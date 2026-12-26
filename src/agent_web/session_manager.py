"""M06-L04 / Wave 4: 多会话生命周期管理、后台回合调度、每作用域记忆池与常驻事件总线。

Wave 4 升级要点：
- 按 `(resolved_project_dir, resolved_global_dir)` 池化共享 `MemoryService`，各会话运行时
  以 `owns_memory_service=False` 复用（空闲回收仅做有界 `flush_session(timeout=5.0)`）；
- 12 行纯内存 `_disk_summary_cache[sid] = (size_bytes, mtime_ns, summary)` 加速会话列表读取；
- 使用 `WeakValueDictionary` `_load_locks` 端到端守护 `create_session` / `_get_or_load` / `delete_session`，
  删除会话时先停回合 → `cancel_session` 等待后台协程彻底退出 → `aclose()` → 删除 `.jsonl`/`.v1.bak`/`tool_results/<sid>/`；
- 常驻工作区 `_notification_bus = StreamBus(max_history=200, subscriber_queue_maxsize=128)` 承接 `MemoryService` 刷新推送；
- `_run_turn_worker` 对 HTTP/厂商异常脱敏（`safe_error_summary`），对普通异常做密钥脱敏并保留可读信息；
- 暴露压缩（`compact_session`）、树状视图与分叉回退（`get_tree`/`fork_session`/`rewind_session`）及记忆治理接口。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import aclosing, suppress
from dataclasses import dataclass, field, replace
import inspect
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Literal
from uuid import uuid4
import weakref

from agent_core.cli import AgentRuntime, AgentRuntimeConfig
from agent_core.context import CancelToken, SteeringInbox
from agent_core.events import AgentEvent
from agent_core.memory import MemoryService, ScopedMemoryPolicy
from agent_core.messages import message_to_dict
from agent_core.models.base import ModelProvider, ModelSlots
from agent_core.permissions import ApprovalDecision
from agent_core.redaction import is_http_or_provider_error, redact_secrets, safe_error_summary
from agent_core.session import JsonlSessionStore
from agent_core.workspace_tools import WorkspaceSandbox

from .stream_bus import StreamBus, WebStreamEvent, encode_agent_event

SessionStatus = Literal["idle", "running", "awaiting_approval"]
RuntimeFactory = Callable[[str, Path], AgentRuntime]
McpHook = Callable[[AgentRuntime], Awaitable[None] | None]

# 仅允许字母数字开头，后接字母数字/下划线/短横线，最长 64 字符，彻底杜绝 ../ 与隐藏文件名
SESSION_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class SessionError(Exception):
    """Web 会话管理器异常基类。"""


class InvalidSessionIdError(SessionError):
    """非法的 session_id（不满足字符白名单或越界）。"""


class SessionNotFoundError(SessionError):
    """目标会话既不在内存中也不存在于磁盘。"""


class SessionBusyError(SessionError):
    """目标会话当前正在运行一轮回合或等待审批，拒绝并发重入/冲突操作。"""


class SessionStateError(SessionError):
    """目标会话所处状态不允许执行当前操作（如未审批先发新聊天、已存在同名会话等）。"""


def validate_session_id(session_id: str) -> str:
    """校验 session_id 是否符合安全白名单。"""
    if not isinstance(session_id, str) or not SESSION_ID_PATTERN.match(session_id):
        raise InvalidSessionIdError(
            f"Invalid session_id {session_id!r}: must match {SESSION_ID_PATTERN.pattern}"
        )
    return session_id


@dataclass(slots=True)
class ActiveTurn:
    """正在后台运行的单轮回合句柄（通过 task 强引用防止被 GC 提前回收）。"""

    turn_id: str
    bus: StreamBus
    task: asyncio.Task[None]
    cancel_token: CancelToken
    inbox: SteeringInbox
    started_at: float


@dataclass(slots=True)
class SessionRecord:
    """单个会话在内存中的托管记录。"""

    session_id: str
    session_path: Path
    runtime: AgentRuntime
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_active_at: float = 0.0
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    active_turn: ActiveTurn | None = None
    last_bus: StreamBus | None = None
    model_override: str | None = None

    @property
    def status(self) -> SessionStatus:
        if self.active_turn is not None:
            return "running"
        if self.runtime.pending_checkpoint is not None:
            return "awaiting_approval"
        return "idle"

    @property
    def effective_model(self) -> str:
        return self.model_override or self.runtime.spec.model or self.runtime.spec.model_slot


class SessionManager:
    """多会话生命周期管理器、每作用域记忆池与后台回合调度中枢。"""

    def __init__(
        self,
        workspace: str | Path,
        *,
        model: ModelProvider | ModelSlots | None = None,
        base_config: AgentRuntimeConfig | None = None,
        state_dir: str | Path | None = None,
        idle_ttl_seconds: float | None = 1800.0,
        reap_interval_seconds: float = 60.0,
        max_history_per_turn: int | None = 2000,
        runtime_factory: RuntimeFactory | None = None,
        mcp_hook: McpHook | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if runtime_factory is None and model is None:
            raise ValueError("Either 'model' or 'runtime_factory' must be provided")
        if idle_ttl_seconds is not None and idle_ttl_seconds <= 0:
            raise ValueError("idle_ttl_seconds must be > 0 or None")
        if reap_interval_seconds <= 0:
            raise ValueError("reap_interval_seconds must be > 0")

        self.workspace = Path(workspace).resolve()
        self.state_dir = (
            Path(state_dir).resolve() if state_dir is not None else (self.workspace / ".agent_state")
        )
        self.sessions_dir = self.state_dir / "sessions"
        self.model = model
        self._base_config = base_config
        self._idle_ttl_seconds = idle_ttl_seconds
        self._reap_interval_seconds = reap_interval_seconds
        self._max_history_per_turn = max_history_per_turn
        self._runtime_factory = runtime_factory
        self._mcp_hook = mcp_hook
        self._clock = clock

        self._records: dict[str, SessionRecord] = {}
        self._load_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = (
            weakref.WeakValueDictionary()
        )
        self._disk_summary_cache: dict[str, tuple[int, int, dict[str, Any]]] = {}
        self._memory_pool: dict[tuple[str, str], MemoryService] = {}
        self._notification_bus = StreamBus(max_history=200, subscriber_queue_maxsize=128)
        self._stop_event = asyncio.Event()
        self._reaper_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def notification_bus(self) -> StreamBus:
        """工作区级常驻 SSE 通知总线（供 GET /api/events 消费记忆变更等后台推送）。"""
        return self._notification_bus

    async def _on_memory_changed(self, payload: dict[str, Any]) -> None:
        if self._closed or self._notification_bus.closed:
            return
        await self._notification_bus.emit(
            WebStreamEvent(
                event="memory_changed",
                data=dict(payload),
                session_id=str(payload.get("session_id") or ""),
            )
        )

    def _get_or_create_memory_service(self, cfg: AgentRuntimeConfig) -> MemoryService | None:
        if not cfg.enable_memory:
            return None
        project_dir = (cfg.state_dir or self.state_dir) / "memory"
        global_dir = cfg.global_memory_dir
        proj_key = os.path.normcase(str(project_dir.resolve()))
        glob_key = os.path.normcase(str(global_dir.resolve())) if global_dir is not None else ""
        pool_key = (proj_key, glob_key)
        svc = self._memory_pool.get(pool_key)
        if svc is None:
            svc = MemoryService(
                project_dir,
                global_dir=global_dir,
                sandbox=WorkspaceSandbox(self.workspace),
                model=self.model,
                embedding_provider=cfg.embedding_provider,
                on_memory_changed=self._on_memory_changed,
            )
            self._memory_pool[pool_key] = svc
        return svc

    def _session_path(self, session_id: str) -> Path:
        sid = validate_session_id(session_id)
        root = self.sessions_dir.resolve()
        candidate = (root / f"{sid}.jsonl").resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise InvalidSessionIdError(f"session_id escapes sessions_dir: {sid!r}") from exc
        return candidate

    def _get_load_lock(self, session_id: str) -> asyncio.Lock:
        lock = self._load_locks.get(session_id)
        if lock is None:
            lock = asyncio.Lock()
            self._load_locks[session_id] = lock
        return lock

    def _build_runtime(self, session_id: str, session_path: Path) -> AgentRuntime:
        if self._runtime_factory is not None:
            return self._runtime_factory(session_id, session_path)
        assert self.model is not None
        if self._base_config is not None:
            cfg = replace(
                self._base_config,
                workspace=self.workspace,
                state_dir=self.state_dir,
                session_path=session_path,
                session_id=session_id,
                owns_memory_service=False,
            )
        else:
            cfg = AgentRuntimeConfig(
                workspace=self.workspace,
                state_dir=self.state_dir,
                session_path=session_path,
                session_id=session_id,
                owns_memory_service=False,
            )
        pooled_memory = self._get_or_create_memory_service(cfg)
        return AgentRuntime(
            cfg,
            self.model,
            memory_service=pooled_memory,
            on_memory_changed=self._on_memory_changed,
            owns_model=False,
        )

    async def _start_runtime(self, session_id: str, session_path: Path) -> AgentRuntime:
        runtime = self._build_runtime(session_id, session_path)
        try:
            await runtime.start()
            if self._mcp_hook is not None:
                maybe = self._mcp_hook(runtime)
                if inspect.isawaitable(maybe):
                    await maybe
        except Exception:
            await runtime.aclose()
            raise
        return runtime

    def _summarize_record(self, rec: SessionRecord) -> dict[str, Any]:
        return {
            "session_id": rec.session_id,
            "status": rec.status,
            "message_count": len(rec.runtime.history),
            "has_pending_approval": rec.runtime.pending_checkpoint is not None,
            "model": rec.effective_model,
            "model_override": rec.model_override,
            "updated_at": rec.updated_at,
            "loaded": True,
        }

    def _summarize_disk(self, session_id: str, path: Path) -> dict[str, Any]:
        stat = path.stat()
        cached = self._disk_summary_cache.get(session_id)
        if cached is not None and cached[0] == stat.st_size and cached[1] == stat.st_mtime_ns:
            return dict(cached[2])
        snapshot = JsonlSessionStore(path, session_id=session_id).load()
        has_pending = snapshot.pending_checkpoint is not None
        default_model = self._base_config.model_name if self._base_config is not None else ""
        summary = {
            "session_id": session_id,
            "status": "awaiting_approval" if has_pending else "idle",
            "message_count": len(snapshot.messages),
            "has_pending_approval": has_pending,
            "model": default_model or "default",
            "model_override": None,
            "updated_at": stat.st_mtime,
            "loaded": False,
        }
        self._disk_summary_cache[session_id] = (stat.st_size, stat.st_mtime_ns, summary)
        return dict(summary)

    async def _get_or_load(self, session_id: str) -> SessionRecord:
        sid = validate_session_id(session_id)
        existing = self._records.get(sid)
        if existing is not None:
            return existing
        path = self._session_path(sid)
        load_lock = self._get_load_lock(sid)
        async with load_lock:
            existing = self._records.get(sid)
            if existing is not None:
                return existing
            if not path.exists():
                raise SessionNotFoundError(f"Session not found: {sid!r}")
            runtime = await self._start_runtime(sid, path)
            mtime = path.stat().st_mtime
            now_mono = self._clock()
            record = SessionRecord(
                session_id=sid,
                session_path=path,
                runtime=runtime,
                last_active_at=now_mono,
                created_at=mtime,
                updated_at=mtime,
            )
            self._records[sid] = record
            self._disk_summary_cache.pop(sid, None)
            return record

    async def create_session(self, session_id: str | None = None) -> dict[str, Any]:
        """新建会话、创建独立 JSONL 占位文件并启动 AgentRuntime。"""
        if self._closed:
            raise SessionStateError("SessionManager is closed")
        sid = validate_session_id(session_id) if session_id is not None else uuid4().hex[:12]
        path = self._session_path(sid)
        load_lock = self._get_load_lock(sid)
        async with load_lock:
            if sid in self._records or path.exists():
                raise SessionStateError(f"Session already exists: {sid!r}")
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            path.touch(exist_ok=False)
            try:
                runtime = await self._start_runtime(sid, path)
            except Exception:
                path.unlink(missing_ok=True)
                raise
            now_wall = time.time()
            record = SessionRecord(
                session_id=sid,
                session_path=path,
                runtime=runtime,
                last_active_at=self._clock(),
                created_at=now_wall,
                updated_at=now_wall,
            )
            self._records[sid] = record
            self._disk_summary_cache.pop(sid, None)
            return self._summarize_record(record)

    async def list_sessions(self) -> list[dict[str, Any]]:
        """列出全部会话（合并内存活跃会话与磁盘上尚未加载的 JSONL 会话）。"""
        items: dict[str, dict[str, Any]] = {}
        for sid, rec in list(self._records.items()):
            items[sid] = self._summarize_record(rec)
        if self.sessions_dir.exists():
            for entry in self.sessions_dir.iterdir():
                if not entry.is_file() or entry.suffix != ".jsonl":
                    continue
                sid = entry.stem
                if sid in items or not SESSION_ID_PATTERN.match(sid):
                    continue
                items[sid] = self._summarize_disk(sid, entry)
        return sorted(items.values(), key=lambda x: x["updated_at"], reverse=True)

    async def get_runtime(self, session_id: str) -> AgentRuntime:
        """获取并按需加载目标会话的 AgentRuntime（供观测路由读取只读状态）。"""
        record = await self._get_or_load(session_id)
        record.last_active_at = self._clock()
        return record.runtime

    async def get_session_detail(self, session_id: str) -> dict[str, Any]:
        """获取会话完整详情（含 JSONL 还原历史、待审批卡片、上下文预算诊断与压缩分隔标记）。"""
        record = await self._get_or_load(session_id)
        record.last_active_at = self._clock()
        summary = self._summarize_record(record)
        pending = record.runtime.pending_checkpoint
        bus = record.active_turn.bus if record.active_turn is not None else record.last_bus
        available_slots: list[str] = []
        if isinstance(record.runtime.model, ModelSlots):
            available_slots = sorted(record.runtime.model.slot_names)
        snapshot = record.runtime.session_store.load()
        return {
            **summary,
            "active_turn_id": record.active_turn.turn_id if record.active_turn is not None else None,
            "latest_seq": bus.latest_seq if bus is not None else 0,
            "messages": [message_to_dict(m) for m in record.runtime.history],
            "pending_checkpoint": pending.to_dict() if pending is not None else None,
            "approval_requests": [req.to_dict() for req in pending.approval_requests] if pending is not None else [],
            "available_slots": available_slots,
            "context_budget": record.runtime.get_context_diagnostics().to_dict(),
            "compactions": [m.to_dict() for m in snapshot.compaction_markers],
        }

    async def delete_session(self, session_id: str, *, cancel_running: bool = False) -> None:
        """端到端持锁删除会话：停回合 → 取消后台记忆协程 → 关闭运行时 → 清理磁盘与产物目录。"""
        sid = validate_session_id(session_id)
        path = self._session_path(sid)
        load_lock = self._get_load_lock(sid)

        async with load_lock:
            record = self._records.get(sid)
            if record is None and not path.exists():
                raise SessionNotFoundError(f"Session not found: {sid!r}")

            if record is not None:
                async with record.lock:
                    turn = record.active_turn
                    if turn is not None:
                        if not cancel_running:
                            raise SessionBusyError(f"Session {sid!r} is currently running")
                        await self._stop_turn(turn, reason="Session deleted")
                    self._records.pop(sid, None)
                if record.runtime.memory_service is not None:
                    with suppress(Exception):
                        await record.runtime.memory_service.cancel_session(sid)
                await record.runtime.aclose()
            else:
                for svc in list(self._memory_pool.values()):
                    with suppress(Exception):
                        await svc.cancel_session(sid)

            path.unlink(missing_ok=True)
            path.with_name(path.name + ".v1.bak").unlink(missing_ok=True)
            tool_results_dir = self.state_dir / "tool_results" / sid
            if tool_results_dir.exists():
                shutil.rmtree(tool_results_dir, ignore_errors=True)
            self._disk_summary_cache.pop(sid, None)

    async def set_model_slot(self, session_id: str, model_or_slot: str | None) -> dict[str, Any]:
        """设置或重置会话级模型/槽位覆盖（下一次回合生效）。"""
        record = await self._get_or_load(session_id)
        normalized = model_or_slot.strip() if isinstance(model_or_slot, str) else None
        record.model_override = normalized or None
        record.runtime.set_model_override(record.model_override)
        record.last_active_at = self._clock()
        record.updated_at = time.time()
        return self._summarize_record(record)

    # ------------------------------------------------------------------
    # Wave 4: 手动压缩 / 树状会话查看、分叉与回退 / 记忆治理
    # ------------------------------------------------------------------

    async def compact_session(
        self,
        session_id: str,
        *,
        instructions: str = "",
    ) -> dict[str, Any]:
        """手动触发上下文压缩（running 或 awaiting_approval 状态一律 409）。"""
        record = await self._get_or_load(session_id)
        async with record.lock:
            if record.status in ("running", "awaiting_approval"):
                raise SessionBusyError(
                    f"Session {record.session_id!r} cannot be compacted while {record.status}"
                )
            res = await record.runtime.compact_now(instructions=instructions)
            record.last_active_at = self._clock()
            record.updated_at = time.time()
            return res

    async def get_tree(self, session_id: str) -> dict[str, Any]:
        """返回会话完整树状结构视图（供 GET /api/sessions/{sid}/tree）。"""
        record = await self._get_or_load(session_id)
        record.last_active_at = self._clock()
        return record.runtime.session_store.get_tree()

    async def fork_session(
        self,
        session_id: str,
        entry_id: str | None,
        *,
        label: str = "",
    ) -> dict[str, Any]:
        """从指定助手节点（或 None 根）分叉（running 返回 409；非法节点抛 SessionTreeError -> 400）。"""
        record = await self._get_or_load(session_id)
        async with record.lock:
            if record.active_turn is not None:
                raise SessionBusyError(f"Session {record.session_id!r} is currently running")
            res = record.runtime.fork_branch(entry_id, label=label)
            record.last_bus = None
            record.last_active_at = self._clock()
            record.updated_at = time.time()
            return res

    async def rewind_session(
        self,
        session_id: str,
        entry_id: str | None,
        *,
        label: str = "",
    ) -> dict[str, Any]:
        """回退到指定历史助手节点（或 None 根）（running 返回 409；非法节点抛 SessionTreeError -> 400）。"""
        record = await self._get_or_load(session_id)
        async with record.lock:
            if record.active_turn is not None:
                raise SessionBusyError(f"Session {record.session_id!r} is currently running")
            res = record.runtime.rewind_branch(entry_id, label=label)
            record.last_bus = None
            record.last_active_at = self._clock()
            record.updated_at = time.time()
            return res

    async def list_or_search_memory(
        self,
        session_id: str,
        *,
        q: str = "",
        scope: Literal["all", "project", "global"] = "all",
        kind: str | None = None,
        include_history: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """查询/检索长期记忆（同时兼容旧字段 enabled/index/records 与 Wave 4 增量元数据）。"""
        runtime = await self.get_runtime(session_id)
        svc = runtime.memory_service
        trusted = runtime.workspace_trusted
        policy = runtime.memory_policy
        has_any_readable = (
            svc is not None
            and (
                policy.allow_project_read
                or (policy.include_global and runtime.config.global_memory_dir is not None)
            )
        )
        if not has_any_readable or svc is None:
            return {"enabled": False, "trusted": trusted, "index": "", "records": []}

        eff_limit = limit if limit is not None else (10 if q.strip() else 100)
        eff_limit = max(1, min(200, int(eff_limit)))
        hits, _ = await svc.recall(
            q,
            policy=policy,
            mode="explicit",
            scope=scope,
            kind=kind,
            include_history=include_history,
            limit=eff_limit,
            budget=runtime.run_budget,
        )
        records = [
            {
                "filename": h.card.filename,
                "name": h.card.name,
                "mem_type": h.card.kind,
                "description": h.card.description,
                "body": h.card.body,
                "id": h.card.id,
                "kind": h.card.kind,
                "scope": h.card.scope,
                "status": h.card.status,
                "provenance": h.card.provenance,
                "updated_at": h.card.updated_at,
                "valid_until": h.card.valid_until,
                "code_anchors": list(h.card.code_anchors),
                "staleness": h.staleness,
                "score": round(h.score, 4),
            }
            for h in hits
        ]
        index_lines = [
            f"- [{r['scope']}/{r['kind']}] {r['name']}: {r['description']}" for r in records[:50]
        ]
        return {
            "enabled": True,
            "trusted": trusted,
            "index": "\n".join(index_lines),
            "records": records,
        }

    async def explain_memory(self, session_id: str, *, q: str = "") -> dict[str, Any]:
        runtime = await self.get_runtime(session_id)
        if runtime.memory_service is None:
            raise SessionStateError("Long-term memory is disabled for this session")
        _, trace = await runtime.memory_service.recall(
            q,
            policy=runtime.memory_policy,
            mode="explicit",
            limit=10,
            budget=runtime.run_budget,
        )
        return trace.to_dict()

    async def create_memory(
        self,
        session_id: str,
        *,
        name: str,
        description: str,
        body: str,
        kind: str = "fact",
        scope: Literal["project", "global"] = "project",
        code_anchors: Sequence[str] = (),
        valid_until: str | None = None,
    ) -> dict[str, Any]:
        runtime = await self.get_runtime(session_id)
        if runtime.memory_service is None:
            raise SessionStateError("Long-term memory is disabled for this session")
        base_policy = runtime.memory_policy
        eff_policy = ScopedMemoryPolicy(
            include_global=base_policy.include_global or (scope == "global"),
            allow_global_write=(scope == "global" and runtime.config.global_memory_dir is not None),
            allow_project_read=base_policy.allow_project_read,
            allow_project_write=base_policy.allow_project_write,
        )
        try:
            card = await runtime.memory_service.save_card(
                name=name,
                description=description,
                body=body,
                kind=kind,
                scope=scope,
                code_anchors=code_anchors,
                valid_until=valid_until,
                policy=eff_policy,
                source="web",
                human_approved=True,
                explicit_user_action=True,
                session_id=session_id,
            )
        except (PermissionError, ValueError) as exc:
            raise SessionStateError(str(exc)) from exc
        return {
            "id": card.id,
            "filename": card.filename,
            "name": card.name,
            "mem_type": card.kind,
            "kind": card.kind,
            "scope": card.scope,
            "status": card.status,
            "provenance": card.provenance,
            "description": card.description,
            "body": card.body,
            "updated_at": card.updated_at,
            "valid_until": card.valid_until,
            "code_anchors": list(card.code_anchors),
        }

    async def delete_memory(
        self,
        session_id: str,
        card_id: str,
        *,
        scope: Literal["project", "global"] = "project",
        reason: str = "",
    ) -> dict[str, Any] | None:
        runtime = await self.get_runtime(session_id)
        if runtime.memory_service is None:
            raise SessionStateError("Long-term memory is disabled for this session")
        base_policy = runtime.memory_policy
        eff_policy = ScopedMemoryPolicy(
            include_global=base_policy.include_global or (scope == "global"),
            allow_global_write=(scope == "global" and runtime.config.global_memory_dir is not None),
            allow_project_read=base_policy.allow_project_read,
            allow_project_write=base_policy.allow_project_write,
        )
        try:
            archived = await runtime.memory_service.forget_card(
                card_id,
                scope=scope,
                reason=reason or "archived via Web UI",
                policy=eff_policy,
                human_approved=True,
                explicit_user_action=True,
                session_id=session_id,
            )
        except (PermissionError, ValueError) as exc:
            raise SessionStateError(str(exc)) from exc
        if archived is None:
            return None
        return {
            "archived": True,
            "id": archived.id,
            "scope": archived.scope,
            "status": archived.status,
        }

    async def dream_memory(
        self,
        session_id: str,
        *,
        scope: Literal["all", "project", "global"] = "all",
    ) -> dict[str, Any]:
        runtime = await self.get_runtime(session_id)
        if runtime.memory_service is None:
            raise SessionStateError("Long-term memory is disabled for this session")
        base_policy = runtime.memory_policy
        eff_policy = ScopedMemoryPolicy(
            include_global=base_policy.include_global,
            allow_global_write=(
                scope in ("all", "global") and runtime.config.global_memory_dir is not None
            ),
            allow_project_read=base_policy.allow_project_read,
            allow_project_write=base_policy.allow_project_write,
        )
        outcome = await runtime.memory_service.run_dream(
            scope=scope,
            policy=eff_policy,
            budget=runtime.run_budget,
            force=True,
            session_id=session_id,
        )
        return outcome.to_dict()

    # ------------------------------------------------------------------
    # 对话流、恢复、Steering 与取消
    # ------------------------------------------------------------------

    async def start_chat(self, session_id: str, user_input: str) -> ActiveTurn:
        """在后台 Task 中启动一轮新对话，立刻返回 ActiveTurn（含 StreamBus）。"""
        if not user_input or not user_input.strip():
            raise SessionStateError("user_input must not be empty")
        record = await self._get_or_load(session_id)
        async with record.lock:
            if record.active_turn is not None:
                raise SessionBusyError(f"Session {record.session_id!r} already has an active turn")
            if record.runtime.pending_checkpoint is not None:
                raise SessionStateError(
                    f"Session {record.session_id!r} is awaiting approval; resume before chatting"
                )
            token = CancelToken()
            inbox = SteeringInbox()
            stream = record.runtime.run_turn(
                user_input,
                cancel_token=token,
                inbox=inbox,
                model_override=record.model_override,
            )
            return self._spawn_turn(record, stream, cancel_token=token, inbox=inbox)

    async def start_resume(
        self,
        session_id: str,
        approval_decisions: Mapping[str, ApprovalDecision],
    ) -> ActiveTurn:
        """携带审批决议在后台 Task 中恢复暂停回合，立刻返回 ActiveTurn。"""
        record = await self._get_or_load(session_id)
        async with record.lock:
            if record.active_turn is not None:
                raise SessionBusyError(f"Session {record.session_id!r} already has an active turn")
            if record.runtime.pending_checkpoint is None:
                raise SessionStateError(
                    f"Session {record.session_id!r} has no pending approval checkpoint"
                )
            token = CancelToken()
            inbox = SteeringInbox()
            stream = record.runtime.resume_turn(
                approval_decisions,
                cancel_token=token,
                inbox=inbox,
                model_override=record.model_override,
            )
            return self._spawn_turn(record, stream, cancel_token=token, inbox=inbox)

    def _spawn_turn(
        self,
        record: SessionRecord,
        stream: AsyncIterator[AgentEvent],
        *,
        cancel_token: CancelToken,
        inbox: SteeringInbox,
    ) -> ActiveTurn:
        turn_id = uuid4().hex[:12]
        bus = StreamBus(max_history=self._max_history_per_turn)
        now_mono = self._clock()
        holder: list[ActiveTurn] = []

        async def _runner() -> None:
            turn = holder[0]
            await self._run_turn_worker(record, turn, stream)

        task = asyncio.create_task(_runner(), name=f"session-{record.session_id}-{turn_id}")
        turn = ActiveTurn(
            turn_id=turn_id,
            bus=bus,
            task=task,
            cancel_token=cancel_token,
            inbox=inbox,
            started_at=now_mono,
        )
        holder.append(turn)
        record.active_turn = turn
        record.last_active_at = now_mono
        record.updated_at = time.time()
        return turn

    async def _run_turn_worker(
        self,
        record: SessionRecord,
        turn: ActiveTurn,
        stream: AsyncIterator[AgentEvent],
    ) -> None:
        try:
            async with aclosing(stream) as guarded:
                async for raw_event in guarded:
                    record.last_active_at = self._clock()
                    record.updated_at = time.time()
                    web_event = encode_agent_event(
                        raw_event,
                        session_id=record.session_id,
                        turn_id=turn.turn_id,
                    )
                    await turn.bus.emit(web_event)
        except asyncio.CancelledError:
            await turn.bus.emit(
                WebStreamEvent(
                    event="error",
                    data={"message": turn.cancel_token.reason or "Turn cancelled", "code": "cancelled"},
                    session_id=record.session_id,
                    turn_id=turn.turn_id,
                )
            )
            raise
        except Exception as exc:
            # HTTP/厂商异常仅吐安全摘要；普通非 HTTP 异常脱敏密钥并保留可读消息（保单测兼容）
            safe_msg = (
                safe_error_summary(exc)
                if is_http_or_provider_error(exc)
                else redact_secrets(str(exc))[:500]
            )
            await turn.bus.emit(
                WebStreamEvent(
                    event="error",
                    data={"message": safe_msg, "code": type(exc).__name__},
                    session_id=record.session_id,
                    turn_id=turn.turn_id,
                )
            )
        finally:
            turn.bus.mark_closed()
            record.last_bus = turn.bus
            if record.active_turn is turn:
                record.active_turn = None
            record.last_active_at = self._clock()
            record.updated_at = time.time()

    async def get_active_bus(self, session_id: str, *, include_last: bool = True) -> StreamBus | None:
        """获取当前正在运行回合的 StreamBus（或刚结束回合的缓存 bus，供断线补发）。"""
        sid = validate_session_id(session_id)
        record = self._records.get(sid)
        if record is None:
            if not self._session_path(sid).exists():
                raise SessionNotFoundError(f"Session not found: {sid!r}")
            return None
        record.last_active_at = self._clock()
        if record.active_turn is not None:
            return record.active_turn.bus
        return record.last_bus if include_last else None

    async def steer(
        self,
        session_id: str,
        content: str,
        *,
        mode: Literal["steering", "followup"] = "steering",
    ) -> None:
        """向正在运行的回合投递中途插话（steering）或收尾追问（followup）。"""
        if not content or not content.strip():
            raise SessionStateError("steer content must not be empty")
        sid = validate_session_id(session_id)
        record = self._records.get(sid)
        if record is None:
            if not self._session_path(sid).exists():
                raise SessionNotFoundError(f"Session not found: {sid!r}")
            raise SessionStateError(f"Session {sid!r} is not currently running")
        turn = record.active_turn
        if turn is None:
            raise SessionStateError(f"Session {sid!r} is not currently running")
        if mode == "followup":
            turn.inbox.push_followup(content)
        else:
            turn.inbox.push_steering(content)
        record.last_active_at = self._clock()

    async def cancel(self, session_id: str, *, reason: str = "Cancelled by user") -> bool:
        """向正在运行的回合发出协作取消信号；若当前空闲则返回 False。"""
        sid = validate_session_id(session_id)
        record = self._records.get(sid)
        if record is None:
            if not self._session_path(sid).exists():
                raise SessionNotFoundError(f"Session not found: {sid!r}")
            return False
        turn = record.active_turn
        if turn is None:
            return False
        turn.cancel_token.cancel(reason)
        record.last_active_at = self._clock()
        return True

    async def _stop_turn(self, turn: ActiveTurn, *, reason: str, grace_seconds: float = 2.0) -> None:
        turn.cancel_token.cancel(reason)
        if turn.task.done():
            return
        try:
            await asyncio.wait_for(asyncio.shield(turn.task), timeout=grace_seconds)
        except TimeoutError:
            turn.task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await turn.task
        except (asyncio.CancelledError, Exception):
            pass

    async def reap_idle_once(self) -> list[str]:
        """执行一轮空闲 TTL 清理：仅回收 idle 会话，跳过 running 与 awaiting_approval。"""
        if self._idle_ttl_seconds is None:
            return []
        evicted: list[str] = []
        now = self._clock()
        for sid, record in list(self._records.items()):
            if record.status != "idle" or (now - record.last_active_at) < self._idle_ttl_seconds:
                continue
            should_close = False
            async with record.lock:
                if (
                    record.status == "idle"
                    and (self._clock() - record.last_active_at) >= self._idle_ttl_seconds
                ):
                    self._records.pop(sid, None)
                    should_close = True
            if should_close:
                await record.runtime.aclose()
                evicted.append(sid)
        return evicted

    async def _reaper_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=self._reap_interval_seconds)
                break
            except TimeoutError:
                with suppress(Exception):
                    await self.reap_idle_once()

    def start_reaper(self) -> None:
        """启动后台空闲会话 TTL 定期清理任务（幂等）。"""
        if self._idle_ttl_seconds is None or self._closed:
            return
        if self._reaper_task is not None and not self._reaper_task.done():
            return
        self._stop_event.clear()
        self._reaper_task = asyncio.create_task(self._reaper_loop(), name="session-idle-reaper")

    async def aclose(self) -> None:
        """优雅关机：停止清理器 -> 取消活跃回合 -> 关闭运行时 -> 关通知总线 -> 释放池化记忆服务。"""
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._reaper_task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await self._reaper_task
            self._reaper_task = None

        records = list(self._records.values())
        self._records.clear()
        for record in records:
            turn = record.active_turn
            if turn is not None:
                await self._stop_turn(turn, reason="Server shutting down")
        for record in records:
            with suppress(Exception):
                await record.runtime.aclose()

        self._notification_bus.mark_closed()

        pooled = list(self._memory_pool.values())
        self._memory_pool.clear()
        for svc in pooled:
            with suppress(Exception):
                await svc.aclose()
        self._disk_summary_cache.clear()
