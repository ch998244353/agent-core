"""M03-L04 / Wave 1: 树状 JSONL v2+ 会话账本与四阶段运行 Checkpoint 模型。

核心能力：
- 严格 7 类记录拓扑：
  1. 根节点：session_meta（存规范 session_id、冻结 system_prompt、工作区信任态与项目指令元信息）；
  2. 推进树干的 3 类节点：message（可附信封级 runtime_delta）、compaction、context_edit；
  3. 挂载旁路的 2 类节点：checkpoint（信封 anchor_entry_id 锚定，不改动 AgentCheckpoint 结构）、approval_decision；
  4. 分支游标记录：branch_head（fork / rewind / clear，永不覆盖旧历史）。
- 100% 只读 __init__() / load()，仅在持有跨进程文件锁的写路径执行半行崩溃 ftruncate 与一次性 v1→v2 `.v1.bak` 备份；
- 双视图投影：project_display_branch()（UI/记忆提取器完整对话 + 平行 compaction_markers）与
  project_model_view()（沿压缩点 + 共享 L1 交接渲染 + 压缩前思考剥离 + context_edit + runtime_delta 精确回放）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
from typing import Any, Literal
from uuid import uuid4

from .file_io import sync_file_lock
from .messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
    message_from_dict,
    message_to_dict,
    part_from_dict,
    part_to_dict,
)
from .permissions import ApprovalDecision, ApprovalRequest
from .transcript_invariants import (
    merge_handoff_into_kept,
    render_compaction_handoff,
    strip_pre_compaction_thinking,
    strip_thinking_from_message,
)

logger = logging.getLogger(__name__)

SESSION_SCHEMA_VERSION = 2
CheckpointPhase = Literal["model_input", "awaiting_tools", "tools_completed", "final_response"]
SessionRecordType = Literal[
    "session_meta",
    "message",
    "compaction",
    "context_edit",
    "checkpoint",
    "approval_decision",
    "branch_head",
]

_TRUNK_RECORD_TYPES: frozenset[str] = frozenset({"message", "compaction", "context_edit"})
_ALL_RECORD_TYPES: frozenset[str] = frozenset(
    {
        "session_meta",
        "message",
        "compaction",
        "context_edit",
        "checkpoint",
        "approval_decision",
        "branch_head",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_entry_id() -> str:
    return uuid4().hex[:12]


class SessionTreeError(ValueError):
    """树状会话分叉/回退目标非法时抛出的确定性业务错误（Web 层映射为 HTTP 400）。"""


@dataclass(frozen=True, slots=True)
class AgentCheckpoint:
    """四阶段运行检查点（保持字段与值相等性 100% 稳定兼容）。

    当同批次工具遇到人工审批暂停时，phase='awaiting_tools' 会把已跑完的工具结果与
    待审批/未执行的工具调用分开落盘，保证跨进程恢复时已跑完工具绝不重跑且结果顺序严格对齐。
    """

    run_id: str
    phase: CheckpointPhase
    step: int
    checkpoint_id: str = field(default_factory=lambda: uuid4().hex)
    assistant_message: ModelResponse | None = None
    completed_tool_results: tuple[ToolReturnPart | RetryPart, ...] = ()
    pending_tool_calls: tuple[ToolCallPart, ...] = ()
    approval_requests: tuple[ApprovalRequest, ...] = ()
    retries_by_tool: dict[str, int] = field(default_factory=dict)
    consecutive_errors: int = 0
    usage: Usage = field(default_factory=Usage)

    @property
    def is_awaiting_approval(self) -> bool:
        return self.phase == "awaiting_tools" and bool(self.pending_tool_calls)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "run_id": self.run_id,
            "phase": self.phase,
            "step": self.step,
            "assistant_message": (
                message_to_dict(self.assistant_message)
                if self.assistant_message is not None
                else None
            ),
            "completed_tool_results": [part_to_dict(p) for p in self.completed_tool_results],
            "pending_tool_calls": [part_to_dict(tc) for tc in self.pending_tool_calls],
            "approval_requests": [req.to_dict() for req in self.approval_requests],
            "retries_by_tool": dict(self.retries_by_tool),
            "consecutive_errors": self.consecutive_errors,
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "reasoning_tokens": self.usage.reasoning_tokens,
                "cache_read_tokens": self.usage.cache_read_tokens,
                "cache_write_tokens": self.usage.cache_write_tokens,
                "cost_usd": self.usage.cost_usd,
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AgentCheckpoint:
        raw_assistant = data.get("assistant_message")
        assistant_msg: ModelResponse | None = None
        if raw_assistant is not None:
            parsed = message_from_dict(raw_assistant)
            if not isinstance(parsed, ModelResponse):
                raise ValueError("checkpoint assistant_message must be a ModelResponse")
            assistant_msg = parsed

        completed: list[ToolReturnPart | RetryPart] = []
        for item in data.get("completed_tool_results", []):
            part = part_from_dict(item)
            if not isinstance(part, (ToolReturnPart, RetryPart)):
                raise ValueError(f"Invalid completed_tool_results part: {part.kind!r}")
            completed.append(part)

        pending: list[ToolCallPart] = []
        for item in data.get("pending_tool_calls", []):
            part = part_from_dict(item)
            if not isinstance(part, ToolCallPart):
                raise ValueError(f"Invalid pending_tool_calls part: {part.kind!r}")
            pending.append(part)

        approvals = tuple(
            ApprovalRequest.from_dict(item) for item in data.get("approval_requests", [])
        )
        usage_raw = data.get("usage") or {}
        usage = Usage(
            input_tokens=int(usage_raw.get("input_tokens", 0)),
            output_tokens=int(usage_raw.get("output_tokens", 0)),
            reasoning_tokens=int(usage_raw.get("reasoning_tokens", 0)),
            cache_read_tokens=int(usage_raw.get("cache_read_tokens", 0)),
            cache_write_tokens=int(usage_raw.get("cache_write_tokens", 0)),
            cost_usd=(
                float(usage_raw["cost_usd"])
                if usage_raw.get("cost_usd") is not None
                else None
            ),
        )

        return cls(
            checkpoint_id=str(data["checkpoint_id"]),
            run_id=str(data["run_id"]),
            phase=data["phase"],
            step=int(data["step"]),
            assistant_message=assistant_msg,
            completed_tool_results=tuple(completed),
            pending_tool_calls=tuple(pending),
            approval_requests=approvals,
            retries_by_tool={str(k): int(v) for k, v in (data.get("retries_by_tool") or {}).items()},
            consecutive_errors=int(data.get("consecutive_errors", 0)),
            usage=usage,
        )


@dataclass(frozen=True, slots=True)
class SessionEntry:
    """解析后的单条树状 JSONL 节点。"""

    entry_id: str
    parent_id: str | None
    record_type: SessionRecordType
    timestamp: str
    payload: dict[str, Any]
    runtime_delta: str | None = None
    anchor_entry_id: str | None = None


@dataclass(frozen=True, slots=True)
class CompactionMarker:
    """平行于展示消息流的压缩分隔标记（供 UI 展示折叠分割线，不混入 ModelMessage）。"""

    entry_id: str
    parent_id: str | None
    timestamp: str
    summary: str
    first_kept_entry_id: str | None = None
    tokens_before: int | None = None
    tokens_after: int | None = None
    details: dict[str, Any] = field(default_factory=dict)
    display_index: int = 0
    reactive: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "parent_id": self.parent_id,
            "timestamp": self.timestamp,
            "summary": self.summary,
            "first_kept_entry_id": self.first_kept_entry_id,
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "details": dict(self.details),
            "display_index": self.display_index,
            "reactive": self.reactive,
        }


@dataclass(frozen=True, slots=True)
class BranchInfo:
    """会话树分支摘要信息。"""

    branch_id: str
    head_entry_id: str | None
    label: str = ""
    kind: Literal["main", "fork", "rewind", "clear"] = "main"
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "branch_id": self.branch_id,
            "head_entry_id": self.head_entry_id,
            "label": self.label,
            "kind": self.kind,
            "created_at": self.created_at,
        }


@dataclass(frozen=True, slots=True)
class SessionTreeNode:
    """面向 `/tree` 与 `GET /api/sessions/{sid}/tree` 的精简树节点视图。"""

    entry_id: str
    parent_id: str | None
    record_type: SessionRecordType
    timestamp: str
    preview: str
    is_on_active_branch: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "parent_id": self.parent_id,
            "record_type": self.record_type,
            "timestamp": self.timestamp,
            "preview": self.preview,
            "is_on_active_branch": self.is_on_active_branch,
        }


@dataclass(frozen=True, slots=True)
class SessionSnapshot:
    """从 Tree JSONL v2+（向下兼容 v1）重放还原出的不可变会话全景快照。"""

    session_id: str
    messages: tuple[ModelMessage, ...] = ()
    checkpoints: tuple[AgentCheckpoint, ...] = ()
    latest_checkpoint: AgentCheckpoint | None = None
    pending_checkpoint: AgentCheckpoint | None = None
    approval_decisions: dict[str, ApprovalDecision] = field(default_factory=dict)
    corrupted_lines: int = 0
    model_messages: tuple[ModelMessage, ...] = ()
    system_prompt: str | None = None
    workspace_trusted: bool | None = None
    project_instructions_meta: dict[str, Any] = field(default_factory=dict)
    active_leaf_id: str | None = None
    root_entry_id: str | None = None
    compaction_markers: tuple[CompactionMarker, ...] = ()
    branches: tuple[BranchInfo, ...] = ()
    message_entry_ids: tuple[str, ...] = ()
    model_message_entry_ids: tuple[str | None, ...] = ()


@dataclass(slots=True)
class _ParsedLedger:
    """内部解析后的完整树状账本状态（只读解析产物）。"""

    session_id: str
    entries: list[SessionEntry]
    by_id: dict[str, SessionEntry]
    root_entry_id: str | None
    active_leaf_id: str | None
    system_prompt: str | None
    workspace_trusted: bool | None
    project_instructions_meta: dict[str, Any]
    checkpoints: list[tuple[int, AgentCheckpoint]]
    approval_decisions: dict[str, ApprovalDecision]
    branches: list[BranchInfo]
    last_branch_switch_seq: int
    corrupted_lines: int
    has_v1_records: bool
    has_v2_records: bool


def _entry_preview(entry: SessionEntry) -> str:
    """生成树节点短摘要文本（<= 120 字符）。"""
    if entry.record_type == "session_meta":
        return f"session_meta ({entry.payload.get('session_id', '')})"
    if entry.record_type == "message":
        role = entry.payload.get("role", "message")
        parts = entry.payload.get("parts") or []
        texts: list[str] = []
        tool_names: list[str] = []
        for p in parts:
            if not isinstance(p, dict):
                continue
            kind = p.get("kind")
            if kind == "text" and p.get("content"):
                texts.append(str(p["content"]).strip())
            elif kind == "tool_call" and p.get("tool_name"):
                tool_names.append(str(p["tool_name"]))
            elif kind == "tool_return" and p.get("tool_name"):
                tool_names.append(f"return:{p['tool_name']}")
        body = " ".join(texts).replace("\n", " ").strip()
        if not body and tool_names:
            body = "[" + ", ".join(tool_names[:4]) + "]"
        prefix = "user" if role == "request" else "assistant"
        snippet = body[:100] + ("..." if len(body) > 100 else "")
        return f"{prefix}: {snippet}" if snippet else prefix
    if entry.record_type == "compaction":
        summary = str(entry.payload.get("summary") or "").replace("\n", " ").strip()
        return f"compaction: {summary[:90]}" + ("..." if len(summary) > 90 else "")
    if entry.record_type == "context_edit":
        masked = entry.payload.get("masked_replacements") or {}
        return f"context_edit (masked={len(masked)})"
    if entry.record_type == "branch_head":
        kind = entry.payload.get("kind", "fork")
        label = entry.payload.get("label", "")
        target = entry.payload.get("target_entry_id")
        return f"{kind} -> {target or 'root'}" + (f" [{label}]" if label else "")
    return entry.record_type


def _apply_context_edit_to_messages(
    items: list[tuple[str | None, ModelMessage]],
    edit_payload: dict[str, Any],
    *,
    branch_order: dict[str, int],
) -> list[tuple[str | None, ModelMessage]]:
    """按顺序将单条 context_edit 叠加到当前模型视图（替换工具回执文本 & 剥离非加密思考）。"""
    masked_raw = edit_payload.get("masked_replacements") or {}
    masked: dict[str, str] = {str(k): str(v) for k, v in masked_raw.items()}
    strip_before_id = edit_payload.get("stripped_thinking_before_entry_id")
    strip_cutoff = branch_order.get(str(strip_before_id)) if strip_before_id else None

    updated: list[tuple[str | None, ModelMessage]] = []
    for entry_id, msg in items:
        cur = msg
        if isinstance(cur, ModelRequest) and masked:
            changed = False
            new_parts = []
            for part in cur.parts:
                if isinstance(part, ToolReturnPart) and part.tool_call_id in masked:
                    replacement = masked[part.tool_call_id]
                    if part.content != replacement:
                        new_parts.append(replace(part, content=replacement))
                        changed = True
                        continue
                new_parts.append(part)
            if changed:
                cur = ModelRequest(parts=tuple(new_parts), system_prompt=cur.system_prompt)
        elif isinstance(cur, ModelResponse) and strip_cutoff is not None and entry_id is not None:
            pos = branch_order.get(entry_id)
            if pos is not None and pos <= strip_cutoff:
                cur = strip_thinking_from_message(cur, preserve_cryptographic=True)
        updated.append((entry_id, cur))
    return updated


class JsonlSessionStore:
    """Tree JSONL v2+ 会话持久化账本（100% 只读加载 + 跨进程锁写盘 + 双视图投影 + 分叉回退）。"""

    def __init__(self, path: str | Path, *, session_id: str | None = None) -> None:
        self._path = Path(path)
        self._explicit_session_id: str | None = session_id
        self._session_id: str = session_id or uuid4().hex
        self._active_leaf_id: str | None = None
        self._root_entry_id: str | None = None
        self._system_prompt: str | None = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def active_leaf_id(self) -> str | None:
        return self._active_leaf_id

    @property
    def root_entry_id(self) -> str | None:
        return self._root_entry_id

    @property
    def system_prompt(self) -> str | None:
        return self._system_prompt

    @property
    def _lock_path(self) -> Path:
        return self._path.parent / ".lock"

    # ------------------------------------------------------------------
    # 只读解析（绝不写盘、绝不建 .v1.bak、绝不 ftruncate）
    # ------------------------------------------------------------------

    def _parse_ledger(self) -> _ParsedLedger:
        canonical_sid = self._explicit_session_id or self._session_id
        if not self._path.exists():
            return _ParsedLedger(
                session_id=canonical_sid,
                entries=[],
                by_id={},
                root_entry_id=None,
                active_leaf_id=None,
                system_prompt=self._system_prompt,
                workspace_trusted=None,
                project_instructions_meta={},
                checkpoints=[],
                approval_decisions={},
                branches=[],
                last_branch_switch_seq=-1,
                corrupted_lines=0,
                has_v1_records=False,
                has_v2_records=False,
            )

        entries: list[SessionEntry] = []
        by_id: dict[str, SessionEntry] = {}
        root_entry_id: str | None = None
        active_leaf_id: str | None = None
        system_prompt: str | None = None
        workspace_trusted: bool | None = None
        project_instructions_meta: dict[str, Any] = {}
        checkpoints: list[tuple[int, AgentCheckpoint]] = []
        approval_decisions: dict[str, ApprovalDecision] = {}
        branches: list[BranchInfo] = []
        last_branch_switch_seq = -1
        corrupted_lines = 0
        has_v1_records = False
        has_v2_records = False
        session_id = canonical_sid
        v1_prev_trunk_id: str | None = None

        with self._path.open("r", encoding="utf-8") as fp:
            for lineno, raw_line in enumerate(fp, start=1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                try:
                    envelope = json.loads(stripped)
                    if not isinstance(envelope, dict):
                        raise ValueError("JSONL line must be a JSON object")
                    record_type = envelope.get("record_type")
                    if record_type not in _ALL_RECORD_TYPES:
                        raise ValueError(f"Unknown JSONL record_type: {record_type!r}")
                    payload = envelope.get("payload")
                    if not isinstance(payload, dict):
                        raise ValueError("JSONL record payload must be a JSON object")

                    version = int(envelope.get("schema_version", 1))
                    if version >= 2:
                        has_v2_records = True
                    else:
                        has_v1_records = True

                    timestamp = str(envelope.get("timestamp") or "")
                    raw_entry_id = envelope.get("entry_id")
                    entry_id = str(raw_entry_id) if raw_entry_id else f"v1_{lineno:06d}"

                    if "parent_id" in envelope:
                        parent_id = (
                            str(envelope["parent_id"])
                            if envelope["parent_id"] is not None
                            else None
                        )
                    else:
                        # v1 线性历史合成父链：根节点无父，其余挂在上一条主干节点下
                        parent_id = None if record_type == "session_meta" else v1_prev_trunk_id

                    runtime_delta_raw = envelope.get("runtime_delta")
                    runtime_delta = str(runtime_delta_raw) if isinstance(runtime_delta_raw, str) else None
                    anchor_raw = envelope.get("anchor_entry_id")
                    anchor_entry_id = (
                        str(anchor_raw)
                        if anchor_raw is not None
                        else (active_leaf_id if record_type in ("checkpoint", "approval_decision") else None)
                    )

                    # 验证关键记录可反序列化（损坏记录计入 corrupted_lines 并安全跳过）
                    parsed_cp: AgentCheckpoint | None = None
                    parsed_approval: tuple[str, ApprovalDecision] | None = None
                    if record_type == "message":
                        _ = message_from_dict(payload)
                    elif record_type == "checkpoint":
                        parsed_cp = AgentCheckpoint.from_dict(payload)
                    elif record_type == "approval_decision":
                        tc_id = str(payload["tool_call_id"])
                        parsed_approval = (tc_id, ApprovalDecision.from_dict(payload["decision"]))

                    entry = SessionEntry(
                        entry_id=entry_id,
                        parent_id=parent_id,
                        record_type=record_type,
                        timestamp=timestamp,
                        payload=payload,
                        runtime_delta=runtime_delta,
                        anchor_entry_id=anchor_entry_id,
                    )
                    seq = len(entries)
                    entries.append(entry)
                    by_id[entry_id] = entry

                    if record_type == "session_meta":
                        if root_entry_id is None:
                            root_entry_id = entry_id
                        meta_sid = payload.get("session_id")
                        if meta_sid and self._explicit_session_id is None:
                            session_id = str(meta_sid)
                        if "system_prompt" in payload and payload["system_prompt"] is not None:
                            system_prompt = str(payload["system_prompt"])
                        if "workspace_trusted" in payload:
                            wt = payload["workspace_trusted"]
                            workspace_trusted = bool(wt) if wt is not None else None
                        if isinstance(payload.get("project_instructions"), dict):
                            project_instructions_meta = dict(payload["project_instructions"])
                        v1_prev_trunk_id = entry_id
                    elif record_type in _TRUNK_RECORD_TYPES:
                        active_leaf_id = entry_id
                        v1_prev_trunk_id = entry_id
                    elif record_type == "checkpoint" and parsed_cp is not None:
                        checkpoints.append((seq, parsed_cp))
                    elif record_type == "approval_decision" and parsed_approval is not None:
                        approval_decisions[parsed_approval[0]] = parsed_approval[1]
                    elif record_type == "branch_head":
                        target_raw = payload.get("target_entry_id")
                        active_leaf_id = str(target_raw) if target_raw is not None else None
                        last_branch_switch_seq = seq
                        if "system_prompt" in payload and payload["system_prompt"] is not None:
                            system_prompt = str(payload["system_prompt"])
                        kind = str(payload.get("kind") or "fork")
                        if kind not in ("main", "fork", "rewind", "clear"):
                            kind = "fork"
                        branches.append(
                            BranchInfo(
                                branch_id=str(payload.get("branch_id") or entry_id),
                                head_entry_id=active_leaf_id,
                                label=str(payload.get("label") or ""),
                                kind=kind,  # type: ignore[arg-type]
                                created_at=timestamp,
                            )
                        )
                except Exception as exc:
                    corrupted_lines += 1
                    logger.warning(
                        "Skipping corrupted JSONL line %d in %s: %s: %s",
                        lineno,
                        self._path,
                        type(exc).__name__,
                        exc,
                    )

        return _ParsedLedger(
            session_id=session_id,
            entries=entries,
            by_id=by_id,
            root_entry_id=root_entry_id,
            active_leaf_id=active_leaf_id,
            system_prompt=system_prompt,
            workspace_trusted=workspace_trusted,
            project_instructions_meta=project_instructions_meta,
            checkpoints=checkpoints,
            approval_decisions=approval_decisions,
            branches=branches,
            last_branch_switch_seq=last_branch_switch_seq,
            corrupted_lines=corrupted_lines,
            has_v1_records=has_v1_records,
            has_v2_records=has_v2_records,
        )

    def _lineage_entries(
        self,
        ledger: _ParsedLedger,
        leaf_id: str | None,
    ) -> list[SessionEntry]:
        """沿 parent_id 从指定叶节点回溯至根，返回根到叶有序主干节点列表。"""
        if leaf_id is None:
            return []
        chain: list[SessionEntry] = []
        visited: set[str] = set()
        cur_id: str | None = leaf_id
        while cur_id is not None and cur_id not in visited:
            entry = ledger.by_id.get(cur_id)
            if entry is None:
                break
            visited.add(cur_id)
            if entry.record_type in _TRUNK_RECORD_TYPES:
                chain.append(entry)
            cur_id = entry.parent_id
        chain.reverse()
        return chain

    # ------------------------------------------------------------------
    # 双视图投影（展示视图 vs 模型视图）
    # ------------------------------------------------------------------

    def _project_display_from_ledger(
        self,
        ledger: _ParsedLedger,
        leaf_id: str | None,
    ) -> tuple[tuple[ModelMessage, ...], tuple[str, ...], tuple[CompactionMarker, ...]]:
        trunk = self._lineage_entries(ledger, leaf_id)
        messages: list[ModelMessage] = []
        entry_ids: list[str] = []
        markers: list[CompactionMarker] = []

        for entry in trunk:
            if entry.record_type == "message":
                messages.append(message_from_dict(entry.payload))
                entry_ids.append(entry.entry_id)
            elif entry.record_type == "compaction":
                p = entry.payload
                markers.append(
                    CompactionMarker(
                        entry_id=entry.entry_id,
                        parent_id=entry.parent_id,
                        timestamp=entry.timestamp,
                        summary=str(p.get("summary") or ""),
                        first_kept_entry_id=(
                            str(p["first_kept_entry_id"])
                            if p.get("first_kept_entry_id") is not None
                            else None
                        ),
                        tokens_before=(
                            int(p["tokens_before"]) if p.get("tokens_before") is not None else None
                        ),
                        tokens_after=(
                            int(p["tokens_after"]) if p.get("tokens_after") is not None else None
                        ),
                        details=dict(p.get("details") or {}),
                        display_index=len(messages),
                        reactive=bool(p.get("reactive", False)),
                    )
                )

        return tuple(messages), tuple(entry_ids), tuple(markers)

    def _materialize_message_for_model(self, entry: SessionEntry) -> ModelMessage:
        msg = message_from_dict(entry.payload)
        if isinstance(msg, ModelRequest) and entry.runtime_delta:
            msg = ModelRequest(
                parts=(*msg.parts, TextPart(content=entry.runtime_delta)),
                system_prompt=msg.system_prompt,
            )
        return msg

    def _project_model_from_ledger(
        self,
        ledger: _ParsedLedger,
        leaf_id: str | None,
        *,
        allow_pending_tail_tools: bool = False,
    ) -> tuple[tuple[ModelMessage, ...], tuple[str | None, ...]]:
        trunk = self._lineage_entries(ledger, leaf_id)
        if not trunk:
            return (), ()

        branch_order: dict[str, int] = {e.entry_id: idx for idx, e in enumerate(trunk)}
        # 寻找分支上最近一条 compaction 节点
        last_comp_idx = next(
            (i for i in range(len(trunk) - 1, -1, -1) if trunk[i].record_type == "compaction"),
            None,
        )

        # 提取有效 system_prompt（优先冻结于 session_meta / branch_head，否则回退首条消息）
        frozen_sys = ledger.system_prompt
        if frozen_sys is None:
            for e in trunk:
                if e.record_type == "message":
                    raw_sys = e.payload.get("system_prompt")
                    if raw_sys:
                        frozen_sys = str(raw_sys)
                        break

        if last_comp_idx is None:
            items: list[tuple[str | None, ModelMessage]] = [
                (e.entry_id, self._materialize_message_for_model(e))
                for e in trunk
                if e.record_type == "message"
            ]
            edits = [e for e in trunk if e.record_type == "context_edit"]
        else:
            comp_entry = trunk[last_comp_idx]
            p = comp_entry.payload
            first_kept_id = p.get("first_kept_entry_id")

            # P[idx(first_kept):idx(C)]：压缩前保留的尾部消息，经共享 L1 辅助函数剥离压缩前非加密思考
            pre_kept_entries: list[SessionEntry] = []
            if first_kept_id is not None:
                fk_idx = branch_order.get(str(first_kept_id))
                if fk_idx is not None and fk_idx < last_comp_idx:
                    pre_kept_entries = [
                        e for e in trunk[fk_idx:last_comp_idx] if e.record_type == "message"
                    ]

            pre_kept_msgs = strip_pre_compaction_thinking(
                [self._materialize_message_for_model(e) for e in pre_kept_entries],
                preserve_cryptographic=True,
            )
            post_entries = [
                e for e in trunk[last_comp_idx + 1 :] if e.record_type == "message"
            ]
            post_msgs = [self._materialize_message_for_model(e) for e in post_entries]

            handoff_text = render_compaction_handoff(
                summary=str(p.get("summary") or ""),
                details=p.get("details") if isinstance(p.get("details"), dict) else None,
                active_request=str(p.get("active_request") or ""),
                transcript_path=p.get("transcript_path"),
                label=str(p.get("label") or ("Reactive compact" if p.get("reactive") else "Compacted")),
            )

            all_kept_msgs = [*pre_kept_msgs, *post_msgs]
            all_kept_ids: list[str | None] = [
                *[e.entry_id for e in pre_kept_entries],
                *[e.entry_id for e in post_entries],
            ]

            merged_msgs = merge_handoff_into_kept(
                handoff_text,
                all_kept_msgs,
                system_prompt=frozen_sys,
            )
            # 对齐 entry_ids：Level 0 时交接已合并进 kept[0]，Level 1/2 时交接作为独立首条消息
            if len(merged_msgs) == len(all_kept_ids):
                merged_ids: list[str | None] = all_kept_ids
            else:
                merged_ids = [comp_entry.entry_id, *all_kept_ids]

            items = list(zip(merged_ids, merged_msgs, strict=True))
            # 仅叠加压缩之后的 context_edit（以及压缩前针对 pre_kept 的遮蔽）
            fk_bound = branch_order.get(str(first_kept_id), last_comp_idx) if first_kept_id else last_comp_idx
            edits = [
                e
                for i, e in enumerate(trunk)
                if e.record_type == "context_edit" and i >= fk_bound
            ]

        for edit_entry in edits:
            items = _apply_context_edit_to_messages(
                items,
                edit_entry.payload,
                branch_order=branch_order,
            )

        # 若未压缩且首条消息缺少冻结 system_prompt，在索引 0 补挂
        if items and frozen_sys:
            first_id, first_msg = items[0]
            if isinstance(first_msg, ModelRequest) and not first_msg.system_prompt:
                items[0] = (first_id, ModelRequest(parts=first_msg.parts, system_prompt=frozen_sys))

        # 崩溃孤儿工具调用自愈：非审批暂停态且末尾留有悬空 ToolCallPart 时合成中断回执
        if items and not allow_pending_tail_tools:
            _, tail_msg = items[-1]
            if isinstance(tail_msg, ModelResponse) and tail_msg.tool_calls:
                crash_returns = tuple(
                    ToolReturnPart(
                        tool_call_id=tc.tool_call_id,
                        tool_name=tc.tool_name,
                        content="[Interrupted: session ended before tool execution completed]",
                        is_error=True,
                    )
                    for tc in tail_msg.tool_calls
                )
                items.append((None, ModelRequest(parts=crash_returns)))

        return (
            tuple(msg for _, msg in items),
            tuple(eid for eid, _ in items),
        )

    def project_display_branch(
        self,
        leaf_id: str | None = None,
    ) -> tuple[tuple[ModelMessage, ...], tuple[CompactionMarker, ...]]:
        """投影展示分支：返回给 UI 与记忆提取器的纯对话序列及平行压缩分隔标记。"""
        ledger = self._parse_ledger()
        target_leaf = ledger.active_leaf_id if leaf_id is None else leaf_id
        msgs, _, markers = self._project_display_from_ledger(ledger, target_leaf)
        return msgs, markers

    def project_model_view(
        self,
        leaf_id: str | None = None,
        *,
        allow_pending_tail_tools: bool = False,
    ) -> tuple[ModelMessage, ...]:
        """投影模型推理视图：严格对齐压缩交接、思考剥离、观测遮蔽与冻结动态块。"""
        ledger = self._parse_ledger()
        target_leaf = ledger.active_leaf_id if leaf_id is None else leaf_id
        msgs, _ = self._project_model_from_ledger(
            ledger,
            target_leaf,
            allow_pending_tail_tools=allow_pending_tail_tools,
        )
        return msgs

    def load(self) -> SessionSnapshot:
        """100% 只读重放整本 JSONL，还原双视图历史、检查点、审批决议与树状分支状态。"""
        ledger = self._parse_ledger()
        self._session_id = ledger.session_id
        self._root_entry_id = ledger.root_entry_id
        self._active_leaf_id = ledger.active_leaf_id
        if ledger.system_prompt is not None:
            self._system_prompt = ledger.system_prompt

        all_checkpoints = tuple(cp for _, cp in ledger.checkpoints)
        latest: AgentCheckpoint | None = None
        pending: AgentCheckpoint | None = None
        if ledger.checkpoints:
            last_cp_seq, last_cp = ledger.checkpoints[-1]
            latest = last_cp
            # 若 fork/rewind/clear 发生在最新检查点之后，必须清空 pending_checkpoint
            if last_cp.is_awaiting_approval and last_cp_seq > ledger.last_branch_switch_seq:
                pending = last_cp

        display_msgs, display_ids, markers = self._project_display_from_ledger(
            ledger, ledger.active_leaf_id
        )
        model_msgs, model_ids = self._project_model_from_ledger(
            ledger,
            ledger.active_leaf_id,
            allow_pending_tail_tools=(pending is not None),
        )

        return SessionSnapshot(
            session_id=ledger.session_id,
            messages=display_msgs,
            checkpoints=all_checkpoints,
            latest_checkpoint=latest,
            pending_checkpoint=pending,
            approval_decisions=dict(ledger.approval_decisions),
            corrupted_lines=ledger.corrupted_lines,
            model_messages=model_msgs,
            system_prompt=ledger.system_prompt,
            workspace_trusted=ledger.workspace_trusted,
            project_instructions_meta=dict(ledger.project_instructions_meta),
            active_leaf_id=ledger.active_leaf_id,
            root_entry_id=ledger.root_entry_id,
            compaction_markers=markers,
            branches=tuple(ledger.branches),
            message_entry_ids=display_ids,
            model_message_entry_ids=model_ids,
        )

    # ------------------------------------------------------------------
    # 锁内写路径（崩溃半行 ftruncate + 一次性 .v1.bak + 严格 7 类记录）
    # ------------------------------------------------------------------

    def _repair_tail_and_backup_v1_locked(self) -> None:
        """必须在持有 sync_file_lock 期间调用：修剪尾部崩溃半行，并为真实 v1 文件创建一次性 .v1.bak。"""
        if not self._path.exists():
            return
        size = self._path.stat().st_size
        if size == 0:
            return

        raw_bytes = self._path.read_bytes()
        lines = raw_bytes.splitlines(keepends=True)
        last_valid_end = 0
        offset = 0
        has_valid_v1 = False
        has_valid_v2 = False
        needs_truncate = False
        needs_trailing_newline = False

        for idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            line_end = offset + len(raw_line)
            if not stripped:
                offset = line_end
                continue
            try:
                obj = json.loads(stripped.decode("utf-8"))
                if not isinstance(obj, dict) or obj.get("record_type") not in _ALL_RECORD_TYPES:
                    raise ValueError("invalid record")
                ver = int(obj.get("schema_version", 1))
                if ver >= 2:
                    has_valid_v2 = True
                else:
                    has_valid_v1 = True
                last_valid_end = line_end
                if idx == len(lines) - 1 and not raw_line.endswith(b"\n"):
                    needs_trailing_newline = True
            except Exception:
                # 仅当损坏残行位于文件尾部（后续再无合法行）时通过 ftruncate 截断修复
                if idx == len(lines) - 1:
                    needs_truncate = True
            offset = line_end

        if needs_truncate and last_valid_end < len(raw_bytes):
            with self._path.open("r+b") as fp:
                fp.truncate(last_valid_end)
                fp.flush()
                os.fsync(fp.fileno())
        elif needs_trailing_newline:
            with self._path.open("ab") as fp:
                fp.write(b"\n")
                fp.flush()
                os.fsync(fp.fileno())

        # 0 字节保护：仅对至少包含 1 条有效 v1 记录且尚未升级为 v2 的真实旧文件建一次性 .v1.bak
        if has_valid_v1 and not has_valid_v2:
            bak_path = self._path.with_name(self._path.name + ".v1.bak")
            if not bak_path.exists():
                shutil.copy2(self._path, bak_path)

    def _append_records(
        self,
        records: Sequence[tuple[SessionRecordType, dict[str, Any], str | None]],
        *,
        meta_payload: dict[str, Any] | None = None,
    ) -> list[str]:
        """在跨进程文件锁内同步磁盘最新状态、必要时写 session_meta 并顺序追加多条 v2 记录。"""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        written_ids: list[str] = []

        with sync_file_lock(self._lock_path):
            self._repair_tail_and_backup_v1_locked()
            ledger = self._parse_ledger()
            self._session_id = ledger.session_id
            self._root_entry_id = ledger.root_entry_id
            self._active_leaf_id = ledger.active_leaf_id
            if ledger.system_prompt is not None:
                self._system_prompt = ledger.system_prompt

            lines_to_write: list[str] = []
            cur_leaf = self._active_leaf_id

            # 首次写入自动落盘 session_meta 根节点（若调用方尚未显式写入）
            if self._root_entry_id is None and not (records and records[0][0] == "session_meta"):
                root_id = _new_entry_id()
                root_payload: dict[str, Any] = {"session_id": self._session_id}
                if meta_payload:
                    root_payload.update(meta_payload)
                if self._system_prompt is not None and "system_prompt" not in root_payload:
                    root_payload["system_prompt"] = self._system_prompt
                meta_env = {
                    "schema_version": SESSION_SCHEMA_VERSION,
                    "entry_id": root_id,
                    "parent_id": None,
                    "record_type": "session_meta",
                    "timestamp": _utc_now_iso(),
                    "session_id": self._session_id,
                    "payload": root_payload,
                }
                lines_to_write.append(json.dumps(meta_env, ensure_ascii=False, separators=(",", ":")) + "\n")
                self._root_entry_id = root_id
                if cur_leaf is None:
                    cur_leaf = root_id

            for record_type, payload, runtime_delta in records:
                entry_id = _new_entry_id()
                if record_type == "session_meta":
                    parent_id = None
                    if self._root_entry_id is None:
                        self._root_entry_id = entry_id
                elif record_type in _TRUNK_RECORD_TYPES:
                    parent_id = cur_leaf if cur_leaf is not None else self._root_entry_id
                else:
                    # checkpoint / approval_decision / branch_head 均不拉长主干链
                    parent_id = cur_leaf

                envelope: dict[str, Any] = {
                    "schema_version": SESSION_SCHEMA_VERSION,
                    "entry_id": entry_id,
                    "parent_id": parent_id,
                    "record_type": record_type,
                    "timestamp": _utc_now_iso(),
                    "session_id": self._session_id,
                    "payload": payload,
                }
                if runtime_delta is not None and record_type == "message":
                    envelope["runtime_delta"] = runtime_delta
                if record_type in ("checkpoint", "approval_decision"):
                    envelope["anchor_entry_id"] = cur_leaf

                lines_to_write.append(json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n")
                written_ids.append(entry_id)

                if record_type in _TRUNK_RECORD_TYPES:
                    cur_leaf = entry_id
                elif record_type == "branch_head":
                    target_raw = payload.get("target_entry_id")
                    cur_leaf = str(target_raw) if target_raw is not None else None
                    if payload.get("system_prompt") is not None:
                        self._system_prompt = str(payload["system_prompt"])

            with self._path.open("a", encoding="utf-8", newline="\n") as fp:
                for line in lines_to_write:
                    fp.write(line)
                fp.flush()
                os.fsync(fp.fileno())

            self._active_leaf_id = cur_leaf

        return written_ids

    def ensure_session_meta(
        self,
        *,
        system_prompt: str | None = None,
        workspace_trusted: bool | None = None,
        project_instructions: dict[str, Any] | None = None,
    ) -> str:
        """若会话尚未落盘 session_meta，则写入包含冻结系统前缀与信任态的根节点。"""
        if system_prompt is not None:
            self._system_prompt = system_prompt
        ledger = self._parse_ledger()
        if ledger.root_entry_id is not None:
            self._root_entry_id = ledger.root_entry_id
            return ledger.root_entry_id
        payload: dict[str, Any] = {"session_id": self._session_id}
        if system_prompt is not None:
            payload["system_prompt"] = system_prompt
        if workspace_trusted is not None:
            payload["workspace_trusted"] = workspace_trusted
        if project_instructions is not None:
            payload["project_instructions"] = dict(project_instructions)
        ids = self._append_records([("session_meta", payload, None)])
        return ids[0]

    def append_message(
        self,
        message: ModelMessage,
        *,
        runtime_delta: str | None = None,
    ) -> str:
        """追加写入单条强类型消息（可选附带冻结在信封上的 runtime_delta），返回新节点 entry_id。"""
        meta: dict[str, Any] | None = None
        if isinstance(message, ModelRequest) and message.system_prompt and self._system_prompt is None:
            self._system_prompt = message.system_prompt
            meta = {"system_prompt": message.system_prompt}
        ids = self._append_records(
            [("message", message_to_dict(message), runtime_delta)],
            meta_payload=meta,
        )
        return ids[0]

    def append_messages(self, messages: Sequence[ModelMessage]) -> list[str]:
        """按顺序批量追加多条消息，返回各节点 entry_id 列表。"""
        if not messages:
            return []
        meta: dict[str, Any] | None = None
        for msg in messages:
            if isinstance(msg, ModelRequest) and msg.system_prompt and self._system_prompt is None:
                self._system_prompt = msg.system_prompt
                meta = {"system_prompt": msg.system_prompt}
                break
        batch: list[tuple[SessionRecordType, dict[str, Any], str | None]] = [
            ("message", message_to_dict(msg), None) for msg in messages
        ]
        return self._append_records(batch, meta_payload=meta)

    def append_compaction(
        self,
        *,
        summary: str,
        first_kept_entry_id: str | None,
        tokens_before: int | None = None,
        tokens_after: int | None = None,
        details: dict[str, Any] | None = None,
        active_request: str = "",
        transcript_path: str | Path | None = None,
        label: str = "Compacted",
        reactive: bool = False,
    ) -> str:
        """追加写入一条树状 compaction 压缩节点，推进主干叶节点。"""
        payload: dict[str, Any] = {
            "summary": summary,
            "first_kept_entry_id": first_kept_entry_id,
            "tokens_before": tokens_before,
            "tokens_after": tokens_after,
            "details": dict(details or {}),
            "active_request": active_request,
            "transcript_path": str(transcript_path) if transcript_path is not None else None,
            "label": label,
            "reactive": reactive,
        }
        ids = self._append_records([("compaction", payload, None)])
        return ids[0]

    def append_context_edit(
        self,
        *,
        masked_replacements: dict[str, str],
        stripped_thinking_before_entry_id: str | None = None,
        watermark_entry_id: str | None = None,
    ) -> str:
        """追加写入一条纯视图 context_edit 节点（量化遮蔽指针与非加密思考剥离水位线）。"""
        payload: dict[str, Any] = {
            "masked_replacements": dict(masked_replacements),
            "stripped_thinking_before_entry_id": stripped_thinking_before_entry_id,
            "watermark_entry_id": watermark_entry_id,
        }
        ids = self._append_records([("context_edit", payload, None)])
        return ids[0]

    def append_checkpoint(self, checkpoint: AgentCheckpoint) -> str:
        """追加写入一条四阶段运行检查点旁路快照。"""
        ids = self._append_records([("checkpoint", checkpoint.to_dict(), None)])
        return ids[0]

    def append_approval_decision(self, tool_call_id: str, decision: ApprovalDecision) -> str:
        """追加写入一条人类审批决议旁路记录。"""
        ids = self._append_records(
            [
                (
                    "approval_decision",
                    {"tool_call_id": tool_call_id, "decision": decision.to_dict()},
                    None,
                )
            ]
        )
        return ids[0]

    # ------------------------------------------------------------------
    # 强校验分叉 / 回退 / 清空 / LCA / 树视图
    # ------------------------------------------------------------------

    def _validate_branch_target(
        self,
        ledger: _ParsedLedger,
        target_entry_id: str | None,
    ) -> None:
        """校验目标节点必须为 None（清空重置根）或不含 tool_calls 的 ModelResponse 节点。"""
        if target_entry_id is None:
            return
        entry = ledger.by_id.get(target_entry_id)
        if entry is None:
            raise SessionTreeError(f"Unknown target entry_id: {target_entry_id!r}")
        if entry.record_type != "message":
            raise SessionTreeError(
                f"Branch target {target_entry_id!r} must be a completed assistant message, "
                f"got record_type={entry.record_type!r}"
            )
        msg = message_from_dict(entry.payload)
        if not isinstance(msg, ModelResponse):
            raise SessionTreeError(
                f"Branch target {target_entry_id!r} must be an assistant ModelResponse, not a user ModelRequest"
            )
        if msg.tool_calls:
            raise SessionTreeError(
                f"Branch target {target_entry_id!r} contains pending tool_calls and cannot be forked/rewound directly"
            )

    def _switch_branch(
        self,
        target_entry_id: str | None,
        *,
        kind: Literal["fork", "rewind", "clear"],
        label: str = "",
        system_prompt: str | None = None,
    ) -> BranchInfo:
        ledger = self._parse_ledger()
        self._validate_branch_target(ledger, target_entry_id)
        branch_id = f"{kind}_{uuid4().hex[:8]}"
        payload: dict[str, Any] = {
            "branch_id": branch_id,
            "target_entry_id": target_entry_id,
            "label": label,
            "kind": kind,
        }
        if system_prompt is not None:
            payload["system_prompt"] = system_prompt
        self._append_records([("branch_head", payload, None)])
        return BranchInfo(
            branch_id=branch_id,
            head_entry_id=target_entry_id,
            label=label,
            kind=kind,
            created_at=_utc_now_iso(),
        )

    def fork(
        self,
        entry_id: str | None,
        *,
        label: str = "",
        system_prompt: str | None = None,
    ) -> BranchInfo:
        """从指定无挂起工具调用的助手消息节点（或 None 根）创建新分支。"""
        return self._switch_branch(entry_id, kind="fork", label=label, system_prompt=system_prompt)

    def rewind(
        self,
        entry_id: str | None,
        *,
        label: str = "",
        system_prompt: str | None = None,
    ) -> BranchInfo:
        """回退当前活跃叶节点到指定历史助手节点（或 None 根），旧分支完整保留在树中。"""
        return self._switch_branch(entry_id, kind="rewind", label=label, system_prompt=system_prompt)

    def clear(
        self,
        *,
        system_prompt: str | None = None,
        label: str = "clear",
    ) -> BranchInfo:
        """清空当前对话分支到空根（持久化 branch_head，重启绝不复活旧历史；可选刷新 system_prompt）。"""
        return self._switch_branch(None, kind="clear", label=label, system_prompt=system_prompt)

    def lca(self, entry_a: str | None, entry_b: str | None) -> str | None:
        """计算树状账本中两个节点的最近公共祖先（供 fork/rewind 后重锚记忆提取游标）。"""
        if not entry_a or not entry_b:
            return None
        ledger = self._parse_ledger()
        if entry_a not in ledger.by_id or entry_b not in ledger.by_id:
            return None

        ancestors_a: set[str] = set()
        cur: str | None = entry_a
        while cur is not None and cur not in ancestors_a:
            entry = ledger.by_id.get(cur)
            if entry is None:
                break
            ancestors_a.add(cur)
            cur = entry.parent_id

        visited_b: set[str] = set()
        cur = entry_b
        while cur is not None and cur not in visited_b:
            if cur in ancestors_a:
                # 避免返回 session_meta 根节点作为消息游标
                found = ledger.by_id.get(cur)
                if found is not None and found.record_type == "session_meta":
                    return None
                return cur
            entry = ledger.by_id.get(cur)
            if entry is None:
                break
            visited_b.add(cur)
            cur = entry.parent_id
        return None

    def get_tree(self) -> dict[str, Any]:
        """导出完整会话树视图（契合 CLI `/tree` 与 Web `GET /api/sessions/{sid}/tree`）。"""
        ledger = self._parse_ledger()
        active_chain = self._lineage_entries(ledger, ledger.active_leaf_id)
        active_ids = {e.entry_id for e in active_chain}
        if ledger.root_entry_id is not None:
            active_ids.add(ledger.root_entry_id)

        nodes = [
            SessionTreeNode(
                entry_id=e.entry_id,
                parent_id=e.parent_id,
                record_type=e.record_type,
                timestamp=e.timestamp,
                preview=_entry_preview(e),
                is_on_active_branch=e.entry_id in active_ids,
            ).to_dict()
            for e in ledger.entries
            if e.record_type in ("session_meta", "message", "compaction", "context_edit", "branch_head")
        ]
        return {
            "session_id": ledger.session_id,
            "active_leaf_id": ledger.active_leaf_id,
            "branches": [b.to_dict() for b in ledger.branches],
            "nodes": nodes,
        }
