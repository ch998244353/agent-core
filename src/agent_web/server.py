"""M06-L06: FastAPI REST + SSE 后端服务与安全只读观测路由。

职责边界：
- 通过 create_app() 工厂注入 SessionManager，零模块级全局状态；
- 使用 lifespan 统一启停空闲会话 TTL 回收器与优雅关机（排空记忆、关闭 MCP 子进程）；
- 暴露完整会话、SSE 流式对话/断线续传、审批恢复、插话转向、停止生成与模型切换路由；
- 暴露 Todo / DAG 任务图 / Skills / MCP / 长期记忆 / 工作区只读文件列表与安全预览路由；
- 预览内容严格经 WorkspaceSandbox 校验、限字节、拦二进制并返回 JSON（配合前端沙箱 iframe）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
import os
from pathlib import Path
from typing import Any, Literal, NoReturn

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent_core.permissions import ApprovalDecision
from agent_core.session import SessionTreeError
from agent_core.workspace_tools import SandboxViolationError

from .session_manager import (
    InvalidSessionIdError,
    SessionBusyError,
    SessionManager,
    SessionNotFoundError,
    SessionStateError,
)
from .stream_bus import StreamBus

# 列出工作区文件时默认跳过的噪音目录
EXCLUDED_DIR_NAMES: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        "node_modules",
        ".venv",
        "venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".agent_state",
    }
)

_CODE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py",
        ".js",
        ".mjs",
        ".ts",
        ".tsx",
        ".jsx",
        ".css",
        ".yaml",
        ".yml",
        ".toml",
        ".sh",
        ".ps1",
        ".go",
        ".rs",
        ".cs",
        ".c",
        ".cpp",
        ".h",
        ".java",
        ".sql",
        ".xml",
    }
)


class CreateSessionRequest(BaseModel):
    session_id: str | None = None


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)


class ApprovalDecisionPayload(BaseModel):
    approved: bool
    reason: str | None = None
    decided_by: str = "user"


class ResumeRequest(BaseModel):
    decisions: dict[str, ApprovalDecisionPayload]


class SteerRequest(BaseModel):
    content: str = Field(..., min_length=1)
    mode: Literal["steering", "followup"] = "steering"


class ModelSlotRequest(BaseModel):
    model: str | None = None


class CancelRequest(BaseModel):
    reason: str = "Cancelled by user"


class CompactRequest(BaseModel):
    instructions: str = ""


class BranchTargetRequest(BaseModel):
    entry_id: str | None = None
    label: str = ""


class CreateMemoryRequest(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    body: str = Field(..., min_length=1)
    kind: Literal["preference", "fact", "procedure", "commitment"] = "fact"
    scope: Literal["project", "global"] = "project"
    code_anchors: list[str] = Field(default_factory=list)
    valid_until: str | None = None


class DreamRequest(BaseModel):
    scope: Literal["all", "project", "global"] = "all"


def _raise_http(exc: Exception) -> NoReturn:
    """将业务与沙箱异常统一翻译为标准 HTTP 状态码。"""
    if isinstance(exc, SessionNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, SessionBusyError):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, (InvalidSessionIdError, SessionStateError, SessionTreeError)):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if isinstance(exc, SandboxViolationError):
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    if isinstance(exc, FileNotFoundError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, IsADirectoryError):
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    raise exc


def _parse_after_seq(query_after_seq: int | None, last_event_id: str | None) -> int:
    """解析续传起始序号：优先使用显式查询参数 after_seq，其次回退标准 Last-Event-ID 头。"""
    if query_after_seq is not None:
        if query_after_seq < 0:
            raise HTTPException(status_code=400, detail="after_seq must be >= 0")
        return query_after_seq
    if last_event_id is None or not last_event_id.strip():
        return 0
    try:
        parsed = int(last_event_id.strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid Last-Event-ID: {last_event_id!r}") from exc
    if parsed < 0:
        raise HTTPException(status_code=400, detail="Last-Event-ID must be >= 0")
    return parsed


def _detect_preview_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".html", ".htm"}:
        return "html"
    if suffix == ".svg":
        return "svg"
    if suffix in {".md", ".markdown"}:
        return "markdown"
    if suffix == ".json":
        return "json"
    if suffix in _CODE_SUFFIXES:
        return "code"
    return "text"


def _sse_response(
    bus: StreamBus,
    request: Request,
    *,
    after_seq: int = 0,
    heartbeat_seconds: float | None = 15.0,
) -> StreamingResponse:
    """将 StreamBus 包装为防缓冲、可感知客户端断连的 SSE StreamingResponse。"""

    async def _event_stream() -> AsyncIterator[str]:
        async with aclosing(
            bus.iter_sse_frames(after_seq=after_seq, heartbeat_seconds=heartbeat_seconds)
        ) as frames:
            async for frame in frames:
                # 仅退出本次 HTTP 推送并退订队列，绝不强杀后台正在落盘的 Agent 回合
                if await request.is_disconnected():
                    break
                yield frame

    return StreamingResponse(
        _event_stream(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _list_workspace_files(root: Path, *, max_entries: int) -> tuple[list[dict[str, Any]], bool]:
    """安全遍历工作区只读文件列表（过滤噪音目录与逃逸符号链接，限制条目数）。"""
    resolved_root = root.resolve()
    entries: list[dict[str, Any]] = []
    truncated = False

    for current_dir, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in EXCLUDED_DIR_NAMES)
        cur_path = Path(current_dir)
        for name in sorted(filenames):
            candidate = cur_path / name
            try:
                resolved_file = candidate.resolve(strict=True)
                resolved_file.relative_to(resolved_root)
                if not resolved_file.is_file():
                    continue
                size = resolved_file.stat().st_size
            except (OSError, ValueError):
                continue

            rel = candidate.relative_to(resolved_root).as_posix()
            entries.append({"path": rel, "size": size, "kind": _detect_preview_kind(candidate)})
            if len(entries) >= max_entries:
                truncated = True
                return entries, truncated
    return entries, truncated


def create_app(
    session_manager: SessionManager,
    *,
    heartbeat_seconds: float | None = 15.0,
    max_preview_bytes: int = 256_000,
    max_file_entries: int = 500,
    static_dir: str | Path | None = None,
    instance_token: str | None = None,
) -> FastAPI:
    """FastAPI 应用工厂：注入 SessionManager 并挂载全部 REST / SSE / 静态资源路由。"""
    if max_preview_bytes <= 0:
        raise ValueError("max_preview_bytes must be > 0")
    if max_file_entries <= 0:
        raise ValueError("max_file_entries must be > 0")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        session_manager.start_reaper()
        try:
            yield
        finally:
            await session_manager.aclose()

    app = FastAPI(title="Agent Web Workbench", version="0.1.0", lifespan=lifespan)

    @app.get("/api/health")
    async def health(response: Response) -> dict[str, str]:
        if instance_token:
            response.headers["X-Agent-Web-Instance"] = instance_token
        return {"status": "ok"}

    @app.get("/api/events")
    async def workspace_events(
        request: Request,
        session_id: str | None = None,
        after_seq: int | None = None,
    ) -> StreamingResponse:
        """工作区级常驻 SSE 事件流（默认尾部订阅，建连即推 `: connected`，支持 session_id 过滤）。"""
        bus = session_manager.notification_bus
        last_event_id = request.headers.get("last-event-id")
        if after_seq is None and (last_event_id is None or not last_event_id.strip()):
            start_seq = bus.latest_seq
        else:
            start_seq = _parse_after_seq(after_seq, last_event_id)

        event_filter = (
            (lambda ev: ev.session_id in (session_id, ""))
            if session_id is not None and session_id.strip()
            else None
        )

        async def _stream() -> AsyncIterator[str]:
            yield ": connected\n\n"
            async with aclosing(
                bus.iter_sse_frames(
                    after_seq=start_seq,
                    heartbeat_seconds=heartbeat_seconds,
                    event_filter=event_filter,
                )
            ) as frames:
                async for frame in frames:
                    if await request.is_disconnected():
                        break
                    yield frame

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream; charset=utf-8",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ---- 会话生命周期路由 ----

    @app.post("/api/sessions", status_code=201)
    async def create_session(body: CreateSessionRequest | None = None) -> dict[str, Any]:
        sid = body.session_id if body is not None else None
        try:
            return await session_manager.create_session(sid)
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/sessions")
    async def list_sessions() -> dict[str, Any]:
        return {"sessions": await session_manager.list_sessions()}

    @app.get("/api/sessions/{sid}")
    async def get_session(sid: str) -> dict[str, Any]:
        try:
            return await session_manager.get_session_detail(sid)
        except Exception as exc:
            _raise_http(exc)

    @app.delete("/api/sessions/{sid}")
    async def delete_session(sid: str, cancel_running: bool = False) -> dict[str, Any]:
        try:
            await session_manager.delete_session(sid, cancel_running=cancel_running)
            return {"deleted": True, "session_id": sid}
        except Exception as exc:
            _raise_http(exc)

    @app.patch("/api/sessions/{sid}/model")
    async def set_model_slot(sid: str, body: ModelSlotRequest) -> dict[str, Any]:
        try:
            return await session_manager.set_model_slot(sid, body.model)
        except Exception as exc:
            _raise_http(exc)

    # ---- 对话、续传、审批与控制路由 ----

    @app.post("/api/sessions/{sid}/chat")
    async def chat(sid: str, body: ChatRequest, request: Request) -> StreamingResponse:
        try:
            turn = await session_manager.start_chat(sid, body.message)
        except Exception as exc:
            _raise_http(exc)
        return _sse_response(
            turn.bus,
            request,
            after_seq=0,
            heartbeat_seconds=heartbeat_seconds,
        )

    @app.get("/api/sessions/{sid}/stream")
    async def stream_session(
        sid: str,
        request: Request,
        after_seq: int | None = None,
    ) -> StreamingResponse:
        seq = _parse_after_seq(after_seq, request.headers.get("last-event-id"))
        try:
            bus = await session_manager.get_active_bus(sid, include_last=True)
        except Exception as exc:
            _raise_http(exc)
        if bus is None:
            raise HTTPException(status_code=404, detail=f"No active or recent stream for session {sid!r}")
        return _sse_response(
            bus,
            request,
            after_seq=seq,
            heartbeat_seconds=heartbeat_seconds,
        )

    @app.post("/api/sessions/{sid}/resume")
    async def resume(sid: str, body: ResumeRequest, request: Request) -> StreamingResponse:
        decisions = {
            call_id: ApprovalDecision(
                approved=payload.approved,
                reason=payload.reason,
                decided_by=payload.decided_by,
            )
            for call_id, payload in body.decisions.items()
        }
        try:
            turn = await session_manager.start_resume(sid, decisions)
        except Exception as exc:
            _raise_http(exc)
        return _sse_response(
            turn.bus,
            request,
            after_seq=0,
            heartbeat_seconds=heartbeat_seconds,
        )

    @app.post("/api/sessions/{sid}/steer")
    async def steer(sid: str, body: SteerRequest) -> dict[str, Any]:
        try:
            await session_manager.steer(sid, body.content, mode=body.mode)
            return {"ok": True, "mode": body.mode}
        except Exception as exc:
            _raise_http(exc)

    @app.post("/api/sessions/{sid}/cancel")
    async def cancel(sid: str, body: CancelRequest | None = None) -> dict[str, Any]:
        reason = body.reason if body is not None else "Cancelled by user"
        try:
            cancelled = await session_manager.cancel(sid, reason=reason)
            return {"cancelled": cancelled}
        except Exception as exc:
            _raise_http(exc)

    # ---- Wave 4: 上下文压缩与树状会话路由 ----

    @app.post("/api/sessions/{sid}/compact")
    async def compact_session(sid: str, body: CompactRequest | None = None) -> dict[str, Any]:
        instructions = body.instructions if body is not None else ""
        try:
            return await session_manager.compact_session(sid, instructions=instructions)
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/sessions/{sid}/tree")
    async def get_session_tree(sid: str) -> dict[str, Any]:
        try:
            return await session_manager.get_tree(sid)
        except Exception as exc:
            _raise_http(exc)

    @app.post("/api/sessions/{sid}/fork")
    async def fork_session(sid: str, body: BranchTargetRequest) -> dict[str, Any]:
        try:
            return await session_manager.fork_session(sid, body.entry_id, label=body.label)
        except Exception as exc:
            _raise_http(exc)

    @app.post("/api/sessions/{sid}/rewind")
    async def rewind_session(sid: str, body: BranchTargetRequest) -> dict[str, Any]:
        try:
            return await session_manager.rewind_session(sid, body.entry_id, label=body.label)
        except Exception as exc:
            _raise_http(exc)

    # ---- 右栏舞台与只读观测路由 ----

    @app.get("/api/sessions/{sid}/todos")
    async def get_todos(sid: str) -> dict[str, Any]:
        try:
            runtime = await session_manager.get_runtime(sid)
        except Exception as exc:
            _raise_http(exc)
        return {
            "items": [
                {"content": item.content, "status": item.status}
                for item in runtime.todo_manager.items
            ]
        }

    @app.get("/api/sessions/{sid}/tasks")
    async def get_tasks(sid: str) -> dict[str, Any]:
        try:
            runtime = await session_manager.get_runtime(sid)
        except Exception as exc:
            _raise_http(exc)
        all_tasks = runtime.task_store.list()
        ready_ids = [t.id for t in runtime.task_store.list_ready_tasks()]
        return {
            "tasks": [t.to_dict() for t in all_tasks],
            "ready_ids": ready_ids,
        }

    @app.get("/api/sessions/{sid}/skills")
    async def get_skills(sid: str) -> dict[str, Any]:
        try:
            runtime = await session_manager.get_runtime(sid)
        except Exception as exc:
            _raise_http(exc)
        runtime.skill_loader.scan()
        return {
            "skills": [
                {"name": meta.name, "description": meta.description}
                for meta in runtime.skill_loader.list_skills()
            ]
        }

    @app.get("/api/sessions/{sid}/mcp")
    async def get_mcp(sid: str) -> dict[str, Any]:
        try:
            runtime = await session_manager.get_runtime(sid)
        except Exception as exc:
            _raise_http(exc)
        return {
            "servers": list(runtime.mcp_manager.connected_server_names),
            "tools": [
                {
                    "prefixed_name": t.prefixed_name,
                    "server_name": t.server_name,
                    "raw_tool_name": t.raw_tool_name,
                    "description": t.spec.description,
                }
                for t in runtime.mcp_manager.list_mounted_tools()
            ],
        }

    @app.get("/api/sessions/{sid}/memory")
    async def get_memory(
        sid: str,
        q: str = "",
        scope: Literal["all", "project", "global"] = "all",
        kind: str | None = None,
        include_history: bool = False,
        limit: int | None = None,
    ) -> dict[str, Any]:
        try:
            return await session_manager.list_or_search_memory(
                sid,
                q=q,
                scope=scope,
                kind=kind,
                include_history=include_history,
                limit=limit,
            )
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/sessions/{sid}/memory/explain")
    async def explain_memory(sid: str, q: str = "") -> dict[str, Any]:
        try:
            return await session_manager.explain_memory(sid, q=q)
        except Exception as exc:
            _raise_http(exc)

    @app.post("/api/sessions/{sid}/memory", status_code=201)
    async def create_memory(sid: str, body: CreateMemoryRequest) -> dict[str, Any]:
        try:
            return await session_manager.create_memory(
                sid,
                name=body.name,
                description=body.description,
                body=body.body,
                kind=body.kind,
                scope=body.scope,
                code_anchors=body.code_anchors,
                valid_until=body.valid_until,
            )
        except Exception as exc:
            _raise_http(exc)

    @app.delete("/api/sessions/{sid}/memory/{card_id}")
    async def delete_memory(
        sid: str,
        card_id: str,
        scope: Literal["project", "global"] = "project",
        reason: str = "",
    ) -> dict[str, Any]:
        try:
            result = await session_manager.delete_memory(
                sid,
                card_id,
                scope=scope,
                reason=reason,
            )
        except Exception as exc:
            _raise_http(exc)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Memory card not found: {card_id!r}")
        return result

    @app.post("/api/sessions/{sid}/memory/dream")
    async def dream_memory(sid: str, body: DreamRequest | None = None) -> dict[str, Any]:
        target_scope = body.scope if body is not None else "all"
        try:
            return await session_manager.dream_memory(sid, scope=target_scope)
        except Exception as exc:
            _raise_http(exc)

    @app.get("/api/sessions/{sid}/files")
    async def list_files(sid: str) -> dict[str, Any]:
        try:
            runtime = await session_manager.get_runtime(sid)
        except Exception as exc:
            _raise_http(exc)
        files, truncated = _list_workspace_files(runtime.sandbox.root, max_entries=max_file_entries)
        return {
            "root": str(runtime.sandbox.root),
            "files": files,
            "truncated": truncated,
        }

    @app.get("/api/sessions/{sid}/files/content")
    async def read_file_content(
        sid: str,
        path: str = Query(..., min_length=1),
    ) -> dict[str, Any]:
        try:
            runtime = await session_manager.get_runtime(sid)
            resolved = runtime.sandbox.resolve_path(
                path,
                must_exist=True,
                mode="read",
                allow_extra_roots=False,
            )
            if resolved.is_dir():
                raise IsADirectoryError(f"Path is a directory: {path!r}")
        except Exception as exc:
            _raise_http(exc)

        total_size = resolved.stat().st_size
        with resolved.open("rb") as fh:
            raw = fh.read(max_preview_bytes + 1)
        truncated = len(raw) > max_preview_bytes
        if truncated:
            raw = raw[:max_preview_bytes]
        if b"\x00" in raw:
            raise HTTPException(status_code=400, detail="Binary file preview is not supported")

        return {
            "path": runtime.sandbox.to_relative(resolved),
            "kind": _detect_preview_kind(resolved),
            "content": raw.decode("utf-8", errors="replace"),
            "size": total_size,
            "truncated": truncated,
        }

    # ---- 原生前端静态资源托管 ----

    resolved_static = (
        Path(static_dir).resolve()
        if static_dir is not None
        else (Path(__file__).resolve().parent / "static")
    )
    if resolved_static.is_dir():
        app.mount("/static", StaticFiles(directory=str(resolved_static)), name="static")

        @app.get("/")
        async def serve_index() -> FileResponse:
            index_file = resolved_static / "index.html"
            if not index_file.is_file():
                raise HTTPException(status_code=404, detail="index.html not found")
            return FileResponse(index_file)

    return app
