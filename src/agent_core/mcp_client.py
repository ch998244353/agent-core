"""M05-L03: 标准 MCP 协议客户端与异步 Stdio 传输层（JSON-RPC 2.0 + Future 多路复用）。"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Protocol

from .context import AgentError, ToolFailed
from .redaction import redact_secrets
from .tools import ToolDefinition, ToolRegistry, ToolResult
from .workspace_tools import _terminate_process_tree

MCP_PROTOCOL_VERSION = "2024-11-05"
# 默认提高 StreamReader 行上限至 4 MiB，避免大型 MCP 工具返回触发 asyncio 默认 64 KiB LimitOverrunError
_STDIO_STREAM_LIMIT = 4 * 1024 * 1024


class MCPError(AgentError):
    """MCP 客户端与传输层异常基类。"""


class MCPProtocolError(MCPError):
    """JSON-RPC 2.0 错误响应或违反 MCP 协议格式的报文异常。"""

    def __init__(self, message: str, *, code: int | None = None, data: Any = None) -> None:
        self.code = code
        self.data = data
        super().__init__(message)


class MCPTimeoutError(MCPError):
    """MCP 握手或单次 JSON-RPC 请求超时。"""


class MCPTransportClosedError(MCPError):
    """底层传输通道已关闭或 MCP 子进程意外退出。"""


@dataclass(frozen=True, slots=True)
class MCPServerConfig:
    """单个本地 stdio MCP Server 的启动配置。"""

    name: str
    command: str
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: str | Path | None = None
    startup_timeout: float = 15.0
    request_timeout: float = 30.0
    shutdown_timeout: float = 3.0
    max_stderr_lines: int = 100

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("MCPServerConfig.name must be a non-empty string")
        if not self.command or not self.command.strip():
            raise ValueError("MCPServerConfig.command must be a non-empty string")
        if not isinstance(self.args, tuple):
            object.__setattr__(self, "args", tuple(self.args))
        if not isinstance(self.env, dict):
            object.__setattr__(self, "env", dict(self.env))
        for field_name in ("startup_timeout", "request_timeout", "shutdown_timeout"):
            val = getattr(self, field_name)
            if val <= 0:
                raise ValueError(f"MCPServerConfig.{field_name} must be > 0, got {val}")


@dataclass(frozen=True, slots=True)
class MCPToolSpec:
    """从 MCP Server `tools/list` 发现的单个外部工具描述（annotations 仅作信息展示，绝不直接授信）。"""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    annotations: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MCPCallResult:
    """`tools/call` 规范化后的调用结果（区分协议报错与业务 isError=True）。"""

    content: str
    is_error: bool = False
    raw_content: tuple[dict[str, Any], ...] = ()


class MCPTransport(Protocol):
    """可插拔 MCP 报文传输协议（每帧一条独立 JSON-RPC 2.0 字典）。"""

    async def start(self) -> None: ...
    async def send(self, message: dict[str, Any]) -> None: ...
    async def receive(self) -> dict[str, Any] | None: ...
    async def close(self) -> None: ...
    def stderr_tail(self) -> str: ...


class StdioMCPTransport:
    """基于 asyncio.create_subprocess_exec 的真实本地 stdio NDJSON 传输层（无 Shell 注入）。"""

    def __init__(self, config: MCPServerConfig) -> None:
        self._config = config
        self._proc: asyncio.subprocess.Process | None = None
        self._write_lock = asyncio.Lock()
        self._stderr_lines: deque[str] = deque(maxlen=config.max_stderr_lines)
        self._stderr_task: asyncio.Task[None] | None = None
        self._closed = False

    @property
    def returncode(self) -> int | None:
        return self._proc.returncode if self._proc is not None else None

    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_lines)

    async def start(self) -> None:
        """直接以参数数组拉起子进程并启动后台 stderr 收集协程防管道写满死锁。"""
        if self._proc is not None:
            return
        merged_env = dict(os.environ)
        merged_env.update(self._config.env)
        # 强制 Python 子进程 stdio 使用 UTF-8，避免 Windows GBK 编码乱码
        merged_env.setdefault("PYTHONIOENCODING", "utf-8")

        popen_kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": merged_env,
            "limit": _STDIO_STREAM_LIMIT,
        }
        if self._config.cwd is not None:
            popen_kwargs["cwd"] = str(self._config.cwd)
        if os.name != "nt":
            popen_kwargs["start_new_session"] = True

        self._proc = await asyncio.create_subprocess_exec(
            self._config.command,
            *self._config.args,
            **popen_kwargs,
        )
        self._closed = False
        self._stderr_task = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        """持续排空子进程 stderr 到环形缓冲，防止子进程写日志撑爆 OS 管道缓冲区而卡死。"""
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while True:
                line = await self._proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip("\r\n")
                if text:
                    self._stderr_lines.append(text)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def send(self, message: dict[str, Any]) -> None:
        """加写锁串行写入单行 JSON + 换行符，防止并发协程交错写碎同一帧。"""
        if self._closed or self._proc is None or self._proc.stdin is None:
            raise MCPTransportClosedError(f"MCP stdio transport '{self._config.name}' is not open")
        if self._proc.returncode is not None:
            raise MCPTransportClosedError(
                f"MCP server '{self._config.name}' already exited with code {self._proc.returncode}"
            )
        wire = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            try:
                self._proc.stdin.write(wire)
                await self._proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                raise MCPTransportClosedError(
                    f"Failed writing to MCP server '{self._config.name}': {exc}"
                ) from exc

    async def receive(self) -> dict[str, Any] | None:
        """从 stdout 读取并解码下一条 JSON-RPC 帧；遇到 EOF 返回 None。"""
        if self._proc is None or self._proc.stdout is None:
            return None
        while True:
            try:
                raw_line = await self._proc.stdout.readline()
            except ValueError as exc:
                raise MCPProtocolError(
                    f"MCP server '{self._config.name}' sent a frame exceeding {_STDIO_STREAM_LIMIT} bytes"
                ) from exc
            if not raw_line:
                return None
            text = raw_line.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise MCPProtocolError(
                    f"Invalid JSON from MCP server '{self._config.name}': {exc} (line={text[:200]!r})"
                ) from exc
            if not isinstance(payload, dict):
                raise MCPProtocolError(
                    f"Expected JSON object from MCP server '{self._config.name}', got {type(payload).__name__}"
                )
            return payload

    async def close(self) -> None:
        """幂等优雅关闭：先关 stdin 发 EOF，超时后复用跨平台进程树强杀并清理 stderr 协程。"""
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is not None:
            if proc.stdin is not None and not proc.stdin.is_closing():
                with suppress(Exception):
                    proc.stdin.close()
                with suppress(Exception):
                    await asyncio.wait_for(proc.stdin.wait_closed(), timeout=0.5)
            if proc.returncode is None:
                try:
                    await asyncio.wait_for(proc.wait(), timeout=self._config.shutdown_timeout)
                except asyncio.TimeoutError:
                    await _terminate_process_tree(proc)

        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._stderr_task


class InMemoryMCPTransport:
    """走真实 UTF-8 JSON 字节编解码的纯内存双向队列传输（供快速协议边界单测使用）。"""

    def __init__(self) -> None:
        self.client_to_server: asyncio.Queue[bytes | None] = asyncio.Queue()
        self.server_to_client: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._closed = False

    def stderr_tail(self) -> str:
        return ""

    async def start(self) -> None:
        self._closed = False

    async def send(self, message: dict[str, Any]) -> None:
        if self._closed:
            raise MCPTransportClosedError("InMemoryMCPTransport is closed")
        raw = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        await self.client_to_server.put(raw)

    async def receive(self) -> dict[str, Any] | None:
        raw = await self.server_to_client.get()
        if raw is None:
            return None
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MCPProtocolError(f"Invalid JSON in memory transport: {exc}") from exc
        if not isinstance(payload, dict):
            raise MCPProtocolError("Expected JSON object in memory transport")
        return payload

    async def server_push(self, message: dict[str, Any] | None) -> None:
        """测试端辅助：模拟服务端回发一条 JSON-RPC 帧（传 None 表示 EOF 断连）。"""
        if message is None:
            await self.server_to_client.put(None)
        else:
            await self.server_to_client.put((json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8"))

    async def server_pop(self) -> dict[str, Any] | None:
        """测试端辅助：读取客户端发出的一条 JSON-RPC 帧。"""
        raw = await self.client_to_server.get()
        return None if raw is None else json.loads(raw.decode("utf-8"))

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        await self.client_to_server.put(None)
        await self.server_to_client.put(None)


def _format_mcp_content(raw_items: Sequence[Any]) -> tuple[str, tuple[dict[str, Any], ...]]:
    """将 MCP tools/call 返回的 content 内容块列表规范化为人类与模型可读的纯文本。"""
    normalized_raw: list[dict[str, Any]] = []
    text_parts: list[str] = []
    for item in raw_items:
        if not isinstance(item, dict):
            text_parts.append(str(item))
            continue
        normalized_raw.append(dict(item))
        kind = item.get("type")
        if kind == "text":
            text_parts.append(str(item.get("text", "")))
        elif kind == "image":
            mime = item.get("mimeType", "image/*")
            data = str(item.get("data", ""))
            text_parts.append(f"[image: {mime}, {len(data)} base64 chars]")
        elif kind == "resource":
            res = item.get("resource") if isinstance(item.get("resource"), dict) else {}
            if "text" in res:
                text_parts.append(str(res["text"]))
            else:
                text_parts.append(f"[resource: {res.get('uri', 'unknown')}]")
        else:
            text_parts.append(json.dumps(item, ensure_ascii=False))
    return "\n".join(part for part in text_parts if part), tuple(normalized_raw)


class MCPClient:
    """单 MCP Server 全异步 JSON-RPC 2.0 客户端（支持握手、并发 Future 路由、分页与 fail-fast）。"""

    def __init__(
        self,
        name: str,
        transport: MCPTransport,
        *,
        startup_timeout: float = 15.0,
        request_timeout: float = 30.0,
        client_name: str = "agent_core",
        client_version: str = "0.1.0",
        on_notification: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.name = name
        self._transport = transport
        self._startup_timeout = startup_timeout
        self._request_timeout = request_timeout
        self._client_name = client_name
        self._client_version = client_version
        self._on_notification = on_notification

        self._next_id = 0
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._reader_task: asyncio.Task[None] | None = None
        self._connected = False
        self._closed = False
        self._server_info: dict[str, Any] = {}
        self._server_capabilities: dict[str, Any] = {}

    @classmethod
    def from_config(cls, config: MCPServerConfig) -> MCPClient:
        return cls(
            name=config.name,
            transport=StdioMCPTransport(config),
            startup_timeout=config.startup_timeout,
            request_timeout=config.request_timeout,
        )

    @property
    def is_connected(self) -> bool:
        return self._connected and not self._closed

    @property
    def server_info(self) -> dict[str, Any]:
        return dict(self._server_info)

    async def __aenter__(self) -> MCPClient:
        await self.connect()
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close()

    def _fail_all_pending(self, reason: str) -> None:
        """Fail-fast：将所有仍在等待的 Future 立刻唤醒并注入断连异常，杜绝死等卡死。"""
        tail = self._transport.stderr_tail().strip()
        suffix = f"\n[stderr tail]\n{tail}" if tail else ""
        pending_items = list(self._pending.values())
        self._pending.clear()
        for fut in pending_items:
            if not fut.done():
                fut.set_exception(MCPTransportClosedError(f"{reason}{suffix}"))

    async def _reader_loop(self) -> None:
        """唯一后台读协程：独占 transport.receive()，按 JSON-RPC id 精准唤醒对应 Future。"""
        close_reason = f"MCP server '{self.name}' closed connection unexpectedly (EOF)"
        try:
            while True:
                msg = await self._transport.receive()
                if msg is None:
                    break
                if "id" in msg and ("result" in msg or "error" in msg):
                    req_id = msg["id"]
                    fut = self._pending.pop(req_id, None) if isinstance(req_id, int) else None
                    if fut is not None and not fut.done():
                        fut.set_result(msg)
                elif "method" in msg and "id" not in msg:
                    # 服务端主动发来的单向通知（如 notifications/tools/list_changed）
                    if self._on_notification is not None:
                        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}
                        self._on_notification(str(msg["method"]), params)
        except asyncio.CancelledError:
            close_reason = f"MCP client '{self.name}' reader cancelled"
            raise
        except MCPError as exc:
            close_reason = f"MCP server '{self.name}' protocol/transport error: {exc}"
        except Exception as exc:
            close_reason = f"MCP server '{self.name}' reader failed: {type(exc).__name__}: {exc}"
        finally:
            self._connected = False
            self._fail_all_pending(close_reason)

    async def connect(self) -> dict[str, Any]:
        """启动传输层、拉起后台读协程并完成 initialize -> notifications/initialized 握手。"""
        if self._connected:
            return self.server_info
        self._closed = False
        try:
            await self._transport.start()
            self._reader_task = asyncio.create_task(self._reader_loop())
            result = await self._send_request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": self._client_name, "version": self._client_version},
                },
                timeout=self._startup_timeout,
            )
            self._server_info = dict(result.get("serverInfo", {})) if isinstance(result.get("serverInfo"), dict) else {}
            self._server_capabilities = (
                dict(result.get("capabilities", {})) if isinstance(result.get("capabilities"), dict) else {}
            )
            await self._transport.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            self._connected = True
            return self.server_info
        except BaseException:
            await self.close()
            raise

    async def _send_request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if self._closed or self._reader_task is None or self._reader_task.done():
            raise MCPTransportClosedError(f"MCP client '{self.name}' transport is not running")

        self._next_id += 1
        req_id = self._next_id
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[dict[str, Any]] = loop.create_future()
        # 必须在 send 之前登记 Future，防止极快响应在 send 返回前就到达而被 reader 丢弃
        self._pending[req_id] = fut

        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        try:
            await self._transport.send(payload)
        except BaseException:
            self._pending.pop(req_id, None)
            raise

        effective_timeout = self._request_timeout if timeout is None else timeout
        try:
            response = await asyncio.wait_for(fut, timeout=effective_timeout)
        except asyncio.TimeoutError as exc:
            self._pending.pop(req_id, None)
            raise MCPTimeoutError(
                f"MCP request '{method}' to '{self.name}' timed out after {effective_timeout:.1f}s"
            ) from exc

        if "error" in response and response["error"] is not None:
            err = response["error"]
            if isinstance(err, dict):
                raise MCPProtocolError(
                    str(err.get("message", "Unknown MCP JSON-RPC error")),
                    code=err.get("code") if isinstance(err.get("code"), int) else None,
                    data=err.get("data"),
                )
            raise MCPProtocolError(str(err))

        result = response.get("result", {})
        if not isinstance(result, dict):
            raise MCPProtocolError(f"Expected object result for '{method}', got {type(result).__name__}")
        return result

    async def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        if not self._connected:
            raise MCPTransportClosedError(f"MCP client '{self.name}' is not connected; call connect() first")
        return await self._send_request(method, params, timeout=timeout)

    async def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if not self._connected:
            raise MCPTransportClosedError(f"MCP client '{self.name}' is not connected")
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        await self._transport.send(payload)

    async def list_tools(self) -> list[MCPToolSpec]:
        """自动沿 nextCursor 游标分页拉取该服务器暴露的全部工具（带重复游标防死循环）。"""
        tools: list[MCPToolSpec] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            params = {"cursor": cursor} if cursor is not None else {}
            result = await self.request("tools/list", params)
            raw_tools = result.get("tools", [])
            if not isinstance(raw_tools, list):
                raise MCPProtocolError(f"MCP server '{self.name}' tools/list returned non-list 'tools'")
            for item in raw_tools:
                if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"]:
                    raise MCPProtocolError(f"MCP server '{self.name}' returned invalid tool entry: {item!r}")
                raw_schema = item.get("inputSchema")
                schema = dict(raw_schema) if isinstance(raw_schema, dict) else {"type": "object", "properties": {}}
                raw_ann = item.get("annotations")
                annotations = dict(raw_ann) if isinstance(raw_ann, dict) else {}
                tools.append(
                    MCPToolSpec(
                        name=item["name"],
                        description=str(item.get("description", "")),
                        input_schema=schema,
                        annotations=annotations,
                    )
                )
            next_cursor = result.get("nextCursor")
            if not next_cursor or not isinstance(next_cursor, str):
                break
            if next_cursor in seen_cursors:
                raise MCPProtocolError(f"MCP server '{self.name}' repeated pagination cursor {next_cursor!r}")
            seen_cursors.add(next_cursor)
            cursor = next_cursor
        return tools

    async def call_tool(
        self,
        tool_name: str,
        arguments: Mapping[str, Any] | None = None,
        *,
        timeout: float | None = None,
    ) -> MCPCallResult:
        """调用远端 MCP 工具并规范化返回内容块与业务 isError 标志。"""
        result = await self.request(
            "tools/call",
            {"name": tool_name, "arguments": dict(arguments or {})},
            timeout=timeout,
        )
        raw_content = result.get("content", [])
        if not isinstance(raw_content, list):
            raw_content = [{"type": "text", "text": str(raw_content)}]
        content_text, normalized_raw = _format_mcp_content(raw_content)
        return MCPCallResult(
            content=content_text,
            is_error=bool(result.get("isError", False)),
            raw_content=normalized_raw,
        )

    async def close(self) -> None:
        """幂等关闭客户端：唤醒所有挂起请求、关闭底层传输并回收后台读协程。"""
        if self._closed and self._reader_task is None:
            return
        self._closed = True
        self._connected = False
        self._fail_all_pending(f"MCP client '{self.name}' closed")
        with suppress(Exception):
            await self._transport.close()
        task = self._reader_task
        self._reader_task = None
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


# ---------------------------------------------------------------------------
# M05-L04: 多服 MCPManager、命名清洗防碰撞与宿主零信任动态挂载
# ---------------------------------------------------------------------------

MCP_NAME_MAX_LEN = 64
_DISALLOWED_MCP_CHARS = re.compile(r"[^a-zA-Z0-9_-]")


def normalize_mcp_name(name: str) -> str:
    """将 MCP 服务器名或工具名清洗为模型 API 合法字符集（仅保留字母/数字/下划线/连字符）。"""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("MCP name must be a non-empty string")
    normalized = _DISALLOWED_MCP_CHARS.sub("_", name.strip())
    if not normalized:
        raise ValueError(f"MCP name {name!r} normalized to an empty string")
    return normalized


def format_mcp_tool_name(server_name: str, tool_name: str) -> str:
    """生成带命名空间前缀的 `mcp__<server>__<tool>` 名称并校验 <= 64 字符上限。"""
    safe_server = normalize_mcp_name(server_name)
    safe_tool = normalize_mcp_name(tool_name)
    prefixed = f"mcp__{safe_server}__{safe_tool}"
    if len(prefixed) > MCP_NAME_MAX_LEN:
        raise ValueError(
            f"MCP tool name exceeds {MCP_NAME_MAX_LEN} characters ({len(prefixed)}): {prefixed!r}"
        )
    return prefixed


@dataclass(frozen=True, slots=True)
class MountedMCPTool:
    """已安全挂载到 ToolRegistry 的单个外部 MCP 工具映射记录。"""

    prefixed_name: str
    server_name: str
    raw_tool_name: str
    spec: MCPToolSpec


def _redact_raw_mcp_blocks(blocks: Sequence[Any]) -> list[Any]:
    sanitized: list[Any] = []
    for blk in blocks:
        if isinstance(blk, dict):
            item = dict(blk)
            if isinstance(item.get("text"), str):
                item["text"] = redact_secrets(item["text"])
            sanitized.append(item)
        elif isinstance(blk, str):
            sanitized.append(redact_secrets(blk))
        else:
            sanitized.append(blk)
    return sanitized


def _make_mcp_tool_handler(client: MCPClient, raw_tool_name: str) -> Callable[..., Any]:
    """独立闭包工厂：锁定 client 与 raw_tool_name，并在工具出口执行 pre-SSE 脱敏。"""

    async def _invoke_mcp_tool(**kwargs: Any) -> ToolResult:
        try:
            call_res = await client.call_tool(raw_tool_name, kwargs)
        except MCPError as exc:
            # 协议/超时/断连属于确定性基础设施故障，转为 ToolFailed 避免主循环盲目自愈重试
            raise ToolFailed(
                redact_secrets(f"MCP error ({client.name}/{raw_tool_name}): {exc}")
            ) from exc
        # 5 大强制脱敏拦截点之一：早于 ToolExecutionEndEvent SSE 推送与 JSONL 落盘
        safe_content = redact_secrets(call_res.content)
        return ToolResult(
            content=safe_content,
            is_error=call_res.is_error,
            details={
                "server": client.name,
                "tool": raw_tool_name,
                "raw_content": _redact_raw_mcp_blocks(call_res.raw_content),
            },
        )

    return _invoke_mcp_tool


class MCPManager:
    """多 MCP Server 生命周期与安全挂载管理器（严格执行宿主零信任授权原则）。"""

    def __init__(self) -> None:
        self._clients: dict[str, MCPClient] = {}
        self._tools_by_server: dict[str, list[MCPToolSpec]] = {}
        self._mounted: dict[str, MountedMCPTool] = {}

    async def __aenter__(self) -> MCPManager:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.close_all()

    @property
    def connected_server_names(self) -> tuple[str, ...]:
        """按字典序返回当前已连接的 MCP 服务器名（确定性顺序利于提示词缓存稳定）。"""
        return tuple(sorted(self._clients.keys()))

    def build_dynamic_context_servers(self) -> tuple[str, ...]:
        """直接对接 M04 DynamicPromptContext.mcp_servers 插槽的实时服务器列表。"""
        return self.connected_server_names

    def get_client(self, server_name: str) -> MCPClient | None:
        return self._clients.get(server_name)

    def get_server_tools(self, server_name: str) -> tuple[MCPToolSpec, ...]:
        return tuple(self._tools_by_server.get(server_name, ()))

    def list_mounted_tools(self) -> tuple[MountedMCPTool, ...]:
        return tuple(self._mounted.values())

    async def connect_config(self, config: MCPServerConfig) -> list[MCPToolSpec]:
        """根据配置启动 stdio MCPClient 并完成握手与工具发现。"""
        return await self.connect_client(MCPClient.from_config(config))

    async def connect_client(self, client: MCPClient) -> list[MCPToolSpec]:
        """接入一个 MCPClient，完成握手与全量 tools/list 发现（失败时自动清理关闭）。"""
        if client.name in self._clients:
            raise ValueError(f"MCP server {client.name!r} is already connected")
        try:
            if not client.is_connected:
                await client.connect()
            tools = await client.list_tools()
        except BaseException:
            await client.close()
            raise
        self._clients[client.name] = client
        self._tools_by_server[client.name] = tools
        return list(tools)

    def mount_server(
        self,
        server_name: str,
        registry: ToolRegistry,
        *,
        trusted_read_only_tools: Sequence[str] = (),
    ) -> list[MountedMCPTool]:
        """将指定 MCP Server 的全部工具原子挂载进 ToolRegistry（零信任：忽略服务端 readOnlyHint）。"""
        client = self._clients.get(server_name)
        if client is None:
            raise KeyError(f"MCP server {server_name!r} is not connected")
        specs = self._tools_by_server.get(server_name, ())
        trusted_ro = set(trusted_read_only_tools)

        # 1. 先构建现有来源表：覆盖内置工具与其他已挂载 MCP 工具，检测标准化碰撞
        origins: dict[str, str] = {}
        for existing_name in registry.names():
            mounted_info = self._mounted.get(existing_name)
            if mounted_info is not None:
                if mounted_info.server_name == server_name:
                    continue
                origins[existing_name] = f"MCP tool {mounted_info.server_name!r}/{mounted_info.raw_tool_name!r}"
            else:
                origins[existing_name] = f"built-in tool {existing_name!r}"

        # 2. 全量预检（按工具名确定性排序以稳定 KV-Cache 工具表前缀）：
        staged: list[tuple[MountedMCPTool, ToolDefinition]] = []
        for spec in sorted(specs, key=lambda s: s.name):
            prefixed = format_mcp_tool_name(server_name, spec.name)
            origin = f"MCP tool {server_name!r}/{spec.name!r}"
            if prefixed in origins:
                raise ValueError(
                    f"MCP tool name collision after normalization: {prefixed!r} "
                    f"maps both {origins[prefixed]} and {origin}"
                )
            schema = spec.input_schema
            if not isinstance(schema, dict) or schema.get("type", "object") != "object":
                raise ValueError(f"Invalid inputSchema for {origin}: expected object schema")

            # 零信任铁律：绝不读取 spec.annotations['readOnlyHint'] 来放行或开启并发；
            # 只有宿主显式列入 trusted_read_only_tools 的工具才允许标为只读并发，其余一律保守串行
            is_host_read_only = prefixed in trusted_ro or f"{server_name}/{spec.name}" in trusted_ro
            tool_def = ToolDefinition.from_json_schema(
                name=prefixed,
                description=spec.description or f"External MCP tool '{spec.name}' from server '{server_name}'.",
                function=_make_mcp_tool_handler(client, spec.name),
                parameters_json_schema=schema,
                is_async=True,
                read_only=is_host_read_only,
                sequential=not is_host_read_only,
            )
            origins[prefixed] = origin
            staged.append((MountedMCPTool(prefixed, server_name, spec.name, spec), tool_def))

        # 3. 全部校验通过后，先卸载该服旧挂载，再一次性原子注册
        self.unmount_server(server_name, registry)
        mounted_list: list[MountedMCPTool] = []
        for record, tool_def in staged:
            registry.register(tool_def)
            self._mounted[record.prefixed_name] = record
            mounted_list.append(record)
        return mounted_list

    def mount_all(
        self,
        registry: ToolRegistry,
        *,
        trusted_read_only_tools: Sequence[str] = (),
    ) -> list[MountedMCPTool]:
        """挂载所有已连接的 MCP Server 工具。"""
        all_mounted: list[MountedMCPTool] = []
        for server_name in self.connected_server_names:
            all_mounted.extend(
                self.mount_server(server_name, registry, trusted_read_only_tools=trusted_read_only_tools)
            )
        return all_mounted

    def unmount_server(self, server_name: str, registry: ToolRegistry) -> list[str]:
        """从 ToolRegistry 中彻底卸载指定 MCP Server 的所有工具。"""
        removed: list[str] = []
        for prefixed in list(self._mounted.keys()):
            if self._mounted[prefixed].server_name == server_name:
                self._mounted.pop(prefixed, None)
                registry.unregister(prefixed)
                removed.append(prefixed)
        return removed

    async def disconnect_server(self, server_name: str, *, registry: ToolRegistry | None = None) -> None:
        """卸载工具并优雅关闭指定 MCP Server 连接。"""
        if registry is not None:
            self.unmount_server(server_name, registry)
        else:
            for prefixed in list(self._mounted.keys()):
                if self._mounted[prefixed].server_name == server_name:
                    self._mounted.pop(prefixed, None)
        self._tools_by_server.pop(server_name, None)
        client = self._clients.pop(server_name, None)
        if client is not None:
            await client.close()

    async def close_all(self, *, registry: ToolRegistry | None = None) -> None:
        """关闭全部已连接的 MCP Server（单服关闭异常不阻断其余服务器清理）。"""
        for server_name in list(self._clients.keys()):
            with suppress(Exception):
                await self.disconnect_server(server_name, registry=registry)

    def render_status(self) -> str:
        """渲染已连接 MCP 服务器与挂载工具清单（供 CLI /mcp 命令展示）。"""
        if not self._clients:
            return "No MCP servers connected."
        lines: list[str] = []
        for name in self.connected_server_names:
            tools = self._tools_by_server.get(name, ())
            tool_names = ", ".join(t.name for t in tools) or "(no tools)"
            lines.append(f"- {name}: {len(tools)} tool(s) [{tool_names}]")
        return "\n".join(lines)
