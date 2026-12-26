"""M05-L03 验收测试：MCP JSON-RPC 2.0 协议客户端与真实 stdio 子进程传输层。"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import textwrap

import pytest

from agent_core.mcp_client import (
    InMemoryMCPTransport,
    MCPClient,
    MCPProtocolError,
    MCPServerConfig,
    MCPTimeoutError,
    MCPTransportClosedError,
    StdioMCPTransport,
)


async def _run_memory_server(transport: InMemoryMCPTransport, *, reverse_calls: bool = False) -> None:
    """运行在纯内存队列上的迷你标准 MCP 服务端，支持分页与乱序回复测试。"""
    buffered_calls: list[dict] = []
    while True:
        msg = await transport.server_pop()
        if msg is None:
            break
        method = msg.get("method")
        req_id = msg.get("id")
        params = msg.get("params") or {}

        if method == "initialize":
            await transport.server_push({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "mem-server", "version": "1.0.0"},
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            cursor = params.get("cursor")
            if cursor is None:
                await transport.server_push({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [{"name": "add", "description": "Add two numbers", "inputSchema": {"type": "object"}}],
                        "nextCursor": "page-2",
                    },
                })
            elif cursor == "page-2":
                await transport.server_push({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": [{"name": "fail_biz", "description": "Business error", "inputSchema": {"type": "object"}}],
                    },
                })
        elif method == "tools/call":
            if reverse_calls:
                buffered_calls.append(msg)
                if len(buffered_calls) == 2:
                    for item in reversed(buffered_calls):
                        args = item["params"]["arguments"]
                        total = args["a"] + args["b"]
                        await transport.server_push({
                            "jsonrpc": "2.0",
                            "id": item["id"],
                            "result": {"content": [{"type": "text", "text": str(total)}], "isError": False},
                        })
                    buffered_calls.clear()
                continue

            name = params.get("name")
            if name == "fail_biz":
                await transport.server_push({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": "division by zero"}], "isError": True},
                })
            elif name == "rpc_err":
                await transport.server_push({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": "Method not found"},
                })


@pytest.mark.asyncio
async def test_mcp_client_handshake_pagination_and_out_of_order_multiplexing() -> None:
    """验证握手、nextCursor 自动分页以及两个并发请求收到乱序响应时按 id 精确还原。"""
    transport = InMemoryMCPTransport()
    srv_task = asyncio.create_task(_run_memory_server(transport, reverse_calls=True))
    try:
        async with MCPClient("mem", transport) as client:
            assert client.is_connected
            assert client.server_info == {"name": "mem-server", "version": "1.0.0"}

            tools = await client.list_tools()
            assert [t.name for t in tools] == ["add", "fail_biz"]

            r1, r2 = await asyncio.gather(
                client.call_tool("add", {"a": 10, "b": 2}),
                client.call_tool("add", {"a": 100, "b": 23}),
            )
            assert r1.content == "12" and r1.is_error is False
            assert r2.content == "123" and r2.is_error is False
    finally:
        await transport.close()
        await srv_task


@pytest.mark.asyncio
async def test_mcp_client_distinguishes_business_error_rpc_error_timeout_and_crash_failfast() -> None:
    """区分业务 isError 与协议 JSON-RPC error；验证超时与服务端崩溃 fail-fast。"""
    transport = InMemoryMCPTransport()
    srv_task = asyncio.create_task(_run_memory_server(transport, reverse_calls=False))
    try:
        client = MCPClient("mem", transport, request_timeout=0.15)
        await client.connect()

        biz = await client.call_tool("fail_biz", {})
        assert biz.is_error is True
        assert biz.content == "division by zero"

        with pytest.raises(MCPProtocolError, match="Method not found") as exc_info:
            await client.call_tool("rpc_err", {})
        assert exc_info.value.code == -32601

        # 服务端不回包时触发 MCPTimeoutError
        with pytest.raises(MCPTimeoutError, match="timed out"):
            await client.call_tool("never_replies", {}, timeout=0.05)

        await client.close()
    finally:
        await transport.close()
        await srv_task

    # 验证中途崩溃断连 fail-fast（不傻等 5 秒超时）
    crash_transport = InMemoryMCPTransport()

    async def crashing_server() -> None:
        init_req = await crash_transport.server_pop()
        assert init_req is not None
        await crash_transport.server_push({
            "jsonrpc": "2.0",
            "id": init_req["id"],
            "result": {"protocolVersion": "2024-11-05", "capabilities": {}, "serverInfo": {"name": "crash"}},
        })
        await crash_transport.server_pop()  # notifications/initialized
        await crash_transport.server_pop()  # slow tool call
        await asyncio.sleep(0.02)
        await crash_transport.server_push(None)  # 模拟子进程直接崩溃退出 EOF

    c_task = asyncio.create_task(crashing_server())
    client2 = MCPClient("crash", crash_transport, request_timeout=5.0)
    await client2.connect()
    with pytest.raises(MCPTransportClosedError, match="EOF"):
        await client2.call_tool("boom", {})
    await client2.close()
    await c_task


@pytest.mark.asyncio
async def test_real_stdio_mcp_subprocess_end_to_end(tmp_path: Path) -> None:
    """拉起真实 Python 子进程 stdio MCP Server，跑通握手、列工具、调工具、stderr 采集与优雅关闭。"""
    server_script = tmp_path / "mini_mcp_server.py"
    server_script.write_text(
        textwrap.dedent(
            """
            import json, sys

            print("mini_mcp_server booting on stderr", file=sys.stderr, flush=True)
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                method = msg.get("method")
                req_id = msg.get("id")
                if method == "initialize":
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {"tools": {}},
                            "serverInfo": {"name": "mini-stdio", "version": "0.1.0"},
                        },
                    }
                    print(json.dumps(resp), flush=True)
                elif method == "notifications/initialized":
                    continue
                elif method == "tools/list":
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {
                                    "name": "echo_upper",
                                    "description": "Echo text in uppercase.",
                                    "inputSchema": {
                                        "type": "object",
                                        "properties": {"text": {"type": "string"}},
                                        "required": ["text"],
                                    },
                                }
                            ]
                        },
                    }
                    print(json.dumps(resp), flush=True)
                elif method == "tools/call":
                    args = msg["params"].get("arguments", {})
                    text = str(args.get("text", "")).upper()
                    resp = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"content": [{"type": "text", "text": f"ECHO:{text}"}], "isError": False},
                    }
                    print(json.dumps(resp), flush=True)
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )

    cfg = MCPServerConfig(
        name="mini-stdio",
        command=sys.executable,
        args=("-u", str(server_script)),
        startup_timeout=5.0,
        request_timeout=5.0,
        shutdown_timeout=2.0,
    )
    transport = StdioMCPTransport(cfg)
    async with MCPClient("mini-stdio", transport, startup_timeout=5.0, request_timeout=5.0) as client:
        assert client.server_info["name"] == "mini-stdio"
        tools = await client.list_tools()
        assert len(tools) == 1 and tools[0].name == "echo_upper"

        res = await client.call_tool("echo_upper", {"text": "hello mcp"})
        assert res.content == "ECHO:HELLO MCP"
        assert res.is_error is False
        assert "mini_mcp_server booting on stderr" in transport.stderr_tail()

    # 退出上下文后子进程已 cleanly 退出，无僵尸残留
    assert transport.returncode == 0
