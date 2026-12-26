"""Tests for agent_web exclusive port allocation, instance reuse, and launcher entrypoint."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import threading
import time
import urllib.request

import pytest
import uvicorn

from collections.abc import AsyncIterator

from agent_core.cli import AgentRuntimeConfig
from agent_core.events import ModelStreamEvent, ResponseCompletedEvent, TextDeltaEvent
from agent_core.messages import ModelResponse, TextPart
from agent_core.models.base import ModelRequestInput
from agent_web.__main__ import (
    _cleanup_runtime_state,
    _find_running_instance,
    _format_browser_url,
    _get_windows_listening_ports,
    _probe_health_sync,
    _runtime_state_path,
    _write_runtime_state,
    bind_exclusive_socket,
    main,
)
from agent_web.server import create_app
from agent_web.session_manager import SessionManager


class _DummyModel:
    model_name = "dummy-model"

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        yield TextDeltaEvent(delta="ok")
        yield ResponseCompletedEvent(
            response=ModelResponse(parts=(TextPart(content="ok"),), finish_reason="stop")
        )


def _open_dummy_listener(addr: str, *, ipv6: bool = False) -> tuple[socket.socket, int]:
    family = socket.AF_INET6 if ipv6 else socket.AF_INET
    sock = socket.socket(family=family, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    if ipv6 and hasattr(socket, "IPV6_V6ONLY"):
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    sock.bind((addr, 0))
    sock.listen(1)
    return sock, int(sock.getsockname()[1])


def test_bind_exclusive_socket_avoids_wildcard_ipv4_listener() -> None:
    """Windows 下若已有进程监听 0.0.0.0:P，绝不抢占 127.0.0.1:P，必须自动换端口或报错。"""
    blocker, busy_port = _open_dummy_listener("0.0.0.0")
    try:
        with pytest.raises(OSError):
            bind_exclusive_socket("127.0.0.1", busy_port, auto_port=False)

        sock, chosen_port = bind_exclusive_socket("127.0.0.1", busy_port, auto_port=True)
        try:
            assert chosen_port != busy_port
            assert 1 <= chosen_port <= 65535
        finally:
            sock.close()
    finally:
        blocker.close()


def test_bind_exclusive_socket_avoids_loopback_listener() -> None:
    blocker, busy_port = _open_dummy_listener("127.0.0.1")
    try:
        sock, chosen_port = bind_exclusive_socket("127.0.0.1", busy_port, auto_port=True)
        try:
            assert chosen_port != busy_port
        finally:
            sock.close()
    finally:
        blocker.close()


def test_bind_exclusive_socket_avoids_ipv6_listener() -> None:
    if not socket.has_ipv6:
        pytest.skip("IPv6 not supported")
    try:
        blocker, busy_port = _open_dummy_listener("::", ipv6=True)
    except OSError:
        pytest.skip("IPv6 bind unavailable in current environment")
    try:
        sock, chosen_port = bind_exclusive_socket("127.0.0.1", busy_port, auto_port=True)
        try:
            assert chosen_port != busy_port
        finally:
            sock.close()
    finally:
        blocker.close()


def test_bind_exclusive_socket_ephemeral_port_zero() -> None:
    sock1, port1 = bind_exclusive_socket("127.0.0.1", 0)
    try:
        assert port1 > 0
        # 已独占绑定的端口不可被再次抢占
        with pytest.raises(OSError):
            bind_exclusive_socket("127.0.0.1", port1, auto_port=False)
    finally:
        sock1.close()


def test_windows_listening_table_detects_ipv4_and_ipv6_listeners() -> None:
    import sys

    if sys.platform != "win32":
        pytest.skip("Windows-only kernel TCP table check")
    s4, p4 = _open_dummy_listener("0.0.0.0")
    s6 = None
    p6 = None
    try:
        if socket.has_ipv6:
            try:
                s6, p6 = _open_dummy_listener("::", ipv6=True)
            except OSError:
                s6, p6 = None, None
        listening = _get_windows_listening_ports()
        assert p4 in listening
        if p6 is not None:
            assert p6 in listening
    finally:
        s4.close()
        if s6 is not None:
            s6.close()


def test_format_browser_url_variants() -> None:
    assert _format_browser_url("127.0.0.1", 51234) == "http://127.0.0.1:51234"
    assert _format_browser_url("0.0.0.0", 51234) == "http://127.0.0.1:51234"
    assert _format_browser_url("::", 51234) == "http://[::1]:51234"
    assert _format_browser_url("::1", 51234) == "http://[::1]:51234"


def test_live_server_health_token_and_reuse_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """真机回环 socket 启动 uvicorn，验证健康检查令牌、重复点击复用与状态文件清理。"""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    token = "test-instance-token-123"

    cfg = AgentRuntimeConfig(workspace=workspace, model_name="dummy-model")
    manager = SessionManager(workspace, model=_DummyModel(), base_config=cfg, idle_ttl_seconds=None)
    app = create_app(manager, heartbeat_seconds=15.0, instance_token=token)

    sock, port = bind_exclusive_socket("127.0.0.1", 0)
    url = _format_browser_url("127.0.0.1", port)
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            if _probe_health_sync(url, expected_token=token, timeout=0.3):
                break
            time.sleep(0.05)
        else:
            pytest.fail("Live uvicorn server did not become healthy in time")

        # /api/health JSON 契约保持不变，同时带有实例令牌头
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"{url}/api/health", timeout=1.0) as resp:
            assert resp.status == 200
            assert resp.headers.get("X-Agent-Web-Instance") == token
            assert json.loads(resp.read().decode("utf-8")) == {"status": "ok"}

        state_file = _runtime_state_path(workspace)
        _write_runtime_state(
            state_file,
            host="127.0.0.1",
            port=port,
            url=url,
            workspace=workspace,
            token=token,
        )
        assert _find_running_instance(workspace) == url

        # 伪造错误令牌时绝不误认
        assert _probe_health_sync(url, expected_token="wrong-token", timeout=0.3) is False

        # 模拟重复点击快速入口：--reuse-running --open 应直接打开已有 URL 并返回 0
        opened_urls: list[str] = []
        monkeypatch.setattr("agent_web.__main__.webbrowser.open", lambda target, new=0: opened_urls.append(target) or True)
        rc = main(["--workspace", str(workspace), "--port", "0", "--reuse-running", "--open"])
        assert rc == 0
        assert opened_urls == [url]

        # 令牌不匹配时不误删状态文件；匹配时才清理
        _cleanup_runtime_state(state_file, "other-token")
        assert state_file.is_file()
        _cleanup_runtime_state(state_file, token)
        assert not state_file.exists()
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)
        sock.close()
