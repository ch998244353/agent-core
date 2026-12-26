"""M06-L06: `python -m agent_web` 启动入口（默认仅绑定本机回环 127.0.0.1，独占防端口挤占）。"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import errno
import json
import os
from pathlib import Path
import secrets
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser

import uvicorn

from agent_core.cli import AgentRuntimeConfig, _load_mcp_configs
from agent_core.models.config_loader import build_model_from_options

from .server import create_app
from .session_manager import SessionManager

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_RUNTIME_STATE_FILENAME = "web_workbench_runtime.json"
_INSTANCE_HEADER = "X-Agent-Web-Instance"
_IPV6_UNSUPPORTED_ERRNOS: frozenset[int] = frozenset(
    code
    for name in (
        "EAFNOSUPPORT",
        "EPROTONOSUPPORT",
        "EADDRNOTAVAIL",
        "WSAEAFNOSUPPORT",
        "WSAEPROTONOSUPPORT",
        "WSAEADDRNOTAVAIL",
    )
    if (code := getattr(errno, name, None)) is not None
)


def _load_dotenv_if_present(paths: Sequence[Path]) -> None:
    """轻量加载 .env 中尚未在系统环境变量中设置的键值对（零额外依赖）。"""
    for env_path in paths:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def _set_exclusive_socket_option(sock: socket.socket) -> None:
    """Windows 下启用 SO_EXCLUSIVEADDRUSE，彻底禁止复用或抢占其他进程已监听的端口。"""
    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)


def _is_ipv6_unsupported_error(exc: OSError) -> bool:
    winerr = getattr(exc, "winerror", None)
    return exc.errno in _IPV6_UNSUPPORTED_ERRNOS or winerr in _IPV6_UNSUPPORTED_ERRNOS


def _get_windows_listening_ports() -> set[int]:
    """在 Windows 下直接读取内核 TCP 监听表（IPv4 + IPv6），避免漏检特定网卡或 SO_REUSEADDR 监听。"""
    if sys.platform != "win32":
        return set()

    import ctypes
    from ctypes import wintypes

    class _MibTcpRowOwnerPid(ctypes.Structure):
        _fields_ = [
            ("dwState", wintypes.DWORD),
            ("dwLocalAddr", wintypes.DWORD),
            ("dwLocalPort", wintypes.DWORD),
            ("dwRemoteAddr", wintypes.DWORD),
            ("dwRemotePort", wintypes.DWORD),
            ("dwOwningPid", wintypes.DWORD),
        ]

    class _MibTcp6RowOwnerPid(ctypes.Structure):
        _fields_ = [
            ("ucLocalAddr", ctypes.c_ubyte * 16),
            ("dwLocalScopeId", wintypes.DWORD),
            ("dwLocalPort", wintypes.DWORD),
            ("ucRemoteAddr", ctypes.c_ubyte * 16),
            ("dwRemoteScopeId", wintypes.DWORD),
            ("dwRemotePort", wintypes.DWORD),
            ("dwState", wintypes.DWORD),
            ("dwOwningPid", wintypes.DWORD),
        ]

    tcp_table_owner_pid_listener = 3
    error_insufficient_buffer = 122
    ports: set[int] = set()
    try:
        iphlpapi = ctypes.WinDLL("iphlpapi")
    except OSError:
        return ports

    for family, row_cls in ((socket.AF_INET, _MibTcpRowOwnerPid), (socket.AF_INET6, _MibTcp6RowOwnerPid)):
        size = wintypes.DWORD(0)
        rc = iphlpapi.GetExtendedTcpTable(None, ctypes.byref(size), False, int(family), tcp_table_owner_pid_listener, 0)
        if rc != error_insufficient_buffer or size.value < 4:
            continue
        buf = (ctypes.c_ubyte * size.value)()
        rc = iphlpapi.GetExtendedTcpTable(buf, ctypes.byref(size), False, int(family), tcp_table_owner_pid_listener, 0)
        if rc != 0:
            continue
        count = ctypes.c_uint32.from_buffer(buf, 0).value
        row_size = ctypes.sizeof(row_cls)
        for i in range(count):
            offset = 4 + i * row_size
            if offset + row_size > size.value:
                break
            row = row_cls.from_buffer(buf, offset)
            ports.add(socket.ntohs(row.dwLocalPort & 0xFFFF))
    return ports


def _is_port_free_all_interfaces(port: int, *, known_listening: set[int] | None = None) -> bool:
    """检查目标端口在内核监听表及 IPv4(0.0.0.0) / IPv6(::) 全接口上均未被任何程序监听。

    在 Windows 上直接绑定 127.0.0.1 可能越过 0.0.0.0 或非独占监听者造成静默抢占，
    因此同时校验内核 TCP 监听表与双栈独占探测，确保绝不挤占任何现有服务端口。
    """
    if port < 1 or port > 65535:
        return False
    listening = known_listening if known_listening is not None else _get_windows_listening_ports()
    if port in listening:
        return False

    s4 = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    try:
        _set_exclusive_socket_option(s4)
        s4.bind(("0.0.0.0", port))
    except OSError:
        return False
    finally:
        s4.close()

    if socket.has_ipv6:
        try:
            s6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM, socket.IPPROTO_TCP)
        except OSError:
            s6 = None
        if s6 is not None:
            try:
                if hasattr(socket, "IPV6_V6ONLY"):
                    s6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                _set_exclusive_socket_option(s6)
                s6.bind(("::", port))
            except OSError as exc:
                if not _is_ipv6_unsupported_error(exc):
                    return False
            finally:
                s6.close()

    return True


def _try_bind_specific_port(
    host: str,
    port: int,
    *,
    known_listening: set[int] | None = None,
) -> tuple[socket.socket, int] | None:
    """确认全接口空闲后，立即在指定 host:port 上独占绑定监听 socket。"""
    if not _is_port_free_all_interfaces(port, known_listening=known_listening):
        return None
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family=family, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    try:
        _set_exclusive_socket_option(sock)
        sock.bind((host, port))
        actual_port = int(sock.getsockname()[1])
        return sock, actual_port
    except OSError:
        sock.close()
        return None


def _bind_ephemeral_port(
    host: str,
    *,
    max_attempts: int = 50,
    known_listening: set[int] | None = None,
) -> tuple[socket.socket, int]:
    """向操作系统申请高位动态空闲端口，并校验双栈无冲突后独占绑定。"""
    is_ipv6_host = ":" in host
    probe_family = socket.AF_INET6 if is_ipv6_host else socket.AF_INET
    probe_addr = "::" if is_ipv6_host else "0.0.0.0"

    for _ in range(max_attempts):
        probe = socket.socket(family=probe_family, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
        try:
            if is_ipv6_host and hasattr(socket, "IPV6_V6ONLY"):
                probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            _set_exclusive_socket_option(probe)
            probe.bind((probe_addr, 0))
            candidate = int(probe.getsockname()[1])
        except OSError:
            continue
        finally:
            probe.close()

        bound = _try_bind_specific_port(host, candidate, known_listening=known_listening)
        if bound is not None:
            return bound

    raise OSError(f"Unable to allocate an exclusive free port on host {host!r}.")


def bind_exclusive_socket(
    host: str,
    preferred_port: int,
    *,
    auto_port: bool = True,
    max_probe_attempts: int = 100,
) -> tuple[socket.socket, int]:
    """分配并独占绑定一个绝对不与本机现有监听冲突的 TCP socket。

    - preferred_port == 0：直接由系统分配动态空闲高端口（绝不碰常见固定端口）；
    - preferred_port > 0 且 auto_port=True：优先尝试目标端口，若被占用则顺延探测，仍满则回退系统动态端口；
    - preferred_port > 0 且 auto_port=False：仅尝试目标端口，冲突时立刻报错退出。
    """
    if preferred_port < 0 or preferred_port > 65535:
        raise ValueError(f"Port must be between 0 and 65535, got {preferred_port}")

    listening = _get_windows_listening_ports()
    if preferred_port == 0:
        return _bind_ephemeral_port(host, known_listening=listening)

    if not auto_port:
        bound = _try_bind_specific_port(host, preferred_port, known_listening=listening)
        if bound is None:
            raise OSError(f"Port {preferred_port} is already in use on this machine.")
        return bound

    end_port = min(65535, preferred_port + max(1, max_probe_attempts) - 1)
    for candidate in range(preferred_port, end_port + 1):
        bound = _try_bind_specific_port(host, candidate, known_listening=listening)
        if bound is not None:
            return bound

    return _bind_ephemeral_port(host, known_listening=listening)


def _format_browser_url(host: str, port: int) -> str:
    if host in {"0.0.0.0", ""}:
        display_host = "127.0.0.1"
    elif host == "::":
        display_host = "[::1]"
    elif ":" in host and not host.startswith("["):
        display_host = f"[{host}]"
    else:
        display_host = host
    return f"http://{display_host}:{port}"


def _probe_health_sync(
    url: str,
    *,
    expected_token: str | None = None,
    timeout: float = 0.5,
) -> bool:
    """直连探测本机 /api/health（显式绕过 Windows 系统 HTTP 代理）。"""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    health_url = f"{url.rstrip('/')}/api/health"
    try:
        with opener.open(health_url, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            if expected_token is not None and resp.headers.get(_INSTANCE_HEADER) != expected_token:
                return False
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            return isinstance(payload, dict) and payload.get("status") == "ok"
    except (OSError, urllib.error.URLError, ValueError):
        return False


def _runtime_state_path(workspace: Path) -> Path:
    return workspace / ".agent_state" / _RUNTIME_STATE_FILENAME


def _find_running_instance(workspace: Path) -> str | None:
    """检查当前工作区是否已有存活的本软件实例（需通过随机实例令牌核验，防误认其他程序）。"""
    state_file = _runtime_state_path(workspace)
    if not state_file.is_file():
        return None
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    recorded_ws = data.get("workspace")
    url = data.get("url")
    token = data.get("token")
    if (
        not isinstance(recorded_ws, str)
        or not isinstance(url, str)
        or not isinstance(token, str)
        or not token
    ):
        return None
    if Path(recorded_ws).resolve() != workspace.resolve():
        return None
    if _probe_health_sync(url, expected_token=token, timeout=0.5):
        return url
    return None


def _write_runtime_state(
    state_file: Path,
    *,
    host: str,
    port: int,
    url: str,
    workspace: Path,
    token: str,
) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pid": os.getpid(),
        "host": host,
        "port": port,
        "url": url,
        "workspace": str(workspace.resolve()),
        "token": token,
    }
    tmp_path = state_file.with_suffix(f".tmp.{os.getpid()}")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, state_file)


def _cleanup_runtime_state(state_file: Path, token: str) -> None:
    """仅当状态文件仍属于当前实例令牌时才删除，避免误删新启动实例的记录。"""
    try:
        if not state_file.is_file():
            return
        data = json.loads(state_file.read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("token") == token:
            state_file.unlink(missing_ok=True)
    except (OSError, ValueError):
        pass


def _open_browser_when_ready(
    url: str,
    *,
    token: str,
    stop_event: threading.Event,
    timeout_seconds: float = 15.0,
) -> None:
    """等待服务真正响应 /api/health 后再自动拉起默认浏览器，避免打开空白连接失败页。"""
    deadline = time.monotonic() + timeout_seconds
    while not stop_event.is_set() and time.monotonic() < deadline:
        if _probe_health_sync(url, expected_token=token, timeout=0.35):
            webbrowser.open(url, new=2)
            return
        stop_event.wait(0.15)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m agent_web",
        description="Start the Agent Web Workbench (FastAPI + SSE).",
    )
    parser.add_argument("--workspace", default=".", help="Workspace root directory (default: current dir)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1 loopback only)")
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Preferred bind port (default: 8765; 0 = OS dynamic free port)",
    )
    parser.add_argument(
        "--strict-port",
        action="store_true",
        help="Fail instead of switching to another free port if --port is already in use",
    )
    parser.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Automatically open the workbench in the default web browser once ready",
    )
    parser.add_argument(
        "--reuse-running",
        action="store_true",
        help="If an instance for this workspace is already running, reuse it instead of starting a new one",
    )
    parser.add_argument("--models-config", default=None, help="Optional YAML file defining multi-provider model slots")
    parser.add_argument(
        "--provider",
        choices=("openai", "anthropic"),
        default="openai",
        help="Model provider when --models-config is not given (default: openai)",
    )
    parser.add_argument("--model", default=None, help="Model name (defaults to OPENAI_MODEL or gpt-4o-mini)")
    parser.add_argument("--base-url", default=None, help="Provider base URL override")
    parser.add_argument("--mcp-config", default=None, help="Optional JSON file declaring stdio MCP servers")
    parser.add_argument(
        "--trust-workspace",
        action="store_true",
        default=False,
        help="Explicitly trust workspace .env, AGENTS.md, skills, and project memory (default: untrusted)",
    )
    parser.add_argument("--idle-ttl", type=float, default=1800.0, help="Idle session TTL in seconds (default: 1800)")
    parser.add_argument(
        "--heartbeat",
        type=float,
        default=15.0,
        help="SSE heartbeat interval in seconds (default: 15)",
    )
    return parser


def _resolve_dotenv_paths(workspace: Path, *, trust_workspace: bool, cwd: Path | None = None) -> list[Path]:
    """R4 P2 安全护栏：未显式信任外部仓库时，跳过加载外来工作区内的 .env 文件。"""
    base_cwd = (cwd if cwd is not None else Path.cwd()).resolve()
    ws = workspace.resolve()
    paths = [base_cwd / ".env"]
    if trust_workspace or os.path.normcase(str(ws)) == os.path.normcase(str(base_cwd)):
        ws_env = ws / ".env"
        if os.path.normcase(str(ws_env)) != os.path.normcase(str(paths[0])):
            paths.append(ws_env)
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    workspace = Path(args.workspace).resolve()
    _load_dotenv_if_present(
        _resolve_dotenv_paths(workspace, trust_workspace=bool(args.trust_workspace))
    )

    if args.reuse_running:
        existing_url = _find_running_instance(workspace)
        if existing_url is not None:
            print(f"[agent_web] 检测到当前工作区服务已在运行：{existing_url}", flush=True)
            if args.open_browser:
                webbrowser.open(existing_url, new=2)
                print("[agent_web] 已在默认浏览器中重新打开页面。", flush=True)
            return 0

    try:
        model_obj, model_name = build_model_from_options(
            models_config=args.models_config,
            provider=args.provider,
            model=args.model,
            base_url=args.base_url,
        )
    except ValueError as exc:
        sys.stderr.write(f"Error: {exc}\n")
        return 2

    if args.host not in _LOOPBACK_HOSTS:
        sys.stderr.write(
            f"[SECURITY WARNING] Binding agent_web to non-loopback host {args.host!r} exposes "
            "workspace file & shell tools over the network without authentication!\n"
        )

    try:
        bound_sock, actual_port = bind_exclusive_socket(
            args.host,
            args.port,
            auto_port=not args.strict_port,
        )
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"Error: failed to bind listening port: {exc}\n")
        return 1

    if args.port != 0 and actual_port != args.port:
        print(
            f"[agent_web] 端口 {args.port} 已被本机其他服务占用，已自动避让至空闲端口 {actual_port}。",
            flush=True,
        )

    url = _format_browser_url(args.host, actual_port)
    instance_token = secrets.token_urlsafe(16)
    runtime_file = _runtime_state_path(workspace)

    base_cfg = AgentRuntimeConfig(
        workspace=workspace,
        model_name=model_name,
        mcp_servers=_load_mcp_configs(args.mcp_config),
        workspace_trusted=bool(args.trust_workspace),
        global_memory_dir=Path.home() / ".agent_core" / "memory",
    )
    manager = SessionManager(
        workspace,
        model=model_obj,
        base_config=base_cfg,
        idle_ttl_seconds=args.idle_ttl if args.idle_ttl > 0 else None,
    )
    app = create_app(manager, heartbeat_seconds=args.heartbeat, instance_token=instance_token)

    stop_event = threading.Event()
    if args.open_browser:
        threading.Thread(
            target=_open_browser_when_ready,
            kwargs={"url": url, "token": instance_token, "stop_event": stop_event},
            name="agent-web-open-browser",
            daemon=True,
        ).start()

    _write_runtime_state(
        runtime_file,
        host=args.host,
        port=actual_port,
        url=url,
        workspace=workspace,
        token=instance_token,
    )

    print(f"[agent_web] Agent Web 工作台已启动：{url}", flush=True)
    print("[agent_web] 提示：按 Ctrl+C 或关闭本窗口即可停止服务。", flush=True)

    config = uvicorn.Config(app, host=args.host, port=actual_port)
    server = uvicorn.Server(config)
    try:
        server.run(sockets=[bound_sock])
    finally:
        stop_event.set()
        bound_sock.close()
        _cleanup_runtime_state(runtime_file, instance_token)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
