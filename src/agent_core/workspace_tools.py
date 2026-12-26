"""M03-L02: 工作区路径防越界沙箱与 5 个工业级内置工具（read/write/edit/glob/shell）。"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
import glob as glob_mod
import os
from pathlib import Path
import re
import signal
from typing import Any, Literal

from .compaction import truncate_tool_output
from .context import ModelRetry, RunCancelledError, RunContext, ToolFailed
from .tools import ToolDefinition, ToolRegistry, tool

DEFAULT_IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".agent_state",
    }
)

_WINDOWS_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_WINDOWS_RESERVED_DEVICES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_ALLOWED_ENV_TEMPLATES: frozenset[str] = frozenset(
    {".env.example", ".env.sample", ".env.template", ".env.dist"}
)
_BLOCKED_DOTFILES: frozenset[str] = frozenset({".envrc", ".npmrc", ".pypirc", ".netrc"})
_BLOCKED_SECRET_SUFFIXES: tuple[str, ...] = (".pem", ".key", ".p12", ".pfx")


def _is_sensitive_filename(name: str) -> bool:
    """判定敏感凭据文件名（仅拦 dotfile .env 及私钥/凭据文件，不误杀 flags.env 等非隐藏配置）。"""
    lower = name.rstrip(". ").lower()
    if lower == ".env" or (lower.startswith(".env.") and lower not in _ALLOWED_ENV_TEMPLATES):
        return True
    if lower in _BLOCKED_DOTFILES:
        return True
    if lower.endswith(_BLOCKED_SECRET_SUFFIXES):
        return True
    if lower in ("id_rsa", "id_ed25519") or lower.startswith(("id_rsa.", "id_ed25519.")):
        return True
    return False


def _is_relative_normcase(candidate: Path, base: Path) -> bool:
    """使用 os.path.normcase 跨平台大小写一致地判定 candidate 是否位于 base 目录内。"""
    cand_norm = os.path.normcase(str(candidate))
    base_norm = os.path.normcase(str(base))
    if cand_norm == base_norm:
        return True
    prefix = base_norm if base_norm.endswith(os.sep) else (base_norm + os.sep)
    return cand_norm.startswith(prefix)


class SandboxViolationError(ToolFailed):
    """路径越界、符号链接逃逸、敏感凭据访问或非法 Windows 路径格式触发的确定性安全拦截异常。"""


class WorkspaceSandbox:
    """工作区路径隔离沙箱：读写分层、封堵穿越/ADS/设备名/尾随点/敏感凭据与符号链接越界。"""

    def __init__(
        self,
        root: str | Path,
        *,
        extra_read_only_roots: Sequence[str | Path] = (),
    ) -> None:
        resolved = Path(root).resolve(strict=False)
        if not resolved.exists() or not resolved.is_dir():
            raise ValueError(f"Workspace root must be an existing directory: {root!r}")
        self._root = resolved
        self._extra_read_only_roots: tuple[Path, ...] = tuple(
            Path(p).resolve(strict=False) for p in extra_read_only_roots
        )

    @property
    def root(self) -> Path:
        return self._root

    @property
    def extra_read_only_roots(self) -> tuple[Path, ...]:
        return self._extra_read_only_roots

    def _is_within_root(self, candidate: Path) -> bool:
        return _is_relative_normcase(candidate, self._root)

    def _matching_extra_root(self, candidate: Path) -> Path | None:
        for extra in self._extra_read_only_roots:
            if _is_relative_normcase(candidate, extra):
                return extra
        return None

    @staticmethod
    def _validate_raw_segments(raw_path: str) -> None:
        """拦截 Windows ADS 流冒号、路径段尾随点/空格与 Windows 保留设备名。"""
        stripped_drive = _WINDOWS_DRIVE_PREFIX_RE.sub("", raw_path, count=1)
        if ":" in stripped_drive:
            raise SandboxViolationError(
                f"Access denied: path '{raw_path}' contains forbidden alternate data stream colon."
            )
        for seg in stripped_drive.replace("\\", "/").split("/"):
            if not seg or seg in (".", ".."):
                continue
            if seg != seg.rstrip(". "):
                raise SandboxViolationError(
                    f"Access denied: path segment {seg!r} has forbidden trailing dot or space."
                )
            base_name = seg.split(".", 1)[0].upper()
            if base_name in _WINDOWS_RESERVED_DEVICES:
                raise SandboxViolationError(
                    f"Access denied: path '{raw_path}' references Windows reserved device name {base_name!r}."
                )

    def _check_sensitive_workspace_path(self, resolved: Path, raw_path: str) -> None:
        """双向（读/写）封堵工作区内的 .agent_state 与 dotfile 凭据/私钥文件。"""
        try:
            rel = resolved.relative_to(self._root)
        except ValueError:
            return
        for seg in rel.parts:
            if seg.rstrip(". ").lower() == ".agent_state":
                raise SandboxViolationError(
                    f"Access denied: path '{raw_path}' targets protected internal '.agent_state' directory."
                )
        if _is_sensitive_filename(resolved.name):
            raise SandboxViolationError(
                f"Access denied: path '{raw_path}' targets protected credential/secret file."
            )

    def resolve_path(
        self,
        raw_path: str,
        *,
        must_exist: bool = False,
        allow_root: bool = False,
        mode: Literal["read", "write"] = "read",
        allow_extra_roots: bool = True,
    ) -> Path:
        """将模型传入的路径按读写模式安全解析为工作区（或只读扩展根）内的真实绝对路径。"""
        if not isinstance(raw_path, str) or not raw_path.strip():
            raise SandboxViolationError("Path must be a non-empty string.")
        if "\x00" in raw_path:
            raise SandboxViolationError("Path must not contain NUL bytes.")
        self._validate_raw_segments(raw_path)

        raw_obj = Path(raw_path)
        candidate = raw_obj if raw_obj.is_absolute() else (self._root / raw_obj)
        resolved = candidate.resolve(strict=False)

        in_extra = (
            self._matching_extra_root(resolved)
            if (mode == "read" and allow_extra_roots)
            else None
        )
        in_workspace = self._is_within_root(resolved)

        ancestor = candidate
        while not ancestor.exists() and ancestor != ancestor.parent:
            ancestor = ancestor.parent
        if ancestor.exists():
            resolved_ancestor = ancestor.resolve(strict=True)
            ancestor_in_ws = self._is_within_root(resolved_ancestor)
            ancestor_in_extra = (
                self._matching_extra_root(resolved_ancestor) is not None
                if (mode == "read" and allow_extra_roots)
                else False
            )
            if not ancestor_in_ws and not ancestor_in_extra:
                raise SandboxViolationError(
                    f"Access denied: path '{raw_path}' escapes workspace via parent or symlink."
                )

        if in_extra is not None:
            if not allow_root and os.path.normcase(str(resolved)) == os.path.normcase(str(in_extra)):
                raise SandboxViolationError("Access denied: target path cannot be the read-only root itself.")
            if _is_sensitive_filename(resolved.name):
                raise SandboxViolationError(
                    f"Access denied: path '{raw_path}' targets protected credential/secret file."
                )
            if must_exist and not resolved.exists():
                raise ToolFailed(f"File not found: '{raw_path}'")
            return resolved

        if not in_workspace:
            raise SandboxViolationError(
                f"Access denied: path '{raw_path}' resolves outside workspace '{self._root}'."
            )

        if not allow_root and os.path.normcase(str(resolved)) == os.path.normcase(str(self._root)):
            raise SandboxViolationError("Access denied: target path cannot be the workspace root itself.")

        self._check_sensitive_workspace_path(resolved, raw_path)

        if must_exist and not resolved.exists():
            raise ToolFailed(f"File not found: '{raw_path}'")

        return resolved

    def to_relative(self, resolved: Path) -> str:
        """将沙箱内绝对路径格式化为统一正斜杠相对路径（只读扩展根回退 <tool_results>/...）。"""
        if self._is_within_root(resolved):
            return resolved.relative_to(self._root).as_posix()
        extra = self._matching_extra_root(resolved)
        if extra is not None:
            return f"<tool_results>/{resolved.relative_to(extra).as_posix()}"
        return resolved.name


_PROXY_URL_CREDS_RE = re.compile(r"(https?|socks5h?)://[^:@/\s]+:[^@/\s]+@", re.IGNORECASE)
_SENSITIVE_ENV_EXACT: frozenset[str] = frozenset(
    {
        "HF_TOKEN",
        "NPM_TOKEN",
        "DATABASE_URL",
        "REDIS_URL",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "SSH_AUTH_SOCK",
    }
)
_SENSITIVE_ENV_PREFIXES: tuple[str, ...] = (
    "AWS_",
    "OPENAI_",
    "ANTHROPIC_",
    "DEEPSEEK_",
    "OPENROUTER_",
    "PYPI_",
    "STRIPE_",
)
_SENSITIVE_ENV_SUFFIXES: tuple[str, ...] = (
    "_API_KEY",
    "_TOKEN",
    "_PASSWORD",
    "_PASS",
    "_PRIVATE_KEY",
)


def scrub_subprocess_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    """清洗 run_shell 子进程环境变量，剥离各类密钥/令牌并剔除代理 URL 中的账号密码。"""
    source = os.environ if base_env is None else base_env
    cleaned: dict[str, str] = {}
    for k, v in source.items():
        ku = k.upper()
        if ku in _SENSITIVE_ENV_EXACT:
            continue
        if ku.startswith(_SENSITIVE_ENV_PREFIXES):
            continue
        if ku.endswith(_SENSITIVE_ENV_SUFFIXES) or "_SECRET" in ku or "_CREDENTIAL" in ku:
            continue
        if ku in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
            cleaned[k] = _PROXY_URL_CREDS_RE.sub(r"\1://", v)
        else:
            cleaned[k] = v
    return cleaned


@dataclass(frozen=True, slots=True)
class WorkspaceDeps:
    """挂在 RunContext.deps 上的工作区依赖配置（无全局状态，支持并发隔离）。"""

    sandbox: WorkspaceSandbox
    shell_timeout_seconds: float = 60.0
    max_shell_output_chars: int = 50_000
    max_read_chars: int = 100_000
    max_read_lines: int = 500
    max_glob_results: int = 200
    ignored_dirs: frozenset[str] = DEFAULT_IGNORED_DIRS
    tool_results_dir: Path | None = None
    usable_tokens: int | None = None


def extract_workspace_deps(ctx: RunContext[Any]) -> WorkspaceDeps:
    """从 RunContext.deps 提取 WorkspaceDeps（兼容直接传 WorkspaceDeps / WorkspaceSandbox / 复合对象）。"""
    deps = ctx.deps
    if isinstance(deps, WorkspaceDeps):
        return deps
    if isinstance(deps, WorkspaceSandbox):
        return WorkspaceDeps(sandbox=deps)
    sandbox = getattr(deps, "sandbox", None)
    if isinstance(sandbox, WorkspaceSandbox):
        return WorkspaceDeps(
            sandbox=sandbox,
            shell_timeout_seconds=getattr(deps, "shell_timeout_seconds", 60.0),
            max_shell_output_chars=getattr(deps, "max_shell_output_chars", 50_000),
            max_read_chars=getattr(deps, "max_read_chars", 100_000),
            max_read_lines=getattr(deps, "max_read_lines", 500),
            max_glob_results=getattr(deps, "max_glob_results", 200),
            ignored_dirs=getattr(deps, "ignored_dirs", DEFAULT_IGNORED_DIRS),
            tool_results_dir=getattr(deps, "tool_results_dir", None),
            usable_tokens=getattr(deps, "usable_tokens", None),
        )
    raise ToolFailed("Workspace tools require WorkspaceDeps or WorkspaceSandbox in RunContext.deps.")


async def _terminate_process_tree(proc: asyncio.subprocess.Process) -> None:
    """跨平台强杀子进程及其全部后代进程，防止超时或取消后残留僵尸/孤儿进程。"""
    if proc.returncode is not None:
        return
    try:
        if os.name == "nt":
            killer = await asyncio.create_subprocess_exec(
                "taskkill",
                "/F",
                "/T",
                "/PID",
                str(proc.pid),
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except Exception:
        pass


@tool(read_only=True, strict=True)
def read_file(ctx: RunContext[Any], path: str, offset: int = 1, limit: int = 200) -> str:
    """读取工作区内的文本文件内容，支持按行分页并附带行号。

    Args:
        path: 工作区内的相对文件路径。
        offset: 起始行号（从 1 开始，默认 1）。
        limit: 最多读取行数（默认 200）。
    """
    if offset < 1:
        raise ModelRetry("offset must be >= 1.")
    if limit < 1:
        raise ModelRetry("limit must be >= 1.")

    wdeps = extract_workspace_deps(ctx)
    target = wdeps.sandbox.resolve_path(path, must_exist=True, mode="read", allow_extra_roots=True)
    if target.is_dir():
        raise ModelRetry(f"'{path}' is a directory, not a file. Use glob_search to list files.")

    raw_bytes = target.read_bytes()
    if b"\x00" in raw_bytes[:8192]:
        raise ToolFailed(f"Cannot read binary file '{path}'.")

    text = raw_bytes.decode("utf-8", errors="replace")
    lines = text.splitlines()
    total_lines = len(lines)
    if total_lines == 0:
        return f"(empty file: {wdeps.sandbox.to_relative(target)})"

    start_idx = offset - 1
    if start_idx >= total_lines:
        return f"(offset {offset} exceeds total lines {total_lines} in {wdeps.sandbox.to_relative(target)})"

    effective_limit = min(limit, wdeps.max_read_lines)
    end_idx = min(start_idx + effective_limit, total_lines)
    numbered = [f"{i + 1}: {lines[i]}" for i in range(start_idx, end_idx)]
    body = "\n".join(numbered)

    truncated = False
    if len(body) > wdeps.max_read_chars:
        body = body[: wdeps.max_read_chars]
        truncated = True

    remaining = total_lines - end_idx
    footer_parts: list[str] = []
    if truncated:
        footer_parts.append(f"truncated at {wdeps.max_read_chars} chars")
    if remaining > 0:
        footer_parts.append(f"{remaining} more lines; use offset={end_idx + 1} to continue")
    if footer_parts:
        return f"{body}\n... ({'; '.join(footer_parts)})"
    return body


@tool(read_only=False, strict=True)
def write_file(ctx: RunContext[Any], path: str, content: str) -> str:
    """将完整文本写入工作区内的指定文件（自动创建缺失的父目录）。

    Args:
        path: 工作区内的目标文件路径。
        content: 要写入的完整 UTF-8 文本内容。
    """
    wdeps = extract_workspace_deps(ctx)
    target = wdeps.sandbox.resolve_path(path, must_exist=False, mode="write", allow_extra_roots=False)
    if target.exists() and target.is_dir():
        raise ToolFailed(f"Cannot overwrite directory '{path}' as a file.")

    target.parent.mkdir(parents=True, exist_ok=True)
    # 再次校验新建目录后的最终落点，杜绝竞态绕过
    wdeps.sandbox.resolve_path(path, must_exist=False, mode="write", allow_extra_roots=False)
    data = content.encode("utf-8")
    target.write_bytes(data)
    rel = wdeps.sandbox.to_relative(target)
    line_count = len(content.splitlines())
    return f"Wrote {len(data)} bytes ({line_count} lines) to {rel}"


@tool(read_only=False, strict=True)
def edit_file(
    ctx: RunContext[Any],
    path: str,
    old_text: str,
    new_text: str,
    replace_all: bool = False,
) -> str:
    """精确替换工作区内文件中的指定文本片段。

    Args:
        path: 工作区内的目标文件路径。
        old_text: 要被替换的原文本片段（不能为空）。
        new_text: 替换后的新文本。
        replace_all: 是否替换全部命中项（默认 False，要求唯一命中以防误改）。
    """
    if not old_text:
        raise ModelRetry("old_text must be non-empty.")

    wdeps = extract_workspace_deps(ctx)
    target = wdeps.sandbox.resolve_path(path, must_exist=True, mode="write", allow_extra_roots=False)
    if target.is_dir():
        raise ToolFailed(f"Cannot edit directory '{path}'.")

    raw_bytes = target.read_bytes()
    if b"\x00" in raw_bytes[:8192]:
        raise ToolFailed(f"Cannot edit binary file '{path}'.")

    # 保留原文件换行风格（LF vs CRLF），避免在 Windows 上 write_text() 静默将 LF 文件改写为 CRLF
    uses_crlf = b"\r\n" in raw_bytes
    text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    norm_old = old_text.replace("\r\n", "\n")
    norm_new = new_text.replace("\r\n", "\n")

    count = text.count(norm_old)
    if count == 0:
        raise ModelRetry(
            f"old_text was not found in '{path}'. Read the file first and match exact whitespace."
        )
    if count > 1 and not replace_all:
        raise ModelRetry(
            f"old_text matched {count} occurrences in '{path}'. "
            "Provide more surrounding context to make it unique, or set replace_all=True."
        )

    updated = text.replace(norm_old, norm_new) if replace_all else text.replace(norm_old, norm_new, 1)
    replaced = count if replace_all else 1
    out_text = updated.replace("\n", "\r\n") if uses_crlf else updated
    target.write_bytes(out_text.encode("utf-8"))
    rel = wdeps.sandbox.to_relative(target)
    return f"Edited {rel} ({replaced} replacement{'s' if replaced > 1 else ''})"


@tool(read_only=True, strict=True)
def glob_search(ctx: RunContext[Any], pattern: str) -> str:
    """在工作区内按通配符递归搜索文件路径（** 匹配任意层级目录）。

    Args:
        pattern: 相对工作区根目录的 glob 模式，例如 '**/*.py' 或 'src/*.txt'。
    """
    if not pattern or not pattern.strip():
        raise ModelRetry("pattern must be a non-empty glob expression.")
    if "\x00" in pattern or pattern.startswith(("/", "\\")) or ".." in Path(pattern).parts:
        raise SandboxViolationError(f"Invalid glob pattern '{pattern}': must stay inside workspace.")

    wdeps = extract_workspace_deps(ctx)
    root = wdeps.sandbox.root
    raw_matches = glob_mod.glob(pattern, root_dir=root, recursive=True)

    ignored_norm = {os.path.normcase(d) for d in wdeps.ignored_dirs}
    safe_files: set[str] = set()
    for rel_match in raw_matches:
        candidate = root / rel_match
        resolved = candidate.resolve(strict=False)
        if not _is_relative_normcase(resolved, root):
            continue
        if not resolved.is_file():
            continue
        rel_posix = resolved.relative_to(root).as_posix()
        parts = rel_posix.split("/")
        if any(os.path.normcase(part) in ignored_norm for part in parts[:-1]):
            continue
        if _is_sensitive_filename(parts[-1]):
            continue
        safe_files.add(rel_posix)

    ordered = sorted(safe_files)
    if not ordered:
        return "(no matches)"

    shown = ordered[: wdeps.max_glob_results]
    if len(ordered) > wdeps.max_glob_results:
        omitted = len(ordered) - wdeps.max_glob_results
        shown.append(f"... ({omitted} more matches omitted; narrow the pattern)")
    return "\n".join(shown)


@tool(read_only=False, sequential=True, strict=True)
async def run_shell(
    ctx: RunContext[Any],
    command: str,
    timeout_seconds: float | None = None,
) -> str:
    """在工作区根目录内异步执行单行 Shell 命令并返回合并输出（Windows 为 cmd.exe，Linux/macOS 为 sh）。

    Args:
        command: 要执行的单行 Shell 命令字符串（避免在 Windows cmd.exe 下传多行命令或 Unix 专用命令如 ls/grep/python3）。
        timeout_seconds: 可选单命令超时秒数（为空时使用工作区默认超时）。
    """
    if not command or not command.strip():
        raise ModelRetry("command must be a non-empty string.")
    if os.name == "nt" and ("\n" in command.strip() or "\r" in command.strip()):
        raise ModelRetry(
            "Windows cmd.exe truncates multiline shell commands at the first newline. "
            "Use a single-line command (chain with '&&'), or write a temporary .py script via write_file and run 'python <script>'."
        )
    if timeout_seconds is not None and timeout_seconds <= 0:
        raise ModelRetry("timeout_seconds must be > 0.")

    wdeps = extract_workspace_deps(ctx)
    ctx.raise_if_cancelled()

    effective_timeout = (
        min(timeout_seconds, wdeps.shell_timeout_seconds)
        if timeout_seconds is not None
        else wdeps.shell_timeout_seconds
    )
    remaining = ctx.remaining_time()
    if remaining is not None:
        effective_timeout = min(effective_timeout, remaining)

    popen_kwargs: dict[str, Any] = {
        "cwd": str(wdeps.sandbox.root),
        "env": scrub_subprocess_env(),
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    proc = await asyncio.create_subprocess_shell(command, **popen_kwargs)
    comm_task = asyncio.create_task(proc.communicate())
    cancel_task = (
        asyncio.create_task(ctx.cancel_token.wait()) if ctx.cancel_token is not None else None
    )

    try:
        wait_set: set[asyncio.Task[Any]] = {comm_task}
        if cancel_task is not None:
            wait_set.add(cancel_task)

        done, _ = await asyncio.wait(
            wait_set,
            timeout=effective_timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )

        if not done:
            await _terminate_process_tree(proc)
            comm_task.cancel()
            try:
                await comm_task
            except (asyncio.CancelledError, Exception):
                pass
            raise ToolFailed(f"Command timed out after {effective_timeout:.1f}s and was terminated.")

        if cancel_task is not None and cancel_task in done:
            reason = cancel_task.result()
            await _terminate_process_tree(proc)
            comm_task.cancel()
            try:
                await comm_task
            except (asyncio.CancelledError, Exception):
                pass
            raise RunCancelledError(reason)

        stdout_bytes, stderr_bytes = comm_task.result()
    except asyncio.CancelledError:
        await _terminate_process_tree(proc)
        comm_task.cancel()
        raise
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            try:
                await cancel_task
            except asyncio.CancelledError:
                pass

    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    combined = (stdout_text + ("\n" if stdout_text and stderr_text else "") + stderr_text).strip()

    exit_code = proc.returncode if proc.returncode is not None else 0
    if combined:
        max_bytes = (
            max(8_192, min(51_200, wdeps.usable_tokens // 4))
            if wdeps.usable_tokens is not None
            else 51_200
        )
        combined = truncate_tool_output(
            combined,
            max_bytes=max_bytes,
            max_lines=500,
            max_line_chars=2_000,
            tail_priority=True,
            max_chars_cap=wdeps.max_shell_output_chars,
            persist_dir=wdeps.tool_results_dir,
            tool_call_id=ctx.tool_call_id or "shell",
        )

    if exit_code != 0:
        body = combined or "(no output)"
        return f"[exit_code={exit_code}]\n{body}"
    return combined or "(no output)"


BUILTIN_WORKSPACE_TOOLS: tuple[ToolDefinition, ...] = (
    read_file,
    write_file,
    edit_file,
    glob_search,
    run_shell,
)


def register_workspace_tools(registry: ToolRegistry) -> ToolRegistry:
    """将 5 个内置工作区工具一键注册到指定 ToolRegistry。"""
    for tool_def in BUILTIN_WORKSPACE_TOOLS:
        registry.register(tool_def)
    return registry
