"""M03-L02 实证单测：WorkspaceSandbox 路径沙箱与 5 个内置工作区工具。"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import pytest

from agent_core.context import CancelToken, RunContext
from agent_core.messages import ToolCallPart
from agent_core.tools import ToolRegistry
from agent_core.workspace_tools import (
    SandboxViolationError,
    WorkspaceDeps,
    WorkspaceSandbox,
    register_workspace_tools,
)


def _make_registry_and_ctx(
    tmp_path: Path,
    *,
    shell_timeout: float = 10.0,
    max_shell_output: int = 50_000,
    cancel_token: CancelToken | None = None,
) -> tuple[ToolRegistry, RunContext[WorkspaceDeps]]:
    registry = register_workspace_tools(ToolRegistry())
    deps = WorkspaceDeps(
        sandbox=WorkspaceSandbox(tmp_path),
        shell_timeout_seconds=shell_timeout,
        max_shell_output_chars=max_shell_output,
    )
    ctx = RunContext(deps=deps, cancel_token=cancel_token)
    return registry, ctx


def test_sandbox_blocks_traversal_absolute_nul_and_symlink(tmp_path: Path) -> None:
    """沙箱拦截 ../ 穿越、绝对路径逃逸、NUL 注入以及符号链接逃逸。"""
    workspace = tmp_path / "ws"
    outside = tmp_path / "outside"
    workspace.mkdir()
    outside.mkdir()
    secret = outside / "secret.txt"
    secret.write_text("top-secret", encoding="utf-8")

    sandbox = WorkspaceSandbox(workspace)
    inside = sandbox.resolve_path("sub/hello.txt", must_exist=False)
    assert inside == (workspace / "sub/hello.txt").resolve()

    with pytest.raises(SandboxViolationError):
        sandbox.resolve_path("../outside/secret.txt")

    with pytest.raises(SandboxViolationError):
        sandbox.resolve_path(str(secret))

    with pytest.raises(SandboxViolationError):
        sandbox.resolve_path("bad\x00name.txt")

    with pytest.raises(SandboxViolationError):
        sandbox.resolve_path(".")

    # 符号链接逃逸校验（部分 Windows 非开发者模式环境可能禁止创建 symlink）
    link_dir = workspace / "escape_link"
    try:
        link_dir.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Current OS account lacks symlink creation privilege")

    with pytest.raises(SandboxViolationError):
        sandbox.resolve_path("escape_link/secret.txt", must_exist=True)
    with pytest.raises(SandboxViolationError):
        sandbox.resolve_path("escape_link/new_evil_file.txt", must_exist=False)


@pytest.mark.asyncio
async def test_read_write_edit_and_binary_rejection(tmp_path: Path) -> None:
    """覆盖 write_file、read_file 分页、二进制拒读、edit_file 唯一替换与歧义自愈。"""
    registry, ctx = _make_registry_and_ctx(tmp_path)

    # 1. write_file 自动创建嵌套目录并写入
    w_out = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="c1",
            tool_name="write_file",
            args={"path": "src/demo.txt", "content": "alpha\nbeta\nalpha\ngamma"},
        ),
        ctx,
    )
    assert w_out.status == "ok"
    assert "src/demo.txt" in w_out.content

    # 2. read_file 分页与行号
    r_out = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="c2",
            tool_name="read_file",
            args={"path": "src/demo.txt", "offset": 2, "limit": 2},
        ),
        ctx,
    )
    assert r_out.status == "ok"
    assert "2: beta\n3: alpha" in r_out.content
    assert "1 more lines" in r_out.content

    # 3. 二进制文件拒读
    (tmp_path / "bin.dat").write_bytes(b"\x89PNG\r\n\x00\x00binary")
    bin_out = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="c3", tool_name="read_file", args={"path": "bin.dat"}),
        ctx,
    )
    assert bin_out.status == "error"
    assert "binary" in bin_out.content.lower()

    # 4. edit_file 命中多处时触发 ModelRetry（status='retry'）防止误改
    amb_out = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="c4",
            tool_name="edit_file",
            args={"path": "src/demo.txt", "old_text": "alpha", "new_text": "ALPHA"},
        ),
        ctx,
    )
    assert amb_out.status == "retry"
    assert "2 occurrences" in amb_out.content

    # 5. 显式 replace_all=True 成功替换全部命中
    edit_out = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="c5",
            tool_name="edit_file",
            args={
                "path": "src/demo.txt",
                "old_text": "alpha",
                "new_text": "ALPHA",
                "replace_all": True,
            },
        ),
        ctx,
    )
    assert edit_out.status == "ok"
    assert "2 replacements" in edit_out.content
    assert (tmp_path / "src/demo.txt").read_text(encoding="utf-8") == "ALPHA\nbeta\nALPHA\ngamma"


@pytest.mark.asyncio
async def test_glob_search_filters_noise_and_blocks_escape(tmp_path: Path) -> None:
    """glob_search 按字典序返回安全文件，过滤 .git/__pycache__ 并拦截越界模式。"""
    (tmp_path / "a.py").write_text("1", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg/b.py").write_text("2", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__/junk.py").write_text("3", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git/config.py").write_text("4", encoding="utf-8")

    registry, ctx = _make_registry_and_ctx(tmp_path)

    ok_out = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="g1", tool_name="glob_search", args={"pattern": "**/*.py"}),
        ctx,
    )
    assert ok_out.status == "ok"
    assert ok_out.content.splitlines() == ["a.py", "pkg/b.py"]

    bad_out = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="g2", tool_name="glob_search", args={"pattern": "../*.py"}),
        ctx,
    )
    assert bad_out.status == "error"
    assert "inside workspace" in bad_out.content.lower()


@pytest.mark.asyncio
async def test_run_shell_success_nonzero_truncation_timeout_and_cancel(tmp_path: Path) -> None:
    """run_shell 支持正常输出、非零退出码、输出截断、超时强杀与取消令牌中止。"""
    py = f'"{sys.executable}"'
    registry, ctx = _make_registry_and_ctx(tmp_path, shell_timeout=5.0, max_shell_output=40)

    # 1. 正常执行并确认 cwd 绑定在工作区根目录
    ok = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="s1",
            tool_name="run_shell",
            args={"command": f"{py} -c \"import os; print('HI', os.path.basename(os.getcwd()))\""},
        ),
        ctx,
    )
    assert ok.status == "ok"
    assert f"HI {tmp_path.name}" in ok.content

    # 2. 非零退出码带 [exit_code=N]
    fail = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="s2",
            tool_name="run_shell",
            args={"command": f"{py} -c \"import sys; print('boom'); sys.exit(3)\""},
        ),
        ctx,
    )
    assert fail.status == "ok"
    assert "[exit_code=3]" in fail.content
    assert "boom" in fail.content

    # 3. 超长输出安全截断
    trunc = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="s3",
            tool_name="run_shell",
            args={"command": f"{py} -c \"print('A' * 120)\""},
        ),
        ctx,
    )
    assert trunc.status == "ok"
    assert "output truncated" in trunc.content

    # 4. 超时强杀（睡眠 10 秒的命令在 0.4 秒内被强杀）
    timed_out = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="s4",
            tool_name="run_shell",
            args={
                "command": f"{py} -c \"import time; time.sleep(10)\"",
                "timeout_seconds": 0.4,
            },
        ),
        ctx,
    )
    assert timed_out.status == "error"
    assert "timed out" in timed_out.content.lower()

    # 5. 运行中途取消令牌立即终止
    token = CancelToken()
    _, cancel_ctx = _make_registry_and_ctx(tmp_path, shell_timeout=10.0, cancel_token=token)

    async def trigger_cancel() -> None:
        await asyncio.sleep(0.25)
        token.cancel("user pressed stop")

    stopper = asyncio.create_task(trigger_cancel())
    cancelled = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="s5",
            tool_name="run_shell",
            args={"command": f"{py} -c \"import time; time.sleep(10)\""},
        ),
        cancel_ctx,
    )
    await stopper
    assert cancelled.status == "error"
    assert "cancelled" in cancelled.content.lower()


def test_builtin_tools_read_only_and_sequential_flags() -> None:
    """核对 5 个内置工具的读写并发与屏障属性符合 M02 调度契约。"""
    registry = register_workspace_tools(ToolRegistry())
    assert registry.get("read_file").read_only is True  # type: ignore[union-attr]
    assert registry.get("glob_search").read_only is True  # type: ignore[union-attr]
    assert registry.get("write_file").read_only is False  # type: ignore[union-attr]
    assert registry.get("edit_file").read_only is False  # type: ignore[union-attr]
    shell_def = registry.get("run_shell")
    assert shell_def is not None
    assert shell_def.read_only is False
    assert shell_def.sequential is True
