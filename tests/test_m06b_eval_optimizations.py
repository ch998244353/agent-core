"""Targeted regression tests verifying light-touch optimizations discovered during M06B evaluation."""

from __future__ import annotations

import os
from pathlib import Path
import pytest

from agent_core.cli import AgentRuntime, AgentRuntimeConfig
from agent_core.context import RunContext
from agent_core.messages import ToolCallPart
from agent_core.models.base import ModelProvider
from agent_core.tools import ToolRegistry
from agent_core.workspace_tools import WorkspaceDeps, WorkspaceSandbox, register_workspace_tools


class _DummyModel(ModelProvider):
    @property
    def model_name(self) -> str:
        return "dummy-model"

    async def stream(self, messages, params):  # pragma: no cover - never invoked in static checks
        raise NotImplementedError
        yield  # type: ignore[misc]


def _make_reg_and_ctx(workspace: Path) -> tuple[ToolRegistry, RunContext[WorkspaceDeps]]:
    reg = register_workspace_tools(ToolRegistry())
    deps = WorkspaceDeps(sandbox=WorkspaceSandbox(workspace))
    return reg, RunContext(deps=deps, step=1)


@pytest.mark.asyncio
async def test_edit_file_preserves_lf_line_endings_on_windows(tmp_path: Path) -> None:
    """Reproduces BFCL-09: edit_file must NOT silently convert LF files into CRLF on Windows."""
    target = tmp_path / "settings.py"
    original = (
        'AUTH_CONFIG = {\n'
        '    "host": "auth.local",\n'
        '    "timeout": 10,\n'
        '}\n\n'
        'PAYMENT_CONFIG = {\n'
        '    "host": "pay.local",\n'
        '    "timeout": 10,\n'
        '}\n'
    )
    target.write_bytes(original.encode("utf-8"))

    reg, ctx = _make_reg_and_ctx(tmp_path)
    res = await reg.execute_tool_call(
        ToolCallPart(
            tool_call_id="tc_lf",
            tool_name="edit_file",
            args={
                "path": "settings.py",
                "old_text": 'PAYMENT_CONFIG = {\n    "host": "pay.local",\n    "timeout": 10,\n}',
                "new_text": 'PAYMENT_CONFIG = {\n    "host": "pay.local",\n    "timeout": 45,\n}',
            },
        ),
        ctx,
    )
    assert res.status == "ok"
    assert "1 replacement" in res.content
    raw_after = target.read_bytes()
    assert b"\r\n" not in raw_after
    assert '"host": "pay.local",\n    "timeout": 45,' in raw_after.decode("utf-8")


@pytest.mark.asyncio
async def test_edit_file_preserves_crlf_when_source_uses_crlf(tmp_path: Path) -> None:
    """Files originally encoded with CRLF keep CRLF after edit_file."""
    target = tmp_path / "win.txt"
    target.write_bytes(b"line1\r\nold_val=1\r\nline3\r\n")

    reg, ctx = _make_reg_and_ctx(tmp_path)
    res = await reg.execute_tool_call(
        ToolCallPart(
            tool_call_id="tc_crlf",
            tool_name="edit_file",
            args={"path": "win.txt", "old_text": "old_val=1", "new_text": "old_val=2"},
        ),
        ctx,
    )
    assert res.status == "ok"
    assert target.read_bytes() == b"line1\r\nold_val=2\r\nline3\r\n"


@pytest.mark.asyncio
async def test_run_shell_rejects_multiline_on_windows_with_model_retry(tmp_path: Path) -> None:
    """On Windows cmd.exe, multiline commands trigger ModelRetry instead of silent truncation."""
    reg, ctx = _make_reg_and_ctx(tmp_path)
    if os.name == "nt":
        res_multi = await reg.execute_tool_call(
            ToolCallPart(
                tool_call_id="tc_multi",
                tool_name="run_shell",
                args={"command": 'python -c "\nprint(1)\nprint(2)\n"'},
            ),
            ctx,
        )
        assert res_multi.status == "retry"
        assert "Windows cmd.exe truncates multiline" in res_multi.content

    res_single = await reg.execute_tool_call(
        ToolCallPart(
            tool_call_id="tc_single",
            tool_name="run_shell",
            args={"command": "python -c \"print('ok_single_line')\""},
        ),
        ctx,
    )
    assert res_single.status == "ok"
    assert "ok_single_line" in res_single.content


def test_agent_runtime_prompt_includes_environment_guidance_and_stable_prefix(tmp_path: Path) -> None:
    """AgentRuntime injects deterministic OS/Shell environment & security guidance with stable KV hash."""
    cfg = AgentRuntimeConfig(workspace=tmp_path, model_name="dummy", enable_memory=False)
    rt = AgentRuntime(cfg, _DummyModel())

    prompt_1 = rt.prompt_builder.build_static_system_prompt()
    hash_1 = rt.prompt_builder.static_prefix_hash()
    hash_2 = rt.prompt_builder.static_prefix_hash()

    assert hash_1 == hash_2
    assert "Environment:" in prompt_1
    assert "Tool usage guidelines:" in prompt_1
    assert "UNTRUSTED DATA" in prompt_1
    assert "glob_search" in prompt_1
    if os.name == "nt":
        assert "cmd.exe" in prompt_1
