"""M03-L03 实证单测：四道安检门分层权限网关与词边界正则。"""

from __future__ import annotations

from pathlib import Path
import pytest

from agent_core.hooks import HookManager, PreToolHookContext
from agent_core.messages import ToolCallPart
from agent_core.permissions import (
    ApprovalDecision,
    ApprovalRequest,
    PermissionGateway,
    PermissionPolicy,
    contains_destructive_command,
    install_permission_hook,
)
from agent_core.workspace_tools import WorkspaceDeps, WorkspaceSandbox


def _ctx(
    tool_name: str,
    args: dict,
    *,
    tool_call_id: str = "tc_1",
    deps: object = None,
    approval_decisions: dict | None = None,
) -> PreToolHookContext:
    return PreToolHookContext(
        run_id="run_1",
        step=1,
        tool_call=ToolCallPart(tool_call_id=tool_call_id, tool_name=tool_name, args=args),
        args=args,
        deps=deps,
        approval_decisions=approval_decisions or {},
    )


def test_destructive_word_boundary_precision() -> None:
    """破坏性命令词边界正则精准命中真命令，不误杀包含 rm/del/format 的普通词。"""
    assert contains_destructive_command("rm -rf dist") is True
    assert contains_destructive_command("echo hi && del temp.log") is True
    assert contains_destructive_command("ls; RMDIR build") is True

    # 普通单词或参数值不应误杀
    assert contains_destructive_command("python format_report.py") is False
    assert contains_destructive_command("echo remove_prefix") is False
    assert contains_destructive_command("pytest tests/test_model.py") is False


def test_gate1_hard_deny_list_and_sandbox_escape(tmp_path: Path) -> None:
    """Gate 1 硬黑名单与越界路径直接硬拒，即使给了批准决议也不能绕过。"""
    deps = WorkspaceDeps(sandbox=WorkspaceSandbox(tmp_path))
    gw = PermissionGateway()

    # 黑名单命令即使传了 approve 也绝不放行
    d1 = gw.evaluate(
        _ctx(
            "run_shell",
            {"command": "sudo rm -rf /"},
            deps=deps,
            approval_decisions={"tc_1": ApprovalDecision.approve()},
        )
    )
    assert d1.action == "deny"
    assert d1.metadata["gate"] == "deny_list"

    # 越界路径直接硬拒（即使是 read_file 只读工具也不能越界）
    d2 = gw.evaluate(_ctx("read_file", {"path": "../secret.txt"}, deps=deps))
    assert d2.action == "deny"
    assert d2.metadata["gate"] == "sandbox"


def test_gate2_read_only_auto_allow_and_write_requires_approval(tmp_path: Path) -> None:
    """工作区内只读工具自动放行；写文件与 Shell 命令触发结构化 require_approval。"""
    deps = WorkspaceDeps(sandbox=WorkspaceSandbox(tmp_path))
    gw = PermissionGateway()

    d_read = gw.evaluate(_ctx("read_file", {"path": "app.py"}, deps=deps))
    assert d_read.action == "allow"

    d_write = gw.evaluate(
        _ctx("write_file", {"path": "app.py", "content": "print(1)"}, deps=deps)
    )
    assert d_write.action == "require_approval"
    req = ApprovalRequest.from_dict(d_write.metadata["approval_request"])
    assert req.tool_name == "write_file"
    assert req.risk_level == "medium"

    d_shell = gw.evaluate(_ctx("run_shell", {"command": "rm -rf build"}, deps=deps))
    assert d_shell.action == "require_approval"
    assert "destructive" in (d_shell.reason or "").lower()
    assert d_shell.metadata["risk_level"] == "high"


def test_gate3_approval_decisions_and_non_interactive_fail_closed(tmp_path: Path) -> None:
    """传入批准/拒绝决议精准生效；非交互后台模式下敏感操作自动安全拒绝。"""
    deps = WorkspaceDeps(sandbox=WorkspaceSandbox(tmp_path))

    # 1. 交互模式下传入批准决议 -> 放行；传入拒绝决议 -> 拒绝
    gw_interactive = PermissionGateway(PermissionPolicy(interactive=True))
    d_ok = gw_interactive.evaluate(
        _ctx(
            "write_file",
            {"path": "a.txt", "content": "hi"},
            tool_call_id="call_write",
            deps=deps,
            approval_decisions={"call_write": ApprovalDecision.approve()},
        )
    )
    assert d_ok.action == "allow"

    d_no = gw_interactive.evaluate(
        _ctx(
            "write_file",
            {"path": "a.txt", "content": "hi"},
            tool_call_id="call_write",
            deps=deps,
            approval_decisions={"call_write": ApprovalDecision.deny("not now")},
        )
    )
    assert d_no.action == "deny"
    assert d_no.reason == "not now"

    # 2. 非交互模式（如后台 Subagent）自动 fail-closed 拒绝，绝不返回 require_approval
    gw_bg = PermissionGateway(PermissionPolicy(interactive=False))
    d_bg = gw_bg.evaluate(_ctx("write_file", {"path": "a.txt", "content": "hi"}, deps=deps))
    assert d_bg.action == "deny"
    assert d_bg.metadata["gate"] == "non_interactive_fail_closed"


@pytest.mark.asyncio
async def test_mcp_policy_and_install_permission_hook() -> None:
    """验证 M05 预留的 mcp__* 策略门控及一键挂载为高优先级 PreToolUse Hook。"""
    policy = PermissionPolicy(
        mcp_default_policy="confirm",
        mcp_tool_policies={"mcp__docs__search": "allow", "mcp__db__drop": "deny"},
    )
    hooks = HookManager()
    install_permission_hook(hooks, PermissionGateway(policy))

    d_allow = await hooks.run_pre_tool(_ctx("mcp__docs__search", {"q": "python"}))
    assert d_allow.action == "allow"

    d_deny = await hooks.run_pre_tool(_ctx("mcp__db__drop", {}))
    assert d_deny.action == "deny"

    d_ask = await hooks.run_pre_tool(_ctx("mcp__github__create_issue", {"title": "bug"}))
    assert d_ask.action == "require_approval"
