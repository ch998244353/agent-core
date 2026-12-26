"""M03-L05 端到端集成验收：混合批次暂停审批、跨进程 JSONL 恢复与安全门控。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
import pytest

from agent_core import (
    AgentSpec,
    ApprovalDecision,
    HookManager,
    JsonlSessionStore,
    ModelRequest,
    ModelResponse,
    PermissionGateway,
    PermissionPolicy,
    RunPausedEvent,
    TextPart,
    ToolCallPart,
    ToolRegistry,
    ToolReturnPart,
    WorkspaceDeps,
    WorkspaceSandbox,
    agent_loop,
    install_permission_hook,
    register_workspace_tools,
    run_agent,
)
from agent_core.events import ModelStreamEvent, ResponseCompletedEvent
from agent_core.models.base import ModelRequestInput


class ScriptedModel:
    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.seen_requests: list[ModelRequestInput] = []

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        self.seen_requests.append(request)
        yield ResponseCompletedEvent(response=self._responses.pop(0))


@pytest.mark.asyncio
async def test_mixed_batch_pause_and_cross_process_resume_approved(tmp_path: Path) -> None:
    """同轮并发 [read_file, write_file] -> 暂停落盘 -> 模拟新进程批准恢复 -> 零重跑且顺序严格对齐。"""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / "a.txt").write_text("hello from a", encoding="utf-8")
    jsonl_path = tmp_path / "session.jsonl"

    # 统计 read_file 真实执行次数，验证恢复时绝不重复执行
    read_counter = 0
    registry = register_workspace_tools(ToolRegistry())
    hooks = HookManager()
    install_permission_hook(hooks, PermissionGateway(PermissionPolicy(interactive=True)))

    @hooks.on_post_tool(priority=50)
    def count_reads(ctx) -> None:
        nonlocal read_counter
        if ctx.tool_call.tool_name == "read_file":
            read_counter += 1
        return None

    deps = WorkspaceDeps(sandbox=WorkspaceSandbox(workspace))
    store1 = JsonlSessionStore(jsonl_path, session_id="sess_mixed")

    model1 = ScriptedModel(
        [
            ModelResponse(
                parts=(
                    ToolCallPart(tool_call_id="tc_read", tool_name="read_file", args={"path": "a.txt"}),
                    ToolCallPart(
                        tool_call_id="tc_write",
                        tool_name="write_file",
                        args={"path": "b.txt", "content": "copied: hello from a"},
                    ),
                ),
                finish_reason="tool_call",
            )
        ]
    )

    # 第一阶段：首次运行 -> read_file 跑完，write_file 触发暂停
    paused_events = []
    async for ev in agent_loop(
        AgentSpec(),
        model1,
        "读 a.txt 并写入 b.txt",
        registry=registry,
        deps=deps,
        hooks=hooks,
        session_store=store1,
    ):
        if isinstance(ev, RunPausedEvent):
            paused_events.append(ev)

    assert len(paused_events) == 1
    assert read_counter == 1
    assert not (workspace / "b.txt").exists()

    # 模拟进程彻底重启：全新 JsonlSessionStore 读取磁盘账本
    store2 = JsonlSessionStore(jsonl_path)
    snap = store2.load()
    assert snap.session_id == "sess_mixed"
    assert snap.pending_checkpoint is not None
    assert snap.pending_checkpoint.phase == "awaiting_tools"
    assert [r.tool_call_id for r in snap.pending_checkpoint.completed_tool_results] == ["tc_read"]
    assert [c.tool_call_id for c in snap.pending_checkpoint.pending_tool_calls] == ["tc_write"]
    # 验证 JSONL 历史中此时没有残缺的 ToolReturnPart（最后一条是 assistant_message）
    assert isinstance(snap.messages[-1], ModelResponse)

    # 第二阶段：人类批准 tc_write，全新进程恢复续跑
    model2 = ScriptedModel([ModelResponse(parts=(TextPart(content="已完成读写！"),))])
    resumed = await run_agent(
        AgentSpec(),
        model2,
        registry=registry,
        history=snap.messages,
        deps=deps,
        hooks=hooks,
        session_store=store2,
        resume_checkpoint=snap.pending_checkpoint,
        approval_decisions={"tc_write": ApprovalDecision.approve(decided_by="owner")},
    )

    assert resumed.stop_reason == "completed"
    assert resumed.text == "已完成读写！"
    assert read_counter == 1  # read_file 绝对没有被重跑！
    assert (workspace / "b.txt").read_text(encoding="utf-8") == "copied: hello from a"

    # 验证发给第二轮模型的 ToolReturnPart 严格按 [tc_read, tc_write] 原顺序对齐
    sent_msgs = model2.seen_requests[0].messages
    feedback_msg = sent_msgs[-1]
    assert isinstance(feedback_msg, ModelRequest)
    returns = [p for p in feedback_msg.parts if isinstance(p, ToolReturnPart)]
    assert [r.tool_call_id for r in returns] == ["tc_read", "tc_write"]
    assert "hello from a" in returns[0].content
    assert returns[1].is_error is False

    # 验证最终 JSONL 账本状态：pending_checkpoint 已清空，最新检查点为 final_response
    final_snap = JsonlSessionStore(jsonl_path).load()
    assert final_snap.pending_checkpoint is None
    assert final_snap.latest_checkpoint is not None
    assert final_snap.latest_checkpoint.phase == "final_response"
    assert "tc_write" in final_snap.approval_decisions


@pytest.mark.asyncio
async def test_pause_and_resume_with_user_denial(tmp_path: Path) -> None:
    """人类在恢复时选择拒绝写文件 -> 文件未写入，模型收到可读拒绝回执并优雅收尾。"""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    jsonl_path = tmp_path / "deny.jsonl"

    registry = register_workspace_tools(ToolRegistry())
    hooks = HookManager()
    install_permission_hook(hooks, PermissionGateway(PermissionPolicy(interactive=True)))
    deps = WorkspaceDeps(sandbox=WorkspaceSandbox(workspace))
    store = JsonlSessionStore(jsonl_path)

    model1 = ScriptedModel(
        [
            ModelResponse(
                parts=(
                    ToolCallPart(
                        tool_call_id="tc_w",
                        tool_name="write_file",
                        args={"path": "danger.txt", "content": "overwrite"},
                    ),
                ),
                finish_reason="tool_call",
            )
        ]
    )
    r1 = await run_agent(
        AgentSpec(), model1, "写 danger.txt", registry=registry, deps=deps, hooks=hooks, session_store=store
    )
    assert r1.stop_reason == "paused_for_approval"
    assert r1.checkpoint is not None

    snap = JsonlSessionStore(jsonl_path).load()
    model2 = ScriptedModel([ModelResponse(parts=(TextPart(content="好的，已取消写入。"),))])
    r2 = await run_agent(
        AgentSpec(),
        model2,
        registry=registry,
        history=snap.messages,
        deps=deps,
        hooks=hooks,
        session_store=store,
        resume_checkpoint=snap.pending_checkpoint,
        approval_decisions={"tc_w": ApprovalDecision.deny("不要修改 danger.txt")},
    )

    assert r2.stop_reason == "completed"
    assert r2.text == "好的，已取消写入。"
    assert not (workspace / "danger.txt").exists()
    feedback = model2.seen_requests[0].messages[-1]
    assert isinstance(feedback, ModelRequest)
    ret = feedback.parts[0]
    assert isinstance(ret, ToolReturnPart)
    assert ret.is_error is True
    assert "不要修改 danger.txt" in ret.content


@pytest.mark.asyncio
async def test_hard_deny_and_non_interactive_never_pause(tmp_path: Path) -> None:
    """越界路径、黑名单命令与非交互后台写操作均直接安全拦截反馈给模型，绝不暂停。"""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    registry = register_workspace_tools(ToolRegistry())
    deps = WorkspaceDeps(sandbox=WorkspaceSandbox(workspace))

    hooks = HookManager()
    install_permission_hook(hooks, PermissionGateway(PermissionPolicy(interactive=False)))

    model = ScriptedModel(
        [
            ModelResponse(
                parts=(
                    ToolCallPart(tool_call_id="e1", tool_name="read_file", args={"path": "../secret.txt"}),
                    ToolCallPart(tool_call_id="e2", tool_name="run_shell", args={"command": "sudo rm -rf /"}),
                    ToolCallPart(
                        tool_call_id="e3",
                        tool_name="write_file",
                        args={"path": "bg.txt", "content": "nope"},
                    ),
                ),
                finish_reason="tool_call",
            ),
            ModelResponse(parts=(TextPart(content="收到，所有危险操作均被拦截。"),)),
        ]
    )

    res = await run_agent(AgentSpec(), model, "执行危险操作", registry=registry, deps=deps, hooks=hooks)
    assert res.stop_reason == "completed"
    assert not (workspace / "bg.txt").exists()
    feedback = model.seen_requests[1].messages[-1]
    assert isinstance(feedback, ModelRequest)
    returns = [p for p in feedback.parts if isinstance(p, ToolReturnPart)]
    assert len(returns) == 3
    assert all(r.is_error for r in returns)
    assert "outside workspace" in returns[0].content.lower() or "escapes workspace" in returns[0].content.lower()
    assert "deny list" in returns[1].content.lower()
    assert "non-interactive" in returns[2].content.lower() or "unavailable" in returns[2].content.lower()
