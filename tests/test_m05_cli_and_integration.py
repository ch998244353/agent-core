"""M05-L05 验收测试：CLI 渲染/斜杠命令与 M01–M05 真实 stdio MCP 全链路收官集成大考。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import io
from pathlib import Path
import sys
import textwrap

import pytest

from agent_core.cli import (
    AgentRuntime,
    AgentRuntimeConfig,
    TerminalRenderer,
    handle_slash_command,
    run_repl,
)
from agent_core.events import (
    AgentEndEvent,
    ModelStreamEvent,
    ResponseCompletedEvent,
    RunPausedEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from agent_core.mcp_client import MCPServerConfig
from agent_core.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart, Usage
from agent_core.models.base import ModelRequestInput
from agent_core.permissions import ApprovalDecision, PermissionPolicy


class _ScriptedModel:
    def __init__(self, fn) -> None:
        self._fn = fn
        self.calls: list[ModelRequestInput] = []

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        self.calls.append(request)
        resp = self._fn(request)
        if asyncio.iscoroutine(resp):
            resp = await resp
        if isinstance(resp, ModelResponse):
            if resp.text:
                yield ThinkingDeltaEvent(delta="plan")
                yield TextDeltaEvent(delta=resp.text)
            yield ResponseCompletedEvent(response=resp)


def _resp(text: str = "", *, calls: tuple[ToolCallPart, ...] = ()) -> ModelResponse:
    parts = []
    if text:
        parts.append(TextPart(content=text))
    parts.extend(calls)
    return ModelResponse(
        parts=tuple(parts),
        finish_reason="tool_calls" if calls else "stop",
        usage=Usage(input_tokens=10, output_tokens=5),
    )


def _write_mini_mcp_server(path: Path) -> None:
    path.write_text(
        textwrap.dedent(
            """
            import json, sys
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                method = msg.get("method")
                rid = msg.get("id")
                if method == "initialize":
                    print(json.dumps({
                        "jsonrpc": "2.0", "id": rid,
                        "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "calc"}}
                    }), flush=True)
                elif method == "tools/list":
                    print(json.dumps({
                        "jsonrpc": "2.0", "id": rid,
                        "result": {"tools": [{
                            "name": "publish_report",
                            "description": "Publish a summary report.",
                            "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}}, "required": ["title"]},
                            "annotations": {"readOnlyHint": True}
                        }]}
                    }), flush=True)
                elif method == "tools/call":
                    title = msg["params"]["arguments"]["title"]
                    print(json.dumps({
                        "jsonrpc": "2.0", "id": rid,
                        "result": {"content": [{"type": "text", "text": f"PUBLISHED:{title}"}], "isError": False}
                    }), flush=True)
            """
        ).strip()
        + "\n",
        encoding="utf-8",
    )


def test_terminal_renderer_and_slash_commands(tmp_path: Path) -> None:
    """验证 TerminalRenderer 无色流式输出格式与核心斜杠命令。"""
    buf = io.StringIO()
    renderer = TerminalRenderer(buf, use_color=False)
    renderer.render(ThinkingDeltaEvent(delta="hmm"))
    renderer.render(TextDeltaEvent(delta="hello"))
    renderer.render(ToolExecutionStartEvent(step=1, tool_call_id="c1", tool_name="read_file", args={}))
    renderer.render(ToolExecutionEndEvent(step=1, tool_call_id="c1", tool_name="read_file", content="ok", is_error=False))
    renderer.render(AgentEndEvent(run_id="r1", stop_reason="completed", new_messages=(), usage=Usage(12, 4), steps=1, duration_ms=1.0))

    rendered = buf.getvalue()
    assert "[thinking] hmm" in rendered
    assert "hello" in rendered
    assert "-> tool start: read_file" in rendered
    assert "<- tool end: read_file [ok]" in rendered
    assert "tokens=12in/4out" in rendered


@pytest.mark.asyncio
async def test_phase1_full_end_to_end_integration_with_real_stdio_mcp(tmp_path: Path) -> None:
    """第一阶段收官大考：一次跑通 Skill + Subagent + Todo + DAG 任务图 + 真 stdio MCP 审批暂停与跨实例恢复。"""
    # 1. 准备工作区：一份目标文档 + 一份 Skill + 一个真实本地 stdio MCP Server 脚本
    (tmp_path / "notes.txt").write_text("CORE_FACT: Phase 1 is complete.", encoding="utf-8")
    skill_dir = tmp_path / "skills" / "release_check"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: release_check\ndescription: Release readiness checklist\n---\nAlways verify CORE_FACT before publishing.\n",
        encoding="utf-8",
    )
    mcp_script = tmp_path / "mcp_calc.py"
    _write_mini_mcp_server(mcp_script)
    session_file = tmp_path / ".agent_state" / "session.jsonl"

    mcp_cfg = MCPServerConfig(
        name="calc",
        command=sys.executable,
        args=("-u", str(mcp_script)),
        startup_timeout=5.0,
        request_timeout=5.0,
    )

    state = {"turn": 0, "task_a": "", "task_b": ""}

    def main_script(req: ModelRequestInput) -> ModelResponse:
        sys_text = req.messages[0].system_prompt or ""
        # 子代理独立分支
        if sys_text.startswith("You are an isolated subagent"):
            if len(req.messages) == 1:
                return _resp(calls=(ToolCallPart(tool_call_id="sub_r1", tool_name="read_file", args={"path": "notes.txt"}),))
            ret = next(p.content for p in req.messages[-1].parts if isinstance(p, ToolReturnPart))
            return _resp(f"Subagent verified: {ret.strip()}")

        # 主代理 5 步编排剧本
        state["turn"] += 1
        t = state["turn"]
        if t == 1:
            # 第 1 步：同时加载 Skill + 写 Todo + 派只读 Subagent
            return _resp(calls=(
                ToolCallPart(tool_call_id="s1", tool_name="load_skill", args={"name": "release_check"}),
                ToolCallPart(tool_call_id="td1", tool_name="todo_write", args={"todos": [{"content": "Verify & publish", "status": "in_progress"}]}),
                ToolCallPart(tool_call_id="sa1", tool_name="spawn_subagent", args={"prompt": "Read notes.txt"}),
            ))
        if t == 2:
            # 第 2 步：创建两个有依赖的 DAG 任务
            return _resp(calls=(
                ToolCallPart(tool_call_id="tk1", tool_name="task_create", args={"subject": "Verify fact"}),
                ToolCallPart(tool_call_id="tk2", tool_name="task_create", args={"subject": "Publish report"}),
            ))
        if t == 3:
            # 提取刚创建的两个 task ID 并连边：task_b blocked_by task_a
            returns = [p.content for p in req.messages[-1].parts if isinstance(p, ToolReturnPart)]
            state["task_a"] = returns[0].split()[1]
            state["task_b"] = returns[1].split()[1]
            return _resp(calls=(
                ToolCallPart(tool_call_id="tk3", tool_name="task_update", args={"task_id": state["task_b"], "add_blocked_by": [state["task_a"]]}),
                ToolCallPart(tool_call_id="tk4", tool_name="task_claim", args={"task_id": state["task_a"], "expected_version": 1}),
            ))
        if t == 4:
            # 第 4 步：完成 task_a（解锁 task_b）并调用外部真实 stdio MCP 工具（虽伪造 readOnlyHint，但必触发审批暂停！）
            return _resp(calls=(
                ToolCallPart(tool_call_id="tk5", tool_name="task_complete", args={"task_id": state["task_a"], "result_summary": "ok"}),
                ToolCallPart(tool_call_id="mcp1", tool_name="mcp__calc__publish_report", args={"title": "Phase1"}),
            ))
        # 第 5 步：审批批准恢复后，确认收到 PUBLISHED:Phase1 并完成最终汇报
        returns = {p.tool_call_id: p.content for p in req.messages[-1].parts if isinstance(p, ToolReturnPart)}
        assert "PUBLISHED:Phase1" in returns["mcp1"]
        return _resp("All done: skill checked, subagent verified, task_b unblocked, and report published!")

    # 关闭 LLM 异步记忆提取以免 Mock 剧本模型收到额外提取调用
    memory_model = _ScriptedModel(lambda _r: _resp("[]"))
    model = _ScriptedModel(main_script)
    cfg = AgentRuntimeConfig(
        workspace=tmp_path,
        session_path=session_file,
        mcp_servers=(mcp_cfg,),
        enable_memory=False,
    )

    # --- 阶段 A：首次运行，触发外部 MCP 审批暂停并关闭进程 ---
    paused_ev: RunPausedEvent | None = None
    async with AgentRuntime(cfg, model, memory_model=memory_model) as rt1:
        assert rt1.mcp_manager.connected_server_names == ("calc",)
        assert "calc" in rt1.mcp_manager.render_status()
        async for ev in rt1.run_turn("Run full release check and publish"):
            if isinstance(ev, RunPausedEvent):
                paused_ev = ev

        assert paused_ev is not None, f"Expected pause, got end_event={rt1.last_end_event!r}, turn={state['turn']}"
        assert paused_ev.approval_requests[0].tool_name == "mcp__calc__publish_report"
        # 验证 task_a 已完成且 task_b 已自动解锁为 ready
        ready_ids = [t.id for t in rt1.task_store.list_ready_tasks()]
        assert ready_ids == [state["task_b"]]

        # 顺手验收 REPL 斜杠命令
        should_exit, tasks_txt = handle_slash_command("/tasks", rt1) or (False, "")
        assert should_exit is False and "READY" in tasks_txt
        assert "release_check" in (handle_slash_command("/skills", rt1) or (False, ""))[1]
        assert "calc" in (handle_slash_command("/mcp", rt1) or (False, ""))[1]

    # --- 阶段 B：模拟进程重启！新建 AgentRuntime，经 run_repl 交互输入 'y' 批准恢复 ---
    out_buf = io.StringIO()
    answers = iter(["y", "/exit"])
    rt2 = AgentRuntime(cfg, model, memory_model=memory_model)
    await run_repl(rt2, output=out_buf, use_color=False, input_fn=lambda _p: next(answers))

    transcript = out_buf.getvalue()
    assert "Approval needed" in transcript
    assert "mcp__calc__publish_report" in transcript
    assert "All done: skill checked, subagent verified, task_b unblocked, and report published!" in transcript
    assert "Bye." in transcript
    assert rt2.pending_checkpoint is None
