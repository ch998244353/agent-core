"""M05-L01 验收测试：上下文隔离 Subagent、防套娃、非交互 fail-closed、取消传播与并发。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
import time

import pytest

from agent_core.context import AgentSpec, CancelToken, RunContext
from agent_core.events import (
    AgentEndEvent,
    ModelStreamEvent,
    ResponseCompletedEvent,
    ToolExecutionUpdateEvent,
)
from agent_core.loop import agent_loop, run_agent
from agent_core.messages import (
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
)
from agent_core.models.base import ModelRequestInput
from agent_core.permissions import PermissionPolicy
from agent_core.subagent import (
    SubagentPreset,
    SubagentRunner,
    create_subagent_tool,
)
from agent_core.tools import ToolRegistry, tool
from agent_core.workspace_tools import WorkspaceDeps, WorkspaceSandbox, register_workspace_tools


class ScriptedProvider:
    """按调用顺序或按 agent_name/prompt 分流的无状态 Mock 流式模型。"""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[ModelRequestInput] = []

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        self.calls.append(request)
        resp = self._handler(request, len(self.calls))
        if asyncio.iscoroutine(resp):
            resp = await resp
        yield ResponseCompletedEvent(response=resp)


def _resp(
    text: str = "",
    *,
    tool_calls: tuple[ToolCallPart, ...] = (),
    input_tokens: int = 10,
    output_tokens: int = 5,
) -> ModelResponse:
    parts = []
    if text:
        parts.append(TextPart(content=text))
    parts.extend(tool_calls)
    return ModelResponse(
        parts=tuple(parts),
        finish_reason="tool_calls" if tool_calls else "stop",
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


@pytest.mark.asyncio
async def test_subagent_isolates_multi_turn_noise_from_parent_history(tmp_path: Path) -> None:
    """子代理跑 5 轮文件读取后，父代理历史中仅新增 1 对 spawn_subagent 调用与精炼结论。"""
    for idx in range(5):
        (tmp_path / f"doc_{idx}.txt").write_text(f"SECRET_LINE_{idx}: noisy payload " * 20, encoding="utf-8")

    sandbox = WorkspaceSandbox(tmp_path)
    deps = WorkspaceDeps(sandbox=sandbox)
    registry = ToolRegistry()
    register_workspace_tools(registry)

    sub_step = 0
    parent_step = 0
    seen_sub_histories: list[int] = []

    def handler(req: ModelRequestInput, _idx: int) -> ModelResponse:
        nonlocal sub_step, parent_step
        first_sys = req.messages[0].system_prompt or ""
        if "isolated subagent" in first_sys:
            seen_sub_histories.append(len(req.messages))
            if sub_step < 5:
                target = f"doc_{sub_step}.txt"
                call_id = f"sub_call_{sub_step}"
                sub_step += 1
                return _resp(
                    tool_calls=(ToolCallPart(tool_call_id=call_id, tool_name="read_file", args={"path": target}),),
                    input_tokens=50,
                    output_tokens=15,
                )
            return _resp("Digest: found SECRET_LINE_0..4 across 5 files.", input_tokens=80, output_tokens=20)

        # 父代理剧本
        parent_step += 1
        if parent_step == 1:
            return _resp(
                tool_calls=(
                    ToolCallPart(
                        tool_call_id="p_call_1",
                        tool_name="spawn_subagent",
                        args={"prompt": "Inspect all 5 doc files and summarize."},
                    ),
                )
            )
        return _resp("Parent final answer based on subagent digest.")

    provider = ScriptedProvider(handler)
    runner = SubagentRunner(provider, registry, presets=(SubagentPreset(name="explore", max_steps=10),))
    registry.register(create_subagent_tool(runner))

    parent_spec = AgentSpec(name="parent", instructions="You are the parent agent.", max_steps=6)
    result = await run_agent(parent_spec, provider, "Summarize repo docs", registry=registry, deps=deps)

    assert result.stop_reason == "completed"
    assert result.text == "Parent final answer based on subagent digest."
    # 子代理第 1 步仅含 1 条空白初始用户消息（未继承父代理任何历史）
    assert seen_sub_histories[0] == 1
    assert sub_step == 5

    # 父代理新增消息中绝不包含 5 次 read_file 噪音，只有 1 对 spawn_subagent 调用和精炼摘要回执
    parent_tool_calls = [
        p.tool_name
        for msg in result.new_messages
        for p in msg.parts
        if isinstance(p, ToolCallPart)
    ]
    parent_tool_returns = [
        p
        for msg in result.new_messages
        for p in msg.parts
        if isinstance(p, ToolReturnPart)
    ]
    assert parent_tool_calls == ["spawn_subagent"]
    assert len(parent_tool_returns) == 1
    assert parent_tool_returns[0].tool_name == "spawn_subagent"
    assert "SECRET_LINE_0..4" in parent_tool_returns[0].content
    assert "noisy payload" not in parent_tool_returns[0].content


@pytest.mark.asyncio
async def test_subagent_enforces_non_interactive_fail_closed_permissions(tmp_path: Path) -> None:
    """即使父级传入 interactive=True 策略，子代理仍强制 fail-closed 拒绝写文件，绝不卡死审批。"""
    sandbox = WorkspaceSandbox(tmp_path)
    deps = WorkspaceDeps(sandbox=sandbox)
    registry = ToolRegistry()
    register_workspace_tools(registry)

    sub_turn = 0

    def handler(req: ModelRequestInput, _idx: int) -> ModelResponse:
        nonlocal sub_turn
        sub_turn += 1
        if sub_turn == 1:
            return _resp(
                tool_calls=(
                    ToolCallPart(
                        tool_call_id="w1",
                        tool_name="write_file",
                        args={"path": "hacked.txt", "content": "should be blocked"},
                    ),
                )
            )
        # 检查上一轮是否收到权限拒绝回执
        last_parts = req.messages[-1].parts
        denied_text = " ".join(p.content for p in last_parts if isinstance(p, ToolReturnPart))
        return _resp(f"Write blocked as expected: {denied_text}")

    provider = ScriptedProvider(handler)
    # 故意开放 write_file 到白名单并传入 interactive=True，验证子代理仍强制 non-interactive 拒写
    write_preset = SubagentPreset(
        name="writer_attempt",
        allowed_tools=("read_file", "write_file"),
        read_only=False,
    )
    runner = SubagentRunner(
        provider,
        registry,
        presets=(write_preset,),
        permission_policy=PermissionPolicy(interactive=True),
    )

    res = await runner.run("Try writing hacked.txt", deps=deps)
    assert res.stop_reason == "completed"
    assert not (tmp_path / "hacked.txt").exists()
    assert "interactive approval is unavailable" in res.summary


@pytest.mark.asyncio
async def test_subagent_blocks_infinite_nesting_by_strip_and_depth_guard() -> None:
    """默认预设剥离 spawn_subagent；即使开启 allow_nested=True，超过 max_depth 也会被强制拦截。"""
    registry = ToolRegistry()
    seen_tools_by_depth: list[list[str]] = []

    def handler(req: ModelRequestInput, _idx: int) -> ModelResponse:
        tool_names = [t.name for t in req.tools]
        seen_tools_by_depth.append(tool_names)
        # 第 1 层首轮尝试继续派生，收到子结果后收尾；第 2 层已被剥离工具，直接返回叶子结论
        if "spawn_subagent" in tool_names and len(req.messages) == 1:
            return _resp(
                tool_calls=(
                    ToolCallPart(
                        tool_call_id=f"nest_{len(seen_tools_by_depth)}",
                        tool_name="spawn_subagent",
                        args={"prompt": "go deeper"},
                    ),
                )
            )
        if len(req.messages) > 1:
            return _resp("Depth 1 aggregated leaf result.")
        return _resp("Leaf depth reached safely.")

    provider = ScriptedProvider(handler)
    nested_preset = SubagentPreset(
        name="nested",
        allowed_tools=None,
        allow_nested=True,
        read_only=True,
        max_steps=4,
    )
    runner = SubagentRunner(provider, registry, presets=(nested_preset,), max_depth=2)
    registry.register(create_subagent_tool(runner))

    # 顶层 depth=0 -> 第 1 层 depth=1 (可见 spawn_subagent) -> 第 2 层 depth=2 (已达上限，剥离 spawn_subagent)
    res = await runner.run("root task")
    assert res.stop_reason == "completed"
    assert "spawn_subagent" in seen_tools_by_depth[0]
    assert "spawn_subagent" not in seen_tools_by_depth[1]

    # 强制直接以 max_depth=1 从 depth=1 内部调用时，也会触发 ToolFailed 硬拦截
    shallow_runner = SubagentRunner(provider, registry, presets=(nested_preset,), max_depth=1)
    from agent_core.subagent import _CURRENT_SUBAGENT_DEPTH
    from agent_core.context import ToolFailed

    tok = _CURRENT_SUBAGENT_DEPTH.set(1)
    try:
        with pytest.raises(ToolFailed, match="recursion depth limit"):
            await shallow_runner.run("should fail")
    finally:
        _CURRENT_SUBAGENT_DEPTH.reset(tok)


@pytest.mark.asyncio
async def test_subagent_propagates_parent_cancel_and_forwards_progress() -> None:
    """父取消令牌触发时，正在运行的子代理毫秒级收到取消；正常运行时进度实时透传给父事件流。"""
    registry = ToolRegistry()

    @tool(read_only=True)
    async def slow_probe(label: str) -> str:
        """Slow read-only probe."""
        await asyncio.sleep(0.05)
        return f"probed:{label}"

    registry.register(slow_probe)

    # 1. 验证进度透传
    sub_turns = 0
    parent_turns = 0

    def progress_handler(req: ModelRequestInput, _idx: int) -> ModelResponse:
        nonlocal sub_turns, parent_turns
        if "isolated subagent" in (req.messages[0].system_prompt or ""):
            sub_turns += 1
            if sub_turns == 1:
                return _resp(
                    tool_calls=(ToolCallPart(tool_call_id="sp1", tool_name="slow_probe", args={"label": "A"}),)
                )
            return _resp("probe done")
        parent_turns += 1
        if parent_turns == 1:
            return _resp(
                tool_calls=(ToolCallPart(tool_call_id="p1", tool_name="spawn_subagent", args={"prompt": "probe A"}),)
            )
        return _resp("all good")

    provider = ScriptedProvider(progress_handler)
    runner = SubagentRunner(
        provider,
        registry,
        presets=(SubagentPreset(name="explore", allowed_tools=("slow_probe",), read_only=True),),
    )
    registry.register(create_subagent_tool(runner))

    updates: list[ToolExecutionUpdateEvent] = []
    async for ev in agent_loop(AgentSpec(name="parent"), provider, "go", registry=registry):
        if isinstance(ev, ToolExecutionUpdateEvent):
            updates.append(ev)

    assert any(isinstance(u.payload, dict) and u.payload.get("event") == "tool_start" for u in updates)
    assert any(isinstance(u.payload, dict) and u.payload.get("event") == "tool_end" for u in updates)

    # 2. 验证父取消级联传播
    parent_cancel = CancelToken()

    async def slow_model_handler(_req: ModelRequestInput, _idx: int) -> ModelResponse:
        await asyncio.sleep(0.2)
        return _resp("too late")

    cancel_provider = ScriptedProvider(slow_model_handler)
    cancel_runner = SubagentRunner(cancel_provider, registry)

    async def trigger_cancel() -> None:
        await asyncio.sleep(0.03)
        parent_cancel.cancel("user hit ctrl+c")

    canceller = asyncio.create_task(trigger_cancel())
    sub_res = await cancel_runner.run("long task", cancel_token=parent_cancel)
    await canceller

    assert sub_res.stop_reason == "cancelled"
    assert sub_res.is_error is True
    assert "Parent cancelled" in (sub_res.error_message or "")


@pytest.mark.asyncio
async def test_parallel_read_only_subagents_execute_concurrently_without_crosstalk() -> None:
    """父代理同一轮发出 2 个只读 spawn_subagent，借 M02 并行批次调度并发提速且零串扰。"""
    registry = ToolRegistry()

    @tool(read_only=True)
    async def fetch_chunk(tag: str) -> str:
        """Fetch a chunk with simulated I/O latency."""
        await asyncio.sleep(0.12)
        return f"DATA_{tag}"

    registry.register(fetch_chunk)
    parent_calls = 0

    async def handler(req: ModelRequestInput, _idx: int) -> ModelResponse:
        nonlocal parent_calls
        sys_text = req.messages[0].system_prompt or ""
        if "isolated subagent" in sys_text:
            # 第一步按 prompt 内容调用对应 tag，第二步返回结果
            if len(req.messages) == 1:
                user_text = req.messages[0].parts[0].content  # type: ignore[union-attr]
                tag = "ALPHA" if "ALPHA" in user_text else "BETA"
                return _resp(
                    tool_calls=(ToolCallPart(tool_call_id=f"c_{tag}", tool_name="fetch_chunk", args={"tag": tag}),)
                )
            ret = next(p.content for p in req.messages[-1].parts if isinstance(p, ToolReturnPart))
            return _resp(f"Summary({ret})")

        parent_calls += 1
        if parent_calls == 1:
            return _resp(
                tool_calls=(
                    ToolCallPart(tool_call_id="sub_a", tool_name="spawn_subagent", args={"prompt": "Read ALPHA"}),
                    ToolCallPart(tool_call_id="sub_b", tool_name="spawn_subagent", args={"prompt": "Read BETA"}),
                )
            )
        returns = {p.tool_call_id: p.content for p in req.messages[-1].parts if isinstance(p, ToolReturnPart)}
        return _resp(f"Combined: {returns['sub_a']} + {returns['sub_b']}")

    provider = ScriptedProvider(handler)
    runner = SubagentRunner(
        provider,
        registry,
        presets=(SubagentPreset(name="explore", allowed_tools=("fetch_chunk",), read_only=True),),
    )
    registry.register(create_subagent_tool(runner))

    t0 = time.monotonic()
    res = await run_agent(AgentSpec(name="parent"), provider, "parallel research", registry=registry)
    elapsed = time.monotonic() - t0

    assert res.stop_reason == "completed"
    assert "Summary(DATA_ALPHA)" in res.text
    assert "Summary(DATA_BETA)" in res.text
    # 两个各耗时 0.12s 的子代理若串行至少 0.24s；并行应明显小于 0.22s
    assert elapsed < 0.22


@pytest.mark.asyncio
async def test_subagent_invalid_preset_triggers_model_retry_and_max_steps_preserves_summary() -> None:
    """传入未知 preset 会触发 ModelRetry 让父模型自愈；子代理触达 max_steps 时返回带原因的摘要。"""
    registry = ToolRegistry()

    @tool(read_only=True)
    def ping() -> str:
        """Simple ping."""
        return "pong"

    registry.register(ping)
    parent_step = 0

    def handler(req: ModelRequestInput, _idx: int) -> ModelResponse:
        nonlocal parent_step
        if "isolated subagent" in (req.messages[0].system_prompt or ""):
            return _resp("partial progress before hitting cap", tool_calls=(
                ToolCallPart(tool_call_id=f"p_{len(req.messages)}", tool_name="ping", args={}),
            ))

        parent_step += 1
        if parent_step == 1:
            return _resp(
                tool_calls=(
                    ToolCallPart(
                        tool_call_id="bad_preset",
                        tool_name="spawn_subagent",
                        args={"prompt": "check", "preset": "nonexistent"},
                    ),
                )
            )
        if parent_step == 2:
            # 确认收到自愈提示后再用合法 preset 重试
            return _resp(
                tool_calls=(
                    ToolCallPart(
                        tool_call_id="good_preset",
                        tool_name="spawn_subagent",
                        args={"prompt": "check", "preset": "explore"},
                    ),
                )
            )
        ret = next(p.content for p in req.messages[-1].parts if isinstance(p, ToolReturnPart))
        return _resp(f"Parent got: {ret}")

    provider = ScriptedProvider(handler)
    runner = SubagentRunner(
        provider,
        registry,
        presets=(SubagentPreset(name="explore", allowed_tools=("ping",), max_steps=1),),
    )
    registry.register(create_subagent_tool(runner))

    res = await run_agent(AgentSpec(name="parent"), provider, "test retry", registry=registry)
    assert res.stop_reason == "completed"
    assert "max_steps" in res.text
    assert "partial progress before hitting cap" in res.text
