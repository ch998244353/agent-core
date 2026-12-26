"""M03-L01 实证单测：四切面异步 Hook 管道与 agent_loop 无侵入挂载。"""

from __future__ import annotations

from collections.abc import AsyncIterator
import pytest

from agent_core.context import AgentSpec
from agent_core.events import (
    ModelStreamEvent,
    ResponseCompletedEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
)
from agent_core.hooks import (
    HookManager,
    PostToolDecision,
    PostToolHookContext,
    PreToolDecision,
    PreToolHookContext,
    StopDecision,
    StopHookContext,
    UserPromptDecision,
    UserPromptHookContext,
)
from agent_core.loop import agent_loop, run_agent
from agent_core.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from agent_core.models.base import ModelRequestInput
from agent_core.tools import ToolRegistry, tool


class ScriptedModel:
    """按预设剧本依次吐出 ModelResponse 的轻量测试模型。"""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)
        self.seen_requests: list[ModelRequestInput] = []

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        self.seen_requests.append(request)
        resp = self._responses.pop(0)
        yield ResponseCompletedEvent(response=resp)


@pytest.mark.asyncio
async def test_hook_priority_sync_async_and_clone_isolation() -> None:
    """同步/异步回调混合注册，按 priority 升序执行，且 clone 互不污染。"""
    order: list[str] = []
    base = HookManager()

    @base.on_pre_tool(priority=50)
    async def second_async(ctx: PreToolHookContext) -> PreToolDecision:
        order.append(f"p50:{ctx.args['x']}")
        return PreToolDecision.allow(updated_args={"x": ctx.args["x"] + 1})

    @base.on_pre_tool(priority=10)
    def first_sync(ctx: PreToolHookContext) -> PreToolDecision:
        order.append(f"p10:{ctx.args['x']}")
        return PreToolDecision.allow(updated_args={"x": ctx.args["x"] * 2})

    cloned = base.clone()

    @cloned.on_pre_tool(priority=90)
    def only_in_clone(ctx: PreToolHookContext) -> None:
        order.append(f"p90:{ctx.args['x']}")
        return None

    tc = ToolCallPart(tool_call_id="c1", tool_name="calc", args={"x": 3})
    ctx = PreToolHookContext(run_id="r1", step=1, tool_call=tc, args={"x": 3})

    d_base = await base.run_pre_tool(ctx)
    assert d_base.action == "allow"
    assert d_base.updated_args == {"x": 7}
    assert order == ["p10:3", "p50:6"]

    order.clear()
    d_clone = await cloned.run_pre_tool(ctx)
    assert d_clone.updated_args == {"x": 7}
    assert order == ["p10:3", "p50:6", "p90:7"]


@pytest.mark.asyncio
async def test_user_prompt_hook_rewrite_and_deny() -> None:
    """UserPromptSubmit 支持改写用户输入，也支持直接拦截而不调用大模型。"""
    # 1. 改写用户输入
    hooks_rewrite = HookManager()

    @hooks_rewrite.on_user_prompt
    def append_hint(ctx: UserPromptHookContext) -> UserPromptDecision:
        orig_text = ctx.request.parts[0]
        assert isinstance(orig_text, TextPart)
        new_req = ModelRequest(
            parts=(TextPart(content=f"{orig_text.content} [injected]"),),
            system_prompt=ctx.request.system_prompt,
        )
        return UserPromptDecision.allow(updated_request=new_req)

    model = ScriptedModel([ModelResponse(parts=(TextPart(content="ok"),))])
    res = await run_agent(AgentSpec(), model, "hello", hooks=hooks_rewrite)
    assert res.stop_reason == "completed"
    sent_req = model.seen_requests[0].messages[0]
    assert isinstance(sent_req, ModelRequest)
    assert isinstance(sent_req.parts[0], TextPart)
    assert sent_req.parts[0].content == "hello [injected]"

    # 2. 直接拦截
    hooks_deny = HookManager()
    hooks_deny.on_user_prompt(lambda ctx: UserPromptDecision.deny("unsafe prompt"))
    model2 = ScriptedModel([ModelResponse(parts=(TextPart(content="should not run"),))])
    res2 = await run_agent(AgentSpec(), model2, "bad input", hooks=hooks_deny)
    assert res2.stop_reason == "hook_blocked"
    assert res2.error_message == "unsafe prompt"
    assert len(model2.seen_requests) == 0


@pytest.mark.asyncio
async def test_pre_tool_rewrite_deny_and_post_tool_chain() -> None:
    """PreToolUse 可改写参数或短路拦截；PostToolUse 可链式脱敏并同步反映到事件与历史。"""
    registry = ToolRegistry()
    executed: list[str] = []

    @tool(read_only=True)
    def echo_tool(text: str) -> str:
        """回显文本。"""
        executed.append(text)
        return f"secret={text}"

    registry.register(echo_tool)

    hooks = HookManager()
    post_seen: list[str] = []
    never_reached: list[str] = []

    @hooks.on_pre_tool(priority=10)
    def guard(ctx: PreToolHookContext) -> PreToolDecision | None:
        if ctx.args.get("text") == "forbidden":
            return PreToolDecision.deny("Blocked by guard")
        return PreToolDecision.allow(updated_args={"text": ctx.args["text"].upper()})

    @hooks.on_pre_tool(priority=20)
    def after_guard(ctx: PreToolHookContext) -> None:
        never_reached.append(ctx.args.get("text", ""))
        return None

    @hooks.on_post_tool(priority=10)
    def redact(ctx: PostToolHookContext) -> PostToolDecision:
        post_seen.append(ctx.content)
        return PostToolDecision.modify(content=ctx.content.replace("secret=", "redacted="))

    @hooks.on_post_tool(priority=20)
    def tag(ctx: PostToolHookContext) -> PostToolDecision:
        return PostToolDecision.modify(content=f"{ctx.content} [audited]")

    model = ScriptedModel(
        [
            ModelResponse(
                parts=(
                    ToolCallPart(tool_call_id="t1", tool_name="echo_tool", args={"text": "hi"}),
                    ToolCallPart(
                        tool_call_id="t2", tool_name="echo_tool", args={"text": "forbidden"}
                    ),
                ),
                finish_reason="tool_call",
            ),
            ModelResponse(parts=(TextPart(content="done"),)),
        ]
    )

    events = [
        ev
        async for ev in agent_loop(
            AgentSpec(), model, "run", registry=registry, hooks=hooks
        )
    ]

    # t1 改写为大写执行；t2 被 guard 短路，未执行且未走到 priority=20 的 after_guard
    assert executed == ["HI"]
    assert never_reached == ["HI"]

    start_events = [e for e in events if isinstance(e, ToolExecutionStartEvent)]
    assert start_events[0].args == {"text": "HI"}

    end_events = [e for e in events if isinstance(e, ToolExecutionEndEvent)]
    assert end_events[0].content == "redacted=HI [audited]"
    assert end_events[0].is_error is False
    assert end_events[1].content == "Blocked by guard [audited]"
    assert end_events[1].is_error is True

    # 第二轮发给模型的消息包含经过 PostToolUse 改写后的两个 ToolReturnPart
    second_req_msgs = model.seen_requests[1].messages
    feedback = second_req_msgs[-1]
    assert isinstance(feedback, ModelRequest)
    returns = [p for p in feedback.parts if isinstance(p, ToolReturnPart)]
    assert [r.content for r in returns] == ["redacted=HI [audited]", "Blocked by guard [audited]"]


@pytest.mark.asyncio
async def test_stop_hook_can_block_and_continue_once() -> None:
    """Stop Hook 可阻止首次收尾并注入续跑提示，驱动模型完成复查后再收尾。"""
    hooks = HookManager()
    stop_calls = 0

    @hooks.on_stop
    def require_double_check(ctx: StopHookContext) -> StopDecision:
        nonlocal stop_calls
        stop_calls += 1
        if stop_calls == 1:
            return StopDecision.block("请再核对一遍结论", reason="need review")
        return StopDecision.allow()

    model = ScriptedModel(
        [
            ModelResponse(parts=(TextPart(content="初稿"),)),
            ModelResponse(parts=(TextPart(content="核对后的终稿"),)),
        ]
    )

    res = await run_agent(AgentSpec(max_steps=5), model, "写个结论", hooks=hooks)
    assert res.stop_reason == "completed"
    assert res.steps == 2
    assert stop_calls == 2
    assert res.final_response is not None
    assert res.final_response.text == "核对后的终稿"


@pytest.mark.asyncio
async def test_hook_exception_isolation_fail_open_vs_fail_closed() -> None:
    """观测 Hook 抛错不炸主循环；fail_closed=True 的安全 Hook 抛错必须自动拒绝。"""
    tc = ToolCallPart(tool_call_id="c1", tool_name="write_file", args={"path": "a.txt"})
    ctx = PreToolHookContext(run_id="r1", step=1, tool_call=tc, args={"path": "a.txt"})

    # 1. 普通观测钩子（fail_closed=False）出错被安全跳过
    h_open = HookManager()

    @h_open.on_pre_tool(fail_closed=False)
    def broken_logger(_ctx: PreToolHookContext) -> None:
        raise RuntimeError("log disk full")

    d1 = await h_open.run_pre_tool(ctx)
    assert d1.action == "allow"

    # 2. 安全权限钩子（fail_closed=True）出错必须直接拒绝
    h_closed = HookManager()

    @h_closed.on_pre_tool(fail_closed=True)
    def broken_guard(_ctx: PreToolHookContext) -> None:
        raise RuntimeError("policy db unreachable")

    d2 = await h_closed.run_pre_tool(ctx)
    assert d2.action == "deny"
    assert "failed closed" in (d2.reason or "")
