"""M02-L04 实证测试：原生异步主循环骨架、流式透传、长度截断保护、自愈回流与流关闭。"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from dataclasses import dataclass

import pytest

from agent_core import (
    INVALID_JSON_KEY,
    AgentEndEvent,
    AgentEvent,
    AgentSpec,
    ModelRequest,
    ModelRequestInput,
    ModelResponse,
    ModelRetry,
    ModelSlot,
    ModelSlots,
    ModelStreamEvent,
    ResponseCompletedEvent,
    RetryPart,
    RetryScheduledEvent,
    RunContext,
    StreamStartEvent,
    TextDeltaEvent,
    TextPart,
    ToolCallPart,
    ToolExecutionUpdateEvent,
    ToolRegistry,
    ToolReturnPart,
    Usage,
    agent_loop,
    run_agent,
    tool,
)


class ScriptedProvider:
    """按预设剧本响应的假流式模型底座（记录每次收到的 ModelRequestInput 与流关闭状态）。"""

    def __init__(
        self,
        handler: Callable[[int, ModelRequestInput], list[ModelStreamEvent]],
    ) -> None:
        self._handler = handler
        self.calls: list[ModelRequestInput] = []
        self.closed_streams: int = 0

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        turn_idx = len(self.calls)
        self.calls.append(request)
        events = self._handler(turn_idx, request)
        try:
            for ev in events:
                yield ev
        finally:
            self.closed_streams += 1


@dataclass
class RepoDeps:
    owner: str


@pytest.mark.asyncio
async def test_plain_text_completes_in_one_turn_and_preserves_caller_history() -> None:
    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        resp = ModelResponse(
            parts=(TextPart("你好！"),),
            model="demo",
            usage=Usage(input_tokens=12, output_tokens=5),
        )
        return [
            StreamStartEvent(model="demo"),
            TextDeltaEvent(delta="你好！"),
            ResponseCompletedEvent(response=resp),
        ]

    provider = ScriptedProvider(script)
    caller_history = [ModelRequest.user_text("前情提要")]
    snapshot_before = list(caller_history)

    events: list[AgentEvent] = []
    async for ev in agent_loop(
        AgentSpec(name="tutor", instructions="你是一位耐心导师"),
        provider,
        "今天学什么？",
        history=caller_history,
    ):
        events.append(ev)

    assert caller_history == snapshot_before
    assert [e.kind for e in events] == [
        "agent_start",
        "turn_start",
        "stream_start",
        "text_delta",
        "response_completed",
        "turn_end",
        "agent_end",
    ]
    end_ev = events[-1]
    assert isinstance(end_ev, AgentEndEvent)
    assert end_ev.stop_reason == "completed"
    assert end_ev.steps == 1
    assert end_ev.usage == Usage(input_tokens=12, output_tokens=5)
    assert provider.calls[0].messages[-1].system_prompt == "你是一位耐心导师"


@pytest.mark.asyncio
async def test_multi_turn_tool_loop_with_progress_and_model_slots() -> None:
    @tool(read_only=True)
    async def lookup_repo(ctx: RunContext[RepoDeps], name: str) -> str:
        """查询仓库信息。"""
        await ctx.report_progress(f"searching:{name}")
        return f"{ctx.deps.owner}/{name}"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            resp = ModelResponse(
                parts=(ToolCallPart(tool_call_id="c1", tool_name="lookup_repo", args={"name": "core"}),),
                finish_reason="tool_call",
                usage=Usage(input_tokens=20, output_tokens=10),
            )
            return [ResponseCompletedEvent(response=resp)]
        # 第 2 轮必须能看到上一轮的 ToolReturnPart
        last_req = req.messages[-1]
        assert isinstance(last_req, ModelRequest)
        assert isinstance(last_req.parts[0], ToolReturnPart)
        assert last_req.parts[0].content == "alice/core"
        resp = ModelResponse(
            parts=(TextPart("找到了 alice/core"),),
            finish_reason="stop",
            usage=Usage(input_tokens=30, output_tokens=8),
        )
        return [ResponseCompletedEvent(response=resp)]

    provider = ScriptedProvider(script)
    slots = ModelSlots(
        providers={"mock": provider},
        slots={"default": ModelSlot(provider_name="mock", model="mock-v1")},
    )
    registry = ToolRegistry([lookup_repo])

    collected_updates: list[object] = []
    async for ev in agent_loop(
        AgentSpec(name="dev"),
        slots,
        "查一下 core 仓库",
        registry=registry,
        deps=RepoDeps(owner="alice"),
    ):
        if isinstance(ev, ToolExecutionUpdateEvent):
            collected_updates.append(ev.payload)

    assert collected_updates == ["searching:core"]
    assert provider.calls[0].model == "mock-v1"

    # 再验证 run_agent 便捷收口与 Usage 累加
    provider2 = ScriptedProvider(script)
    result = await run_agent(
        AgentSpec(name="dev"),
        provider2,
        "查一下 core 仓库",
        registry=registry,
        deps=RepoDeps(owner="alice"),
    )
    assert result.stop_reason == "completed"
    assert result.steps == 2
    assert result.text == "找到了 alice/core"
    assert result.usage == Usage(input_tokens=50, output_tokens=18)


@pytest.mark.asyncio
async def test_length_truncated_tool_calls_are_never_executed() -> None:
    executed_count = 0

    @tool
    def dangerous_write(path: str, content: str) -> str:
        nonlocal executed_count
        executed_count += 1
        return f"wrote:{path}:{len(content)}"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            resp = ModelResponse(
                parts=(
                    ToolCallPart(
                        tool_call_id="c_trunc",
                        tool_name="dangerous_write",
                        args={"path": "a.txt", "content": "half..."},
                    ),
                ),
                finish_reason="length",
            )
            return [ResponseCompletedEvent(response=resp)]
        last_req = req.messages[-1]
        assert isinstance(last_req, ModelRequest)
        part = last_req.parts[0]
        assert isinstance(part, ToolReturnPart) and part.is_error is True
        assert "finish_reason='length'" in part.content
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("已放弃残缺写入"),)))]

    provider = ScriptedProvider(script)
    result = await run_agent(
        AgentSpec(name="writer"),
        provider,
        "写文件",
        registry=ToolRegistry([dangerous_write]),
    )
    assert executed_count == 0
    assert result.text == "已放弃残缺写入"


@pytest.mark.asyncio
async def test_invalid_json_and_model_retry_self_heal_and_budget_exhaustion() -> None:
    @tool(max_retries=2)
    def query_month(month: int) -> str:
        if not 1 <= month <= 12:
            raise ModelRetry("month 必须在 1 到 12 之间")
        return f"report-{month:02d}"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart(
                                tool_call_id="c1",
                                tool_name="query_month",
                                args={INVALID_JSON_KEY: "{month:"},
                                args_error="Invalid JSON",
                            ),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        if turn == 1:
            assert isinstance(req.messages[-1], ModelRequest)
            assert isinstance(req.messages[-1].parts[0], RetryPart)
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart(tool_call_id="c2", tool_name="query_month", args={"month": 13}),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        if turn == 2:
            assert isinstance(req.messages[-1], ModelRequest)
            assert isinstance(req.messages[-1].parts[0], RetryPart)
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart(tool_call_id="c3", tool_name="query_month", args={"month": 12}),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("12月报表已获取"),)))]

    provider = ScriptedProvider(script)
    retry_events: list[RetryScheduledEvent] = []
    async for ev in agent_loop(
        AgentSpec(name="analyst"),
        provider,
        "查12月报表",
        registry=ToolRegistry([query_month]),
    ):
        if isinstance(ev, RetryScheduledEvent):
            retry_events.append(ev)

    assert len(retry_events) == 2
    assert [e.retry for e in retry_events] == [1, 2]

    # 验证重试预算耗尽（max_retries=1 时第 2 次错参应降级为 ToolReturnPart(is_error=True)）
    @tool(max_retries=1)
    def strict_month(month: int) -> str:
        raise ModelRetry("always bad")

    def exhaust_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn < 2:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(ToolCallPart(tool_call_id=f"e{turn}", tool_name="strict_month", args={"month": 99}),),
                        finish_reason="tool_call",
                    )
                )
            ]
        last_part = req.messages[-1].parts[0]  # type: ignore[union-attr]
        assert isinstance(last_part, ToolReturnPart)
        assert last_part.is_error is True
        assert "retry budget exhausted" in last_part.content
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("放弃重试"),)))]

    res_exhausted = await run_agent(
        AgentSpec(name="analyst"),
        ScriptedProvider(exhaust_script),
        "test",
        registry=ToolRegistry([strict_month]),
    )
    assert res_exhausted.text == "放弃重试"


@pytest.mark.asyncio
async def test_early_consumer_break_closes_underlying_model_stream() -> None:
    def infinite_deltas(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [
            StreamStartEvent(model="m"),
            TextDeltaEvent(delta="a"),
            TextDeltaEvent(delta="b"),
            ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("ab"),))),
        ]

    provider = ScriptedProvider(infinite_deltas)
    async with aclosing(agent_loop(AgentSpec(), provider, "hi")) as stream:
        async for ev in stream:
            if isinstance(ev, TextDeltaEvent):
                break

    assert provider.closed_streams == 1
