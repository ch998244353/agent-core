"""M02-L05 实证测试：读写分批并发/屏障串行调度、四重熔断、Steering/FollowUp 双层循环与实时取消。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import time

import pytest

from agent_core import (
    AgentSpec,
    CancelToken,
    ModelRequest,
    ModelRequestInput,
    ModelResponse,
    ModelStreamEvent,
    ResponseCompletedEvent,
    RunContext,
    SteeringAppliedEvent,
    SteeringInbox,
    StreamStartEvent,
    TextDeltaEvent,
    TextPart,
    ToolCallPart,
    ToolFailed,
    ToolRegistry,
    ToolReturnPart,
    agent_loop,
    partition_tool_batches,
    run_agent,
    tool,
)


class ScriptedProvider:
    def __init__(
        self,
        handler: Callable[[int, ModelRequestInput], list[ModelStreamEvent]],
    ) -> None:
        self._handler = handler
        self.calls: list[ModelRequestInput] = []
        self.closed_streams: int = 0

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        idx = len(self.calls)
        self.calls.append(request)
        try:
            for ev in self._handler(idx, request):
                yield ev
        finally:
            self.closed_streams += 1


def test_partition_tool_batches_auto_sequential_and_parallel_modes() -> None:
    @tool(read_only=True)
    def read_a() -> str:
        return "a"

    @tool(read_only=False)
    def write_b() -> str:
        return "b"

    @tool(read_only=True, sequential=True)
    def barrier_read() -> str:
        return "barrier"

    registry = ToolRegistry([read_a, write_b, barrier_read])
    calls = [
        ToolCallPart(tool_call_id="1", tool_name="read_a"),
        ToolCallPart(tool_call_id="2", tool_name="read_a"),
        ToolCallPart(tool_call_id="3", tool_name="write_b"),
        ToolCallPart(tool_call_id="4", tool_name="read_a"),
        ToolCallPart(tool_call_id="5", tool_name="barrier_read"),
        ToolCallPart(tool_call_id="6", tool_name="read_a"),
    ]

    auto_batches = partition_tool_batches(calls, registry, mode="auto")
    assert [(is_par, [c.tool_call_id for c in batch]) for is_par, batch in auto_batches] == [
        (True, ["1", "2"]),
        (False, ["3"]),
        (False, ["4"]),
        (False, ["5"]),
        (False, ["6"]),
    ]

    seq_batches = partition_tool_batches(calls, registry, mode="sequential")
    assert all(not is_par and len(b) == 1 for is_par, b in seq_batches)

    par_batches = partition_tool_batches(calls, registry, mode="parallel")
    assert [(is_par, [c.tool_call_id for c in batch]) for is_par, batch in par_batches] == [
        (True, ["1", "2", "3", "4"]),
        (False, ["5"]),
        (False, ["6"]),
    ]


@pytest.mark.asyncio
async def test_read_only_parallel_speedup_and_original_order_preservation() -> None:
    @tool(read_only=True)
    async def timed_read(label: str, delay: float) -> str:
        await asyncio.sleep(delay)
        return f"res:{label}"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            # 故意让第一个最慢、第二个最快，验证并发加速且结果仍按 A -> B -> C 原序回填
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart(tool_call_id="c1", tool_name="timed_read", args={"label": "A", "delay": 0.16}),
                            ToolCallPart(tool_call_id="c2", tool_name="timed_read", args={"label": "B", "delay": 0.04}),
                            ToolCallPart(tool_call_id="c3", tool_name="timed_read", args={"label": "C", "delay": 0.10}),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        last_req = req.messages[-1]
        assert isinstance(last_req, ModelRequest)
        ids_and_contents = [
            (p.tool_call_id, p.content)
            for p in last_req.parts
            if isinstance(p, ToolReturnPart)
        ]
        assert ids_and_contents == [("c1", "res:A"), ("c2", "res:B"), ("c3", "res:C")]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("all read"),)))]

    t0 = time.monotonic()
    result = await run_agent(
        AgentSpec(tool_execution_mode="auto"),
        ScriptedProvider(script),
        "并发读三个源",
        registry=ToolRegistry([timed_read]),
    )
    elapsed = time.monotonic() - t0
    assert result.stop_reason == "completed"
    # 串行总耗时为 0.30s；并发应明显小于 0.28s
    assert elapsed < 0.28


@pytest.mark.asyncio
async def test_mixed_read_write_barrier_enforces_strict_phase_ordering() -> None:
    timeline: list[str] = []

    @tool(read_only=True)
    async def read_item(name: str) -> str:
        timeline.append(f"start:{name}")
        await asyncio.sleep(0.03)
        timeline.append(f"end:{name}")
        return name

    @tool(read_only=False)
    async def write_item(name: str) -> str:
        timeline.append(f"start:{name}")
        await asyncio.sleep(0.02)
        timeline.append(f"end:{name}")
        return name

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart(tool_call_id="1", tool_name="read_item", args={"name": "R1"}),
                            ToolCallPart(tool_call_id="2", tool_name="read_item", args={"name": "R2"}),
                            ToolCallPart(tool_call_id="3", tool_name="write_item", args={"name": "W1"}),
                            ToolCallPart(tool_call_id="4", tool_name="read_item", args={"name": "R3"}),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("ordered"),)))]

    result = await run_agent(
        AgentSpec(tool_execution_mode="auto"),
        ScriptedProvider(script),
        "混合读写",
        registry=ToolRegistry([read_item, write_item]),
    )
    assert result.stop_reason == "completed"
    # W1 开始必须在 R1 与 R2 都结束之后；R3 开始必须在 W1 结束之后
    idx_w1_start = timeline.index("start:W1")
    idx_w1_end = timeline.index("end:W1")
    idx_r3_start = timeline.index("start:R3")
    assert timeline.index("end:R1") < idx_w1_start
    assert timeline.index("end:R2") < idx_w1_start
    assert idx_w1_end < idx_r3_start


@pytest.mark.asyncio
async def test_circuit_breakers_max_steps_wall_time_and_consecutive_errors() -> None:
    @tool
    def always_fail() -> str:
        raise ToolFailed("boom")

    def loop_tool_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [
            ResponseCompletedEvent(
                response=ModelResponse(
                    parts=(ToolCallPart(tool_call_id=f"c{turn}", tool_name="always_fail", args={}),),
                    finish_reason="tool_call",
                )
            )
        ]

    # 1) 连续错误熔断
    res_err = await run_agent(
        AgentSpec(max_steps=10, max_consecutive_errors=2),
        ScriptedProvider(loop_tool_script),
        "run",
        registry=ToolRegistry([always_fail]),
    )
    assert res_err.stop_reason == "consecutive_errors"
    assert res_err.steps == 2

    # 2) 步数熔断（关闭连续错误熔断）
    res_steps = await run_agent(
        AgentSpec(max_steps=3, max_consecutive_errors=0),
        ScriptedProvider(loop_tool_script),
        "run",
        registry=ToolRegistry([always_fail]),
    )
    assert res_steps.stop_reason == "max_steps"
    assert res_steps.steps == 3

    # 3) 墙钟超时熔断（用可控假时钟精确推进）
    now = 100.0

    def fake_clock() -> float:
        return now

    @tool
    def slow_tick() -> str:
        nonlocal now
        now += 6.0
        return "ok"

    def tick_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [
            ResponseCompletedEvent(
                response=ModelResponse(
                    parts=(ToolCallPart(tool_call_id=f"t{turn}", tool_name="slow_tick", args={}),),
                    finish_reason="tool_call",
                )
            )
        ]

    res_time = await run_agent(
        AgentSpec(max_steps=10, max_wall_time_seconds=10.0),
        ScriptedProvider(tick_script),
        "run",
        registry=ToolRegistry([slow_tick]),
        clock=fake_clock,
    )
    assert res_time.stop_reason == "wall_time"
    assert res_time.steps == 2


@pytest.mark.asyncio
async def test_steering_mid_run_and_followup_after_inner_completion() -> None:
    inbox = SteeringInbox(mode="all")

    @tool
    async def step1_tool(ctx: RunContext[None]) -> str:
        # 模拟工具执行期间用户发来一条中途插话，同时排队一条收尾追问
        inbox.push_steering("改查错误日志，不用改代码了")
        inbox.push_followup("最后帮我总结成三点")
        return "step1_done"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(ToolCallPart(tool_call_id="c1", tool_name="step1_tool", args={}),),
                        finish_reason="tool_call",
                    )
                )
            ]
        if turn == 1:
            # 第 2 轮必须立刻看到 Steering 插话消息
            assert isinstance(req.messages[-1], ModelRequest)
            assert req.messages[-1].parts == (TextPart("改查错误日志，不用改代码了"),)
            return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("已转向分析日志"),)))]
        if turn == 2:
            # 内层结束后，外层应自动接住 FollowUp 追问拉起第 3 轮
            assert isinstance(req.messages[-1], ModelRequest)
            assert req.messages[-1].parts == (TextPart("最后帮我总结成三点"),)
            return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("三点总结完毕"),)))]
        raise AssertionError("Unexpected extra turn")

    applied: list[SteeringAppliedEvent] = []
    async for ev in agent_loop(
        AgentSpec(name="steerable"),
        ScriptedProvider(script),
        "开始重构",
        registry=ToolRegistry([step1_tool]),
        inbox=inbox,
    ):
        if isinstance(ev, SteeringAppliedEvent):
            applied.append(ev)

    assert [(e.source, e.step) for e in applied] == [("steering", 2), ("followup", 3)]


@pytest.mark.asyncio
async def test_cancel_token_mid_stream_and_mid_tool_batch() -> None:
    # 场景 A：流式吐字途中取消，立即关闭底层流并受控返回 cancelled
    token_a = CancelToken()

    def stream_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [
            StreamStartEvent(model="m"),
            TextDeltaEvent(delta="part1"),
            TextDeltaEvent(delta="part2"),
            ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("part1part2"),))),
        ]

    provider_a = ScriptedProvider(stream_script)
    events_a = []
    async for ev in agent_loop(AgentSpec(), provider_a, "hi", cancel_token=token_a):
        events_a.append(ev)
        if isinstance(ev, TextDeltaEvent) and ev.delta == "part1":
            token_a.cancel("user pressed Esc")

    assert provider_a.closed_streams == 1
    assert events_a[-1].kind == "agent_end"
    assert events_a[-1].stop_reason == "cancelled"  # type: ignore[union-attr]

    # 场景 B：批次 1 执行期间取消，批次 2 跳过不跑，但历史中所有 ToolCallPart 仍有配对回执
    token_b = CancelToken()
    batch2_ran = False

    @tool(read_only=False)
    def first_write() -> str:
        token_b.cancel("stop after first write")
        return "w1_ok"

    @tool(read_only=False)
    def second_write() -> str:
        nonlocal batch2_ran
        batch2_ran = True
        return "w2_ok"

    def batch_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [
            ResponseCompletedEvent(
                response=ModelResponse(
                    parts=(
                        ToolCallPart(tool_call_id="w1", tool_name="first_write", args={}),
                        ToolCallPart(tool_call_id="w2", tool_name="second_write", args={}),
                    ),
                    finish_reason="tool_call",
                )
            )
        ]

    res_b = await run_agent(
        AgentSpec(),
        ScriptedProvider(batch_script),
        "写两步",
        registry=ToolRegistry([first_write, second_write]),
        cancel_token=token_b,
    )
    assert res_b.stop_reason == "cancelled"
    assert batch2_ran is False
    # 确认最后一条反馈消息里对 w1 和 w2 均有配对回执（杜绝孤儿 tool_call）
    last_msg = res_b.new_messages[-1]
    assert isinstance(last_msg, ModelRequest)
    assert [p.tool_call_id for p in last_msg.parts if isinstance(p, ToolReturnPart)] == ["w1", "w2"]
    assert last_msg.parts[1].is_error is True  # type: ignore[union-attr]
