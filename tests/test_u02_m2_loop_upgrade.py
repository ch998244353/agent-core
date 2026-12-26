"""U02-M02 升级全覆盖测试：四模式死循环检测、路径锁与信号量、实时进度流、抢占取消、批间 Steering、预算熔断与 4 项 Bug 回归。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import time
from typing import Any

import pytest

from agent_core import (
    AgentSpec,
    CancelToken,
    HookManager,
    LengthRecoveryConfig,
    ModelRequest,
    ModelRequestInput,
    ModelResponse,
    ModelRetry,
    ModelStreamEvent,
    ResponseCompletedEvent,
    RetryScheduledEvent,
    RunContext,
    SteeringInbox,
    StopDecision,
    StuckConfig,
    StuckDetectedEvent,
    StuckDetector,
    TextDeltaEvent,
    TextPart,
    ToolCallOutcome,
    ToolCallPart,
    ToolExecutionEndEvent,
    ToolExecutionUpdateEvent,
    ToolRegistry,
    ToolResult,
    ToolReturnPart,
    Usage,
    agent_loop,
    assert_tool_pairing_valid,
    run_agent,
    tool,
)


class _ScriptedModel:
    def __init__(self, handler: Callable[[int, ModelRequestInput], list[ModelStreamEvent]]) -> None:
        self._handler = handler
        self.requests: list[ModelRequestInput] = []

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        idx = len(self.requests)
        self.requests.append(request)
        for ev in self._handler(idx, request):
            yield ev


# ---------------------------------------------------------------------------
# 1. StuckDetector 四模式死循环检测 + 首击软轻推 + 用户重置
# ---------------------------------------------------------------------------


async def test_stuck_repeating_call_result_nudges_first_then_aborts() -> None:
    @tool(read_only=True)
    def inspect_file(path: str) -> str:
        return "unchanged content"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        # 顽固模型每轮都重复调用完全相同的工具与参数，且返回 is_error=False
        return [
            ResponseCompletedEvent(
                response=ModelResponse(
                    parts=(ToolCallPart(tool_call_id=f"c{turn}", tool_name="inspect_file", args={"path": "a.py"}),),
                    finish_reason="tool_call",
                )
            )
        ]

    model = _ScriptedModel(script)
    events = [
        ev
        async for ev in agent_loop(
            AgentSpec(max_steps=10, stuck_config=StuckConfig(repeat_threshold=3, enable_nudge=True)),
            model,
            "Fix bug",
            registry=ToolRegistry([inspect_file]),
        )
    ]

    stuck_events = [e for e in events if isinstance(e, StuckDetectedEvent)]
    assert len(stuck_events) == 2
    assert stuck_events[0].pattern == "repeating_call_result"
    assert stuck_events[0].action == "nudge"
    assert stuck_events[0].step == 3
    assert stuck_events[1].pattern == "repeating_call_result"
    assert stuck_events[1].action == "abort"
    assert stuck_events[1].step == 4

    # 验证第 4 轮请求确实收到了 Nudge 诊断提示
    turn4_texts = [
        p.content for m in model.requests[3].messages if isinstance(m, ModelRequest) for p in m.parts if isinstance(p, TextPart)
    ]
    assert any("Loop Guard Warning" in t for t in turn4_texts)
    assert events[-1].stop_reason == "stuck_loop"  # type: ignore[union-attr]


async def test_stuck_nudge_allows_recovery_when_model_changes_strategy() -> None:
    @tool(read_only=True)
    def inspect_file(path: str) -> str:
        return f"content of {path}"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn < 3:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(ToolCallPart(tool_call_id=f"c{turn}", tool_name="inspect_file", args={"path": "a.py"}),),
                        finish_reason="tool_call",
                    )
                )
            ]
        if turn == 3:
            # 收到 Nudge 后换文件读取，不应被旧窗口误杀
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(ToolCallPart(tool_call_id="c3", tool_name="inspect_file", args={"path": "b.py"}),),
                        finish_reason="tool_call",
                    )
                )
            ]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("Recovered!"),), finish_reason="stop"))]

    result = await run_agent(
        AgentSpec(max_steps=10, stuck_config=StuckConfig(repeat_threshold=3, enable_nudge=True)),
        _ScriptedModel(script),
        "Investigate",
        registry=ToolRegistry([inspect_file]),
    )
    assert result.stop_reason == "completed"
    assert result.text == "Recovered!"


async def test_stuck_repeating_error_folds_parallel_batch_and_ignores_masking_ok_tool() -> None:
    # 1) 单批内 3 个并行报错按步折叠只算 1 步，绝不误判为连续 3 步
    detector = StuckDetector(StuckConfig(error_threshold=3, enable_nudge=True))
    calls_one_step = [
        ToolCallPart("c1", "lint", {"f": "a.py"}),
        ToolCallPart("c2", "lint", {"f": "b.py"}),
        ToolCallPart("c3", "lint", {"f": "c.py"}),
    ]
    outs_one_step = [
        ToolCallOutcome("c1", "lint", "error", "SyntaxError: bad token", True),
        ToolCallOutcome("c2", "lint", "error", "SyntaxError: bad token", True),
        ToolCallOutcome("c3", "lint", "error", "SyntaxError: bad token", True),
    ]
    assert detector.record_tool_step(1, calls_one_step, outs_one_step) is None

    # 2) 混合批次（同批有 1 个成功工具 + 1 个持续报同样错误的工具）不被成功工具掩盖
    @tool(read_only=True)
    def ok_tool(seq: int) -> str:
        return f"fine_{seq}"

    @tool(read_only=True)
    def failing_tool(attempt: int) -> ToolResult:
        return ToolResult(content="Permission denied on /etc/secret", is_error=True)

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        # 参数每次变化（绕过 repeating_call_result），且混入 ok_tool（绕过旧 consecutive_errors）
        return [
            ResponseCompletedEvent(
                response=ModelResponse(
                    parts=(
                        ToolCallPart(tool_call_id=f"ok_{turn}", tool_name="ok_tool", args={"seq": turn}),
                        ToolCallPart(tool_call_id=f"err_{turn}", tool_name="failing_tool", args={"attempt": turn}),
                    ),
                    finish_reason="tool_call",
                )
            )
        ]

    events = [
        ev
        async for ev in agent_loop(
            AgentSpec(max_steps=10, stuck_config=StuckConfig(error_threshold=3, enable_nudge=True)),
            _ScriptedModel(script),
            "Keep trying",
            registry=ToolRegistry([ok_tool, failing_tool]),
        )
    ]
    stuck_events = [e for e in events if isinstance(e, StuckDetectedEvent)]
    assert [e.pattern for e in stuck_events] == ["repeating_error", "repeating_error"]
    assert [e.action for e in stuck_events] == ["nudge", "abort"]
    assert events[-1].stop_reason == "stuck_loop"  # type: ignore[union-attr]


async def test_stuck_oscillation_cycle_and_user_reset() -> None:
    counter = [0]

    @tool(read_only=True)
    def step_a() -> str:
        counter[0] += 1
        return f"a_{counter[0]}"  # 返回值每次变化，绕过 repeating_call_result

    @tool(read_only=True)
    def step_b() -> str:
        counter[0] += 1
        return f"b_{counter[0]}"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        tool_name = "step_a" if turn % 2 == 0 else "step_b"
        return [
            ResponseCompletedEvent(
                response=ModelResponse(
                    parts=(ToolCallPart(tool_call_id=f"c{turn}", tool_name=tool_name, args={}),),
                    finish_reason="tool_call",
                )
            )
        ]

    events = [
        ev
        async for ev in agent_loop(
            AgentSpec(max_steps=10, stuck_config=StuckConfig(enable_nudge=True)),
            _ScriptedModel(script),
            "Oscillate",
            registry=ToolRegistry([step_a, step_b]),
        )
    ]
    stuck_events = [e for e in events if isinstance(e, StuckDetectedEvent)]
    assert len(stuck_events) == 2
    assert stuck_events[0].pattern == "oscillation_cycle" and stuck_events[0].action == "nudge"
    assert stuck_events[1].pattern == "oscillation_cycle" and stuck_events[1].action == "abort"
    assert events[-1].stop_reason == "stuck_loop"  # type: ignore[union-attr]

    # 验证用户新输入后 StuckDetector 窗口与 nudge 标志正确重置
    det = StuckDetector(StuckConfig(repeat_threshold=3))
    c = [ToolCallPart("1", "t", {})]
    o = [ToolCallOutcome("1", "t", "ok", "same", False)]
    assert det.record_tool_step(1, c, o) is None
    assert det.record_tool_step(2, c, o) is None
    sig = det.record_tool_step(3, c, o)
    assert sig is not None and sig.action == "nudge"
    det.reset_on_user_input()
    assert det.nudge_sent is False
    assert det.record_tool_step(4, c, o) is None


async def test_monologue_loop_and_max_stop_hook_retries() -> None:
    # 场景 1：Stop 钩子打回且模型原地复读 -> 触发 monologue_loop (nudge -> abort)
    hooks = HookManager()

    def reject_stop(ctx: Any) -> StopDecision:
        return StopDecision(allow_stop=False, continue_prompt="Please finish the task")

    hooks.on_stop(reject_stop)

    def repeat_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("I cannot do that right now."),)))]

    events = [
        ev
        async for ev in agent_loop(
            AgentSpec(
                max_steps=10,
                max_stop_hook_retries=10,
                stuck_config=StuckConfig(monologue_threshold=3, enable_nudge=True),
            ),
            _ScriptedModel(repeat_script),
            "Go",
            hooks=hooks,
        )
    ]
    stuck_events = [e for e in events if isinstance(e, StuckDetectedEvent)]
    assert [e.pattern for e in stuck_events] == ["monologue_loop", "monologue_loop"]
    assert [e.action for e in stuck_events] == ["nudge", "abort"]
    assert events[-1].stop_reason == "stuck_loop"  # type: ignore[union-attr]

    # 场景 2：回复每次不同但 Stop 钩子始终拒停 -> 受 max_stop_hook_retries 兜底自然收官
    def varying_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [
            ResponseCompletedEvent(
                response=ModelResponse(parts=(TextPart(f"Completely unique progress note #{turn} " + "xyz" * turn),))
            )
        ]

    res = await run_agent(
        AgentSpec(max_steps=10, max_stop_hook_retries=2),
        _ScriptedModel(varying_script),
        "Go",
        hooks=hooks,
    )
    assert res.stop_reason == "completed"
    assert res.steps == 3  # 首轮 + 最多 2 次 Stop 钩子打回续跑


# ---------------------------------------------------------------------------
# 2. 并行工具真正实时进度流（先于 ToolExecutionEndEvent 到达）
# ---------------------------------------------------------------------------


async def test_parallel_tools_emit_realtime_progress_before_completion() -> None:
    @tool(read_only=True)
    async def slow_worker(ctx: RunContext[Any], name: str, progress_delay: float) -> str:
        await asyncio.sleep(progress_delay)
        await ctx.report_progress({"worker": name, "pct": 50})
        await asyncio.sleep(0.08)
        return f"done:{name}"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart("c1", "slow_worker", {"name": "A", "progress_delay": 0.01}),
                            ToolCallPart("c2", "slow_worker", {"name": "B", "progress_delay": 0.02}),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("finished"),)))]

    timeline: list[tuple[float, str, str]] = []
    t0 = time.monotonic()
    async for ev in agent_loop(
        AgentSpec(tool_execution_mode="auto"),
        _ScriptedModel(script),
        "run",
        registry=ToolRegistry([slow_worker]),
    ):
        if isinstance(ev, ToolExecutionUpdateEvent):
            timeline.append((time.monotonic() - t0, "update", ev.tool_call_id))
        elif isinstance(ev, ToolExecutionEndEvent):
            timeline.append((time.monotonic() - t0, "end", ev.tool_call_id))

    update_times = [t for t, kind, _ in timeline if kind == "update"]
    end_times = [t for t, kind, _ in timeline if kind == "end"]
    assert len(update_times) == 2
    assert len(end_times) == 2
    # 两个实时进度事件必须在任意 ToolExecutionEndEvent 之前就已实时吐出！
    assert max(update_times) < min(end_times) - 0.03


# ---------------------------------------------------------------------------
# 3. 路径粒度并发资源锁（异文件并行 / 同文件串行）与信号量限流
# ---------------------------------------------------------------------------


async def test_resource_lock_parallel_different_files_serial_same_file_and_semaphore() -> None:
    active_same = 0
    max_active_same = 0
    timeline: list[str] = []

    @tool(read_only=False)
    async def edit_file(path: str, tag: str) -> str:
        nonlocal active_same, max_active_same
        timeline.append(f"start:{path}:{tag}")
        if path == "same.py":
            active_same += 1
            max_active_same = max(max_active_same, active_same)
        await asyncio.sleep(0.06)
        if path == "same.py":
            active_same -= 1
        timeline.append(f"end:{path}:{tag}")
        return f"edited:{path}:{tag}"

    # ① 异文件并发：a.py 与 b.py 总耗时应显著小于 0.12s（串行耗时）
    def diff_files_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart("w1", "edit_file", {"path": "a.py", "tag": "1"}),
                            ToolCallPart("w2", "edit_file", {"path": "b.py", "tag": "2"}),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("ok"),)))]

    t0 = time.monotonic()
    res1 = await run_agent(
        AgentSpec(tool_execution_mode="auto"),
        _ScriptedModel(diff_files_script),
        "edit two files",
        registry=ToolRegistry([edit_file]),
    )
    elapsed_diff = time.monotonic() - t0
    assert res1.stop_reason == "completed"
    assert elapsed_diff < 0.11

    # ② 同文件严格串行：same.py 两个编辑任务绝不可同时进入临界区
    timeline.clear()

    def same_file_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart("s1", "edit_file", {"path": "same.py", "tag": "1"}),
                            ToolCallPart("s2", "edit_file", {"path": "same.py", "tag": "2"}),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("ok"),)))]

    res2 = await run_agent(
        AgentSpec(tool_execution_mode="auto"),
        _ScriptedModel(same_file_script),
        "edit same file twice",
        registry=ToolRegistry([edit_file]),
    )
    assert res2.stop_reason == "completed"
    assert max_active_same == 1

    # ③ 信号量限流：max_tool_concurrency=2 时，5 个并发只读工具峰值并发度 <= 2
    concurrent_now = 0
    peak_concurrent = 0

    @tool(read_only=True)
    async def limited_read(idx: int) -> str:
        nonlocal concurrent_now, peak_concurrent
        concurrent_now += 1
        peak_concurrent = max(peak_concurrent, concurrent_now)
        await asyncio.sleep(0.03)
        concurrent_now -= 1
        return str(idx)

    def sem_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=tuple(ToolCallPart(f"r{i}", "limited_read", {"idx": i}) for i in range(5)),
                        finish_reason="tool_call",
                    )
                )
            ]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("done"),)))]

    res3 = await run_agent(
        AgentSpec(tool_execution_mode="auto", max_tool_concurrency=2),
        _ScriptedModel(sem_script),
        "read 5",
        registry=ToolRegistry([limited_read]),
    )
    assert res3.stop_reason == "completed"
    assert peak_concurrent <= 2


# ---------------------------------------------------------------------------
# 4. 抢占式取消（流 & 慢工具 <200ms 响应）与批间 Steering 抢占
# ---------------------------------------------------------------------------


async def test_preemptive_cancel_interrupts_blocking_stream_and_slow_tool() -> None:
    # ① 阻塞 10s 的模型流在 30ms 取消 -> <250ms 内退出
    class _BlockingStreamProvider:
        async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
            yield TextDeltaEvent(delta="partial hello")
            await asyncio.sleep(10.0)
            yield ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("never"),)))

    token1 = CancelToken()

    async def cancel_later(tok: CancelToken) -> None:
        await asyncio.sleep(0.03)
        tok.cancel("stop now")

    c1 = asyncio.create_task(cancel_later(token1))
    t0 = time.monotonic()
    res_stream = await run_agent(
        AgentSpec(),
        _BlockingStreamProvider(),
        "hi",
        cancel_token=token1,
    )
    dt1 = time.monotonic() - t0
    await c1
    assert res_stream.stop_reason == "cancelled"
    assert dt1 < 0.25
    assert res_stream.final_response is not None
    assert res_stream.final_response.state == "interrupted"
    assert res_stream.text == "partial hello"

    # ② 阻塞 10s 的慢工具在 30ms 取消 -> <250ms 内退出
    @tool(read_only=True)
    async def hang_tool() -> str:
        await asyncio.sleep(10.0)
        return "never"

    def tool_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [
            ResponseCompletedEvent(
                response=ModelResponse(
                    parts=(ToolCallPart("h1", "hang_tool", {}),),
                    finish_reason="tool_call",
                )
            )
        ]

    token2 = CancelToken()
    c2 = asyncio.create_task(cancel_later(token2))
    t1 = time.monotonic()
    res_tool = await run_agent(
        AgentSpec(),
        _ScriptedModel(tool_script),
        "run slow tool",
        registry=ToolRegistry([hang_tool]),
        cancel_token=token2,
    )
    dt2 = time.monotonic() - t1
    await c2
    assert res_tool.stop_reason == "cancelled"
    assert dt2 < 0.25


async def test_inter_batch_steering_skips_remaining_batches_without_orphan_calls() -> None:
    inbox = SteeringInbox()
    executed: list[str] = []

    @tool(read_only=True)
    async def batch1_read() -> str:
        executed.append("batch1_read")
        # 第 1 批工具运行期间用户发来 Steering 插话
        inbox.push_steering("Stop editing and just summarize!")
        return "read ok"

    @tool(read_only=False)
    async def batch2_write() -> str:
        executed.append("batch2_write")
        return "should not run"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            # 批次 0: batch1_read (read_only), 批次 1: batch2_write (无路径写屏障)
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart("c1", "batch1_read", {}),
                            ToolCallPart("c2", "batch2_write", {}),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        # 验证第 2 轮送入模型的历史严格配对，包含 c2 的跳过回执与用户 Steering
        assert_tool_pairing_valid(req.messages)
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("Switched per steering!"),)))]

    model = _ScriptedModel(script)
    res = await run_agent(
        AgentSpec(tool_execution_mode="auto"),
        model,
        "Read then write",
        registry=ToolRegistry([batch1_read, batch2_write]),
        inbox=inbox,
    )
    assert res.stop_reason == "completed"
    assert res.text == "Switched per steering!"
    assert executed == ["batch1_read"]  # 批 2 已被跳过

    # 检查 c2 回执内容明确说明因用户 Steering 跳过
    feedback_req = next(
        m for m in model.requests[1].messages if isinstance(m, ModelRequest) and any(isinstance(p, ToolReturnPart) for p in m.parts)
    )
    c2_ret = next(p for p in feedback_req.parts if isinstance(p, ToolReturnPart) and p.tool_call_id == "c2")
    assert c2_ret.is_error is True
    assert "steering" in c2_ret.text.lower()


# ---------------------------------------------------------------------------
# 5. 预算熔断、单工具超时兜底与 4 项 Bug 精准回归
# ---------------------------------------------------------------------------


async def test_budget_exceeded_cost_and_tokens_and_usage_aggregation() -> None:
    def cost_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [
            ResponseCompletedEvent(
                response=ModelResponse(
                    parts=(ToolCallPart(f"c{turn}", "ping", {}),) if turn == 0 else (TextPart("ok"),),
                    finish_reason="tool_call" if turn == 0 else "stop",
                    usage=Usage(
                        input_tokens=1000,
                        output_tokens=200,
                        cache_read_tokens=500,
                        cache_write_tokens=100,
                        cost_usd=0.06,
                    ),
                )
            )
        ]

    @tool(read_only=True)
    def ping() -> str:
        return "pong"

    # ① max_cost_usd 熔断（第 1 轮已达 0.06 >= 0.05，立刻中止不再跑工具）
    res_cost = await run_agent(
        AgentSpec(max_cost_usd=0.05),
        _ScriptedModel(cost_script),
        "hi",
        registry=ToolRegistry([ping]),
    )
    assert res_cost.stop_reason == "budget_exceeded"
    assert res_cost.usage.cache_write_tokens == 100
    assert res_cost.usage.cost_usd == pytest.approx(0.06)

    # ② max_total_tokens 熔断（1200 > 1000）
    res_tok = await run_agent(
        AgentSpec(max_total_tokens=1000),
        _ScriptedModel(cost_script),
        "hi",
        registry=ToolRegistry([ping]),
    )
    assert res_tok.stop_reason == "budget_exceeded"


async def test_default_tool_timeout_guards_hung_tool() -> None:
    @tool(read_only=True)
    async def unguarded_hang() -> str:
        await asyncio.sleep(5.0)
        return "never"

    def script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(ToolCallPart("t1", "unguarded_hang", {}),),
                        finish_reason="tool_call",
                    )
                )
            ]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("handled timeout"),)))]

    model = _ScriptedModel(script)
    t0 = time.monotonic()
    res = await run_agent(
        AgentSpec(default_tool_timeout=0.06, max_wall_time_seconds=5.0),
        model,
        "run",
        registry=ToolRegistry([unguarded_hang]),
    )
    elapsed = time.monotonic() - t0
    assert res.stop_reason == "completed"
    assert elapsed < 0.5
    feedback_req = model.requests[1].messages[-1]
    assert isinstance(feedback_req, ModelRequest)
    ret = feedback_req.parts[0]
    assert isinstance(ret, ToolReturnPart)
    assert ret.is_error is True
    assert "timed out" in ret.text.lower()


async def test_bug_regressions_parallel_retries_content_filter_and_length_recovery_dedup() -> None:
    # Bug ②：同批并行调用两个同名工具均触发 ModelRetry -> retries_by_tool 必须准确累进为 1 和 2
    @tool(read_only=True)
    async def flaky_fetch(item: str) -> str:
        raise ModelRetry(f"retry {item}")

    def parallel_retry_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(
                        parts=(
                            ToolCallPart("f1", "flaky_fetch", {"item": "x"}),
                            ToolCallPart("f2", "flaky_fetch", {"item": "y"}),
                        ),
                        finish_reason="tool_call",
                    )
                )
            ]
        return [ResponseCompletedEvent(response=ModelResponse(parts=(TextPart("done"),)))]

    ev_retry = [
        ev
        async for ev in agent_loop(
            AgentSpec(max_retries=3),
            _ScriptedModel(parallel_retry_script),
            "fetch",
            registry=ToolRegistry([flaky_fetch]),
        )
    ]
    retry_events = [e for e in ev_retry if isinstance(e, RetryScheduledEvent)]
    assert [e.retry for e in retry_events] == [1, 2]

    # Bug ④：finish_reason="content_filter" 不再静默伪装为 completed
    def cf_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        return [
            ResponseCompletedEvent(
                response=ModelResponse(parts=(TextPart(""),), finish_reason="content_filter")
            )
        ]

    res_cf = await run_agent(AgentSpec(), _ScriptedModel(cf_script), "blocked prompt")
    assert res_cf.stop_reason == "model_error"
    assert res_cf.error_message is not None and "content_filter" in res_cf.error_message

    # Bug ③：length_recovery 收官拼合时，收官轮只发 1 次 ResponseCompletedEvent 且历史不堆叠重复碎片
    def lr_script(turn: int, req: ModelRequestInput) -> list[ModelStreamEvent]:
        if turn == 0:
            return [
                ResponseCompletedEvent(
                    response=ModelResponse(parts=(TextPart("Part A\n"),), finish_reason="length")
                )
            ]
        return [
            ResponseCompletedEvent(
                response=ModelResponse(parts=(TextPart("Part B."),), finish_reason="stop")
            )
        ]

    ev_lr = [
        ev
        async for ev in agent_loop(
            AgentSpec(),
            _ScriptedModel(lr_script),
            "Write long text",
            length_recovery=LengthRecoveryConfig(enabled=True, max_recoveries=2),
        )
    ]
    completed_lr = [e for e in ev_lr if isinstance(e, ResponseCompletedEvent)]
    # 第 1 轮截断 1 次 + 第 2 轮最终拼合 1 次 = 总计 2 次（绝不是旧版的 3 次！）
    assert len(completed_lr) == 2
    assert completed_lr[-1].response.text == "Part A\nPart B."

    end_ev = ev_lr[-1]
    assistant_msgs = [m for m in end_ev.new_messages if isinstance(m, ModelResponse)]  # type: ignore[union-attr]
    # 历史中中间断片已去重，只保留最终完整合并版
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0].text == "Part A\nPart B."
