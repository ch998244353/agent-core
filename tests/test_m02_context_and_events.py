"""M02-L01 实证测试：不可变配置、泛型上下文隔离、取消/插话原语、异常体系与生命周期事件。"""

from __future__ import annotations

import asyncio
from dataclasses import FrozenInstanceError, dataclass
import pytest

from agent_core.context import (
    AgentRunResult,
    AgentSpec,
    CancelToken,
    ConsecutiveErrorLimitExceeded,
    ModelRetry,
    RunCancelledError,
    RunContext,
    SteeringInbox,
    StepLimitExceeded,
    ToolFailed,
    WallTimeExceeded,
)
from agent_core.events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    RetryScheduledEvent,
    SteeringAppliedEvent,
    TextDeltaEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from agent_core.messages import (
    ImagePart,
    ModelRequest,
    ModelResponse,
    RetryPart,
    TextPart,
    ToolReturnPart,
    Usage,
)


@dataclass
class FakeDeps:
    workspace: str
    counter: int = 0


def test_agent_spec_is_immutable_and_validates_limits() -> None:
    spec = AgentSpec(
        name="coder",
        instructions="Be helpful",
        allowed_tools=["read_file", "write_file"],  # type: ignore[arg-type]
        max_steps=10,
        max_wall_time_seconds=30.0,
        max_consecutive_errors=2,
        max_retries=3,
    )
    assert spec.allowed_tools == ("read_file", "write_file")
    with pytest.raises(FrozenInstanceError):
        spec.max_steps = 99  # type: ignore[misc]

    with pytest.raises(ValueError, match="max_steps"):
        AgentSpec(max_steps=-1)
    with pytest.raises(ValueError, match="max_wall_time_seconds"):
        AgentSpec(max_wall_time_seconds=0)
    with pytest.raises(ValueError, match="max_consecutive_errors"):
        AgentSpec(max_consecutive_errors=-1)
    with pytest.raises(ValueError, match="max_retries"):
        AgentSpec(max_retries=-1)


@pytest.mark.asyncio
async def test_run_context_isolation_deadline_and_progress() -> None:
    now = 100.0
    deps = FakeDeps(workspace="/repo")
    token = CancelToken()
    progress_events: list[object] = []

    async def on_progress(payload: object) -> None:
        progress_events.append(payload)

    root_ctx = RunContext(
        deps=deps,
        deadline=112.5,
        cancel_token=token,
        clock=lambda: now,
    )
    assert root_ctx.remaining_time() == 12.5
    now = 120.0
    assert root_ctx.remaining_time() == 0.0

    step_ctx = root_ctx.with_step(
        step=2,
        messages=[ModelRequest.user_text("hi")],
        retries_by_tool={"search": 1},
    )
    tool_ctx_a = step_ctx.with_tool_call(
        tool_call_id="call_a",
        tool_name="read_file",
        retry=0,
        max_retries=2,
        progress_callback=on_progress,
    )
    tool_ctx_b = step_ctx.with_tool_call(
        tool_call_id="call_b",
        tool_name="glob",
        retry=1,
        max_retries=3,
    )

    assert tool_ctx_a.deps is deps
    assert tool_ctx_b.deps is deps
    assert tool_ctx_a.tool_call_id == "call_a"
    assert tool_ctx_b.tool_call_id == "call_b"
    assert step_ctx.tool_call_id is None
    assert tool_ctx_a.retries_by_tool == {"search": 1}

    await tool_ctx_a.report_progress({"pct": 50})
    await tool_ctx_b.report_progress({"pct": 100})
    assert progress_events == [{"pct": 50}]


@pytest.mark.asyncio
async def test_cancel_token_is_idempotent_and_awaitable() -> None:
    token = CancelToken()
    assert not token.is_cancelled
    assert token.reason is None
    token.raise_if_cancelled()

    async def trigger_soon() -> None:
        await asyncio.sleep(0.01)
        token.cancel("user clicked stop")
        token.cancel("second ignore")

    task = asyncio.create_task(trigger_soon())
    reason = await token.wait()
    await task

    assert reason == "user clicked stop"
    assert token.is_cancelled
    assert token.reason == "user clicked stop"
    with pytest.raises(RunCancelledError, match="user clicked stop"):
        token.raise_if_cancelled()


def test_steering_inbox_all_and_one_at_a_time_modes() -> None:
    inbox_all = SteeringInbox(mode="all")
    assert inbox_all.drain_steering() == ()
    assert inbox_all.drain_followup() == ()

    inbox_all.push_steering("改查日志")
    inbox_all.push_steering([TextPart("顺便看下图片"), ImagePart(url="https://example.com/a.png")])
    inbox_all.push_followup("顺便总结")

    assert inbox_all.has_steering
    assert inbox_all.has_followup

    drained_s = inbox_all.drain_steering()
    assert len(drained_s) == 2
    assert drained_s[0].source == "steering"
    assert drained_s[1].parts[1] == ImagePart(url="https://example.com/a.png")
    assert not inbox_all.has_steering
    assert inbox_all.has_followup

    drained_f = inbox_all.drain_followup()
    assert len(drained_f) == 1
    assert drained_f[0].source == "followup"
    assert not inbox_all.has_followup

    inbox_one = SteeringInbox(mode="one_at_a_time")
    inbox_one.push_steering("第一条")
    inbox_one.push_steering("第二条")
    first = inbox_one.drain_steering()
    second = inbox_one.drain_steering()
    assert len(first) == 1 and first[0].parts == (TextPart("第一条"),)
    assert len(second) == 1 and second[0].parts == (TextPart("第二条"),)

    with pytest.raises(ValueError, match="at least one"):
        inbox_one.push_steering([])


def test_exceptions_events_and_run_result_contracts() -> None:
    assert ModelRetry("fix date") == ModelRetry("fix date")
    assert ModelRetry("fix date") != ToolFailed("fix date")

    step_err = StepLimitExceeded(max_steps=5, observed_steps=5)
    time_err = WallTimeExceeded(max_wall_time_seconds=10.0, elapsed_seconds=10.2)
    err_limit = ConsecutiveErrorLimitExceeded(max_consecutive_errors=3, observed_errors=3)
    assert step_err.limit_kind == "max_steps"
    assert time_err.limit_kind == "wall_time"
    assert err_limit.limit_kind == "consecutive_errors"

    resp = ModelResponse(parts=(TextPart("done"),), usage=Usage(input_tokens=10, output_tokens=5))
    events: list[AgentEvent] = [
        AgentStartEvent(run_id="r1", agent_name="coder"),
        TurnStartEvent(step=1),
        TextDeltaEvent(delta="do"),
        ToolExecutionStartEvent(step=1, tool_call_id="c1", tool_name="read", args={"path": "a.py"}),
        ToolExecutionUpdateEvent(step=1, tool_call_id="c1", tool_name="read", payload="50%"),
        ToolExecutionEndEvent(step=1, tool_call_id="c1", tool_name="read", content="ok", is_error=False, duration_ms=12.0),
        RetryScheduledEvent(step=1, tool_call_id="c2", tool_name="calc", retry=1, max_retries=2, reason="bad x"),
        SteeringAppliedEvent(step=1, source="steering", messages=(ModelRequest.user_text("stop"),)),
        TurnEndEvent(
            step=1,
            response=resp,
            tool_returns=(ToolReturnPart(tool_call_id="c1", tool_name="read", content="ok"),),
            retries=(RetryPart(content="bad x", tool_call_id="c2", tool_name="calc"),),
        ),
        AgentEndEvent(
            run_id="r1",
            stop_reason="completed",
            new_messages=(resp,),
            usage=resp.usage,
            steps=1,
            duration_ms=25.0,
        ),
    ]
    assert [e.kind for e in events] == [
        "agent_start",
        "turn_start",
        "text_delta",
        "tool_execution_start",
        "tool_execution_update",
        "tool_execution_end",
        "retry_scheduled",
        "steering_applied",
        "turn_end",
        "agent_end",
    ]

    result = AgentRunResult(
        stop_reason="completed",
        new_messages=(resp,),
        final_response=resp,
        usage=resp.usage,
        steps=1,
        duration_ms=25.0,
    )
    assert result.text == "done"
    assert AgentRunResult(stop_reason="cancelled", new_messages=()).text == ""
