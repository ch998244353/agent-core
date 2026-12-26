"""M06-L02: StreamBus 与 SSE 编解码器单元测试。"""

from __future__ import annotations

import asyncio
from contextlib import aclosing
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import typing

import pytest

from agent_core.events import (
    AgentEndEvent,
    AgentEvent,
    AgentLifecycleEvent,
    AgentStartEvent,
    CompactionEvent,
    LengthRecoveryEvent,
    ModelFallbackEvent,
    ModelRetryEvent,
    ModelStreamEvent,
    ResponseCompletedEvent,
    RetryScheduledEvent,
    RunPausedEvent,
    SteeringAppliedEvent,
    StreamStartEvent,
    StuckDetectedEvent,
    TextDeltaEvent,
    TextEndEvent,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
    ToolCallDeltaEvent,
    ToolCallReadyEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from agent_core.messages import (
    ModelRequest,
    ModelResponse,
    RetryPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
)
from agent_core.permissions import ApprovalRequest
from agent_core.session import AgentCheckpoint
from agent_web import (
    SSE_KEEPALIVE_FRAME,
    StreamBus,
    WebStreamEvent,
    encode_agent_event,
    encode_sse_frame,
    format_sse_frame,
)


def _all_20_agent_events() -> list[AgentEvent]:
    tool_call = ToolCallPart(
        tool_call_id="tc_1",
        tool_name="write_file",
        args={"path": "a.txt", "content": "hi"},
    )
    tool_return = ToolReturnPart(
        tool_call_id="tc_1",
        tool_name="write_file",
        content="ok",
        is_error=False,
    )
    retry_part = RetryPart(content="bad arg", tool_call_id="tc_1", tool_name="write_file")
    usage = Usage(input_tokens=10, output_tokens=20, reasoning_tokens=5, cache_read_tokens=4)
    response = ModelResponse(
        parts=(TextPart(content="hello"), tool_call),
        model="gpt-test",
        finish_reason="tool_call",
        usage=usage,
    )
    req = ModelRequest.user_text("please hurry")
    approval = ApprovalRequest(
        tool_call_id="tc_1",
        tool_name="write_file",
        args={"path": "a.txt"},
        reason="writes workspace file",
        risk_level="medium",
    )
    checkpoint = AgentCheckpoint(
        run_id="run_1",
        phase="awaiting_tools",
        step=1,
        assistant_message=response,
        completed_tool_results=(tool_return,),
        pending_tool_calls=(tool_call,),
        approval_requests=(approval,),
        usage=usage,
    )
    return [
        StreamStartEvent(model="gpt-test"),
        ThinkingDeltaEvent(delta="hmm"),
        ThinkingEndEvent(content="hmm"),
        TextDeltaEvent(delta="hel"),
        TextEndEvent(content="hello"),
        ToolCallDeltaEvent(index=0, tool_call_id="tc_1", tool_name_delta="write", args_delta='{"a":1}'),
        ToolCallReadyEvent(index=0, tool_call=tool_call),
        ModelRetryEvent(
            model="gpt-test",
            provider="openai",
            attempt=1,
            max_retries=3,
            delay_seconds=0.5,
            reason="429 rate limit",
            status_code=429,
        ),
        ModelFallbackEvent(
            slot="default",
            from_provider="openai",
            from_model="gpt-test",
            to_provider="anthropic",
            to_model="claude-sonnet-4-5",
            reason="529 overloaded",
            skipped_by_circuit_breaker=False,
        ),
        ResponseCompletedEvent(response=response),
        AgentStartEvent(run_id="run_1", agent_name="assistant"),
        TurnStartEvent(step=1),
        ToolExecutionStartEvent(step=1, tool_call_id="tc_1", tool_name="write_file", args={"p": Path("x")}),
        ToolExecutionUpdateEvent(step=1, tool_call_id="tc_1", tool_name="write_file", payload={"pct": 50}),
        ToolExecutionEndEvent(
            step=1, tool_call_id="tc_1", tool_name="write_file", content="ok", is_error=False, duration_ms=12.5
        ),
        RetryScheduledEvent(
            step=1, tool_call_id="tc_1", tool_name="write_file", retry=1, max_retries=3, reason="invalid"
        ),
        SteeringAppliedEvent(step=1, source="steering", messages=(req,)),
        TurnEndEvent(step=1, response=response, tool_returns=(tool_return,), retries=(retry_part,)),
        CompactionEvent(
            step=2,
            tiers_applied=("tier1", "tier2"),
            before_messages=20,
            after_messages=10,
            before_chars=5000,
            after_chars=2000,
            transcript_paths=(".agent_state/t.jsonl",),
            reactive=False,
        ),
        LengthRecoveryEvent(
            step=2,
            recovery_kind="text",
            attempt=1,
            max_recoveries=2,
            action="continue",
            next_effort_override="low",
        ),
        StuckDetectedEvent(
            step=3,
            pattern="repeating_call_result",
            action="nudge",
            summary="Repeated read_file 3 times",
        ),
        RunPausedEvent(step=1, checkpoint=checkpoint, approval_requests=(approval,)),
        AgentEndEvent(
            run_id="run_1",
            stop_reason="stop",
            new_messages=(req, response),
            usage=usage,
            steps=2,
            duration_ms=99.0,
            error_message=None,
            checkpoint=checkpoint,
        ),
    ]


def test_encode_all_20_agent_events_strictly_json_safe() -> None:
    union_types = set(typing.get_args(ModelStreamEvent)) | set(typing.get_args(AgentLifecycleEvent))
    samples = _all_20_agent_events()
    assert len(union_types) == 23
    assert {type(ev) for ev in samples} == union_types

    for raw in samples:
        encoded = encode_agent_event(raw, session_id="s1", turn_id="t1", timestamp=1234.5)
        assert encoded.event == raw.kind
        assert encoded.seq == 0
        assert encoded.session_id == "s1"
        assert encoded.turn_id == "t1"
        assert encoded.timestamp == 1234.5
        # 确保严格符合 RFC-8259，不允许 NaN/Infinity
        dumped = json.dumps(encoded.to_dict(), ensure_ascii=False, allow_nan=False)
        parsed = json.loads(dumped)
        assert parsed["event"] == raw.kind

    paused = encode_agent_event(samples[-2], session_id="s1", turn_id="t1")
    assert paused.data["approval_requests"][0]["tool_name"] == "write_file"
    assert paused.data["checkpoint"]["phase"] == "awaiting_tools"

    ended = encode_agent_event(samples[-1], session_id="s1", turn_id="t1")
    assert ended.data["usage"]["total_tokens"] == 30


def test_encode_non_json_payload_and_unknown_event() -> None:
    @dataclass
    class _Weird:
        lock: threading.Lock
        raw: bytes
        nan: float
        path: Path

    ev = ToolExecutionUpdateEvent(
        step=1,
        tool_call_id="tc",
        tool_name="demo",
        payload=_Weird(lock=threading.Lock(), raw=b"\xffok", nan=float("nan"), path=Path("a/b")),
    )
    encoded = encode_agent_event(ev)
    assert encoded.data["payload"]["nan"] is None
    assert "ok" in encoded.data["payload"]["raw"]
    assert encoded.data["payload"]["path"] == str(Path("a/b"))
    json.dumps(encoded.to_dict(), allow_nan=False)

    with pytest.raises(TypeError, match="Unsupported AgentEvent"):
        encode_agent_event(object())  # type: ignore[arg-type]


def test_sse_frame_encoding_and_multiline_safety() -> None:
    multiline = encode_sse_frame("line1\n\nline2\r\nline3\n", event="note\ninjected", event_id="7\r\n")
    assert multiline == (
        "id: 7\n"
        "event: noteinjected\n"
        "data: line1\n"
        "data: \n"
        "data: line2\n"
        "data: line3\n"
        "data: \n\n"
    )

    unstamped = WebStreamEvent(event="ping", data={"text": "a\nb"}, seq=0, timestamp=1.0)
    frame0 = format_sse_frame(unstamped)
    assert not frame0.startswith("id:")
    assert frame0.endswith("\n\n")
    data_line = [ln[6:] for ln in frame0.strip().split("\n") if ln.startswith("data:")][0]
    assert json.loads(data_line)["data"]["text"] == "a\nb"

    stamped = WebStreamEvent(event="text_delta", data={"delta": "你好"}, seq=3, timestamp=1.0)
    frame3 = format_sse_frame(stamped)
    assert "id: 3\n" in frame3
    assert "event: text_delta\n" in frame3
    assert "你好" in frame3


async def test_stream_bus_fanout_and_cleanup() -> None:
    bus = StreamBus()
    got_a: list[int] = []
    got_b: list[int] = []

    async def consumer(target: list[int], stop_after: int | None = None) -> None:
        async with aclosing(bus.subscribe()) as stream:
            async for ev in stream:
                target.append(ev.seq)
                if stop_after is not None and len(target) >= stop_after:
                    break

    task_a = asyncio.create_task(consumer(got_a))
    task_b = asyncio.create_task(consumer(got_b, stop_after=1))
    await asyncio.sleep(0)
    assert bus.subscriber_count == 2

    await bus.emit(WebStreamEvent(event="a"))
    await asyncio.sleep(0)
    await task_b
    assert bus.subscriber_count == 1

    await bus.emit(WebStreamEvent(event="b"))
    await bus.close()
    assert await bus.emit(WebStreamEvent(event="ignored")) is None
    await task_a

    assert got_a == [1, 2]
    assert got_b == [1]
    assert bus.latest_seq == 2
    assert bus.closed is True
    assert bus.subscriber_count == 0


async def test_stream_bus_replay_no_duplicate_no_gap_during_emit() -> None:
    bus = StreamBus()
    await bus.emit(WebStreamEvent(event="e1"))
    await bus.emit(WebStreamEvent(event="e2"))
    await bus.emit(WebStreamEvent(event="e3"))

    received: list[int] = []
    stream = bus.subscribe(after_seq=1)
    first = await anext(stream)
    received.append(first.seq)

    # 在重放尚未结束的暂停点继续 emit 新事件并关闭总线
    await bus.emit(WebStreamEvent(event="e4"))
    await bus.emit(WebStreamEvent(event="e5"))
    await bus.close()

    async for ev in stream:
        received.append(ev.seq)

    assert received == [2, 3, 4, 5]


async def test_stream_bus_bounded_history_and_late_subscriber() -> None:
    bus = StreamBus(max_history=2)
    for i in range(4):
        await bus.emit(WebStreamEvent(event=f"e{i}"))
    assert bus.history_size == 2

    bus.mark_closed()
    bus.mark_closed()  # 幂等关闭

    replayed = [ev.seq async for ev in bus.subscribe(after_seq=0)]
    assert replayed == [3, 4]


async def test_iter_sse_frames_heartbeat_keeps_stream_alive() -> None:
    bus = StreamBus()
    frames: list[str] = []

    async def reader() -> None:
        async for frame in bus.iter_sse_frames(heartbeat_seconds=0.03):
            frames.append(frame)

    task = asyncio.create_task(reader())
    await asyncio.sleep(0.08)
    await bus.emit(WebStreamEvent(event="text_delta", data={"delta": "hi"}))
    await bus.close()
    await task

    assert SSE_KEEPALIVE_FRAME in frames
    assert any("event: text_delta\n" in f and "id: 1\n" in f for f in frames)


async def test_cross_thread_mark_closed_and_emit() -> None:
    bus = StreamBus()
    received: list[str] = []

    async def reader() -> None:
        async for ev in bus.subscribe():
            received.append(ev.event)

    task = asyncio.create_task(reader())
    await asyncio.sleep(0)

    def other_thread() -> None:
        other_loop = asyncio.new_event_loop()
        try:
            other_loop.run_until_complete(bus.emit(WebStreamEvent(event="from_thread")))
            bus.mark_closed()
        finally:
            other_loop.close()

    t = threading.Thread(target=other_thread)
    t.start()
    await asyncio.wait_for(task, timeout=2.0)
    t.join(timeout=2.0)

    assert received == ["from_thread"]


async def test_stream_bus_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="max_history"):
        StreamBus(max_history=-1)

    bus = StreamBus()
    with pytest.raises(ValueError, match="heartbeat_seconds"):
        async for _ in bus.iter_sse_frames(heartbeat_seconds=0):
            pass
