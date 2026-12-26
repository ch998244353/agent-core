"""M01-L02 单元测试：验证流式事件、并发工具按 index 拼装、坏 JSON 兜底与断流防呆。"""

import pytest

from agent_core import (
    INVALID_JSON_KEY,
    ResponseCompletedEvent,
    StreamAccumulator,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolCallDeltaEvent,
    Usage,
    parse_tool_arguments,
)


def test_accumulate_thinking_text_and_interleaved_tool_calls() -> None:
    acc = StreamAccumulator(model="deepseek-reasoner")
    assert acc.has_emitted_content is False

    events = [
        acc.feed_thinking("先思考"),
        acc.feed_thinking("怎么查。"),
        acc.feed_text("好的，"),
        acc.feed_text("马上查。"),
        # 两个并发工具按 index=0 和 index=1 交错到达
        acc.feed_tool_call(0, tool_call_id="call_a", tool_name_delta="get_wea"),
        acc.feed_tool_call(1, tool_call_id="call_b", tool_name_delta="get_cal"),
        acc.feed_tool_call(0, tool_name_delta="ther", args_delta='{"city":'),
        acc.feed_tool_call(1, tool_name_delta="endar", args_delta='{"day":'),
        acc.feed_tool_call(0, args_delta='"北京"}'),
        acc.feed_tool_call(1, args_delta='"今天"}'),
    ]
    acc.set_usage(Usage(input_tokens=30, output_tokens=20, reasoning_tokens=8))
    acc.set_finish_reason("tool_call")
    completed = acc.finish()

    assert acc.has_emitted_content is True
    assert isinstance(events[0], ThinkingDeltaEvent)
    assert isinstance(events[2], TextDeltaEvent)
    assert isinstance(events[4], ToolCallDeltaEvent)
    assert isinstance(completed, ResponseCompletedEvent)

    resp = completed.response
    assert resp.state == "complete"
    assert resp.finish_reason == "tool_call"
    assert resp.model == "deepseek-reasoner"
    assert resp.thinking == "先思考怎么查。"
    assert resp.text == "好的，马上查。"
    assert resp.usage.total_tokens == 50

    assert len(resp.tool_calls) == 2
    c0, c1 = resp.tool_calls
    assert c0.tool_call_id == "call_a"
    assert c0.tool_name == "get_weather"
    assert c0.args == {"city": "北京"}
    assert c0.is_valid is True

    assert c1.tool_call_id == "call_b"
    assert c1.tool_name == "get_calendar"
    assert c1.args == {"day": "今天"}
    assert c1.is_valid is True


def test_parse_tool_arguments_empty_malformed_and_non_dict() -> None:
    assert parse_tool_arguments("") == ({}, None)
    assert parse_tool_arguments("   ") == ({}, None)

    bad_args, bad_err = parse_tool_arguments('{"city": "北京"')
    assert bad_args == {INVALID_JSON_KEY: '{"city": "北京"'}
    assert bad_err is not None and "Invalid JSON" in bad_err

    arr_args, arr_err = parse_tool_arguments('["a", "b"]')
    assert arr_args == {INVALID_JSON_KEY: '["a", "b"]'}
    assert arr_err is not None and "JSON object" in arr_err


def test_malformed_json_in_complete_stream_is_safely_wrapped() -> None:
    acc = StreamAccumulator(model="gpt-4o")
    acc.feed_tool_call(0, tool_call_id="c1", tool_name_delta="read_file", args_delta='{"path": "a.py')
    acc.set_finish_reason("tool_call")
    resp = acc.finish().response

    assert resp.state == "complete"
    assert len(resp.tool_calls) == 1
    call = resp.tool_calls[0]
    assert call.is_valid is False
    assert call.raw_args == '{"path": "a.py'
    assert call.args == {INVALID_JSON_KEY: '{"path": "a.py'}


def test_truncated_stream_without_finish_reason_marks_incomplete() -> None:
    acc = StreamAccumulator(model="gpt-4o")
    acc.feed_text("正在准备调用")
    # 故意喂入看似合法的半截调用但没有收到 finish_reason（模拟网络突然断流）
    acc.feed_tool_call(0, tool_call_id="c1", tool_name_delta="delete_file", args_delta='{"path": "a.txt"}')

    resp = acc.finish().response
    assert resp.state == "incomplete"
    assert resp.finish_reason == "error"
    assert resp.tool_calls[0].is_valid is False
    assert resp.tool_calls[0].args_error is not None
    assert "incomplete" in resp.tool_calls[0].args_error


def test_interrupted_stream_marks_interrupted() -> None:
    acc = StreamAccumulator()
    acc.feed_text("说到一半被用户按了停止")
    resp = acc.finish(interrupted=True).response

    assert resp.state == "interrupted"
    assert resp.text == "说到一半被用户按了停止"


def test_guardrails_against_conflicting_id_and_double_finish() -> None:
    acc = StreamAccumulator()
    acc.feed_tool_call(0, tool_call_id="call_1", tool_name_delta="a")
    with pytest.raises(ValueError, match="Conflicting tool_call_id"):
        acc.feed_tool_call(0, tool_call_id="call_2", args_delta="{}")

    acc.set_finish_reason("stop")
    acc.finish()
    with pytest.raises(RuntimeError, match="already finalized"):
        acc.feed_text("late chunk")
    with pytest.raises(RuntimeError, match="already finalized"):
        acc.finish()
