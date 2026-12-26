"""M01-L01 单元测试：验证强类型消息、不可变约束与无损序列化。"""

from dataclasses import FrozenInstanceError
import json

import pytest

from agent_core import (
    INVALID_JSON_KEY,
    ModelRequest,
    ModelResponse,
    RetryPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
    message_from_dict,
    message_to_dict,
)


def test_parts_are_immutable_and_slotted() -> None:
    part = TextPart(content="hello")
    assert not hasattr(part, "__dict__")
    with pytest.raises(FrozenInstanceError):
        part.content = "mutated"  # type: ignore[misc]
    with pytest.raises((AttributeError, TypeError)):
        part.extra_field = 123  # type: ignore[attr-defined]


def test_model_response_convenience_properties() -> None:
    resp = ModelResponse(
        parts=(
            ThinkingPart(content="先查天气，"),
            ThinkingPart(content="再查日历。"),
            TextPart(content="好的，"),
            TextPart(content="正在查询。"),
            ToolCallPart(tool_call_id="c1", tool_name="get_weather", args={"city": "北京"}),
            ToolCallPart(tool_call_id="c2", tool_name="get_calendar", args={"day": "今天"}),
        ),
        model="deepseek-reasoner",
        finish_reason="tool_call",
        usage=Usage(input_tokens=120, output_tokens=80, reasoning_tokens=50),
    )

    assert resp.thinking == "先查天气，再查日历。"
    assert resp.text == "好的，正在查询。"
    assert [c.tool_name for c in resp.tool_calls] == ["get_weather", "get_calendar"]
    assert resp.usage.total_tokens == 200


def test_tool_call_invalid_json_flag() -> None:
    good = ToolCallPart(tool_call_id="c1", tool_name="read_file", args={"path": "a.py"})
    bad = ToolCallPart(
        tool_call_id="c2",
        tool_name="read_file",
        args={INVALID_JSON_KEY: '{"path": "a.py'},
        raw_args='{"path": "a.py',
        args_error="Expecting ',' delimiter",
    )

    assert good.is_valid is True
    assert bad.is_valid is False
    assert bad.args[INVALID_JSON_KEY] == '{"path": "a.py'


def test_messages_json_roundtrip_lossless() -> None:
    transcript = [
        ModelRequest.user_text("帮我查北京天气并看日程", system_prompt="你是简洁助手"),
        ModelResponse(
            parts=(
                ThinkingPart(content="需要并发调用两个工具"),
                TextPart(content="马上查询"),
                ToolCallPart(tool_call_id="c1", tool_name="get_weather", args={"city": "北京"}),
                ToolCallPart(
                    tool_call_id="c2",
                    tool_name="get_calendar",
                    args={INVALID_JSON_KEY: "{bad"},
                    raw_args="{bad",
                    args_error="Invalid JSON",
                ),
            ),
            model="deepseek-reasoner",
            finish_reason="tool_call",
            state="complete",
            usage=Usage(input_tokens=50, output_tokens=30, reasoning_tokens=12, cache_read_tokens=20),
        ),
        ModelRequest(
            parts=(
                ToolReturnPart(tool_call_id="c1", tool_name="get_weather", content="晴 22°C"),
                RetryPart(content="参数必须是合法 JSON 对象", tool_call_id="c2", tool_name="get_calendar"),
            )
        ),
    ]

    encoded = json.dumps([message_to_dict(m) for m in transcript], ensure_ascii=False)
    decoded = [message_from_dict(item) for item in json.loads(encoded)]

    assert decoded == transcript


def test_deserialization_rejects_invalid_kind_or_role_mismatch() -> None:
    with pytest.raises(ValueError, match="Unknown message role"):
        message_from_dict({"role": "alien", "parts": []})

    with pytest.raises(ValueError, match="Unknown part kind"):
        message_from_dict({"role": "request", "parts": [{"kind": "video", "url": "x"}]})

    # ThinkingPart 只能出现在模型响应中，禁止混入 ModelRequest
    with pytest.raises(ValueError, match="not allowed in ModelRequest"):
        message_from_dict({"role": "request", "parts": [{"kind": "thinking", "content": "hmm"}]})

    # ToolReturnPart 只能出现在 ModelRequest 中，禁止混入 ModelResponse
    with pytest.raises(ValueError, match="not allowed in ModelResponse"):
        message_from_dict(
            {
                "role": "response",
                "parts": [
                    {
                        "kind": "tool_return",
                        "tool_call_id": "c1",
                        "tool_name": "t",
                        "content": "ok",
                    }
                ],
            }
        )
