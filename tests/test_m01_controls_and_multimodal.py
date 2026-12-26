"""M01-L05 单元测试：多模态 ImagePart、思考签名、遥测元数据、块起止事件与请求全控制面。"""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from agent_core import (
    ImagePart,
    ModelRequest,
    ModelRequestInput,
    ModelResponse,
    ModelSettings,
    OpenAICompatProvider,
    ResponseCompletedEvent,
    ResponseFormat,
    StreamStartEvent,
    TextDeltaEvent,
    TextEndEvent,
    TextPart,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
    ThinkingPart,
    ToolCallDeltaEvent,
    ToolCallReadyEvent,
    ToolSchema,
    message_from_dict,
    message_to_dict,
    project_messages_to_openai,
    project_response_format_to_openai,
    project_tool_choice_to_openai,
    project_tools_to_openai,
)


def test_image_part_validation_data_url_and_roundtrip_serialization() -> None:
    with pytest.raises(ValueError, match="requires either 'url' or 'data'"):
        ImagePart()

    url_img = ImagePart(url="https://example.com/a.png", detail="high")
    b64_img = ImagePart(data="iVBORw0KGgo=", media_type="image/png", detail="low")
    assert url_img.as_data_url == "https://example.com/a.png"
    assert b64_img.as_data_url == "data:image/png;base64,iVBORw0KGgo="

    transcript = [
        ModelRequest(parts=(TextPart("看这两张图"), url_img, b64_img)),
        ModelResponse(
            parts=(
                ThinkingPart(content="分析图一", signature="sig_encrypted_123", redacted=False),
                TextPart("图一是架构图"),
            ),
            model="gpt-4o",
            response_id="chatcmpl-999",
            provider="openai",
            ttft_ms=120.5,
            duration_ms=850.25,
        ),
    ]

    raw = json.dumps([message_to_dict(m) for m in transcript], ensure_ascii=False)
    restored = [message_from_dict(item) for item in json.loads(raw)]
    assert restored == transcript


def test_multimodal_projection_and_full_request_control_plane() -> None:
    # 1) 混合文本 + 图片投影为多模态 content 数组；纯文本依然保持简洁字符串
    msgs = [
        ModelRequest.user_text("纯文本消息"),
        ModelRequest(parts=(TextPart("请看图"), ImagePart(data="AAAA", media_type="image/jpeg", detail="high"))),
    ]
    projected = project_messages_to_openai(msgs)
    assert projected[0] == {"role": "user", "content": "纯文本消息"}
    assert projected[1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "请看图"},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA", "detail": "high"}},
        ],
    }

    # 2) 三态 strict 开关透传（True / False 下发，None 不下发）
    tools = [
        ToolSchema(name="strict_tool", description="严格工具", strict=True),
        ToolSchema(name="loose_tool", description="非严格工具", strict=False),
        ToolSchema(name="default_tool", description="默认工具"),
    ]
    p_tools = project_tools_to_openai(tools)
    assert p_tools[0]["function"]["strict"] is True
    assert p_tools[1]["function"]["strict"] is False
    assert "strict" not in p_tools[2]["function"]

    # 3) tool_choice 与 response_format 投影及校验
    assert project_tool_choice_to_openai("required") == "required"
    assert project_tool_choice_to_openai("get_weather") == {
        "type": "function",
        "function": {"name": "get_weather"},
    }

    with pytest.raises(ValueError, match="requires both schema_name and json_schema"):
        ResponseFormat(kind="json_schema")

    fmt = ResponseFormat(
        kind="json_schema",
        schema_name="answer",
        json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "additionalProperties": False},
        strict=True,
    )
    assert project_response_format_to_openai(fmt)["json_schema"]["strict"] is True


async def test_provider_emits_lifecycle_boundary_events_telemetry_and_payload_controls() -> None:
    class _FakeStream:
        def __init__(self, chunks: list[Any]) -> None:
            self._chunks = chunks

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            for c in self._chunks:
                yield c

    class _FakeClient:
        def __init__(self, stream: _FakeStream) -> None:
            self.payloads: list[dict[str, Any]] = []
            self._stream = stream
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs: Any) -> _FakeStream:
            self.payloads.append(kwargs)
            return self._stream

    def _chunk(
        *,
        cid: str | None = "chatcmpl-abc",
        reasoning: str | None = None,
        content: str | None = None,
        tool_calls: list[Any] | None = None,
        finish_reason: str | None = None,
    ) -> Any:
        delta = SimpleNamespace(reasoning_content=reasoning, content=content, tool_calls=tool_calls)
        return SimpleNamespace(
            id=cid,
            choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)],
            usage=None,
        )

    # 确定性假单调时钟：开始 10.0s -> 首个分片推进至 10.15s (TTFT=150ms) -> 末尾推进至 10.60s (duration=600ms)
    now = [10.0]

    class _TimedStream(_FakeStream):
        async def _gen(self):
            for idx, c in enumerate(self._chunks):
                if idx == 0:
                    now[0] = 10.15
                elif idx == len(self._chunks) - 1:
                    now[0] = 10.60
                yield c

    fake_stream = _TimedStream(
        [
            _chunk(reasoning="先思考"),
            _chunk(content="再作答"),
            _chunk(
                tool_calls=[
                    SimpleNamespace(
                        index=0,
                        id="c0",
                        function=SimpleNamespace(name="search", arguments='{"q":"ai"}'),
                    )
                ]
            ),
            _chunk(finish_reason="tool_calls"),
        ]
    )
    client = _FakeClient(fake_stream)
    provider = OpenAICompatProvider(
        model="gpt-5",
        provider_name="openai",
        clock=lambda: now[0],
        client=client,
    )

    long_cache_key = "k" * 80
    req = ModelRequestInput(
        messages=[ModelRequest.user_text("测试全控制面")],
        tools=[ToolSchema(name="search", description="搜索", strict=True)],
        settings=ModelSettings(
            tool_choice="search",
            parallel_tool_calls=False,
            reasoning_effort="high",
            response_format=ResponseFormat(kind="json_object"),
            prompt_cache_key=long_cache_key,
            extra_body={"vendor_flag": 1},
        ),
    )

    events = [e async for e in provider.stream(req)]

    # 验证请求 payload 精准透传所有控制面旋钮，且 prompt_cache_key 截断至 64 字符
    payload = client.payloads[0]
    assert payload["tool_choice"] == {"type": "function", "function": {"name": "search"}}
    assert payload["parallel_tool_calls"] is False
    assert payload["reasoning_effort"] == "high"
    assert payload["response_format"] == {"type": "json_object"}
    assert len(payload["prompt_cache_key"]) == 64
    assert payload["extra_body"] == {"vendor_flag": 1}

    # 验证完整的块起止生命周期事件顺序：思考一结束在正文之前就立刻发出 ThinkingEndEvent！
    assert [type(e) for e in events] == [
        StreamStartEvent,
        ThinkingDeltaEvent,
        ThinkingEndEvent,
        TextDeltaEvent,
        ToolCallDeltaEvent,
        TextEndEvent,
        ToolCallReadyEvent,
        ResponseCompletedEvent,
    ]
    assert isinstance(events[2], ThinkingEndEvent) and events[2].content == "先思考"
    assert isinstance(events[5], TextEndEvent) and events[5].content == "再作答"
    assert isinstance(events[6], ToolCallReadyEvent) and events[6].tool_call.args == {"q": "ai"}

    # 验证精准遥测字段
    resp = events[-1].response
    assert isinstance(events[-1], ResponseCompletedEvent)
    assert resp.response_id == "chatcmpl-abc"
    assert resp.provider == "openai"
    assert resp.ttft_ms == 150.0
    assert resp.duration_ms == 600.0
