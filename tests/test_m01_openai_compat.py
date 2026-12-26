"""M01-L03 单元测试：验证纯函数消息投影、DeepSeek 思考链兼容、无状态流式适配与断流关闭。"""

from contextlib import aclosing
from types import SimpleNamespace
from typing import Any

import pytest

from agent_core import (
    ModelProvider,
    ModelRequest,
    ModelRequestInput,
    ModelResponse,
    ModelSettings,
    OpenAICompatProvider,
    ResponseCompletedEvent,
    RetryPart,
    TextDeltaEvent,
    TextPart,
    ThinkingDeltaEvent,
    ThinkingPart,
    ToolCallDeltaEvent,
    ToolCallPart,
    ToolReturnPart,
    ToolSchema,
    project_messages_to_openai,
    project_tools_to_openai,
)


def _make_chunk(
    *,
    reasoning: str | None = None,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
    usage: Any | None = None,
) -> Any:
    delta = SimpleNamespace(
        reasoning_content=reasoning,
        content=content,
        tool_calls=tool_calls,
    )
    choices = [] if (delta is None and finish_reason is None) else [
        SimpleNamespace(delta=delta, finish_reason=finish_reason)
    ]
    return SimpleNamespace(choices=choices, usage=usage)


def _tc_delta(index: int, *, tc_id: str | None = None, name: str | None = None, args: str | None = None) -> Any:
    return SimpleNamespace(
        index=index,
        id=tc_id,
        function=SimpleNamespace(name=name, arguments=args),
    )


class _FakeAsyncStream:
    """模拟 AsyncOpenAI 返回的异步分片流，并记录是否被安全关闭。"""

    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = list(chunks)
        self.closed = False

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class _FakeClient:
    """模拟 AsyncOpenAI 客户端，捕获请求 payload 并返回预设分片流。"""

    def __init__(self, stream: _FakeAsyncStream) -> None:
        self.captured_payloads: list[dict[str, Any]] = []
        self._stream = stream
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> _FakeAsyncStream:
        self.captured_payloads.append(kwargs)
        return self._stream


def test_project_messages_and_tools_to_openai() -> None:
    tools = [ToolSchema(name="get_weather", description="查天气")]
    projected_tools = project_tools_to_openai(tools)
    assert projected_tools[0]["type"] == "function"
    assert projected_tools[0]["function"]["name"] == "get_weather"

    messages = [
        ModelRequest.user_text("北京天气如何？", system_prompt="你是简洁助手"),
        ModelResponse(
            parts=(
                ThinkingPart(content="先调用天气工具"),
                ToolCallPart(tool_call_id="c1", tool_name="get_weather", args={"city": "北京"}),
                ToolCallPart(tool_call_id="c2", tool_name="get_time", args={}),
            ),
            finish_reason="tool_call",
        ),
        ModelRequest(
            parts=(
                ToolReturnPart(tool_call_id="c1", tool_name="get_weather", content="晴 22°C"),
                RetryPart(content="参数格式错误，请重传", tool_call_id="c2", tool_name="get_time"),
                TextPart(content="顺便告诉我穿什么"),
            )
        ),
    ]

    out = project_messages_to_openai(messages, include_reasoning=True)
    assert out[0] == {"role": "system", "content": "你是简洁助手"}
    assert out[1] == {"role": "user", "content": "北京天气如何？"}
    assert out[2]["role"] == "assistant"
    assert out[2]["content"] is None
    assert out[2]["reasoning_content"] == "先调用天气工具"
    assert len(out[2]["tool_calls"]) == 2
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "晴 22°C"}
    assert out[4] == {"role": "tool", "tool_call_id": "c2", "content": "[RETRY] 参数格式错误，请重传"}
    assert out[5] == {"role": "user", "content": "顺便告诉我穿什么"}

    # 关闭 reasoning 回传开关时不应出现 reasoning_content
    out_no_reasoning = project_messages_to_openai(messages, include_reasoning=False)
    assert "reasoning_content" not in out_no_reasoning[2]


async def test_openai_compat_provider_streams_reasoning_text_and_parallel_tools() -> None:
    usage = SimpleNamespace(
        prompt_tokens=100,
        completion_tokens=45,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=15),
        prompt_tokens_details=SimpleNamespace(cached_tokens=40),
    )
    fake_stream = _FakeAsyncStream(
        [
            _make_chunk(reasoning="先思考"),
            _make_chunk(reasoning="两件事。"),
            _make_chunk(content="马上查询。"),
            _make_chunk(tool_calls=[_tc_delta(0, tc_id="c0", name="get_weather", args='{"city":')]),
            _make_chunk(tool_calls=[_tc_delta(1, tc_id="c1", name="get_time", args="{}")]),
            _make_chunk(tool_calls=[_tc_delta(0, args='"北京"}')]),
            _make_chunk(finish_reason="tool_calls"),
            SimpleNamespace(choices=[], usage=usage),
        ]
    )
    client = _FakeClient(fake_stream)
    provider = OpenAICompatProvider(model="deepseek-reasoner", client=client)
    assert isinstance(provider, ModelProvider)

    req = ModelRequestInput(
        messages=[ModelRequest.user_text("查天气和时间")],
        tools=[ToolSchema(name="get_weather", description="查天气")],
        settings=ModelSettings(temperature=0.2, max_tokens=512),
    )

    events = [event async for event in provider.stream(req)]
    assert fake_stream.closed is True
    assert client.captured_payloads[0]["model"] == "deepseek-reasoner"
    assert client.captured_payloads[0]["temperature"] == 0.2
    assert client.captured_payloads[0]["max_tokens"] == 512

    event_kinds = [e.kind for e in events]
    assert event_kinds[0] == "stream_start"
    assert "thinking_delta" in event_kinds
    assert "thinking_end" in event_kinds
    assert "text_delta" in event_kinds
    assert "tool_call_delta" in event_kinds
    assert "text_end" in event_kinds
    assert event_kinds.count("tool_call_ready") == 2
    assert isinstance(events[-1], ResponseCompletedEvent)

    resp = events[-1].response
    assert resp.state == "complete"
    assert resp.finish_reason == "tool_call"
    assert resp.thinking == "先思考两件事。"
    assert resp.text == "马上查询。"
    assert [(c.tool_call_id, c.tool_name, c.args) for c in resp.tool_calls] == [
        ("c0", "get_weather", {"city": "北京"}),
        ("c1", "get_time", {}),
    ]
    assert resp.usage.input_tokens == 100
    assert resp.usage.output_tokens == 45
    assert resp.usage.reasoning_tokens == 15
    assert resp.usage.cache_read_tokens == 40


async def test_early_consumer_break_closes_underlying_stream() -> None:
    fake_stream = _FakeAsyncStream(
        [
            _make_chunk(content="第一段"),
            _make_chunk(content="第二段"),
            _make_chunk(finish_reason="stop"),
        ]
    )
    provider = OpenAICompatProvider(model="gpt-4o", client=_FakeClient(fake_stream))
    req = ModelRequestInput(messages=[ModelRequest.user_text("你好")])

    seen: list[str] = []
    async with aclosing(provider.stream(req)) as stream:
        async for event in stream:
            if isinstance(event, TextDeltaEvent):
                seen.append(event.delta)
                break

    assert seen == ["第一段"]
    assert fake_stream.closed is True


async def test_unexpected_eof_produces_incomplete_response() -> None:
    fake_stream = _FakeAsyncStream(
        [
            _make_chunk(tool_calls=[_tc_delta(0, tc_id="c0", name="rm", args='{"path":"x"}')]),
            # 没有 finish_reason 分片，模拟网络异常断开
        ]
    )
    provider = OpenAICompatProvider(model="gpt-4o", client=_FakeClient(fake_stream))
    req = ModelRequestInput(messages=[ModelRequest.user_text("删掉文件")])

    events = [event async for event in provider.stream(req)]
    assert fake_stream.closed is True
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    assert completed.response.state == "incomplete"
    assert completed.response.tool_calls[0].is_valid is False
