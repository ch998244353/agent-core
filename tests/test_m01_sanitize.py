"""M01-L06 单元测试：发送前历史清洗管道（残缺跳过/孤儿补齐/跨模型思考剥离/图片降级/ID 归一化）与多思考字段兼容。"""

import re
from types import SimpleNamespace
from typing import Any

from agent_core import (
    ImagePart,
    ModelCapabilities,
    ModelRequest,
    ModelRequestInput,
    ModelResponse,
    OpenAICompatProvider,
    ResponseCompletedEvent,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    normalize_tool_call_id,
    project_messages_to_openai,
    sanitize_messages,
)
from agent_core.models.sanitize import NON_VISION_IMAGE_PLACEHOLDER, ORPHAN_TOOL_RESULT_TEXT


def test_sanitize_skips_incomplete_and_interrupted_responses() -> None:
    history = [
        ModelRequest.user_text("你好"),
        ModelResponse(
            parts=(TextPart("说到一半断网"), ToolCallPart("bad_1", "rm", {})),
            state="incomplete",
            finish_reason="error",
        ),
        ModelRequest(parts=(ToolReturnPart("bad_1", "rm", "悬空返回"),)),
        ModelResponse(parts=(TextPart("说到一半被用户按停"),), state="interrupted"),
        ModelRequest.user_text("重新回答一下"),
    ]

    clean = sanitize_messages(history)
    assert len(clean) == 2
    assert [m.parts[0].content for m in clean] == ["你好", "重新回答一下"]  # type: ignore[union-attr]


def test_sanitize_synthesizes_missing_tool_returns_for_orphan_calls() -> None:
    # 模型发了 c1 和 c2 两个工具调用，但只回了 c1，用户就插话发了新问题；
    # 末尾又挂了一个未闭合的 c3！
    history = [
        ModelRequest.user_text("帮我查两件事"),
        ModelResponse(
            parts=(
                ToolCallPart("c1", "weather", {"city": "北京"}),
                ToolCallPart("c2", "calendar", {"day": "今天"}),
            ),
            finish_reason="tool_call",
        ),
        ModelRequest(
            parts=(
                ToolReturnPart("c1", "weather", "晴 22°C"),
                TextPart("算了日历不用查了，直接告诉我穿什么"),
            )
        ),
        ModelResponse(parts=(ToolCallPart("c3", "outfit", {}),), finish_reason="tool_call"),
    ]

    clean = sanitize_messages(history)
    projected = project_messages_to_openai(clean)

    # 精确检查协议合法顺序：user -> assistant(c1,c2) -> tool(c1) -> tool(合成c2) -> user -> assistant(c3) -> tool(合成c3)
    assert [m["role"] for m in projected] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "user",
        "assistant",
        "tool",
    ]
    assert projected[2]["tool_call_id"] == "c1"
    assert projected[3] == {"role": "tool", "tool_call_id": "c2", "content": ORPHAN_TOOL_RESULT_TEXT}
    assert projected[4] == {"role": "user", "content": "算了日历不用查了，直接告诉我穿什么"}
    assert projected[6] == {"role": "tool", "tool_call_id": "c3", "content": ORPHAN_TOOL_RESULT_TEXT}


def test_sanitize_strips_cross_model_thinking_and_downgrades_images_for_non_vision() -> None:
    history = [
        ModelRequest(
            parts=(
                TextPart("请分析截图"),
                ImagePart(url="https://example.com/1.png"),
                ImagePart(url="https://example.com/2.png"),  # 连续两张图应折叠为单条占位
            )
        ),
        ModelResponse(
            parts=(
                ThinkingPart(content="DeepSeek 的私有思考草稿", signature="reasoning_content"),
                TextPart("这是初步分析"),
            ),
            model="deepseek-reasoner",
            provider="deepseek",
        ),
    ]

    # 场景 A：切到纯文本 OpenAI 备用模型 -> 思考链被剥离，两张图折叠降级为纯文本占位
    clean_fallback = sanitize_messages(
        history,
        target_model="gpt-4o-mini",
        target_provider="openai",
        capabilities=ModelCapabilities(supports_images=False, supports_reasoning=True),
    )
    projected_fb = project_messages_to_openai(clean_fallback)
    assert projected_fb[0] == {"role": "user", "content": f"请分析截图\n{NON_VISION_IMAGE_PLACEHOLDER}"}
    assert "reasoning_content" not in projected_fb[1]
    assert projected_fb[1]["content"] == "这是初步分析"

    # 场景 B：同模型继续调用 -> 思考链与原字段签名完整保留
    clean_same = sanitize_messages(
        history,
        target_model="deepseek-reasoner",
        target_provider="deepseek",
        capabilities=ModelCapabilities(supports_images=True, supports_reasoning=True),
    )
    projected_same = project_messages_to_openai(clean_same)
    assert projected_same[1]["reasoning_content"] == "DeepSeek 的私有思考草稿"


def test_normalize_tool_call_id_is_deterministic_and_keeps_pairs_aligned() -> None:
    ugly_long_id = "call_resp|item:1234567890/" + "x" * 90
    normalized = normalize_tool_call_id(ugly_long_id, max_length=64, strict_alnum=True)
    assert len(normalized) <= 64
    assert re.match(r"^[a-zA-Z0-9_-]+$", normalized)
    assert normalized == normalize_tool_call_id(ugly_long_id, max_length=64, strict_alnum=True)

    # 合法短 ID 不改写，保住 KV Cache
    assert normalize_tool_call_id("call_abc_123", max_length=64, strict_alnum=True) == "call_abc_123"

    history = [
        ModelResponse(parts=(ToolCallPart(ugly_long_id, "search", {"q": "a"}),), finish_reason="tool_call"),
        ModelRequest(parts=(ToolReturnPart(ugly_long_id, "search", "ok"),)),
    ]
    clean = sanitize_messages(
        history,
        capabilities=ModelCapabilities(max_tool_call_id_length=64, strict_alnum_tool_call_id=True),
    )
    call_id_after = clean[0].tool_calls[0].tool_call_id  # type: ignore[union-attr]
    return_id_after = clean[1].parts[0].tool_call_id  # type: ignore[union-attr]
    assert call_id_after == return_id_after == normalized


async def test_provider_extracts_vendor_reasoning_fields_and_sanitizes_before_sending() -> None:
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

    # 模拟 OpenRouter 风格的 delta.reasoning（而非 reasoning_content）
    chunks = [
        SimpleNamespace(
            id="or-1",
            choices=[SimpleNamespace(delta=SimpleNamespace(reasoning="OpenRouter思考"), finish_reason=None)],
            usage=None,
        ),
        SimpleNamespace(
            id="or-1",
            choices=[SimpleNamespace(delta=SimpleNamespace(content="最终回复"), finish_reason="stop")],
            usage=None,
        ),
    ]
    client = _FakeClient(_FakeStream(chunks))
    provider = OpenAICompatProvider(
        model="qwen-qwq",
        provider_name="openrouter",
        capabilities=ModelCapabilities(supports_images=False, supports_reasoning=True),
        client=client,
    )

    # 喂入包含未闭合孤儿工具调用 + 图片的脏历史，验证发出去的 payload 已被自动洗净！
    dirty_history = [
        ModelRequest(parts=(TextPart("看图"), ImagePart(url="https://example.com/x.png"))),
        ModelResponse(parts=(ToolCallPart("orphan_1", "calc", {}),), finish_reason="tool_call"),
        ModelRequest.user_text("跳过计算直接答"),
    ]
    events = [e async for e in provider.stream(ModelRequestInput(messages=dirty_history))]

    sent_msgs = client.payloads[0]["messages"]
    assert [m["role"] for m in sent_msgs] == ["user", "assistant", "tool", "user"]
    assert NON_VISION_IMAGE_PLACEHOLDER in sent_msgs[0]["content"]
    assert sent_msgs[2] == {"role": "tool", "tool_call_id": "orphan_1", "content": ORPHAN_TOOL_RESULT_TEXT}

    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    resp = completed.response
    assert resp.thinking == "OpenRouter思考"
    # 验证思考块记住了原始厂商字段名 "reasoning"，下次同模型回放时按原字段名回传！
    thinking_part = resp.parts[0]
    assert isinstance(thinking_part, ThinkingPart)
    assert thinking_part.signature == "reasoning"

    replayed = project_messages_to_openai([resp])
    assert replayed[0]["reasoning"] == "OpenRouter思考"
    assert "reasoning_content" not in replayed[0]
