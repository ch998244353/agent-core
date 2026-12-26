"""U01-M01 升级全覆盖测试：计价核算、Anthropic 原生适配器、JSON 修复、多模态回执、熔断器与清洗边界。"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from agent_core import (
    INVALID_JSON_KEY,
    AnthropicProvider,
    CancelToken,
    CircuitBreaker,
    FatalModelError,
    ImagePart,
    ModelCapabilities,
    ModelFallbackEvent,
    ModelPrice,
    ModelRequest,
    ModelRequestInput,
    ModelResponse,
    ModelRetryEvent,
    ModelSettings,
    ModelSlot,
    ModelSlots,
    OpenAICompatProvider,
    PricingRegistry,
    ResponseCompletedEvent,
    ResponseFormat,
    RetryableModelError,
    RetryPart,
    RetryPolicy,
    StreamAccumulator,
    TextDeltaEvent,
    TextPart,
    ThinkingEndEvent,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    ToolSchema,
    Usage,
    calculate_cost,
    extract_retry_after,
    merge_model_settings,
    message_from_dict,
    message_to_dict,
    parse_tool_arguments,
    project_messages_to_anthropic,
    project_messages_to_openai,
    repair_tool_json,
    sanitize_messages,
    tool_return_text,
)
from agent_core.models.sanitize import NON_VISION_IMAGE_PLACEHOLDER


# ---------------------------------------------------------------------------
# 1. 模型单价表与实时美元成本核算
# ---------------------------------------------------------------------------


def test_pricing_registry_openai_deepseek_anthropic_and_unknown() -> None:
    # OpenAI gpt-4o: input=2.50, cache_read=1.25, output=10.00 (/1M)
    # 总输入 1_000_000 中含 400_000 cache_read -> 600_000 未缓存 + 400_000 缓存读
    openai_usage = Usage(input_tokens=1_000_000, output_tokens=100_000, cache_read_tokens=400_000)
    openai_cost = calculate_cost("gpt-4o-2024-11-20", openai_usage)
    assert openai_cost == pytest.approx(0.6 * 2.50 + 0.4 * 1.25 + 0.1 * 10.00, rel=1e-6)
    assert openai_usage.cache_hit_ratio == pytest.approx(0.4)

    # 最长前缀匹配：gpt-4o-mini-2024-07-18 必须命中 gpt-4o-mini 而非 gpt-4o
    mini_cost = calculate_cost("gpt-4o-mini-2024-07-18", Usage(input_tokens=1_000_000, output_tokens=0))
    assert mini_cost == pytest.approx(0.15)

    # DeepSeek deepseek-chat: input=0.27, cache_read=0.07, output=1.10
    ds_cost = calculate_cost(
        "deepseek:deepseek-chat",
        Usage(input_tokens=200_000, output_tokens=50_000, cache_read_tokens=100_000),
    )
    assert ds_cost == pytest.approx(0.1 * 0.27 + 0.1 * 0.07 + 0.05 * 1.10, rel=1e-6)

    # Anthropic claude-sonnet-4-5: input=3.00, cache_write=3.75 (1.25x), cache_read=0.30 (0.1x), output=15.00
    # 总输入 = 100k uncached + 200k write + 700k read = 1_000_000
    claude_usage = Usage(
        input_tokens=1_000_000,
        output_tokens=100_000,
        cache_write_tokens=200_000,
        cache_read_tokens=700_000,
    )
    claude_cost = calculate_cost("claude-sonnet-4-5-20250929", claude_usage)
    expected_claude = 0.1 * 3.00 + 0.2 * 3.75 + 0.7 * 0.30 + 0.1 * 15.00
    assert claude_cost == pytest.approx(expected_claude, rel=1e-6)

    # 未知模型优雅返回 None
    assert calculate_cost("custom-local-llama-99b", claude_usage) is None


def test_pricing_registry_yaml_override_and_accumulator_auto_cost() -> None:
    yaml_cfg = """
    models:
      my-private-coder:
        input_per_million: 2.0
        output_per_million: 8.0
        cache_read_per_million: 0.2
        cache_write_per_million: 2.5
    """
    reg = PricingRegistry.from_yaml(yaml_cfg)
    acc = StreamAccumulator(model="my-private-coder-v2", pricing=reg)
    acc.feed_text("done")
    acc.set_usage(Usage(input_tokens=500_000, output_tokens=100_000, cache_read_tokens=300_000, cache_write_tokens=100_000))
    acc.set_finish_reason("stop")
    resp = acc.finish().response

    expected = 0.1 * 2.0 + 0.3 * 0.2 + 0.1 * 2.5 + 0.1 * 8.0
    assert resp.usage.cost_usd == pytest.approx(expected, rel=1e-6)
    # 验证 Usage 新字段无损序列化/反序列化
    restored = message_from_dict(message_to_dict(resp))
    assert isinstance(restored, ModelResponse)
    assert restored.usage.cache_write_tokens == 100_000
    assert restored.usage.cost_usd == pytest.approx(expected, rel=1e-6)


# ---------------------------------------------------------------------------
# 2. 原生 Anthropic Messages 流式适配器（MockTransport 零网络测试）
# ---------------------------------------------------------------------------


def _build_anthropic_sse(frames: list[tuple[str, dict[str, Any]]]) -> bytes:
    chunks: list[str] = []
    for event_name, payload in frames:
        chunks.append(f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n")
    return "".join(chunks).encode("utf-8")


async def test_anthropic_provider_3_cache_breakpoints_thinking_signature_tools_and_cost() -> None:
    captured_headers: dict[str, str] = {}
    captured_body: dict[str, Any] = {}

    sse_bytes = _build_anthropic_sse(
        [
            (
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_01abc",
                        "usage": {
                            "input_tokens": 1000,
                            "cache_creation_input_tokens": 2000,
                            "cache_read_input_tokens": 7000,
                            "output_tokens": 0,
                        },
                    },
                },
            ),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Step 1. "}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig_part_1_"}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "sig_part_2"}},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "Checking file..."}},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": {"type": "tool_use", "id": "toolu_1", "name": "read_file", "input": {}},
                },
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '{"path": '}},
            ),
            (
                "content_block_delta",
                {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": '"a.py"}'}},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 2}),
            (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use"},
                    "usage": {"output_tokens": 500},
                },
            ),
            ("message_stop", {"type": "message_stop"}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(request.headers))
        captured_body.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=sse_bytes,
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = AnthropicProvider(
            model="claude-sonnet-4-5-20250929",
            api_key="sk-ant-test",
            client=client,
        )
        req = ModelRequestInput(
            messages=[
                ModelRequest.user_text("First message", system_prompt="You are a coder."),
                ModelRequest.user_text("Second user message"),  # 相邻 user 应被自动合并满足严格交替
            ],
            tools=[
                ToolSchema(name="list_dir", description="List dir"),
                ToolSchema(name="read_file", description="Read file"),
            ],
            settings=ModelSettings(
                reasoning_effort="medium",
                extra_headers={"x-custom-trace": "trace-123"},
            ),
        )
        events = [ev async for ev in provider.stream(req)]

    # 断言 3 处 cache_control 断点全部精准放置且不超过上限
    assert captured_headers["x-api-key"] == "sk-ant-test"
    assert captured_headers["x-custom-trace"] == "trace-123"
    assert captured_body["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in captured_body["tools"][0]
    assert captured_body["tools"][-1]["cache_control"] == {"type": "ephemeral"}
    assert len(captured_body["messages"]) == 1  # 两条连续 user 已合并
    assert captured_body["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert captured_body["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    assert captured_body["max_tokens"] > 4096

    # 断言流式思考结束事件、签名拼接、工具聚合与统一输入口径计费
    assert any(isinstance(ev, ThinkingEndEvent) for ev in events)
    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    resp = completed.response
    assert resp.response_id == "msg_01abc"
    assert resp.finish_reason == "tool_call"
    assert resp.thinking == "Step 1. "
    thinking_part = next(p for p in resp.parts if isinstance(p, ThinkingPart))
    assert thinking_part.signature == "sig_part_1_sig_part_2"
    assert resp.text == "Checking file..."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].tool_call_id == "toolu_1"
    assert resp.tool_calls[0].args == {"path": "a.py"}

    # 统一总输入口径：1000 uncached + 2000 write + 7000 read = 10000
    assert resp.usage.input_tokens == 10_000
    assert resp.usage.cache_write_tokens == 2_000
    assert resp.usage.cache_read_tokens == 7_000
    assert resp.usage.output_tokens == 500
    expected_cost = (1000 * 3.00 + 2000 * 3.75 + 7000 * 0.30 + 500 * 15.00) / 1_000_000.0
    assert resp.usage.cost_usd == pytest.approx(expected_cost, rel=1e-6)


async def test_anthropic_provider_redacted_thinking_and_retry_event() -> None:
    attempts = 0
    sse_bytes = _build_anthropic_sse(
        [
            (
                "message_start",
                {"type": "message_start", "message": {"id": "msg_r", "usage": {"input_tokens": 50, "output_tokens": 0}}},
            ),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "redacted_thinking", "data": "opaque_blob_xyz"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": "Safe answer"}},
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 10}}),
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(529, headers={"Retry-After": "0.1"}, text="overloaded")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_bytes)

    sleeps: list[float] = []

    async def fake_sleep(d: float) -> None:
        sleeps.append(d)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            model="claude-sonnet-4-5",
            retry_policy=RetryPolicy(max_retries=2, base_delay=0.5, jitter_ratio=0.0),
            sleep_fn=fake_sleep,
            client=client,
        )
        events = [ev async for ev in provider.stream(ModelRequestInput(messages=[ModelRequest.user_text("hi")]))]

    retry_events = [ev for ev in events if isinstance(ev, ModelRetryEvent)]
    assert len(retry_events) == 1
    assert retry_events[0].status_code == 529
    assert retry_events[0].delay_seconds == pytest.approx(0.1)
    assert sleeps == [0.1]

    completed = events[-1]
    assert isinstance(completed, ResponseCompletedEvent)
    tp = next(p for p in completed.response.parts if isinstance(p, ThinkingPart))
    assert tp.redacted is True
    assert tp.signature == "opaque_blob_xyz"

    # 回放 redacted_thinking 投影检查
    _, projected = project_messages_to_anthropic([completed.response], enable_prompt_caching=False)
    assert projected[0]["content"][0] == {"type": "redacted_thinking", "data": "opaque_blob_xyz"}


# ---------------------------------------------------------------------------
# 3. 工具参数安全 JSON 自动修复 & 历史防 400 回放
# ---------------------------------------------------------------------------


def test_repair_and_parse_tool_arguments_and_safe_replay() -> None:
    # 1) Markdown 围栏 + 尾逗号
    fenced = '```json\n{"path": "a.py", "lines": [1, 2,],}\n```'
    args, err = parse_tool_arguments(fenced)
    assert err is None
    assert args == {"path": "a.py", "lines": [1, 2]}

    # 2) 多行代码字符串内部未转义换行与制表符（绝不误伤引号外结构）
    multiline_code = '{"path": "app.py", "content": "def foo():\n\treturn \'ok,}\'\n",}'
    args2, err2 = parse_tool_arguments(multiline_code)
    assert err2 is None
    assert args2 == {"path": "app.py", "content": "def foo():\n\treturn 'ok,}'\n"}

    # 3) 真语法损坏仍安全拦截包装
    broken = '{"path": "a.py", "missing_close": [1, 2'
    args3, err3 = parse_tool_arguments(broken)
    assert err3 is not None
    assert args3 == {INVALID_JSON_KEY: broken}
    assert repair_tool_json("") == ""

    # 4) 历史回放防 400：args_error 非空时绝不把非法 raw_args 原样发给服务端
    bad_call = ToolCallPart(
        tool_call_id="c_bad",
        tool_name="edit_file",
        args={INVALID_JSON_KEY: broken},
        raw_args=broken,
        args_error="Invalid JSON arguments",
    )
    projected_openai = project_messages_to_openai([ModelResponse(parts=(bad_call,), finish_reason="tool_call")])
    sent_args_str = projected_openai[0]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(sent_args_str) == {INVALID_JSON_KEY: broken}

    _, projected_ant = project_messages_to_anthropic(
        [ModelResponse(parts=(bad_call,), finish_reason="tool_call")],
        enable_prompt_caching=False,
    )
    assert projected_ant[0]["content"][0]["input"] == {INVALID_JSON_KEY: broken}


# ---------------------------------------------------------------------------
# 4. 多模态 ToolReturnPart 序列化、双厂商投影与非视觉降级
# ---------------------------------------------------------------------------


def test_multimodal_tool_return_serialization_projection_and_downgrade() -> None:
    img = ImagePart(data="iVBORw0KGgo=", media_type="image/png", detail="high")
    part = ToolReturnPart(
        tool_call_id="call_shot",
        tool_name="take_screenshot",
        content=(TextPart("Screenshot captured"), img),
    )
    assert part.text == "Screenshot captured"
    assert tool_return_text(part) == "Screenshot captured"
    assert part.has_images is True

    # 无损序列化 / 反序列化
    req = ModelRequest(parts=(part,))
    restored = message_from_dict(message_to_dict(req))
    assert isinstance(restored, ModelRequest)
    restored_part = restored.parts[0]
    assert isinstance(restored_part, ToolReturnPart)
    assert restored_part == part

    # OpenAI 投影：多个并发 tool 回执时，绝不把延后图片 user 插在两个 tool 消息之间（防 400）
    multi_history = [
        ModelResponse(
            parts=(
                ToolCallPart("call_shot", "take_screenshot", {}),
                ToolCallPart("call_txt", "read_file", {}),
            ),
            finish_reason="tool_call",
        ),
        ModelRequest(
            parts=(
                part,
                ToolReturnPart("call_txt", "read_file", "plain text"),
            )
        ),
    ]
    openai_msgs = project_messages_to_openai(multi_history)
    assert [m["role"] for m in openai_msgs] == ["assistant", "tool", "tool", "user"]
    assert openai_msgs[1]["content"] == "Screenshot captured"
    assert openai_msgs[2]["content"] == "plain text"
    assert any(b.get("type") == "image_url" for b in openai_msgs[3]["content"])

    history = [
        ModelResponse(parts=(ToolCallPart("call_shot", "take_screenshot", {}),), finish_reason="tool_call"),
        req,
    ]

    # Anthropic 投影：tool_result.content 原生支持 [text, image] 数组
    _, ant_msgs = project_messages_to_anthropic(history, enable_prompt_caching=False)
    tool_res_block = ant_msgs[1]["content"][0]
    assert tool_res_block["type"] == "tool_result"
    assert tool_res_block["content"][0] == {"type": "text", "text": "Screenshot captured"}
    assert tool_res_block["content"][1]["type"] == "image"
    assert tool_res_block["content"][1]["source"]["data"] == "iVBORw0KGgo="

    # 非视觉模型清洗降级
    clean_non_vision = sanitize_messages(
        history,
        capabilities=ModelCapabilities(supports_images=False),
    )
    downgraded = clean_non_vision[1].parts[0]  # type: ignore[union-attr]
    assert isinstance(downgraded, ToolReturnPart)
    assert isinstance(downgraded.content, str)
    assert NON_VISION_IMAGE_PLACEHOLDER in downgraded.content
    assert "Screenshot captured" in downgraded.content


# ---------------------------------------------------------------------------
# 5. ModelSlots 配置字段合并、CircuitBreaker、404/402 降级与事件
# ---------------------------------------------------------------------------


def test_merge_model_settings_preserves_slot_defaults_and_applies_request_overrides() -> None:
    slot_cfg = ModelSettings(
        temperature=0.2,
        timeout=30.0,
        first_event_timeout=5.0,
        reasoning_effort="high",
        prompt_cache_key="slot-key",
        extra_body={"a": 1, "b": 2},
        extra_headers={"x-slot": "1", "x-shared": "slot"},
        cache_control=True,
    )
    req_override = ModelSettings(
        reasoning_effort="low",
        prompt_cache_key="req-key",
        response_format=ResponseFormat(kind="json_object"),
        extra_body={"b": 20, "c": 3},
        extra_headers={"x-shared": "req"},
    )
    merged = merge_model_settings(slot_cfg, req_override)
    assert merged.temperature == 0.2
    assert merged.timeout == 30.0
    assert merged.first_event_timeout == 5.0
    assert merged.reasoning_effort == "low"
    assert merged.prompt_cache_key == "req-key"
    assert merged.response_format == ResponseFormat(kind="json_object")
    assert merged.extra_body == {"a": 1, "b": 20, "c": 3}
    assert merged.extra_headers == {"x-slot": "1", "x-shared": "req"}
    assert merged.cache_control is True


async def test_model_slots_circuit_breaker_fatal_404_fallback_and_events() -> None:
    now = [100.0]

    class _FakeProvider:
        def __init__(self, name: str, outcomes: list[Any]) -> None:
            self.name = name
            self.outcomes = list(outcomes)
            self.calls = 0
            self.seen_settings: list[ModelSettings] = []

        async def stream(self, request: ModelRequestInput):
            self.calls += 1
            self.seen_settings.append(request.settings)
            outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
            if isinstance(outcome, Exception):
                raise outcome
            yield ResponseCompletedEvent(
                response=ModelResponse(parts=(TextPart(outcome),), model=request.model, provider=self.name)
            )

    primary = _FakeProvider("p1", [FatalModelError("model not found", status_code=404)])
    backup = _FakeProvider("p2", ["backup-ok"])
    breaker = CircuitBreaker(failure_threshold=2, recovery_timeout=60.0, clock=lambda: now[0])

    slots = ModelSlots(
        providers={"p1": primary, "p2": backup},
        slots={
            "default": ModelSlot(
                provider_name="p1",
                model="gone-model",
                fallback=("p2", "stable-model"),
                settings=ModelSettings(temperature=0.1, reasoning_effort="high"),
            )
        },
        circuit_breaker=breaker,
    )

    req = ModelRequestInput(
        messages=[ModelRequest.user_text("hi")],
        settings=ModelSettings(reasoning_effort="low", prompt_cache_key="turn-1"),
    )

    # 第 1、2 次失败触发降级并打开熔断器
    ev1 = [e async for e in slots.stream(req)]
    assert any(isinstance(e, ModelFallbackEvent) and not e.skipped_by_circuit_breaker for e in ev1)
    assert primary.calls == 1
    assert backup.seen_settings[0].temperature == 0.1
    assert backup.seen_settings[0].reasoning_effort == "low"
    assert backup.seen_settings[0].prompt_cache_key == "turn-1"

    _ = [e async for e in slots.stream(req)]
    assert primary.calls == 2
    assert breaker.is_open(("p1", "gone-model")) is True

    # 第 3 次：熔断器已打开，直接瞬间跳过 primary，不再调用 primary！
    ev3 = [e async for e in slots.stream(req)]
    assert primary.calls == 2
    fb3 = [e for e in ev3 if isinstance(e, ModelFallbackEvent)]
    assert len(fb3) == 1 and fb3[0].skipped_by_circuit_breaker is True

    # 冷却期满（+61s）进入半开探测，成功后自动闭合
    now[0] += 61.0
    primary.outcomes = ["primary-recovered"]
    ev4 = [e async for e in slots.stream(req)]
    assert primary.calls == 3
    assert isinstance(ev4[-1], ResponseCompletedEvent)
    assert ev4[-1].response.text == "primary-recovered"
    assert breaker.is_open(("p1", "gone-model")) is False


# ---------------------------------------------------------------------------
# 6. OpenAI 兼容层 3 项边界修复 & HTTP-Date & sanitize 边界
# ---------------------------------------------------------------------------


async def test_openai_compat_o_series_stream_options_cancel_and_retry_event() -> None:
    class _Stream:
        def __init__(self, chunks: list[Any], *, delay: float = 0.0) -> None:
            self._chunks = chunks
            self._delay = delay

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            for c in self._chunks:
                if self._delay:
                    await asyncio.sleep(self._delay)
                yield c

    class _Client:
        def __init__(self, outcomes: list[Any]) -> None:
            self._outcomes = list(outcomes)
            self.payloads: list[dict[str, Any]] = []
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs: Any) -> Any:
            self.payloads.append(kwargs)
            out = self._outcomes.pop(0)
            if isinstance(out, Exception):
                raise out
            return out

    # ① o3 模型自动切 max_completion_tokens，且 include_stream_usage=False 不发 stream_options
    chunk_ok = SimpleNamespace(
        id="r1",
        choices=[SimpleNamespace(delta=SimpleNamespace(content="ok"), finish_reason="stop")],
        usage=None,
    )
    client1 = _Client([_Stream([chunk_ok])])
    p1 = OpenAICompatProvider(model="o3-mini", include_stream_usage=False, client=client1)
    resp1 = await p1.complete(
        ModelRequestInput(
            messages=[ModelRequest.user_text("hi")],
            settings=ModelSettings(max_tokens=512),
        )
    )
    assert resp1.text == "ok"
    assert client1.payloads[0]["max_completion_tokens"] == 512
    assert "max_tokens" not in client1.payloads[0]
    assert "stream_options" not in client1.payloads[0]

    # ② 重试休眠响应 CancelToken 毫秒级打断
    class _Err429(Exception):
        status_code = 429

    client2 = _Client([_Err429("rate limited"), _Stream([chunk_ok])])
    p2 = OpenAICompatProvider(
        model="gpt-4o",
        retry_policy=RetryPolicy(max_retries=2, base_delay=10.0, jitter_ratio=0.0),
        client=client2,
    )
    token = CancelToken()
    seen_events: list[Any] = []

    async def cancel_soon() -> None:
        await asyncio.sleep(0.03)
        token.cancel("user stopped")

    canceller = asyncio.create_task(cancel_soon())
    started = asyncio.get_running_loop().time()
    async for ev in p2.stream(ModelRequestInput(messages=[ModelRequest.user_text("hi")], cancel_token=token)):
        seen_events.append(ev)
    elapsed = asyncio.get_running_loop().time() - started
    await canceller

    assert elapsed < 0.5
    assert any(isinstance(e, ModelRetryEvent) for e in seen_events)
    assert isinstance(seen_events[-1], ResponseCompletedEvent)
    assert seen_events[-1].response.state == "interrupted"

    # ③ 流中收到 CancelledError 时先产出 interrupted 终态保留已生成内容与 Usage
    class _CancellingStream:
        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            yield SimpleNamespace(
                id="r2",
                choices=[SimpleNamespace(delta=SimpleNamespace(content="partial output"), finish_reason=None)],
                usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
            )
            raise asyncio.CancelledError()

    client3 = _Client([_CancellingStream()])
    p3 = OpenAICompatProvider(model="gpt-4o", client=client3)
    ev3 = [e async for e in p3.stream(ModelRequestInput(messages=[ModelRequest.user_text("hi")]))]
    assert any(isinstance(e, TextDeltaEvent) and e.delta == "partial output" for e in ev3)
    assert isinstance(ev3[-1], ResponseCompletedEvent)
    assert ev3[-1].response.state == "interrupted"
    assert ev3[-1].response.text == "partial output"
    assert ev3[-1].response.usage.input_tokens == 100


def test_stream_accumulator_duplicate_index_zero_gateway_and_http_date_retry_after() -> None:
    # Ollama/vLLM 恒发 index=0 的多工具流
    acc = StreamAccumulator(model="gpt-4o")
    e1 = acc.feed_tool_call(0, tool_call_id="c1", tool_name_delta="read_file", args_delta='{"path": "a.py"}')
    e2 = acc.feed_tool_call(0, tool_call_id="c2", tool_name_delta="read_file", args_delta='{"path":')
    e3 = acc.feed_tool_call(0, args_delta=' "b.py"}')
    acc.set_finish_reason("tool_call")
    resp = acc.finish().response

    assert e1 is not None and e1.index == 0
    assert e2 is not None and e2.index == 1
    assert e3 is not None and e3.index == 1
    assert len(resp.tool_calls) == 2
    assert resp.tool_calls[0].tool_call_id == "c1" and resp.tool_calls[0].args == {"path": "a.py"}
    assert resp.tool_calls[1].tool_call_id == "c2" and resp.tool_calls[1].args == {"path": "b.py"}

    # HTTP-Date Retry-After 解析
    exc = SimpleNamespace(response=SimpleNamespace(headers={"Retry-After": "Wed, 21 Oct 2026 07:28:30 GMT"}))
    ref_now = datetime(2026, 10, 21, 7, 28, 0, tzinfo=timezone.utc)
    assert extract_retry_after(exc, now=ref_now) == pytest.approx(30.0)


def test_sanitize_drops_dangling_tool_returns_and_merges_adjacent_same_role() -> None:
    history = [
        ModelRequest.user_text("Start", system_prompt="sys"),
        # 切片遗留的悬空 ToolReturnPart 和工具型 RetryPart（没有对应前置 ToolCallPart）
        ModelRequest(
            parts=(
                ToolReturnPart("stale_id", "old_tool", "stale result"),
                RetryPart("stale retry", tool_call_id="stale_id", tool_name="old_tool"),
                TextPart("Follow up user msg"),
            )
        ),
        ModelResponse(parts=(TextPart("Resp A"),), finish_reason="stop", usage=Usage(input_tokens=10, output_tokens=5)),
        ModelResponse(parts=(TextPart("Resp B"),), finish_reason="stop", usage=Usage(input_tokens=20, output_tokens=8)),
    ]

    clean = sanitize_messages(history, capabilities=ModelCapabilities(strict_role_alternation=True))
    assert len(clean) == 2
    assert isinstance(clean[0], ModelRequest)
    assert clean[0].system_prompt == "sys"
    # 悬空回执已被彻底清除，只留两条合并后的文本
    assert [p.content for p in clean[0].parts if isinstance(p, TextPart)] == ["Start", "Follow up user msg"]
    assert not any(isinstance(p, (ToolReturnPart, RetryPart)) for p in clean[0].parts)

    assert isinstance(clean[1], ModelResponse)
    assert clean[1].text == "Resp AResp B"
    assert clean[1].usage.input_tokens == 30
    assert clean[1].usage.output_tokens == 13
