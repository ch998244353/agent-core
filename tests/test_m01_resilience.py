"""M01-L07 单元测试：双时钟超时、禁用 SDK 双重重试、Retry-After、连接池关闭、多级 Fallback 链与 complete()。"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from agent_core import (
    ModelRequest,
    ModelRequestInput,
    ModelSettings,
    ModelSlots,
    ModelTimeoutError,
    OpenAICompatProvider,
    RetryPolicy,
    TextDeltaEvent,
)


def _chunk(*, content: str | None = None, finish_reason: str | None = None) -> Any:
    delta = SimpleNamespace(content=content)
    return SimpleNamespace(id="id-1", choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)], usage=None)


class _SlowStream:
    """可按每片延迟吐出分片并记录是否已关闭的异步流。"""

    def __init__(self, items: list[tuple[float, Any]]) -> None:
        self._items = items
        self.closed = False

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for delay, chunk in self._items:
            if delay > 0:
                await asyncio.sleep(delay)
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


class _QueueClient:
    """按次弹出流或异常，并记录底层连接池是否被关闭。"""

    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0
        self.payloads: list[dict[str, Any]] = []
        self.closed = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.calls += 1
        self.payloads.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    async def close(self) -> None:
        self.closed = True


def test_default_async_openai_client_disables_sdk_retries() -> None:
    provider = OpenAICompatProvider(model="gpt-4o", api_key="test-key-not-real")
    assert provider._client.max_retries == 0


async def test_first_event_timeout_retries_before_emitting_and_succeeds() -> None:
    slow_first = _SlowStream([(0.2, _chunk(content="太慢了")), (0.0, _chunk(finish_reason="stop"))])
    fast_second = _SlowStream([(0.0, _chunk(content="秒回成功")), (0.0, _chunk(finish_reason="stop"))])
    client = _QueueClient([slow_first, fast_second])

    sleep_log: list[float] = []

    async def fake_sleep(d: float) -> None:
        sleep_log.append(d)

    provider = OpenAICompatProvider(
        model="gpt-4o",
        retry_policy=RetryPolicy(max_retries=2, base_delay=0.25, jitter_ratio=0.0),
        sleep_fn=fake_sleep,
        client=client,
    )
    req = ModelRequestInput(
        messages=[ModelRequest.user_text("hi")],
        settings=ModelSettings(timeout=5.0, first_event_timeout=0.04),
    )

    resp = await provider.complete(req)
    assert client.calls == 2
    assert slow_first.closed is True
    assert sleep_log == [0.25]
    assert resp.text == "秒回成功"


async def test_request_timeout_mid_stream_never_replays_and_closes_stream() -> None:
    # 第一片立即吐出，第二片卡住超过 request_timeout -> 绝不重试，立刻抛 ModelTimeoutError(phase="request")
    stalled = _SlowStream(
        [
            (0.0, _chunk(content="前半句")),
            (0.25, _chunk(content="卡死的后半句")),
            (0.0, _chunk(finish_reason="stop")),
        ]
    )
    client = _QueueClient([stalled])
    provider = OpenAICompatProvider(
        model="gpt-4o",
        retry_policy=RetryPolicy(max_retries=3, base_delay=0.01),
        client=client,
    )
    req = ModelRequestInput(
        messages=[ModelRequest.user_text("长文")],
        settings=ModelSettings(timeout=0.05, first_event_timeout=0.04),
    )

    seen: list[str] = []
    with pytest.raises(ModelTimeoutError) as exc_info:
        async for event in provider.stream(req):
            if isinstance(event, TextDeltaEvent):
                seen.append(event.delta)

    assert exc_info.value.phase == "request"
    assert seen == ["前半句"]
    assert client.calls == 1
    assert stalled.closed is True


async def test_retry_after_header_is_respected_and_capped_by_max_delay() -> None:
    class _RateLimitWithHeader(Exception):
        def __init__(self, headers: dict[str, str]) -> None:
            super().__init__("429 Too Many Requests")
            self.status_code = 429
            self.response = SimpleNamespace(headers=headers)

    client = _QueueClient(
        [
            _RateLimitWithHeader({"Retry-After": "3.5"}),
            _RateLimitWithHeader({"retry-after-ms": "1500"}),
            _RateLimitWithHeader({"Retry-After": "999"}),  # 超过 max_delay 应被封顶保护
            _SlowStream([(0.0, _chunk(content="恢复")), (0.0, _chunk(finish_reason="stop"))]),
        ]
    )
    sleeps: list[float] = []

    async def fake_sleep(d: float) -> None:
        sleeps.append(d)

    provider = OpenAICompatProvider(
        model="gpt-4o",
        retry_policy=RetryPolicy(max_retries=3, base_delay=0.5, max_delay=10.0, jitter_ratio=0.0),
        sleep_fn=fake_sleep,
        client=client,
    )
    resp = await provider.complete(ModelRequestInput(messages=[ModelRequest.user_text("hi")]))
    assert resp.text == "恢复"
    assert sleeps == [3.5, 1.5, 10.0]


async def test_provider_async_context_manager_closes_client_pool() -> None:
    client = _QueueClient([_SlowStream([(0.0, _chunk(content="ok")), (0.0, _chunk(finish_reason="stop"))])])
    async with OpenAICompatProvider(model="gpt-4o", client=client) as provider:
        resp = await provider.complete(ModelRequestInput(messages=[ModelRequest.user_text("hi")]))
        assert resp.text == "ok"
        assert client.closed is False
    assert client.closed is True


async def test_model_slots_multi_level_fallback_chain_and_slot_settings() -> None:
    class _Err529(Exception):
        status_code = 529

    # 主模型首包超时 -> 备用 1 报 529 -> 备用 2 成功接住！
    primary_client = _QueueClient([_SlowStream([(0.2, _chunk(content="太慢"))])])
    fb1_client = _QueueClient([_Err529("529 overloaded")])
    fb2_client = _QueueClient(
        [_SlowStream([(0.0, _chunk(content="二级备用兜底成功")), (0.0, _chunk(finish_reason="stop"))])]
    )

    providers = {
        "deepseek": OpenAICompatProvider(
            model="deepseek-reasoner",
            retry_policy=RetryPolicy(max_retries=0),
            client=primary_client,
        ),
        "openai": OpenAICompatProvider(
            model="gpt-4o",
            retry_policy=RetryPolicy(max_retries=0),
            client=fb1_client,
        ),
        "local": OpenAICompatProvider(
            model="qwen3:32b",
            retry_policy=RetryPolicy(max_retries=0),
            client=fb2_client,
        ),
    }

    yaml_cfg = """
    slots:
      reasoning:
        primary: deepseek:deepseek-reasoner
        fallbacks:
          - openai:gpt-4o
          - local:qwen3:32b
        settings:
          temperature: 0.1
          first_event_timeout: 0.03
          timeout: 5.0
          reasoning_effort: high
    """
    slots = ModelSlots.from_yaml(yaml_cfg, providers)
    resp = await slots.complete(
        ModelRequestInput(messages=[ModelRequest.user_text("解方程")]),
        slot="reasoning",
    )

    assert resp.text == "二级备用兜底成功"
    assert resp.model == "qwen3:32b"
    assert fb2_client.payloads[0]["temperature"] == 0.1
    assert fb2_client.payloads[0]["reasoning_effort"] == "high"
