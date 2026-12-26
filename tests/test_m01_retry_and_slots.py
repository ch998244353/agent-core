"""M01-L04 单元测试与集成验收：错误分类、退避重试、语义槽位降级与并发无状态零串扰。"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from agent_core import (
    ContextLengthExceededError,
    FatalModelError,
    ModelRequest,
    ModelRequestInput,
    ModelSlots,
    OpenAICompatProvider,
    ResponseCompletedEvent,
    RetryableModelError,
    RetryPolicy,
    TextDeltaEvent,
)


class _FakeAPIError(Exception):
    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


def _chunk(
    *,
    reasoning: str | None = None,
    content: str | None = None,
    tool_calls: list[Any] | None = None,
    finish_reason: str | None = None,
) -> Any:
    delta = SimpleNamespace(reasoning_content=reasoning, content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=finish_reason)], usage=None)


class _ScriptedStream:
    """按脚本逐片吐出分片或在中途抛出指定异常，支持异步让权检验并发隔离。"""

    def __init__(self, steps: list[Any], *, yield_control: bool = False) -> None:
        self._steps = steps
        self._yield_control = yield_control

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for step in self._steps:
            if self._yield_control:
                await asyncio.sleep(0)
            if isinstance(step, Exception):
                raise step
            yield step


class _ScriptedClient:
    """按调用顺序回放异常或流脚本。"""

    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.call_count = 0
        self.models_seen: list[str] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> Any:
        self.call_count += 1
        self.models_seen.append(kwargs["model"])
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


async def test_429_rate_limit_retries_with_exponential_backoff_and_succeeds() -> None:
    client = _ScriptedClient(
        [
            _FakeAPIError("Rate limit exceeded", status_code=429),
            _FakeAPIError("Server overloaded", status_code=529),
            _ScriptedStream([_chunk(content="重试成功！"), _chunk(finish_reason="stop")]),
        ]
    )
    sleep_log: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_log.append(delay)

    provider = OpenAICompatProvider(
        model="deepseek-chat",
        retry_policy=RetryPolicy(max_retries=3, base_delay=1.0, jitter_ratio=0.0),
        sleep_fn=fake_sleep,
        client=client,
    )

    events = [e async for e in provider.stream(ModelRequestInput(messages=[ModelRequest.user_text("hi")]))]
    assert client.call_count == 3
    assert sleep_log == [1.0, 2.0]
    assert isinstance(events[-1], ResponseCompletedEvent)
    assert events[-1].response.text == "重试成功！"


async def test_401_fatal_and_400_context_length_do_not_retry() -> None:
    sleep_log: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleep_log.append(delay)

    # 401 鉴权失败 -> FatalModelError，零重试
    auth_client = _ScriptedClient([_FakeAPIError("Invalid API key", status_code=401)])
    provider_auth = OpenAICompatProvider(model="gpt-4o", sleep_fn=fake_sleep, client=auth_client)
    with pytest.raises(FatalModelError) as exc_info:
        _ = [e async for e in provider_auth.stream(ModelRequestInput(messages=[ModelRequest.user_text("hi")]))]
    assert exc_info.value.status_code == 401
    assert auth_client.call_count == 1
    assert sleep_log == []

    # 400 上下文超长 -> ContextLengthExceededError，零重试（留给 M04 压缩）
    ctx_client = _ScriptedClient([_FakeAPIError("context_length_exceeded: max 128k", status_code=400)])
    provider_ctx = OpenAICompatProvider(model="gpt-4o", sleep_fn=fake_sleep, client=ctx_client)
    with pytest.raises(ContextLengthExceededError):
        _ = [e async for e in provider_ctx.stream(ModelRequestInput(messages=[ModelRequest.user_text("too long")]))]
    assert ctx_client.call_count == 1
    assert sleep_log == []


async def test_mid_stream_failure_after_emitting_content_never_replays() -> None:
    # 已经吐出“半截话”之后网络报 503 -> 严禁重放，必须直接报错
    client = _ScriptedClient(
        [
            _ScriptedStream(
                [
                    _chunk(content="半截话"),
                    _FakeAPIError("upstream disconnected", status_code=503),
                ]
            ),
            _ScriptedStream([_chunk(content="绝不该执行到这里"), _chunk(finish_reason="stop")]),
        ]
    )
    provider = OpenAICompatProvider(
        model="gpt-4o",
        retry_policy=RetryPolicy(max_retries=2, base_delay=0.01),
        client=client,
    )

    seen_deltas: list[str] = []
    with pytest.raises(RetryableModelError):
        async for event in provider.stream(ModelRequestInput(messages=[ModelRequest.user_text("hi")])):
            if isinstance(event, TextDeltaEvent):
                seen_deltas.append(event.delta)

    assert seen_deltas == ["半截话"]
    assert client.call_count == 1


async def test_model_slots_yaml_routing_and_fallback_on_retryable_error() -> None:
    primary_client = _ScriptedClient([_FakeAPIError("529 overloaded", status_code=529)])
    fallback_client = _ScriptedClient(
        [_ScriptedStream([_chunk(content="来自备用模型"), _chunk(finish_reason="stop")])]
    )

    providers = {
        "deepseek": OpenAICompatProvider(
            model="deepseek-reasoner",
            retry_policy=RetryPolicy(max_retries=0),
            client=primary_client,
        ),
        "openai": OpenAICompatProvider(
            model="gpt-4o-mini",
            retry_policy=RetryPolicy(max_retries=0),
            client=fallback_client,
        ),
    }
    yaml_cfg = """
    slots:
      default: openai:gpt-4o-mini
      reasoning:
        primary: deepseek:deepseek-reasoner
        fallback: openai:gpt-4o-mini
    """
    slots = ModelSlots.from_yaml(yaml_cfg, providers)

    events = [
        e
        async for e in slots.stream(
            ModelRequestInput(messages=[ModelRequest.user_text("证明哥德巴赫猜想")]),
            slot="reasoning",
        )
    ]
    assert primary_client.models_seen == ["deepseek-reasoner"]
    assert fallback_client.models_seen == ["gpt-4o-mini"]
    assert isinstance(events[-1], ResponseCompletedEvent)
    assert events[-1].response.text == "来自备用模型"
    assert events[-1].response.model == "gpt-4o-mini"


async def test_single_provider_concurrent_sessions_have_zero_cross_talk() -> None:
    """M01 集成验收：同一 Provider 实例通过 asyncio.gather 并发跑两个不同会话，100% 零串扰。"""

    def _tc(idx: int, tc_id: str | None, name: str | None, args: str | None) -> Any:
        return SimpleNamespace(index=idx, id=tc_id, function=SimpleNamespace(name=name, arguments=args))

    class _ConcurrentFakeClient:
        def __init__(self) -> None:
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        async def _create(self, **kwargs: Any) -> _ScriptedStream:
            user_prompt = kwargs["messages"][-1]["content"]
            if "天气" in user_prompt:
                return _ScriptedStream(
                    [
                        _chunk(reasoning="A思考"),
                        _chunk(content="A北京晴"),
                        _chunk(tool_calls=[_tc(0, "a0", "weather", '{"city":')]),
                        _chunk(tool_calls=[_tc(0, None, None, '"BJ"}')]),
                        _chunk(finish_reason="tool_calls"),
                    ],
                    yield_control=True,
                )
            return _ScriptedStream(
                [
                    _chunk(reasoning="B思考"),
                    _chunk(content="B股价涨"),
                    _chunk(tool_calls=[_tc(0, "b0", "stock", '{"code":')]),
                    _chunk(tool_calls=[_tc(0, None, None, '"AAPL"}')]),
                    _chunk(finish_reason="tool_calls"),
                ],
                yield_control=True,
            )

    shared_provider = OpenAICompatProvider(model="deepseek-reasoner", client=_ConcurrentFakeClient())

    async def run_session(prompt: str):
        events = [
            e
            async for e in shared_provider.stream(
                ModelRequestInput(messages=[ModelRequest.user_text(prompt)])
            )
        ]
        assert isinstance(events[-1], ResponseCompletedEvent)
        return events[-1].response

    resp_a, resp_b = await asyncio.gather(
        run_session("查北京天气"),
        run_session("查苹果股价"),
    )

    assert resp_a.thinking == "A思考"
    assert resp_a.text == "A北京晴"
    assert resp_a.tool_calls[0].tool_name == "weather"
    assert resp_a.tool_calls[0].args == {"city": "BJ"}

    assert resp_b.thinking == "B思考"
    assert resp_b.text == "B股价涨"
    assert resp_b.tool_calls[0].tool_name == "stock"
    assert resp_b.tool_calls[0].args == {"code": "AAPL"}
