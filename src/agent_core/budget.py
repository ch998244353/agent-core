"""L3 会话级前后台双账本（RunBudget）与后台隔离网关（BackgroundModelGateway）。

职责边界：
- RunBudget 严格分离前台（主循环 + 同步压缩 + 子代理）与后台（记忆提取 + 整理 + 向量化）用量，
  防止后台消耗干扰单轮前台预算熔断，同时通过 drain_background_delta() 把后台花费无损汇总上报；
- BackgroundModelGateway 为后台任务提供独立熔断器、低重试策略与按通道拆分的信号量，
  严格只在 HTTP 调用期间持锁，绝不在文件锁或等待期占用并发槽位。
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import replace
import time
from typing import Any, Literal

from .messages import ModelResponse, Usage
from .models.base import (
    CircuitBreaker,
    ModelProvider,
    ModelRequestInput,
    ModelSlots,
    RetryPolicy,
    complete_stream,
    open_model_stream,
)


def add_usage(left: Usage, right: Usage) -> Usage:
    """累加两份 Usage（兼容 None cost_usd 与全部缓存细分字段）。"""
    if left.cost_usd is None and right.cost_usd is None:
        cost: float | None = None
    else:
        cost = round((left.cost_usd or 0.0) + (right.cost_usd or 0.0), 6)
    return Usage(
        input_tokens=left.input_tokens + right.input_tokens,
        output_tokens=left.output_tokens + right.output_tokens,
        reasoning_tokens=left.reasoning_tokens + right.reasoning_tokens,
        cache_read_tokens=left.cache_read_tokens + right.cache_read_tokens,
        cache_write_tokens=left.cache_write_tokens + right.cache_write_tokens,
        cost_usd=cost,
    )


def diff_usage(current: Usage, baseline: Usage) -> Usage:
    """计算两份累计 Usage 的非负增量差值。"""
    if current.cost_usd is None and baseline.cost_usd is None:
        cost: float | None = None
    else:
        cost = round(max(0.0, (current.cost_usd or 0.0) - (baseline.cost_usd or 0.0)), 6)
    return Usage(
        input_tokens=max(0, current.input_tokens - baseline.input_tokens),
        output_tokens=max(0, current.output_tokens - baseline.output_tokens),
        reasoning_tokens=max(0, current.reasoning_tokens - baseline.reasoning_tokens),
        cache_read_tokens=max(0, current.cache_read_tokens - baseline.cache_read_tokens),
        cache_write_tokens=max(0, current.cache_write_tokens - baseline.cache_write_tokens),
        cost_usd=cost,
    )


def _usage_to_dict(usage: Usage) -> dict[str, int | float | None]:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "cost_usd": usage.cost_usd,
        "total_tokens": usage.total_tokens,
    }


class RunBudget:
    """会话级前后台双账本：追踪前台交互用量与后台记忆/向量用量。"""

    def __init__(
        self,
        *,
        foreground: Usage | None = None,
        background: Usage | None = None,
    ) -> None:
        self._foreground: Usage = foreground if foreground is not None else Usage()
        self._background: Usage = background if background is not None else Usage()
        self._last_drained_background: Usage = self._background

    @property
    def foreground(self) -> Usage:
        return self._foreground

    @property
    def background(self) -> Usage:
        return self._background

    def record_foreground(self, usage: Usage) -> None:
        """记入前台模型消耗（主循环、同步压缩、子代理）。"""
        self._foreground = add_usage(self._foreground, usage)

    def record_background(self, usage: Usage) -> None:
        """记入后台异步任务消耗（记忆提取、Auto-Dream、向量化）。"""
        self._background = add_usage(self._background, usage)

    def foreground_since(self, baseline: Usage) -> Usage:
        """计算自指定基线快照以来的前台消耗，用于本轮 max_cost_usd / max_total_tokens 熔断判定。"""
        return diff_usage(self._foreground, baseline)

    def drain_background_delta(self) -> Usage:
        """提取自上次收口以来新增的后台消耗，并将游标推进至当前值。"""
        delta = diff_usage(self._background, self._last_drained_background)
        self._last_drained_background = self._background
        return delta

    def to_dict(self) -> dict[str, Any]:
        return {
            "foreground": _usage_to_dict(self._foreground),
            "background": _usage_to_dict(self._background),
        }


DEFAULT_BACKGROUND_RETRY_POLICY = RetryPolicy(
    max_retries=1,
    base_delay=0.5,
    max_delay=4.0,
)


class BackgroundModelGateway:
    """后台任务隔离模型网关：独立熔断器 + 拆分信号量 + 按需归账到指定 RunBudget。"""

    def __init__(
        self,
        model: ModelProvider | ModelSlots,
        *,
        extract_concurrency: int = 2,
        dream_concurrency: int = 1,
        circuit_breaker: CircuitBreaker | None = None,
        retry_policy: RetryPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if extract_concurrency < 1 or dream_concurrency < 1:
            raise ValueError("Background concurrency limits must be >= 1")
        self._retry_policy = retry_policy or DEFAULT_BACKGROUND_RETRY_POLICY
        self._circuit_breaker = circuit_breaker or CircuitBreaker(clock=clock)
        if isinstance(model, ModelSlots):
            # 派生隔离槽位，杜绝后台超时连续失败把前台主对话熔断拖垮
            self._model: ModelProvider | ModelSlots = model.fork_isolated(
                circuit_breaker=self._circuit_breaker,
                retry_policy=self._retry_policy,
            )
        else:
            self._model = model
        self.extract_semaphore = asyncio.Semaphore(extract_concurrency)
        self.dream_semaphore = asyncio.Semaphore(dream_concurrency)
        self._gateway_usage = Usage()

    @property
    def model(self) -> ModelProvider | ModelSlots:
        return self._model

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._circuit_breaker

    @property
    def gateway_usage(self) -> Usage:
        """未绑定单会话 RunBudget 时落入网关级累计总账的后台用量。"""
        return self._gateway_usage

    def _semaphore_for(self, lane: Literal["extract", "dream"]) -> asyncio.Semaphore:
        return self.dream_semaphore if lane == "dream" else self.extract_semaphore

    async def complete(
        self,
        request: ModelRequestInput,
        *,
        slot: str = "fast",
        lane: Literal["extract", "dream"] = "extract",
        budget: RunBudget | None = None,
    ) -> ModelResponse:
        """仅在 HTTP 请求窗口内持有对应通道信号量，完成后把用量计入目标 RunBudget 或网关总账。"""
        effective_req = (
            replace(request, retry_policy=self._retry_policy)
            if request.retry_policy is None
            else request
        )
        sem = self._semaphore_for(lane)
        async with sem:
            response = await complete_stream(open_model_stream(self._model, effective_req, slot=slot))
        if budget is not None:
            budget.record_background(response.usage)
        else:
            self._gateway_usage = add_usage(self._gateway_usage, response.usage)
        return response
