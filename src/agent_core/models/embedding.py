"""L2 独立向量嵌入协议（EmbeddingProvider）与轻量 OpenAI 兼容实现。

职责边界：
- 仅复用既有 openai.AsyncOpenAI，零新增第三方依赖；
- 发往远端前强制执行 redact_secrets() 脱敏，防止凭据外泄；
- 输出 L2 归一化单位向量，并对接 PricingRegistry 计算本次向量化美元成本。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
from typing import Any, Protocol, runtime_checkable

from openai import AsyncOpenAI

from ..messages import Usage
from ..redaction import redact_secrets
from .pricing import DEFAULT_PRICING_REGISTRY, PricingRegistry, calculate_cost


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """单次批量向量化结果（已做 L2 归一化）。"""

    vectors: tuple[tuple[float, ...], ...]
    model: str
    dims: int
    usage: Usage


@runtime_checkable
class EmbeddingProvider(Protocol):
    """独立于对话大模型的轻量向量嵌入协议。"""

    @property
    def model(self) -> str: ...

    @property
    def dims(self) -> int: ...

    async def embed(self, texts: Sequence[str]) -> EmbeddingResult: ...


def l2_normalize(vec: Sequence[float]) -> tuple[float, ...]:
    """将任意浮点向量 L2 归一化为单位向量（零向量原样返回）。"""
    floats = [float(x) for x in vec]
    norm_sq = math.sumprod(floats, floats)
    if norm_sq <= 0.0:
        return tuple(floats)
    inv = 1.0 / math.sqrt(norm_sq)
    return tuple(x * inv for x in floats)


class OpenAIEmbeddingProvider:
    """基于 AsyncOpenAI 的 512 维 L2 归一化嵌入提供者。"""

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        dims: int = 512,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 15.0,
        pricing: PricingRegistry | None = None,
        client: Any | None = None,
    ) -> None:
        if dims <= 0:
            raise ValueError("dims must be > 0")
        self._model = model
        self._dims = dims
        self._pricing = pricing if pricing is not None else DEFAULT_PRICING_REGISTRY
        self._client = (
            client
            if client is not None
            else AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=1, timeout=timeout)
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def dims(self) -> int:
        return self._dims

    async def aclose(self) -> None:
        close_fn = getattr(self._client, "aclose", None) or getattr(self._client, "close", None)
        if close_fn is not None:
            res = close_fn()
            if hasattr(res, "__await__"):
                await res

    async def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        if not texts:
            return EmbeddingResult(vectors=(), model=self._model, dims=self._dims, usage=Usage())
        # 5 大强制脱敏拦截点之一：外发嵌入请求前先脱敏
        sanitized = [redact_secrets(t) for t in texts]
        kwargs: dict[str, Any] = {"model": self._model, "input": sanitized}
        if self._dims:
            kwargs["dimensions"] = self._dims
        resp = await self._client.embeddings.create(**kwargs)
        data_items = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
        vectors = tuple(l2_normalize(item.embedding) for item in data_items)
        raw_usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or getattr(raw_usage, "total_tokens", 0) or 0)
        base_usage = Usage(input_tokens=prompt_tokens)
        cost = calculate_cost(self._model, base_usage, registry=self._pricing)
        usage = Usage(input_tokens=prompt_tokens, cost_usd=cost)
        actual_dims = len(vectors[0]) if vectors else self._dims
        return EmbeddingResult(vectors=vectors, model=self._model, dims=actual_dims, usage=usage)
