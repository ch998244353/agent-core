"""M01-U01: 模型单价表与跨厂商统一美元成本核算。

设计要点：
- 统一输入口径：全框架 Usage.input_tokens 表示“总输入 Token 数”（已包含 cache_read_tokens 与 cache_write_tokens），
  因此计费时常规未缓存输入为 max(0, input_tokens - cache_read_tokens - cache_write_tokens)；
- 支持最长前缀匹配（如 claude-sonnet-4-5-20250929 命中 claude-sonnet-4-5）与 YAML 自定义覆写；
- 未知模型优雅返回 None，绝不猜测错误单价误导预算熔断。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..messages import Usage


@dataclass(frozen=True, slots=True)
class ModelPrice:
    """单个模型的每百万 Token 美元单价（USD per 1M tokens）及上下文窗口上限。"""

    input_per_million: float
    output_per_million: float
    cache_read_per_million: float | None = None
    cache_write_per_million: float | None = None
    context_window: int | None = None

    def __post_init__(self) -> None:
        if self.input_per_million < 0 or self.output_per_million < 0:
            raise ValueError("Token prices must be >= 0")
        if self.cache_read_per_million is not None and self.cache_read_per_million < 0:
            raise ValueError("cache_read_per_million must be >= 0")
        if self.cache_write_per_million is not None and self.cache_write_per_million < 0:
            raise ValueError("cache_write_per_million must be >= 0")
        if self.context_window is not None and self.context_window <= 0:
            raise ValueError("context_window must be > 0")


# 内置主流模型参考单价与上下文窗口表（USD / 1M tokens；支持通过 PricingRegistry.from_yaml 随时覆写）
DEFAULT_MODEL_PRICES: dict[str, ModelPrice] = {
    # OpenAI 系列（缓存读通常为 0.5x 或 0.25x / 0.1x，无单独缓存写附加费）
    "gpt-4o": ModelPrice(2.50, 10.00, cache_read_per_million=1.25, context_window=128_000),
    "gpt-4o-mini": ModelPrice(0.15, 0.60, cache_read_per_million=0.075, context_window=128_000),
    "gpt-4.1": ModelPrice(2.00, 8.00, cache_read_per_million=0.50, context_window=1_047_576),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60, cache_read_per_million=0.10, context_window=1_047_576),
    "gpt-4.1-nano": ModelPrice(0.10, 0.40, cache_read_per_million=0.025, context_window=1_047_576),
    "gpt-5": ModelPrice(1.25, 10.00, cache_read_per_million=0.125, context_window=400_000),
    "gpt-5-mini": ModelPrice(0.25, 2.00, cache_read_per_million=0.025, context_window=400_000),
    "gpt-5-nano": ModelPrice(0.05, 0.40, cache_read_per_million=0.005, context_window=400_000),
    "o1": ModelPrice(15.00, 60.00, cache_read_per_million=7.50, context_window=200_000),
    "o3": ModelPrice(2.00, 8.00, cache_read_per_million=0.50, context_window=200_000),
    "o3-mini": ModelPrice(1.10, 4.40, cache_read_per_million=0.55, context_window=200_000),
    "o4-mini": ModelPrice(1.10, 4.40, cache_read_per_million=0.275, context_window=200_000),
    # 嵌入模型（仅计输入 Token）
    "text-embedding-3-small": ModelPrice(0.02, 0.0, context_window=8_191),
    "text-embedding-3-large": ModelPrice(0.13, 0.0, context_window=8_191),
    # Anthropic Claude 系列（标准 5m ephemeral 缓存写 1.25x、缓存读 0.1x）
    "claude-opus-4-6": ModelPrice(15.00, 75.00, cache_read_per_million=1.50, cache_write_per_million=18.75, context_window=200_000),
    "claude-opus-4-5": ModelPrice(15.00, 75.00, cache_read_per_million=1.50, cache_write_per_million=18.75, context_window=200_000),
    "claude-opus-4-1": ModelPrice(15.00, 75.00, cache_read_per_million=1.50, cache_write_per_million=18.75, context_window=200_000),
    "claude-opus-4": ModelPrice(15.00, 75.00, cache_read_per_million=1.50, cache_write_per_million=18.75, context_window=200_000),
    "claude-sonnet-4-6": ModelPrice(3.00, 15.00, cache_read_per_million=0.30, cache_write_per_million=3.75, context_window=200_000),
    "claude-sonnet-4-5": ModelPrice(3.00, 15.00, cache_read_per_million=0.30, cache_write_per_million=3.75, context_window=200_000),
    "claude-sonnet-4": ModelPrice(3.00, 15.00, cache_read_per_million=0.30, cache_write_per_million=3.75, context_window=200_000),
    "claude-3-7-sonnet": ModelPrice(3.00, 15.00, cache_read_per_million=0.30, cache_write_per_million=3.75, context_window=200_000),
    "claude-3-5-sonnet": ModelPrice(3.00, 15.00, cache_read_per_million=0.30, cache_write_per_million=3.75, context_window=200_000),
    "claude-haiku-4-5": ModelPrice(1.00, 5.00, cache_read_per_million=0.10, cache_write_per_million=1.25, context_window=200_000),
    "claude-3-5-haiku": ModelPrice(0.80, 4.00, cache_read_per_million=0.08, cache_write_per_million=1.00, context_window=200_000),
    # DeepSeek 系列
    "deepseek-chat": ModelPrice(0.27, 1.10, cache_read_per_million=0.07, context_window=128_000),
    "deepseek-reasoner": ModelPrice(0.55, 2.19, cache_read_per_million=0.14, context_window=128_000),
    # Gemini 系列
    "gemini-2.5-pro": ModelPrice(1.25, 10.00, cache_read_per_million=0.3125, context_window=1_048_576),
    "gemini-2.5-flash": ModelPrice(0.30, 2.50, cache_read_per_million=0.075, context_window=1_048_576),
    "gemini-2.0-flash": ModelPrice(0.10, 0.40, cache_read_per_million=0.025, context_window=1_048_576),
}

_PREFIX_BOUNDARY_CHARS = frozenset({"-", "_", "@", ":", "."})


def _normalize_model_key(model: str) -> str:
    """规范化模型名：去首尾空白、转小写，并剥离常见 provider/ 或 provider: 前缀。"""
    key = model.strip().lower()
    if "/" in key:
        key = key.rsplit("/", 1)[-1]
    if ":" in key:
        prefix, rest = key.split(":", 1)
        if prefix in {"openai", "anthropic", "deepseek", "google", "gemini", "openrouter", "local"}:
            key = rest
    return key


def _parse_price_entry(raw: Mapping[str, Any]) -> ModelPrice:
    input_price = raw.get("input_per_million", raw.get("input"))
    output_price = raw.get("output_per_million", raw.get("output"))
    if input_price is None or output_price is None:
        raise ValueError("ModelPrice YAML entry requires input_per_million (or input) and output_per_million (or output)")
    cache_read = raw.get("cache_read_per_million", raw.get("cache_read"))
    cache_write = raw.get("cache_write_per_million", raw.get("cache_write"))
    ctx_window = raw.get("context_window")
    return ModelPrice(
        input_per_million=float(input_price),
        output_per_million=float(output_price),
        cache_read_per_million=float(cache_read) if cache_read is not None else None,
        cache_write_per_million=float(cache_write) if cache_write is not None else None,
        context_window=int(ctx_window) if ctx_window is not None else None,
    )


class PricingRegistry:
    """模型价格注册表：支持最长前缀匹配与 YAML 自定义覆写。"""

    def __init__(
        self,
        prices: Mapping[str, ModelPrice] | None = None,
        *,
        include_defaults: bool = True,
    ) -> None:
        self._prices: dict[str, ModelPrice] = {}
        if include_defaults:
            for name, price in DEFAULT_MODEL_PRICES.items():
                self._prices[name.lower()] = price
        if prices:
            for name, price in prices.items():
                self.register(name, price)

    def register(self, model_prefix: str, price: ModelPrice) -> None:
        key = _normalize_model_key(model_prefix)
        if not key:
            raise ValueError("model_prefix must be non-empty")
        self._prices[key] = price

    @classmethod
    def from_yaml(
        cls,
        yaml_text: str,
        *,
        include_defaults: bool = True,
    ) -> PricingRegistry:
        """从 YAML 文本加载价格表并覆写默认配置（支持顶层 models/pricing 节或直接映射）。"""
        raw = yaml.safe_load(yaml_text) or {}
        if not isinstance(raw, Mapping):
            raise ValueError("Pricing YAML root must be a mapping")
        entries = raw.get("models", raw.get("pricing", raw))
        if not isinstance(entries, Mapping):
            raise ValueError("Pricing YAML entries must be a mapping")
        overrides: dict[str, ModelPrice] = {}
        for model_name, entry in entries.items():
            if not isinstance(entry, Mapping):
                raise ValueError(f"Price entry for {model_name!r} must be a mapping")
            overrides[str(model_name)] = _parse_price_entry(entry)
        return cls(prices=overrides, include_defaults=include_defaults)

    @classmethod
    def from_yaml_file(
        cls,
        path: str | Path,
        *,
        include_defaults: bool = True,
    ) -> PricingRegistry:
        return cls.from_yaml(Path(path).read_text(encoding="utf-8"), include_defaults=include_defaults)

    def lookup(self, model: str) -> ModelPrice | None:
        """按精确匹配 -> 最长边界前缀匹配查找模型单价，未知模型返回 None。"""
        if not model or not model.strip():
            return None
        key = _normalize_model_key(model)
        exact = self._prices.get(key)
        if exact is not None:
            return exact

        best_key: str | None = None
        best_price: ModelPrice | None = None
        for prefix, price in self._prices.items():
            if not key.startswith(prefix):
                continue
            # 要求前缀后紧跟分隔符边界，避免 gpt-4 误匹配 gpt-4o 或自定义前缀串台
            if len(key) > len(prefix) and key[len(prefix)] not in _PREFIX_BOUNDARY_CHARS:
                continue
            if best_key is None or len(prefix) > len(best_key):
                best_key = prefix
                best_price = price
        return best_price

    def calculate_cost(self, model: str, usage: Usage) -> float | None:
        """基于归一化总输入口径计算本次调用的美元成本（精确到 6 位小数）。"""
        price = self.lookup(model)
        if price is None:
            return None

        cache_read = max(0, usage.cache_read_tokens)
        cache_write = max(0, usage.cache_write_tokens)
        uncached_input = max(0, usage.input_tokens - cache_read - cache_write)
        output_tokens = max(0, usage.output_tokens)

        cache_read_rate = (
            price.cache_read_per_million
            if price.cache_read_per_million is not None
            else price.input_per_million
        )
        cache_write_rate = (
            price.cache_write_per_million
            if price.cache_write_per_million is not None
            else price.input_per_million
        )

        total_usd = (
            uncached_input * price.input_per_million
            + cache_read * cache_read_rate
            + cache_write * cache_write_rate
            + output_tokens * price.output_per_million
        ) / 1_000_000.0
        return round(total_usd, 6)


DEFAULT_PRICING_REGISTRY = PricingRegistry()


def calculate_cost(
    model: str,
    usage: Usage,
    *,
    registry: PricingRegistry | None = None,
) -> float | None:
    """使用指定或默认价格注册表核算单次模型调用的美元成本。"""
    active = registry if registry is not None else DEFAULT_PRICING_REGISTRY
    return active.calculate_cost(model, usage)


def resolve_context_window(
    model: str,
    *,
    registry: PricingRegistry | None = None,
    default: int = 128_000,
) -> int:
    """解析目标模型的上下文窗口大小（未知或未配置时优雅回退 default）。"""
    active = registry if registry is not None else DEFAULT_PRICING_REGISTRY
    price = active.lookup(model)
    if price is not None and price.context_window is not None:
        return price.context_window
    return default
