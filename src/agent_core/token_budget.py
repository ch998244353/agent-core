"""L3 锚定单调 Token 预算器（TokenBudgetEstimator）。

设计原则（对照 02 第四节）：
- 基于 ModelPrice.context_window（支持 context_window_override 压测/定制覆盖）计算 usable_tokens；
- Tier 1 真实锚定：每次模型正常收口（usage.input_tokens > 0）时在 len(sent_messages) 处锚定真实输入，
  并首轮缓存 measured_fixed_overhead（精准捕获系统提示词 + 全部工具 Schema 的真实服务端消耗）；
- (provider, model, system_hash, tools_digest) 变更时同时失效锚点与 measured_fixed_overhead；
  compaction / context_edit / branch_switch / clear 仅失效锚点；
- Tier 2 单调估算：cjk / 1.5 + other / 3.5 + 1600 * images（彻底修复 B5 base64 虚爆）；
- 不可压缩底线守卫：防止系统提示词 + 工具表占比过高时陷入死循环无效压缩。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import math
from typing import Any

from .messages import (
    ImagePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
)
from .models.base import ToolSchema
from .models.pricing import DEFAULT_PRICING_REGISTRY, PricingRegistry, resolve_context_window


def _text_tokens_float(text: str) -> float:
    if not text:
        return 0.0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf")
    other = len(text) - cjk
    return cjk / 1.5 + other / 3.5


def estimate_message_tokens(message: ModelMessage) -> int:
    """单调估算单条强类型消息的 Token 体量（图片固定 1600 tokens，绝不按 base64 原文长度计算）。"""
    tokens = 4.0
    if isinstance(message, ModelRequest):
        if message.system_prompt:
            tokens += _text_tokens_float(message.system_prompt)
        for part in message.parts:
            if isinstance(part, TextPart):
                tokens += _text_tokens_float(part.content)
            elif isinstance(part, ImagePart):
                tokens += 1600.0
            elif isinstance(part, ToolReturnPart):
                tokens += _text_tokens_float(part.tool_name) + 8.0
                if isinstance(part.content, str):
                    tokens += _text_tokens_float(part.content)
                else:
                    for block in part.content:
                        if isinstance(block, TextPart):
                            tokens += _text_tokens_float(block.content)
                        else:
                            tokens += 1600.0
            elif isinstance(part, RetryPart):
                tokens += _text_tokens_float(part.content) + 8.0
    elif isinstance(message, ModelResponse):
        for part in message.parts:
            if isinstance(part, (TextPart, ThinkingPart)):
                tokens += _text_tokens_float(part.content)
            elif isinstance(part, ToolCallPart):
                raw = (
                    part.raw_args
                    if part.raw_args is not None
                    else json.dumps(part.args, ensure_ascii=False)
                )
                tokens += _text_tokens_float(part.tool_name) + _text_tokens_float(raw) + 8.0
    return math.ceil(tokens)


def estimate_messages_tokens(messages: Sequence[ModelMessage]) -> int:
    """单调估算整段消息历史的 Token 体量。"""
    return sum(estimate_message_tokens(msg) for msg in messages)


def estimate_tool_schemas_tokens(tools: Sequence[ToolSchema]) -> int:
    """估算工具 Schema 列表占用的固定 Token 开销（tool_schemas_chars / 2.8）。"""
    if not tools:
        return 0
    total_chars = sum(
        len(t.name) + len(t.description) + len(json.dumps(t.parameters, ensure_ascii=False))
        for t in tools
    )
    return math.ceil(total_chars / 2.8)


@dataclass(frozen=True, slots=True)
class TokenBudgetSnapshot:
    """某时刻上下文窗口预算的只读诊断快照。"""

    model: str
    context_window: int
    output_reserve_tokens: int
    usable_tokens: int
    measured_input_tokens: int
    unmeasured_est_tokens: int
    total_estimated_tokens: int
    fill_ratio: float
    anchor_valid: bool
    fixed_overhead_tokens: int
    fixed_overhead_warning: bool
    non_compactable_tokens: int
    reclaimable_tokens: int
    effective_target_tokens: int

    @property
    def input_token_estimate(self) -> tuple[int, int]:
        """直接对接 ModelRequestInput.input_token_estimate 的 (measured, unmeasured_est) 二元组。"""
        return (self.measured_input_tokens, self.unmeasured_est_tokens)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "context_window": self.context_window,
            "output_reserve_tokens": self.output_reserve_tokens,
            "usable_tokens": self.usable_tokens,
            "measured_input_tokens": self.measured_input_tokens,
            "unmeasured_est_tokens": self.unmeasured_est_tokens,
            "total_estimated_tokens": self.total_estimated_tokens,
            "fill_ratio": round(self.fill_ratio, 4),
            "anchor_valid": self.anchor_valid,
            "fixed_overhead_tokens": self.fixed_overhead_tokens,
            "fixed_overhead_warning": self.fixed_overhead_warning,
            "non_compactable_tokens": self.non_compactable_tokens,
            "reclaimable_tokens": self.reclaimable_tokens,
            "effective_target_tokens": self.effective_target_tokens,
        }


class TokenBudgetEstimator:
    """锚定单调 Token 预算器：Tier 1 真实输入锚定 + Tier 2 单调增量估算 + 不可压缩底线守卫。"""

    def __init__(
        self,
        *,
        pricing: PricingRegistry | None = None,
        context_window_override: int | None = None,
        output_reserve_tokens: int = 4_096,
        default_context_window: int = 128_000,
    ) -> None:
        if context_window_override is not None and context_window_override <= 0:
            raise ValueError("context_window_override must be > 0")
        if output_reserve_tokens < 0:
            raise ValueError("output_reserve_tokens must be >= 0")
        self._pricing = pricing if pricing is not None else DEFAULT_PRICING_REGISTRY
        self._context_window_override = context_window_override
        self._output_reserve_tokens = output_reserve_tokens
        self._default_context_window = default_context_window

        # Tier 1 锚点状态
        self._anchor_measured_input: int = 0
        self._anchor_msg_count: int = 0
        self._anchor_tag: tuple[str, str, str, str] | None = None
        self._anchor_valid: bool = False
        self._measured_fixed_overhead: int | None = None
        self._fixed_overhead_tag: tuple[str, str, str, str] | None = None

    @property
    def context_window_override(self) -> int | None:
        return self._context_window_override

    @property
    def output_reserve_tokens(self) -> int:
        return self._output_reserve_tokens

    @property
    def anchor_valid(self) -> bool:
        return self._anchor_valid

    @property
    def measured_fixed_overhead(self) -> int | None:
        return self._measured_fixed_overhead

    def resolve_window(self, model: str) -> tuple[int, int, int]:
        """返回 `(context_window, effective_output_reserve, usable_tokens)`。"""
        window = (
            self._context_window_override
            if self._context_window_override is not None
            else resolve_context_window(
                model,
                registry=self._pricing,
                default=self._default_context_window,
            )
        )
        # 在压测小窗口 override 下避免 output_reserve 吃光整个窗口
        eff_reserve = min(self._output_reserve_tokens, max(256, window // 4))
        usable = max(256, window - eff_reserve)
        return window, eff_reserve, usable

    def record_measured(
        self,
        usage: Usage,
        *,
        sent_messages: Sequence[ModelMessage],
        provider: str = "",
        model: str = "",
        system_hash: str = "",
        tools_digest: str = "",
    ) -> None:
        """在模型正常收口（state=='complete' 且 input_tokens > 0）后锚定真实服务端输入消耗。"""
        if usage.input_tokens <= 0:
            return
        tag = (provider, model, system_hash, tools_digest)
        if self._fixed_overhead_tag != tag:
            self._measured_fixed_overhead = None
            self._fixed_overhead_tag = tag
        self._anchor_measured_input = usage.input_tokens
        self._anchor_msg_count = len(sent_messages)
        self._anchor_tag = tag
        self._anchor_valid = True
        if self._measured_fixed_overhead is None:
            est_msgs = estimate_messages_tokens(sent_messages)
            self._measured_fixed_overhead = max(0, usage.input_tokens - est_msgs)

    def invalidate_anchor(self, *, invalidate_fixed_overhead: bool = False) -> None:
        """在 compaction / context_edit / branch_switch / clear 后失效 Tier 1 锚点。"""
        self._anchor_valid = False
        self._anchor_measured_input = 0
        self._anchor_msg_count = 0
        if invalidate_fixed_overhead:
            self._measured_fixed_overhead = None
            self._fixed_overhead_tag = None

    def reset(self) -> None:
        """彻底重置锚点与固定开销缓存（用于 /clear 或切换模型）。"""
        self.invalidate_anchor(invalidate_fixed_overhead=True)
        self._anchor_tag = None

    def estimate(
        self,
        messages: Sequence[ModelMessage],
        *,
        model: str = "",
        provider: str = "",
        system_hash: str = "",
        tools_digest: str = "",
        tools: Sequence[ToolSchema] = (),
    ) -> TokenBudgetSnapshot:
        """计算当前消息历史与工具集的完整上下文预算快照。"""
        window, eff_reserve, usable = self.resolve_window(model)
        tag = (provider, model, system_hash, tools_digest)

        # (provider, model, system_hash, tools_digest) 任一变化时同时失效锚点与固定开销缓存
        if self._fixed_overhead_tag is not None and self._fixed_overhead_tag != tag:
            self._anchor_valid = False
            self._measured_fixed_overhead = None
            self._fixed_overhead_tag = None

        fixed_overhead = (
            self._measured_fixed_overhead
            if self._measured_fixed_overhead is not None
            else estimate_tool_schemas_tokens(tools)
        )

        anchor_usable = (
            self._anchor_valid
            and self._anchor_tag == tag
            and len(messages) >= self._anchor_msg_count
            and self._anchor_msg_count > 0
        )

        if anchor_usable:
            measured = self._anchor_measured_input
            unmeasured = estimate_messages_tokens(messages[self._anchor_msg_count :])
            total = measured + unmeasured
        else:
            measured = 0
            msg_tokens = estimate_messages_tokens(messages)
            unmeasured = fixed_overhead + msg_tokens
            total = unmeasured

        fill_ratio = total / usable if usable > 0 else 1.0
        fixed_warning = fixed_overhead > (0.50 * usable)

        # 计算不可压缩底线与可回收对话量
        sys_tokens = 0
        if messages and isinstance(messages[0], ModelRequest) and messages[0].system_prompt:
            sys_tokens = math.ceil(_text_tokens_float(messages[0].system_prompt))
        non_compactable = fixed_overhead + sys_tokens
        reclaimable = max(0, total - non_compactable)
        effective_target = max(
            int(0.55 * usable),
            non_compactable + int(0.15 * usable),
        )

        return TokenBudgetSnapshot(
            model=model,
            context_window=window,
            output_reserve_tokens=eff_reserve,
            usable_tokens=usable,
            measured_input_tokens=measured,
            unmeasured_est_tokens=unmeasured,
            total_estimated_tokens=total,
            fill_ratio=fill_ratio,
            anchor_valid=anchor_usable,
            fixed_overhead_tokens=fixed_overhead,
            fixed_overhead_warning=fixed_warning,
            non_compactable_tokens=non_compactable,
            reclaimable_tokens=reclaimable,
            effective_target_tokens=effective_target,
        )

    @staticmethod
    def should_trigger_proactive_compaction(
        snapshot: TokenBudgetSnapshot,
        *,
        trigger_ratio: float = 0.80,
    ) -> bool:
        """判定是否满足宽滞回主动 Tier 4 压缩条件（带不可压缩底线守卫）。"""
        min_reclaimable = min(4_000, max(512, int(0.25 * snapshot.usable_tokens)))
        return (
            snapshot.fill_ratio >= trigger_ratio
            and snapshot.reclaimable_tokens >= min_reclaimable
        )
