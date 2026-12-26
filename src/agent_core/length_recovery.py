"""L3 推理模型 max_tokens 超长截断自愈状态机（从 compaction.py 抽离以理顺 L3→L4a 分层）。

说明：`compaction.py` 继续完整重导出本模块全部公开符号，保证既有导入与 `tests/test_m04_length_recovery.py` 100% 兼容。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from .messages import ModelResponse
from .models.base import ReasoningEffort

LengthRecoveryKind = Literal["text", "empty", "tool_call"]

_LOW_REASONING_EFFORTS: frozenset[str] = frozenset({"", "none", "minimal", "minimum", "low"})


@dataclass(frozen=True, slots=True)
class LengthRecoveryConfig:
    """推理模型 finish_reason='length' 超长截断自愈配置（不可变）。"""

    enabled: bool = True
    max_recoveries: int = 3
    tail_anchor_chars: int = 240

    def __post_init__(self) -> None:
        if self.max_recoveries < 0:
            raise ValueError("max_recoveries must be >= 0")
        if self.tail_anchor_chars < 32:
            raise ValueError("tail_anchor_chars must be >= 32")


def has_reasoning_pressure(
    effort: ReasoningEffort | str | None,
    response: ModelResponse,
) -> bool:
    """判断本次截断是否大概率由高档推理思考或大量 ThinkingPart 吃光 max_tokens 引起。"""
    normalized = effort.strip().lower() if isinstance(effort, str) else ""
    if normalized and normalized not in _LOW_REASONING_EFFORTS:
        return True
    return bool(response.thinking.strip() or response.usage.reasoning_tokens > 0)


def lower_reasoning_effort(effort: ReasoningEffort | str | None) -> ReasoningEffort | None:
    """将推理强度逐级降档（high -> medium -> low -> None），为正文或工具参数腾出输出预算。"""
    normalized = effort.strip().lower() if isinstance(effort, str) else ""
    match normalized:
        case "high":
            return "medium"
        case "medium":
            return "low"
        case _:
            return None


def restore_outer_whitespace(content: str, original: str | None) -> str:
    """还原分片原始的前导/尾随空白与换行，确保多段截断续写拼接时不粘连错位。"""
    if not original:
        return content
    leading_size = len(original) - len(original.lstrip())
    trailing_size = len(original) - len(original.rstrip())
    leading = original[:leading_size]
    trailing = original[-trailing_size:] if trailing_size else ""
    return f"{leading}{content}{trailing}"


def build_text_continuation_prompt(
    accumulated_text: str,
    *,
    tail_anchor_chars: int = 240,
    brief_reasoning: bool = False,
) -> str:
    """构造正文截断续写提示：附上末尾锚点，指令模型从断点无缝接着写而不重头重复。"""
    anchor = accumulated_text[-tail_anchor_chars:] if accumulated_text else ""
    brevity_note = (
        "Keep internal reasoning very brief so the output budget goes to visible text. "
        if brief_reasoning
        else ""
    )
    return (
        "Your previous response was cut off because it hit the output token limit (finish_reason='length'). "
        f"{brevity_note}"
        "Continue directly from where you stopped without repeating earlier text or restarting.\n\n"
        f"Already delivered tail anchor:\n<<<\n{anchor}\n>>>"
    )


def build_empty_length_recovery_prompt() -> str:
    """构造思考耗尽导致正文全空时的重试提示：引导精简内部思考、直出核心答案。"""
    return (
        "Your previous turn exhausted the output token limit during internal reasoning before producing "
        "any visible answer. Keep your reasoning brief and provide a clear, direct response now."
    )


def build_truncated_tool_call_recovery_prompt(
    tool_names: Sequence[str],
    *,
    partial_content: str = "",
) -> str:
    """构造工具调用因超限截断被拒跑后的恢复提示。"""
    names = ", ".join(tool_names) if tool_names else "unknown"
    prefix = (
        "Your previous turn hit the output token limit (finish_reason='length') while emitting tool call(s) "
        f"[{names}], so none of them were executed to avoid running truncated arguments. "
        "Please re-issue the tool call(s) concisely with complete, valid JSON arguments."
    )
    if partial_content.strip():
        return f"{prefix}\n\nNote: partial visible text before the truncated call was already shown."
    return prefix


@dataclass(frozen=True, slots=True)
class LengthRecoveryDecision:
    """LengthRecoveryState 对单次 finish_reason='length' 截断给出的结构化动作决策。"""

    kind: LengthRecoveryKind
    should_retry: bool
    persist_assistant: bool
    recovery_prompt: str
    continues_visible: bool
    next_effort_override: ReasoningEffort | None
    attempt: int
    max_recoveries: int
    action: str


@dataclass(slots=True)
class LengthRecoveryState:
    """单条不间断 `finish_reason='length'` 截断续写链的有界状态机。

    一旦模型正常收官、进入工具执行或收到用户 Steering 插话，主循环必须立刻调用 reset() 清空。
    """

    config: LengthRecoveryConfig = field(default_factory=LengthRecoveryConfig)
    parts: list[str] = field(default_factory=list)
    attempts: int = 0
    next_effort_override: ReasoningEffort | None = None

    @property
    def has_parts(self) -> bool:
        return bool(self.parts)

    @property
    def recovered_text(self) -> str:
        return "".join(self.parts).strip() if self.parts else ""

    def reset(self) -> None:
        self.parts.clear()
        self.attempts = 0
        self.next_effort_override = None

    def take_effort_override(self) -> ReasoningEffort | None:
        override = self.next_effort_override
        self.next_effort_override = None
        return override

    def join_with_final(self, final_text: str, original_content: str | None = None) -> str:
        if not self.parts:
            return final_text
        tail = (
            restore_outer_whitespace(final_text, original_content)
            if original_content is not None
            else final_text
        )
        return ("".join(self.parts) + tail).strip()

    def join_with_terminal(self, terminal_content: str) -> tuple[str, str]:
        terminal_tail = f"\n\n{terminal_content.lstrip()}"
        final_content = ("".join(self.parts).rstrip() + terminal_tail).strip()
        return final_content, terminal_tail

    def record_truncation(
        self,
        response: ModelResponse,
        *,
        effective_effort: ReasoningEffort | None = None,
    ) -> LengthRecoveryDecision:
        original_text = response.text
        clean_text = original_text.strip()
        has_visible = bool(clean_text)

        if not self.config.enabled or self.attempts >= self.config.max_recoveries:
            if not response.tool_calls and has_visible:
                self.parts.append(restore_outer_whitespace(clean_text, original_text))
            kind: LengthRecoveryKind = (
                "tool_call" if response.tool_calls else ("text" if has_visible else "empty")
            )
            return LengthRecoveryDecision(
                kind=kind,
                should_retry=False,
                persist_assistant=has_visible,
                recovery_prompt="",
                continues_visible=bool(self.parts),
                next_effort_override=None,
                attempt=self.attempts,
                max_recoveries=self.config.max_recoveries,
                action="exhausted",
            )

        self.attempts += 1

        if response.tool_calls:
            self.parts.clear()
            tool_names = [tc.tool_name for tc in response.tool_calls if tc.tool_name]
            prompt = build_truncated_tool_call_recovery_prompt(
                tool_names,
                partial_content=clean_text,
            )
            if self.attempts >= 2 and has_reasoning_pressure(effective_effort, response):
                self.next_effort_override = lower_reasoning_effort(effective_effort)
            return LengthRecoveryDecision(
                kind="tool_call",
                should_retry=True,
                persist_assistant=has_visible,
                recovery_prompt=prompt,
                continues_visible=False,
                next_effort_override=self.next_effort_override,
                attempt=self.attempts,
                max_recoveries=self.config.max_recoveries,
                action="retrying_tool_call",
            )

        if has_visible:
            self.parts.append(restore_outer_whitespace(clean_text, original_text))
            prompt = build_text_continuation_prompt(
                "".join(self.parts),
                tail_anchor_chars=self.config.tail_anchor_chars,
            )
            return LengthRecoveryDecision(
                kind="text",
                should_retry=True,
                persist_assistant=True,
                recovery_prompt=prompt,
                continues_visible=True,
                next_effort_override=None,
                attempt=self.attempts,
                max_recoveries=self.config.max_recoveries,
                action="continuing_text",
            )

        if has_reasoning_pressure(effective_effort, response):
            self.next_effort_override = lower_reasoning_effort(effective_effort)

        if self.recovered_text:
            prompt = build_text_continuation_prompt(
                "".join(self.parts),
                tail_anchor_chars=self.config.tail_anchor_chars,
                brief_reasoning=True,
            )
            continues_visible = True
        else:
            prompt = build_empty_length_recovery_prompt()
            continues_visible = False

        return LengthRecoveryDecision(
            kind="empty",
            should_retry=True,
            persist_assistant=False,
            recovery_prompt=prompt,
            continues_visible=continues_visible,
            next_effort_override=self.next_effort_override,
            attempt=self.attempts,
            max_recoveries=self.config.max_recoveries,
            action=f"retrying_empty_effort={self.next_effort_override}",
        )
