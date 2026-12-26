"""M04-L04 验收测试：推理模型 max_tokens 超长截断自愈与思考降档状态机。"""

from __future__ import annotations

from agent_core.compaction import (
    LengthRecoveryConfig,
    LengthRecoveryState,
    has_reasoning_pressure,
    lower_reasoning_effort,
    restore_outer_whitespace,
)
from agent_core.messages import (
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    Usage,
)


class TestReasoningEffortAndWhitespaceHelpers:
    def test_lower_reasoning_effort_steps_down_cleanly(self) -> None:
        assert lower_reasoning_effort("high") == "medium"
        assert lower_reasoning_effort("medium") == "low"
        assert lower_reasoning_effort("low") is None
        assert lower_reasoning_effort(None) is None

    def test_has_reasoning_pressure_detects_effort_thinking_and_tokens(self) -> None:
        plain = ModelResponse(parts=(TextPart(content=""),), finish_reason="length")
        assert has_reasoning_pressure("high", plain) is True
        assert has_reasoning_pressure("low", plain) is False
        assert has_reasoning_pressure(None, plain) is False

        with_thinking = ModelResponse(
            parts=(ThinkingPart(content="deep thoughts..."),),
            finish_reason="length",
        )
        assert has_reasoning_pressure("low", with_thinking) is True

        with_usage = ModelResponse(
            parts=(TextPart(content=""),),
            finish_reason="length",
            usage=Usage(output_tokens=4096, reasoning_tokens=4096),
        )
        assert has_reasoning_pressure(None, with_usage) is True

    def test_restore_outer_whitespace_preserves_indentation_and_newlines(self) -> None:
        assert restore_outer_whitespace("line2", "\n    line2\n") == "\n    line2\n"
        assert restore_outer_whitespace("hello", "hello") == "hello"


class TestLengthRecoveryStateMachine:
    def test_multi_segment_text_truncation_joins_seamlessly(self) -> None:
        state = LengthRecoveryState(LengthRecoveryConfig(max_recoveries=3, tail_anchor_chars=64))

        seg1 = ModelResponse(parts=(TextPart(content="Part 1:\n"),), finish_reason="length")
        d1 = state.record_truncation(seg1, effective_effort="medium")
        assert d1.kind == "text"
        assert d1.should_retry is True
        assert d1.persist_assistant is True
        assert d1.continues_visible is True
        assert "Part 1:" in d1.recovery_prompt
        assert d1.next_effort_override is None

        seg2 = ModelResponse(parts=(TextPart(content="    indented line 2\n"),), finish_reason="length")
        d2 = state.record_truncation(seg2, effective_effort="medium")
        assert d2.kind == "text"
        assert d2.attempt == 2
        assert "indented line 2" in d2.recovery_prompt

        final_joined = state.join_with_final("Part 3 done.", "    Part 3 done.\n")
        assert final_joined == "Part 1:\n    indented line 2\n    Part 3 done."

        state.reset()
        assert state.has_parts is False
        assert state.attempts == 0

    def test_empty_reasoning_exhaustion_lowers_effort_and_preserves_mid_chain_anchor(self) -> None:
        state = LengthRecoveryState(LengthRecoveryConfig(max_recoveries=3))

        # 第 1 次：思考吃光配额、正文全空 -> 降档 high -> medium，且不把空回复写进历史
        empty_high = ModelResponse(
            parts=(ThinkingPart(content="thinking way too much..."),),
            finish_reason="length",
        )
        d1 = state.record_truncation(empty_high, effective_effort="high")
        assert d1.kind == "empty"
        assert d1.should_retry is True
        assert d1.persist_assistant is False
        assert d1.continues_visible is False
        assert d1.next_effort_override == "medium"
        assert state.take_effort_override() == "medium"
        assert state.take_effort_override() is None  # 一次性消费

        # 第 2 次：写出一半正文后又截断
        partial_mid = ModelResponse(
            parts=(TextPart(content="Step A complete.\n"),),
            finish_reason="length",
        )
        d2 = state.record_truncation(partial_mid, effective_effort="medium")
        assert d2.kind == "text"
        assert d2.continues_visible is True

        # 第 3 次：续写中途突然又因思考耗尽吐空气 -> 降档 medium -> low，且必须保住 Step A 锚点！
        empty_mid = ModelResponse(
            parts=(ThinkingPart(content="stuck thinking again..."),),
            finish_reason="length",
        )
        d3 = state.record_truncation(empty_mid, effective_effort="medium")
        assert d3.kind == "empty"
        assert d3.persist_assistant is False
        assert d3.continues_visible is True
        assert d3.next_effort_override == "low"
        assert "Step A complete." in d3.recovery_prompt
        assert "brief" in d3.recovery_prompt.lower()

        # 第 4 次：超过 max_recoveries=3 优雅止损
        over_limit = ModelResponse(parts=(TextPart(content="Step B tail"),), finish_reason="length")
        d4 = state.record_truncation(over_limit, effective_effort="low")
        assert d4.should_retry is False
        assert d4.action == "exhausted"
        final_text, tail_note = state.join_with_terminal("[Truncated: max recoveries reached]")
        assert "Step A complete." in final_text
        assert "Step B tail" in final_text
        assert "[Truncated: max recoveries reached]" in tail_note

    def test_truncated_tool_call_clears_prose_chain_and_lowers_effort_on_repeat(self) -> None:
        state = LengthRecoveryState(LengthRecoveryConfig(max_recoveries=3))

        # 先累积一段正文，再遇到截断的工具调用 -> 正文链必须清空防串台
        state.record_truncation(
            ModelResponse(parts=(TextPart(content="Draft text"),), finish_reason="length"),
            effective_effort="high",
        )
        assert state.has_parts is True

        trunc_tool = ModelResponse(
            parts=(
                ThinkingPart(content="planning huge edit..."),
                ToolCallPart(tool_call_id="call_cut", tool_name="write_file", args={"path": "a.py"}),
            ),
            finish_reason="length",
        )
        d2 = state.record_truncation(trunc_tool, effective_effort="high")
        assert d2.kind == "tool_call"
        assert d2.should_retry is True
        assert d2.continues_visible is False
        assert state.has_parts is False  # 文本链已清空
        assert "write_file" in d2.recovery_prompt
        assert d2.next_effort_override == "medium"  # 第 2 次且存在推理压力 -> 自动降档
