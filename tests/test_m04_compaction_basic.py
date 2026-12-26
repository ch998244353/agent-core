"""M04-L02 验收测试：Tier 1 大输出落盘头尾预览与 Tier 2 安全配对裁切。"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from agent_core.compaction import (
    CompactionConfig,
    ContextCompactor,
    assert_tool_pairing_valid,
    estimate_messages_chars,
)
from agent_core.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    message_from_dict,
)


def _make_tool_turn(idx: int, output_text: str = "ok") -> tuple[ModelResponse, ModelRequest]:
    call_id = f"call_{idx}"
    resp = ModelResponse(
        parts=(
            ToolCallPart(
                tool_call_id=call_id,
                tool_name="read_file",
                args={"path": f"file_{idx}.py"},
            ),
        ),
        finish_reason="tool_call",
    )
    req = ModelRequest(
        parts=(
            ToolReturnPart(
                tool_call_id=call_id,
                tool_name="read_file",
                content=output_text,
            ),
        )
    )
    return resp, req


class TestToolPairingValidator:
    def test_valid_and_orphan_histories_detected(self) -> None:
        resp, req = _make_tool_turn(1, "hello")
        assert_tool_pairing_valid([ModelRequest.user_text("hi"), resp, req])

        # 孤儿调用：缺少紧随的 ToolReturnPart
        with pytest.raises(ValueError, match="unresolved pending ToolCallPart"):
            assert_tool_pairing_valid([ModelRequest.user_text("hi"), resp])

        # 孤儿回执：缺少前置 ToolCallPart
        with pytest.raises(ValueError, match="orphan tool feedback"):
            assert_tool_pairing_valid([ModelRequest.user_text("hi"), req])


class TestTier1ToolResultBudget:
    def test_large_output_persists_with_head_tail_preview_and_is_idempotent(
        self, tmp_path: Path
    ) -> None:
        compactor = ContextCompactor(
            tmp_path / "transcripts",
            tmp_path / "tool_results",
            config=CompactionConfig(
                large_result_char_limit=500,
                tool_result_batch_char_limit=1_200,
                preview_chars=200,
            ),
        )
        head_marker = "START_HEADER_INFO_"
        tail_marker = "_FINAL_TRACEBACK_ROOT_CAUSE"
        huge_output = head_marker + ("X" * 1_500) + tail_marker

        resp, req = _make_tool_turn(1, huge_output)
        original_messages: list[ModelMessage] = [
            ModelRequest.user_text("run tests", system_prompt="SYS"),
            resp,
            req,
        ]

        compacted, changed = compactor.tool_result_budget(original_messages)
        assert changed is True
        # 不可变性：原消息对象保持原样
        assert isinstance(original_messages[-1], ModelRequest)
        assert isinstance(original_messages[-1].parts[0], ToolReturnPart)
        assert original_messages[-1].parts[0].content == huge_output

        assert isinstance(compacted[-1], ModelRequest)
        new_part = compacted[-1].parts[0]
        assert isinstance(new_part, ToolReturnPart)
        assert new_part.content.startswith("<persisted-output>\n")
        assert head_marker in new_part.content
        assert tail_marker in new_part.content
        assert "omitted" in new_part.content

        saved_files = list((tmp_path / "tool_results").glob("*.txt"))
        assert len(saved_files) == 1
        assert saved_files[0].read_text(encoding="utf-8") == huge_output

        # 二次调用幂等：不重复写新文件，也不会嵌套 <persisted-output>
        compacted_again, changed_again = compactor.tool_result_budget(compacted)
        assert changed_again is False
        assert compacted_again[-1] == compacted[-1]
        assert len(list((tmp_path / "tool_results").glob("*.txt"))) == 1

    def test_batch_budget_evicts_largest_results_first_and_sanitizes_call_id(
        self, tmp_path: Path
    ) -> None:
        compactor = ContextCompactor(
            tmp_path / "transcripts",
            tmp_path / "tool_results",
            config=CompactionConfig(
                large_result_char_limit=5_000,  # 单条均未超 5000，但总批次超 1200
                tool_result_batch_char_limit=1_200,
                preview_chars=120,
            ),
        )
        evil_id = "../../escape/evil_call"
        req = ModelRequest(
            parts=(
                ToolReturnPart(tool_call_id="small_1", tool_name="t", content="S" * 100),
                ToolReturnPart(tool_call_id=evil_id, tool_name="t", content="L" * 1_500),
            )
        )
        compacted, changed = compactor.tool_result_budget([req])
        assert changed is True
        assert isinstance(compacted[-1], ModelRequest)
        small_part, big_part = compacted[-1].parts
        assert isinstance(small_part, ToolReturnPart) and small_part.content == "S" * 100
        assert isinstance(big_part, ToolReturnPart) and big_part.content.startswith("<persisted-output>")

        # 确认恶意 call_id 被清洗，文件严格落在 tool_results 目录内
        saved = list((tmp_path / "tool_results").glob("*.txt"))
        assert len(saved) == 1
        assert saved[0].resolve().is_relative_to((tmp_path / "tool_results").resolve())
        assert not (tmp_path / "evil_call.txt").exists()


class TestTier2SnipCompact:
    def test_snip_compact_preserves_tool_pairing_system_prompt_and_active_request(
        self, tmp_path: Path
    ) -> None:
        compactor = ContextCompactor(
            tmp_path / "transcripts",
            tmp_path / "tool_results",
            config=CompactionConfig(
                snip_trigger_messages=20,
                snip_target_messages=10,
                snip_head_messages=2,  # 故意让 head_end=2 精准撞在第一对 ToolCall/ToolReturn 中间！
            ),
        )
        messages: list[ModelMessage] = [
            ModelRequest.user_text("Initial goal", system_prompt="STATIC_SYSTEM_PREFIX"),
        ]
        # 紧接着放 12 对工具调用（24 条），并在中间第 5 轮插入当前诉求
        active_req = "Please fix the race condition in session.py"
        for i in range(12):
            resp, req = _make_tool_turn(i, f"result_{i}_" + ("a" * 80))
            messages.append(resp)
            messages.append(req)
            if i == 4:
                messages.append(ModelRequest.user_text(active_req))
                messages.append(ModelResponse(parts=(TextPart(content="Working on it."),)))

        assert len(messages) == 27
        assert_tool_pairing_valid(messages)

        compacted, transcript_path = compactor.snip_compact(
            messages,
            active_request=active_req,
        )
        assert transcript_path is not None and transcript_path.is_file()
        assert len(compacted) < len(messages)
        # 最关键断言：裁切后的消息 100% 满足工具配对不变量，零孤儿！
        assert_tool_pairing_valid(compacted)

        # 校验原 system_prompt 完整保留在首条请求
        assert isinstance(compacted[0], ModelRequest)
        assert compacted[0].system_prompt == "STATIC_SYSTEM_PREFIX"
        # 校验当前用户诉求被保活
        assert any(
            isinstance(m, ModelRequest)
            and any(isinstance(p, TextPart) and active_req in p.content for p in m.parts)
            for m in compacted
        )
        # 校验归档 JSONL 无损包含全部原始 27 条消息且可反序列化
        archived_lines = transcript_path.read_text(encoding="utf-8").splitlines()
        assert len(archived_lines) == 27
        restored = [message_from_dict(json.loads(line)) for line in archived_lines]
        assert_tool_pairing_valid(restored)
        assert estimate_messages_chars(compacted) < estimate_messages_chars(messages)

    def test_snip_compact_skips_when_already_archived_marker_in_middle(
        self, tmp_path: Path
    ) -> None:
        compactor = ContextCompactor(
            tmp_path / "transcripts",
            tmp_path / "tool_results",
            config=CompactionConfig(
                snip_trigger_messages=10,
                snip_target_messages=6,
                snip_head_messages=2,
            ),
        )
        # 先构造恰好 10 条普通消息执行一次裁切，得到 6 条（head=2, marker=1, tail=3）
        msgs: list[ModelMessage] = [ModelRequest.user_text(f"msg_{i}") for i in range(10)]
        first, path1 = compactor.snip_compact(msgs)
        assert path1 is not None
        assert len(first) == 6
        assert compactor.is_archive_marker(first[2])

        # 构造 6 条消息：[m0, m1, marker, CALL, RETURN, m5]，其中索引 3~4 是一对工具调用
        # 当 trigger=6, target=5, head=2 时，初始 tail_start=4 恰好落在 RETURN 上，
        # 滑移保护将 tail_start 左移为 3，导致中段仅剩 [marker] 一条 -> 必须防死循环跳过！
        resp, req = _make_tool_turn(99, "tail result")
        tricky_history: list[ModelMessage] = [
            first[0],
            first[1],
            first[2],  # 上一轮留下的合法 archive marker
            resp,
            req,
            ModelRequest.user_text("latest user msg"),
        ]
        second, path2 = compactor.snip_compact(
            tricky_history,
            trigger_messages=6,
            target_messages=5,
        )
        assert path2 is None
        assert second == tricky_history
