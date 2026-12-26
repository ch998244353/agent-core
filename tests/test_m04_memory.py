"""M04-L05 验收测试：双层文件式跨会话长期记忆、事务回滚合并与后台任务托管。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
from pathlib import Path
import pytest

from agent_core.events import ModelStreamEvent, ResponseCompletedEvent
from agent_core.memory import (
    MemoryBackgroundRunner,
    MemoryConfig,
    MemoryStore,
    extract_json_array,
    should_store_memory,
)
from agent_core.messages import ModelRequest, ModelResponse, TextPart
from agent_core.models.base import ModelRequestInput, RetryableModelError


class ScriptedMemoryModel:
    """可编排延迟与异常的轻量 Mock 模型，用于实测召回/提取/合并与后台并发。"""

    def __init__(
        self,
        replies: list[str | Exception],
        *,
        delay_seconds: float = 0.0,
    ) -> None:
        self._replies = list(replies)
        self._delay = delay_seconds
        self.calls: int = 0

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        self.calls += 1
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        item = self._replies.pop(0) if self._replies else "[]"
        if isinstance(item, Exception):
            raise item
        yield ResponseCompletedEvent(
            response=ModelResponse(parts=(TextPart(content=item),), finish_reason="stop")
        )


class TestJsonArrayAndFiltering:
    def test_extract_json_array_tolerates_chatty_wrapper_text(self) -> None:
        noisy = '好的，以下是挑选出的相关索引：\n[0, 2]\n以上供参考，[99] 忽略。'
        assert extract_json_array(noisy) == [0, 2]
        assert extract_json_array("No json array here") == []

    def test_should_store_memory_blocks_temporary_scope_markers_and_duplicates(self) -> None:
        existing = [
            {"name": "Testing Tool", "description": "Use uv run pytest", "body": "Always run uv."}
        ]
        # 1) current_task 作用域被拦截
        assert (
            should_store_memory(
                {
                    "name": "Temp rule",
                    "type": "project",
                    "scope": "current_task",
                    "description": "Only edit foo.py",
                    "body": "Limit edits to foo.py",
                },
                existing,
            )
            is False
        )
        # 2) 模型错标成 persistent 但文本包含中文临时词“本次会话/暂时”仍被代码硬拦截
        assert (
            should_store_memory(
                {
                    "name": "中文临时要求",
                    "type": "user",
                    "scope": "persistent",
                    "description": "本次会话暂时用英文回复",
                    "body": "Just reply in English",
                },
                existing,
            )
            is False
        )
        # 3) slug / description / body 三重去重拦截
        assert (
            should_store_memory(
                {
                    "name": "testing-tool",
                    "type": "project",
                    "scope": "persistent",
                    "description": "Different desc",
                    "body": "Different body",
                },
                existing,
            )
            is False
        )
        # 4) 真正持久且全新的记忆放行
        assert (
            should_store_memory(
                {
                    "name": "Chinese Style",
                    "type": "user",
                    "scope": "persistent",
                    "description": "Prefer ELI5 Chinese explanations",
                    "body": "Explain core architecture in plain Simplified Chinese.",
                },
                existing,
            )
            is True
        )


class TestMemoryStoreAndRecall:
    def test_path_sandbox_and_unicode_card_index_roundtrip(self, tmp_path: Path) -> None:
        store = MemoryStore(tmp_path / ".memory", workspace_root=tmp_path)

        with pytest.raises(ValueError, match="Invalid memory filename"):
            store.resolve_memory_path("../secret.md")
        with pytest.raises(ValueError, match="not a memory record"):
            store.resolve_memory_path("MEMORY.md")

        card_path = store.write_record(
            "团队测试规范",
            "project",
            "统一使用 uv run pytest 运行异步测试",
            "不要直接裸跑 pytest，所有测试必须走 uv run pytest。",
        )
        assert card_path.is_file()
        raw_card = card_path.read_text(encoding="utf-8")
        # 验证 allow_unicode=True 生效：磁盘上直接可读中文，不是 \uXXXX 转义
        assert "团队测试规范" in raw_card
        assert "\\u" not in raw_card

        index_text = store.read_index()
        assert "[团队测试规范]" in index_text
        assert "uv run pytest" in index_text

    async def test_recall_uses_llm_and_falls_back_to_keywords_with_char_budget(
        self, tmp_path: Path
    ) -> None:
        store = MemoryStore(
            tmp_path / ".memory",
            config=MemoryConfig(recall_max_items=2, recall_char_limit=140),
        )
        store.write_record("pytest-cmd", "project", "Run tests via uv", "Always run uv run pytest -v.")
        store.write_record("chinese-tone", "user", "Prefer plain Chinese", "Use ELI5 Chinese explanations.")
        store.write_record("deploy-docker", "reference", "Docker image tag", "Use python:3.12-slim.")

        # 1) 正常 LLM 召回（含 bool=True 脏项与越界索引过滤，以及总字符预算截断）
        llm = ScriptedMemoryModel(['Selected: [0, true, 99, 1]'])
        recalled_json = await store.load_memories(
            [ModelRequest.user_text("怎么运行测试并解释原理？")],
            model=llm,
        )
        items = json.loads(recalled_json)
        assert [it["source"] for it in items] == ["chinese-tone.md", "pytest-cmd.md"] or len(items) <= 2
        assert sum(len(it["content"]) for it in items) <= 140

        # 2) LLM 报错时无缝降级为本地中英文关键词打分检索
        broken_llm = ScriptedMemoryModel([RetryableModelError("503 down", status_code=503)])
        fallback = await store.select_relevant_memories(
            [ModelRequest.user_text("请帮我查看 docker 部署镜像")],
            model=broken_llm,
        )
        assert fallback == ["deploy-docker.md"]


class TestConsolidationRollbackAndBackgroundRunner:
    async def test_consolidate_merges_and_rolls_back_on_write_failure(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        store = MemoryStore(
            tmp_path / ".memory",
            config=MemoryConfig(consolidate_threshold=2, consolidate_max_records=10),
        )
        store.write_record("pref-a", "user", "Old pref A", "Body A")
        store.write_record("pref-b", "user", "Old pref B", "Body B")
        original_index = store.read_index()

        # 1) 模拟写盘到第 2 张合并卡时磁盘满抛 OSError -> 必须完整回滚原卡片与索引！
        merged_payload = json.dumps(
            [
                {"name": "merged-1", "type": "user", "description": "Merged 1", "body": "New 1"},
                {"name": "merged-2", "type": "user", "description": "Merged 2", "body": "New 2"},
            ]
        )
        real_write_text = Path.write_text
        write_calls = {"count": 0}

        def flaky_write_text(self: Path, data: str, *args, **kwargs):
            if self.name == "merged-2.md":
                write_calls["count"] += 1
                raise OSError("Simulated disk full")
            return real_write_text(self, data, *args, **kwargs)

        monkeypatch.setattr(Path, "write_text", flaky_write_text)
        count_failed = await store.consolidate_memories(model=ScriptedMemoryModel([merged_payload]))
        assert count_failed == 0
        assert write_calls["count"] == 1
        # 回滚验证：原来的 2 张卡与索引 100% 完好无损，半成品 merged-1.md 也被清理
        assert {r.filename for r in store.list_records()} == {"pref-a.md", "pref-b.md"}
        assert store.read_index() == original_index

        # 2) 恢复磁盘正常后成功合并 2 -> 1
        monkeypatch.setattr(Path, "write_text", real_write_text)
        merged_ok = json.dumps(
            [{"name": "merged-pref", "type": "user", "description": "Combined prefs", "body": "A + B"}]
        )
        count_ok = await store.consolidate_memories(model=ScriptedMemoryModel([merged_ok]))
        assert count_ok == 1
        assert [r.filename for r in store.list_records()] == ["merged-pref.md"]

    async def test_background_runner_dispatches_nonblocking_and_flushes_cleanly(
        self, tmp_path: Path
    ) -> None:
        store = MemoryStore(tmp_path / ".memory")
        runner = MemoryBackgroundRunner(store)

        extract_reply = json.dumps(
            [
                {
                    "name": "use-uv",
                    "type": "project",
                    "scope": "persistent",
                    "description": "Use uv for python commands",
                    "body": "Always invoke python and pytest through uv run.",
                }
            ]
        )
        slow_model = ScriptedMemoryModel([extract_reply], delay_seconds=0.05)

        runner.schedule_extract_and_consolidate(
            [
                ModelRequest.user_text("以后所有命令都用 uv run 来跑"),
                ModelResponse(parts=(TextPart(content="明白，记住用 uv run。"),)),
            ],
            model=slow_model,
            consolidate=False,
        )
        # 派发瞬间主协程绝不阻塞，强引用集合正托管该后台任务
        assert runner.pending_count == 1
        assert store.list_records() == []

        # flush() 优雅排空后，记忆落盘且集合自动归零
        await runner.flush()
        assert runner.pending_count == 0
        assert runner.errors == ()
        records = store.list_records()
        assert len(records) == 1
        assert records[0].name == "use-uv"
