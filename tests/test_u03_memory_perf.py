"""Wave 2 性能门禁回归测试（01 第七节 & 03 第三节硬指标）：
1. 500 张中英文双语卡片混合检索 p95 < 20ms；
2. 被动模式短句门控 0 次 SQLite/向量调用且 p95 < 0.2ms。
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
import time

from agent_core import (
    EmbeddingResult,
    MemoryService,
    ScopedMemoryPolicy,
    Usage,
    l2_normalize,
)
from agent_core.memory.store import (
    MemoryCard,
    card_filename,
    generate_ulid,
    render_card_markdown,
    utc_now_iso,
)


class _CountingEmbeddingSpy:
    def __init__(self) -> None:
        self.calls = 0

    @property
    def model(self) -> str:
        return "spy-embed"

    @property
    def dims(self) -> int:
        return 4

    async def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        self.calls += 1
        return EmbeddingResult(
            vectors=tuple(l2_normalize([1.0, 0.0, 0.0, 0.0]) for _ in texts),
            model=self.model,
            dims=self.dims,
            usage=Usage(),
        )


def _percentile(samples: list[float], p: float) -> float:
    ordered = sorted(samples)
    idx = min(len(ordered) - 1, max(0, int(round((p / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def test_500_bilingual_cards_p95_under_20ms_and_short_utterance_gate_under_0_2ms(
    tmp_path: Path,
) -> None:
    mem_dir = tmp_path / "perf_mem"
    mem_dir.mkdir(parents=True)

    now_iso = utc_now_iso()
    topics = [
        ("pytest", "测试运行规范", "Always run uv run pytest for async unit tests"),
        ("postgresql", "数据库选型", "Production migrated from SQLite to PostgreSQL 16"),
        ("fastapi", "后端路由规范", "SSE streams must send keepalive comments every 15s"),
        ("anthropic", "模型缓存断点", "Place ephemeral cache_control at system, tools, and user tail"),
        ("zwk二分", "算法竞赛术语", "zwk二分指40分钟在线评测二分答案题型"),
    ]
    for i in range(500):
        tag, zh_title, desc = topics[i % len(topics)]
        cid = generate_ulid()
        card = MemoryCard(
            id=cid,
            name=f"{tag}-card-{i:03d}",
            description=f"{zh_title} #{i}: {desc}",
            kind="fact" if i % 2 == 0 else "preference",
            updated_at=now_iso,
            provenance="inferred",
            body=f"详细说明第 {i} 条：关键词 {tag}，模块 src/mod_{i % 25}.py，避免重复踩坑。",
            scope="project",
            filename=card_filename(f"{tag}-card-{i:03d}", cid),
        )
        (mem_dir / card.filename).write_text(render_card_markdown(card), encoding="utf-8")

    # 1. 短句门控性能与零查询验证（带间谍 EmbeddingProvider 验证 0 调用）
    spy = _CountingEmbeddingSpy()
    svc_gated = MemoryService(mem_dir, embedding_provider=spy)
    short_queries = ["ok", "好的", "thanks", "继续", "hi", "收到", "yes", "嗯"]
    # 预热 1 次消除冷启动抖动
    await svc_gated.recall("ok", mode="passive")
    assert spy.calls == 0

    gate_latencies_ms: list[float] = []
    for _ in range(50):
        for q in short_queries:
            t0 = time.perf_counter()
            hits, trace = await svc_gated.recall(q, mode="passive")
            gate_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert hits == []
            assert trace.short_utterance_gated is True
    assert spy.calls == 0
    assert not (mem_dir / ".memory_index.sqlite3").exists()  # 连 SQLite 都没打开！
    gate_p95 = _percentile(gate_latencies_ms, 95)
    assert gate_p95 < 0.2, f"Short utterance gate p95 too slow: {gate_p95:.4f}ms"
    await svc_gated.aclose()

    # 2. 500 张中英文卡片 BM25+ / SQLite 混合检索 p95 < 20ms
    svc = MemoryService(mem_dir)
    # 首次同步建库（不计入热查 p95）
    warm_hits, _ = await svc.recall("uv run pytest 测试规范", mode="passive", limit=3)
    assert len(warm_hits) >= 1

    queries = [
        "怎么用 uv run pytest 跑测试",
        "PostgreSQL 数据库迁移规范",
        "Anthropic cache_control 断点位置",
        "zwk二分 40分钟时限说明",
        "FastAPI SSE keepalive 间隔",
    ]
    search_latencies_ms: list[float] = []
    policy = ScopedMemoryPolicy(include_global=False)
    for _ in range(10):
        for q in queries:
            t0 = time.perf_counter()
            hits, trace = await svc.recall(q, policy=policy, mode="passive", limit=3)
            search_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            assert len(hits) >= 1
            assert trace.short_utterance_gated is False

    p95_ms = _percentile(search_latencies_ms, 95)
    assert p95_ms < 20.0, f"500-card bilingual recall p95 too slow: {p95_ms:.2f}ms"
    await svc.aclose()
