"""L6 100% 可丢弃 SQLite WAL 混合检索引擎与数学评分实现。

核心算法与工程约束（严格对照 01 第四节）：
- 5 张纯派生数据表（index_meta, cards, fts_cards, embeddings, card_anchors），删库秒级从 .md 无损重建；
- 双语零插件分词：保留复合代码标识符 + 子词 + 短语言名（c++/c#/f#）+ CJK 重叠 2-gram + 单字 CJK INSTR 兜底；
- 经冷启动实盘验证的对称 Top-4 平滑 BM25+（s_fts）、模型校准 512 维向量（s_vec，math.sumprod 零 NumPy）、
  确定性 1 跳代码锚点扩展（s_graph，保护 @scope 路径、去自环、枢纽剪枝）、单调 Noisy-OR 融合；
- `@sha256_12` 最坏值过期核验、时间衰减、新鲜限定项目域优先加权、短句零查询门控与跨作用域极性剥离去重。
"""

from __future__ import annotations

import array
import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import time
from typing import Any, Literal

from ..models.embedding import EmbeddingProvider
from ..workspace_tools import SandboxViolationError, WorkspaceSandbox
from .store import (
    MemoryCard,
    MemoryKind,
    MemoryScope,
    ScopeDirectoryStore,
    ScopedMemoryPolicy,
    acquire_scope_locks,
    card_slug,
    parse_card_markdown,
    parse_utc_iso,
    utc_now_iso,
)

INDEX_SCHEMA_VERSION = "2"
INDEX_FILENAME = ".memory_index.sqlite3"
PASSIVE_INJECT_THRESHOLD = 0.35
_MAX_ANCHOR_FILE_BYTES = 2 * 1024 * 1024

_SHA12_SUFFIX_RE = re.compile(r"^[0-9a-f]{12}$")
_SHORT_LANG_RE = re.compile(r"(?<![a-z0-9_])(c\+\+|c#|f#)(?![a-z0-9_])", re.IGNORECASE)
_EN_IDENT_RE = re.compile(r"[a-z0-9][a-z0-9_./@-]{0,63}", re.IGNORECASE)
_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z0-9]+|[A-Z]+(?=[A-Z][a-z]|\b)")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
_PUNCT_STRIP_RE = re.compile(r"[\s\.,!?;:，。！？；：、\"'()（）\[\]【】~～`]+")
_FILE_OR_SYMBOL_HINT_RE = re.compile(r"[/\\]|\.[a-z]{1,6}\b|[A-Za-z_][A-Za-z0-9_]*::|@|#|c\+\+|c#|f#", re.IGNORECASE)
_CODE_SYM_EXTRACT_RE = re.compile(r"\b(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[a-z]+_[a-z0-9_]{2,})\b")

_SHORT_UTTERANCE_SET: frozenset[str] = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "ok",
        "okay",
        "yes",
        "no",
        "y",
        "n",
        "thanks",
        "thx",
        "continue",
        "goon",
        "好的",
        "好",
        "嗯",
        "谢谢",
        "继续",
        "明白",
        "收到",
        "可以",
        "行",
        "知道了",
        "继续吧",
    }
)

_EN_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "from",
        "as",
        "it",
        "this",
        "that",
        "these",
        "those",
        "i",
        "you",
        "we",
        "they",
        "he",
        "she",
        "my",
        "your",
        "our",
        "and",
        "or",
        "but",
        "if",
        "then",
        "so",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "please",
        "help",
        "me",
        "about",
        "what",
        "how",
        "why",
        "when",
        "where",
        "which",
    }
)
_ZH_STOPWORDS: frozenset[str] = frozenset(
    {
        "我们",
        "你们",
        "他们",
        "这个",
        "那个",
        "一下",
        "请问",
        "帮我",
        "怎么",
        "什么",
        "可以",
        "能否",
        "一下",
        "现在",
        "关于",
        "如果",
        "就是",
        "还是",
        "以及",
        "但是",
        "因为",
        "所以",
    }
)

# 跨作用域/同域冲突对比前剥离中英文极性与情态词，防反义改写被误判为不相关
_POLARITY_STRIP_RE = re.compile(
    r"(?i)\b(?:never|always|must|should|do\s+not|don't|dont|avoid|prefer|use|no\s+longer|stop|instead)\b"
    r"|不要用|不要|禁止|必须|一定|总是|从不|改为|改成|优先用|优先|不再|别用|切勿|严禁"
)

_KIND_DECAY_PARAMS: dict[str, tuple[float, float]] = {
    # (beta_age, tau_days)
    "preference": (0.10, 365.0),
    "procedure": (0.20, 180.0),
    "fact": (0.25, 120.0),
    "commitment": (0.20, 90.0),
}


@dataclass(frozen=True, slots=True)
class ScoredCandidateTrace:
    """单张候选卡全链路可解释评分明细（面向 RecallDebugTrace 与 /memory explain）。"""

    card_id: str
    name: str
    scope: MemoryScope
    kind: MemoryKind
    s_fts: float
    s_vec: float
    s_graph: float
    r_base: float
    r_total: float
    stale_factor: float
    staleness: Literal["fresh", "stale", "broken"]
    s_decayed: float
    final_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "card_id": self.card_id,
            "name": self.name,
            "scope": self.scope,
            "kind": self.kind,
            "s_fts": round(self.s_fts, 4),
            "s_vec": round(self.s_vec, 4),
            "s_graph": round(self.s_graph, 4),
            "r_base": round(self.r_base, 4),
            "r_total": round(self.r_total, 4),
            "stale_factor": round(self.stale_factor, 4),
            "staleness": self.staleness,
            "s_decayed": round(self.s_decayed, 4),
            "final_score": round(self.final_score, 4),
        }


@dataclass(frozen=True, slots=True)
class RecallDebugTrace:
    """一次召回查询的完整可解释调试追踪快照。"""

    query: str
    mode: Literal["passive", "explicit"]
    short_utterance_gated: bool
    query_tokens: tuple[str, ...]
    fts_candidate_count: int
    vec_candidate_count: int
    graph_candidate_count: int
    scored_items: tuple[ScoredCandidateTrace, ...]
    dropped: tuple[dict[str, str], ...]
    selected_ids: tuple[str, ...]
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "short_utterance_gated": self.short_utterance_gated,
            "query_tokens": list(self.query_tokens),
            "fts_candidate_count": self.fts_candidate_count,
            "vec_candidate_count": self.vec_candidate_count,
            "graph_candidate_count": self.graph_candidate_count,
            "scored_items": [item.to_dict() for item in self.scored_items],
            "dropped": list(self.dropped),
            "selected_ids": list(self.selected_ids),
            "latency_ms": round(self.latency_ms, 3),
        }


@dataclass(frozen=True, slots=True)
class RecallHit:
    """最终召回命中项。"""

    card: MemoryCard
    score: float
    staleness: Literal["fresh", "stale", "broken"]
    stale_factor: float
    trace: ScoredCandidateTrace


def _is_cjk_token(token: str) -> bool:
    return bool(token) and all("\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf" for ch in token)


def _fts_encode_token(token: str) -> str:
    """将含特殊符号的短语言名映射为 FTS5 unicode61 安全的词元别名，确保 c++/c#/f# 精确命中。"""
    low = token.lower()
    if low == "c++":
        return "lang_cpp"
    if low == "c#":
        return "lang_csharp"
    if low == "f#":
        return "lang_fsharp"
    return low


def tokenize_bilingual(
    text: str,
    *,
    for_query: bool = False,
) -> tuple[list[str], list[str]]:
    """双语零插件分词器：返回 `(fts_tokens, single_cjk_chars)`。

    - 显式保护短语言名 c++/c#/f#；
    - 保留完整英文/代码复合词（如 agent_loop、@scope）并拆分 snake/camel/路径子词；
    - 中文生成重叠 2-gram，独立单字中文额外返回供 SQLite INSTR 兜底；
    - 查询模式剥离常用停用词（若全被剥光则回退原始词元）并限长 32 词元。
    """
    if not text:
        return [], []
    tokens: list[str] = []
    single_cjk: list[str] = []

    for m in _SHORT_LANG_RE.finditer(text):
        tokens.append(_fts_encode_token(m.group(1)))

    for m in _EN_IDENT_RE.finditer(text):
        raw = m.group(0)
        low = raw.lower().strip(".-_/")
        if len(low) >= 2:
            tokens.append(low)
        # 拆分路径/snake/kebab/camel 子词（保留原完整词元的同时增强子词召回）
        for part in re.split(r"[_./@-]+", raw):
            part_low = part.lower()
            if len(part_low) >= 2 and part_low != low:
                tokens.append(part_low)
            if any("A" <= ch <= "Z" for ch in part) and any("a" <= ch <= "z" for ch in part):
                for sub in _CAMEL_SPLIT_RE.findall(part):
                    sub_low = sub.lower()
                    if len(sub_low) >= 2 and sub_low != part_low:
                        tokens.append(sub_low)

    for m in _CJK_RUN_RE.finditer(text):
        run = m.group(0)
        if len(run) == 1:
            single_cjk.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])

    if not for_query:
        return tokens, single_cjk

    # 查询模式：去重保序，剥离停用词，若剥光则回退原始词元，最多 32 词元
    seen: set[str] = set()
    raw_unique: list[str] = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            raw_unique.append(t)

    content = [t for t in raw_unique if t not in _EN_STOPWORDS and t not in _ZH_STOPWORDS]
    final_tokens = (content if content else raw_unique)[:32]
    unique_single = list(dict.fromkeys(single_cjk))[:8]
    return final_tokens, unique_single


def is_short_utterance_gated(query: str) -> bool:
    """被动召回短句门控精确谓词（0 SQLite / 0 向量调用，绝不误杀 zwk / c++ / pytest / bug）。"""
    stripped = query.strip()
    if not stripped:
        return True
    compact = _PUNCT_STRIP_RE.sub("", stripped).lower()
    if compact in _SHORT_UTTERANCE_SET:
        return True
    tokens, single_cjk = tokenize_bilingual(stripped, for_query=True)
    if not tokens and not single_cjk and not _FILE_OR_SYMBOL_HINT_RE.search(stripped):
        return True
    return False


def strip_anchor_sha12(anchor: str) -> tuple[str, str | None]:
    """仅当末尾 `@` 右侧严格匹配 12 位小写十六进制哈希时才拆分，完整保护 packages/@scope/index.ts。"""
    if "@" not in anchor:
        return anchor, None
    left, right = anchor.rsplit("@", 1)
    if left and _SHA12_SUFFIX_RE.fullmatch(right):
        return left, right
    return anchor, None


def extract_anchor_keys(card: MemoryCard) -> list[str]:
    """提取卡片的确定性 1 跳代码/符号锚点键（file:... 与 sym:...）。"""
    keys: set[str] = set()
    for raw_anchor in card.code_anchors:
        rel_path, _ = strip_anchor_sha12(raw_anchor.strip())
        if rel_path:
            keys.add(f"file:{rel_path.replace(os.sep, '/')}")
    for sym in _CODE_SYM_EXTRACT_RE.findall(f"{card.name} {card.description} {card.body[:600]}"):
        if len(sym) >= 4:
            keys.add(f"sym:{sym}")
    return sorted(keys)[:24]


def verify_file_anchors(
    card: MemoryCard,
    sandbox: WorkspaceSandbox | None,
) -> tuple[float, Literal["fresh", "stale", "broken"]]:
    """核验 Project 卡片的 code_anchors 新鲜度：对所有锚点取最坏值（fresh=1.0, stale=0.75, broken=0.40）。"""
    if card.scope != "project" or not card.code_anchors or sandbox is None:
        return 1.0, "fresh"

    worst_factor = 1.0
    worst_state: Literal["fresh", "stale", "broken"] = "fresh"
    card_dt = parse_utc_iso(card.updated_at)

    for raw_anchor in card.code_anchors:
        rel_path, expected_sha12 = strip_anchor_sha12(raw_anchor.strip())
        if not rel_path:
            continue
        try:
            resolved = sandbox.resolve_path(
                rel_path,
                must_exist=True,
                mode="read",
                allow_extra_roots=False,
            )
            st = resolved.stat()
        except (SandboxViolationError, OSError, Exception):
            return 0.40, "broken"

        if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_ANCHOR_FILE_BYTES:
            return 0.40, "broken"

        if expected_sha12 is not None:
            try:
                actual_sha12 = hashlib.sha256(resolved.read_bytes()).hexdigest()[:12]
            except OSError:
                return 0.40, "broken"
            if actual_sha12 != expected_sha12 and worst_factor > 0.75:
                worst_factor = 0.75
                worst_state = "stale"
        elif card_dt is not None:
            if st.st_mtime > card_dt.timestamp() + 1.0 and worst_factor > 0.75:
                worst_factor = 0.75
                worst_state = "stale"

    return worst_factor, worst_state


def _pack_vector(vec: Sequence[float]) -> bytes:
    arr = array.array("f", (float(x) for x in vec))
    return arr.tobytes()


def _unpack_vector(blob: bytes) -> tuple[float, ...]:
    arr = array.array("f")
    arr.frombytes(blob)
    return tuple(arr)


def _calibration_bounds(model_name: str, all_cosines: Sequence[float]) -> tuple[float, float]:
    """根据嵌入模型名选择余弦归一化校准区间，未知模型在 N>=15 时基于中位数 + 1.5*MAD 自校准。"""
    low = model_name.strip().lower()
    if "text-embedding-3" in low:
        return 0.28, 0.82
    if "qwen3-embedding" in low:
        return 0.30, 0.85
    if "bge" in low or "nomic" in low:
        return 0.48, 0.90
    if len(all_cosines) >= 15:
        ordered = sorted(all_cosines)
        n = len(ordered)
        med = ordered[n // 2] if n % 2 == 1 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])
        abs_dev = sorted(abs(x - med) for x in ordered)
        mad = abs_dev[n // 2] if n % 2 == 1 else 0.5 * (abs_dev[n // 2 - 1] + abs_dev[n // 2])
        p95 = ordered[min(n - 1, int(0.95 * (n - 1)))]
        cos_floor = min(0.80, max(0.30, med + 1.5 * mad))
        cos_ceil = min(0.98, max(cos_floor + 0.15, p95))
        return cos_floor, cos_ceil
    return 0.30, 0.85


def _comparison_tokens(card: MemoryCard) -> tuple[set[str], set[str]]:
    """剥离中英文极性与情态词后提取 (通用比对词元集, 实体/代码标识符集) 供跨作用域覆盖判断。"""
    raw = f"{card.name} {card.description}"
    stripped = _POLARITY_STRIP_RE.sub(" ", raw)
    toks, singles = tokenize_bilingual(stripped, for_query=True)
    all_toks = set(toks) | set(singles)
    # 识别具备判别力的实体/技术标识符（英文词 >= 3 或大写/下划线标识符）
    entities = {
        t
        for t in all_toks
        if (not _is_cjk_token(t)) and len(t) >= 3 and t not in _EN_STOPWORDS
    }
    return all_toks, entities


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union > 0 else 0.0


def cards_conflict_cross_scope(
    proj: MemoryCard,
    glob: MemoryCard,
    *,
    cos_sim: float | None = None,
) -> bool:
    """判定 Project 卡片是否合法覆盖同 kind 的 Global 卡片（含极性剥离与不同实体防误杀）。"""
    if proj.kind != glob.kind:
        return False
    if card_slug(proj.name) == card_slug(glob.name):
        return True
    if cos_sim is not None and cos_sim >= 0.85:
        return True
    p_toks, p_ent = _comparison_tokens(proj)
    g_toks, g_ent = _comparison_tokens(glob)
    if _jaccard(p_toks, g_toks) < 0.75:
        return False
    # 若两者存在互不重叠的不同实体/代码标识符，不误判为冲突覆盖
    if p_ent and g_ent and (p_ent - g_ent) and (g_ent - p_ent):
        return False
    return True


def cards_duplicate_same_scope(
    a: MemoryCard,
    b: MemoryCard,
    *,
    cos_sim: float | None = None,
) -> bool:
    """同作用域重复卡片抑制判定（相似度 >= 0.85）。"""
    if a.kind != b.kind:
        return False
    if card_slug(a.name) == card_slug(b.name):
        return True
    if cos_sim is not None and cos_sim >= 0.85:
        return True
    a_toks, _ = _comparison_tokens(a)
    b_toks, _ = _comparison_tokens(b)
    return _jaccard(a_toks, b_toks) >= 0.85


class ScopeSQLiteIndex:
    """单个作用域的 100% 可丢弃 SQLite WAL 索引（5 表纯派生，无 drift 时 0 锁纯 WAL 读取）。"""

    def __init__(
        self,
        store: ScopeDirectoryStore,
        *,
        process_locks: dict[str, asyncio.Lock],
    ) -> None:
        self._store = store
        self._process_locks = process_locks
        self._db_path = store.directory / INDEX_FILENAME
        self._conn: sqlite3.Connection | None = None
        # 缓存上次校验的磁盘 (filename -> (mtime_ns, size)) 与活跃词元统计，实现 500 卡 <5ms 极速检索
        self._synced_stat: dict[str, tuple[int, int]] | None = None
        self._active_df: Counter[str] = Counter()
        self._active_count: int = 0
        self._active_avgdl: float = 1.0
        self._card_token_counts: dict[str, tuple[Counter[str], int]] = {}
        self._card_cache: dict[str, MemoryCard] = {}

    @property
    def db_path(self) -> Path:
        return self._db_path

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None

    def _open_conn(self) -> sqlite3.Connection:
        if self._conn is not None:
            return self._conn
        self._store.directory.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        self._ensure_schema(conn)
        self._conn = conn
        return conn

    @staticmethod
    def _ensure_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS cards (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                provenance TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                valid_until TEXT,
                superseded_by TEXT,
                code_anchors_json TEXT NOT NULL,
                body TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                mtime_ns INTEGER NOT NULL,
                file_size INTEGER NOT NULL,
                tokens_text TEXT NOT NULL,
                token_len INTEGER NOT NULL
            );
            CREATE VIRTUAL TABLE IF NOT EXISTS fts_cards USING fts5(
                card_id UNINDEXED,
                name,
                description,
                body,
                tokenize = 'unicode61'
            );
            CREATE TABLE IF NOT EXISTS embeddings (
                content_sha256 TEXT NOT NULL,
                model TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vec BLOB NOT NULL,
                PRIMARY KEY (content_sha256, model, dims)
            );
            CREATE TABLE IF NOT EXISTS card_anchors (
                card_id TEXT NOT NULL,
                anchor_key TEXT NOT NULL,
                PRIMARY KEY (card_id, anchor_key)
            );
            CREATE INDEX IF NOT EXISTS idx_card_anchors_key ON card_anchors(anchor_key);
            CREATE INDEX IF NOT EXISTS idx_cards_status ON cards(status);
            """
        )

    def _reset_corrupt_db(self) -> None:
        self.close()
        self._synced_stat = None
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(self._db_path) + suffix)
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    def _scan_disk_stats(self) -> dict[str, tuple[int, int]]:
        """利用 os.scandir 零额外 stat 开销扫描目录顶层 .md 卡片元数据。"""
        root = self._store.directory
        if not root.is_dir():
            return {}
        stats: dict[str, tuple[int, int]] = {}
        try:
            with os.scandir(root) as it:
                for entry in it:
                    name = entry.name
                    if not name.lower().endswith(".md") or name.lower() == "memory.md":
                        continue
                    try:
                        if not entry.is_file():
                            continue
                        st = entry.stat()
                        stats[name] = (st.st_mtime_ns, st.st_size)
                    except OSError:
                        continue
        except OSError:
            return {}
        return stats

    def _refresh_in_memory_stats(self, conn: sqlite3.Connection) -> None:
        """从 SQLite cards 表加载内存词频与卡片快照，保障 500 卡检索 < 5ms。"""
        rows = conn.execute(
            """
            SELECT id, filename, name, description, kind, status, provenance,
                   updated_at, valid_until, superseded_by, code_anchors_json,
                   body, content_sha256, tokens_text, token_len
            FROM cards
            """
        ).fetchall()
        df: Counter[str] = Counter()
        token_counts: dict[str, tuple[Counter[str], int]] = {}
        card_cache: dict[str, MemoryCard] = {}
        active_count = 0
        total_dl = 0

        for r in rows:
            anchors_raw = json.loads(r["code_anchors_json"] or "[]")
            card = MemoryCard(
                id=r["id"],
                name=r["name"],
                description=r["description"],
                kind=r["kind"],
                updated_at=r["updated_at"],
                provenance=r["provenance"],
                body=r["body"],
                scope=self._store.scope,
                status=r["status"],
                superseded_by=r["superseded_by"],
                valid_until=r["valid_until"],
                code_anchors=tuple(anchors_raw),
                filename=r["filename"],
                content_sha256=r["content_sha256"],
            )
            card_cache[card.id] = card
            tok_list = r["tokens_text"].split() if r["tokens_text"] else []
            tc = Counter(tok_list)
            dl = max(1, int(r["token_len"] or len(tok_list) or 1))
            token_counts[card.id] = (tc, dl)
            if card.status == "active":
                active_count += 1
                total_dl += dl
                for tok in tc:
                    df[tok] += 1

        self._active_df = df
        self._active_count = active_count
        self._active_avgdl = (total_dl / active_count) if active_count > 0 else 1.0
        self._card_token_counts = token_counts
        self._card_cache = card_cache

    def _sync_unlocked(
        self,
        conn: sqlite3.Connection,
        disk_stats: dict[str, tuple[int, int]],
        *,
        embedding_provider: EmbeddingProvider | None = None,
    ) -> list[tuple[str, str]]:
        """在 L2->L3->L4 锁内完成增量同步，返回缺失向量的 `[(content_sha256, embed_text)]`（供锁外计算）。"""
        existing_rows = conn.execute(
            "SELECT id, filename, mtime_ns, file_size FROM cards"
        ).fetchall()
        db_by_file: dict[str, tuple[str, int, int]] = {
            r["filename"]: (r["id"], int(r["mtime_ns"]), int(r["file_size"]))
            for r in existing_rows
        }

        removed_files = set(db_by_file.keys()) - set(disk_stats.keys())
        changed_files = [
            fname
            for fname, (mtime_ns, fsize) in disk_stats.items()
            if fname not in db_by_file
            or db_by_file[fname][1] != mtime_ns
            or db_by_file[fname][2] != fsize
        ]

        need_meta_update = False
        row_schema = conn.execute(
            "SELECT value FROM index_meta WHERE key = 'schema_version'"
        ).fetchone()
        if row_schema is None or row_schema["value"] != INDEX_SCHEMA_VERSION:
            need_meta_update = True

        # 仅当当前启用了 EmbeddingProvider 且 (model, dims) 不匹配时才清理不兼容旧向量缓存
        clear_incompatible_embeddings = False
        if embedding_provider is not None:
            em_model = conn.execute(
                "SELECT value FROM index_meta WHERE key = 'embedding_model'"
            ).fetchone()
            em_dims = conn.execute(
                "SELECT value FROM index_meta WHERE key = 'embedding_dims'"
            ).fetchone()
            if (
                em_model is not None
                and em_dims is not None
                and (
                    em_model["value"] != embedding_provider.model
                    or int(em_dims["value"]) != embedding_provider.dims
                )
            ):
                clear_incompatible_embeddings = True

        if removed_files or changed_files or need_meta_update or clear_incompatible_embeddings:
            conn.execute("BEGIN IMMEDIATE;")
            try:
                if need_meta_update:
                    conn.execute(
                        "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('schema_version', ?)",
                        (INDEX_SCHEMA_VERSION,),
                    )
                if clear_incompatible_embeddings and embedding_provider is not None:
                    conn.execute(
                        "DELETE FROM embeddings WHERE model != ? OR dims != ?",
                        (embedding_provider.model, embedding_provider.dims),
                    )
                if embedding_provider is not None:
                    conn.execute(
                        "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('embedding_model', ?)",
                        (embedding_provider.model,),
                    )
                    conn.execute(
                        "INSERT OR REPLACE INTO index_meta(key, value) VALUES ('embedding_dims', ?)",
                        (str(embedding_provider.dims),),
                    )

                for fname in removed_files:
                    old_id = db_by_file[fname][0]
                    conn.execute("DELETE FROM cards WHERE id = ?", (old_id,))
                    conn.execute("DELETE FROM fts_cards WHERE card_id = ?", (old_id,))
                    conn.execute("DELETE FROM card_anchors WHERE card_id = ?", (old_id,))

                for fname in changed_files:
                    path = self._store.directory / fname
                    try:
                        st = path.stat()
                        raw_text = path.read_text(encoding="utf-8")
                    except OSError:
                        continue
                    card, _ = parse_card_markdown(
                        raw_text,
                        filename=fname,
                        scope=self._store.scope,
                        mtime_ts=st.st_mtime,
                    )
                    # 若同一文件旧记录 ID 变化先清理旧 ID
                    if fname in db_by_file and db_by_file[fname][0] != card.id:
                        old_id = db_by_file[fname][0]
                        conn.execute("DELETE FROM cards WHERE id = ?", (old_id,))
                        conn.execute("DELETE FROM fts_cards WHERE card_id = ?", (old_id,))
                        conn.execute("DELETE FROM card_anchors WHERE card_id = ?", (old_id,))

                    name_toks, _ = tokenize_bilingual(card.name, for_query=False)
                    desc_toks, _ = tokenize_bilingual(card.description, for_query=False)
                    body_toks, _ = tokenize_bilingual(card.body, for_query=False)
                    all_toks = [*name_toks, *desc_toks, *body_toks]

                    conn.execute(
                        """
                        INSERT OR REPLACE INTO cards (
                            id, filename, name, description, kind, status, provenance,
                            updated_at, valid_until, superseded_by, code_anchors_json,
                            body, content_sha256, mtime_ns, file_size, tokens_text, token_len
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            card.id,
                            card.filename,
                            card.name,
                            card.description,
                            card.kind,
                            card.status,
                            card.provenance,
                            card.updated_at,
                            card.valid_until,
                            card.superseded_by,
                            json.dumps(list(card.code_anchors), ensure_ascii=False),
                            card.body,
                            card.content_sha256,
                            st.st_mtime_ns,
                            st.st_size,
                            " ".join(all_toks),
                            max(1, len(all_toks)),
                        ),
                    )
                    conn.execute("DELETE FROM fts_cards WHERE card_id = ?", (card.id,))
                    conn.execute(
                        "INSERT INTO fts_cards(card_id, name, description, body) VALUES (?, ?, ?, ?)",
                        (
                            card.id,
                            " ".join(name_toks),
                            " ".join(desc_toks),
                            " ".join(body_toks),
                        ),
                    )
                    conn.execute("DELETE FROM card_anchors WHERE card_id = ?", (card.id,))
                    for akey in extract_anchor_keys(card):
                        conn.execute(
                            "INSERT OR IGNORE INTO card_anchors(card_id, anchor_key) VALUES (?, ?)",
                            (card.id, akey),
                        )
                conn.commit()
            except BaseException:
                conn.rollback()
                raise

        self._synced_stat = dict(disk_stats)
        self._refresh_in_memory_stats(conn)

        missing_vecs: list[tuple[str, str]] = []
        if embedding_provider is not None:
            rows = conn.execute(
                """
                SELECT DISTINCT c.content_sha256, c.name, c.description, c.body
                FROM cards c
                WHERE c.status = 'active'
                  AND NOT EXISTS (
                      SELECT 1 FROM embeddings e
                      WHERE e.content_sha256 = c.content_sha256
                        AND e.model = ?
                        AND e.dims = ?
                  )
                """,
                (embedding_provider.model, embedding_provider.dims),
            ).fetchall()
            for r in rows:
                missing_vecs.append(
                    (
                        r["content_sha256"],
                        f"{r['name']}\n{r['description']}\n{r['body'][:1200]}",
                    )
                )
        return missing_vecs

    async def ensure_synced(
        self,
        *,
        embedding_provider: EmbeddingProvider | None = None,
        budget_callback: Any | None = None,
        already_locked: bool = False,
    ) -> None:
        """检测磁盘漂移；无漂移时 0 锁跳过；缺失向量一律在锁外批量计算再幂等落库。"""
        disk_stats = self._scan_disk_stats()
        if not disk_stats and not self._db_path.exists():
            self._synced_stat = {}
            self._active_df.clear()
            self._active_count = 0
            self._active_avgdl = 1.0
            self._card_token_counts.clear()
            self._card_cache.clear()
            return

        # 极速路径：若本实例已同步且磁盘无漂移且 SQLite 仍在，零锁返回
        if (
            self._conn is not None
            and self._synced_stat == disk_stats
            and self._db_path.exists()
            and embedding_provider is None
        ):
            return

        async def _run_sync() -> list[tuple[str, str]]:
            for attempt in range(2):
                try:
                    conn = self._open_conn()
                    # 检查 DB 与磁盘是否其实一致（无写操作则只读刷新内存缓存）
                    if self._synced_stat is None:
                        db_rows = conn.execute("SELECT filename, mtime_ns, file_size FROM cards").fetchall()
                        db_stat = {r["filename"]: (int(r["mtime_ns"]), int(r["file_size"])) for r in db_rows}
                        if db_stat == disk_stats and embedding_provider is None:
                            self._synced_stat = dict(disk_stats)
                            self._refresh_in_memory_stats(conn)
                            return []
                    return self._sync_unlocked(conn, disk_stats, embedding_provider=embedding_provider)
                except sqlite3.DatabaseError:
                    if attempt == 0:
                        self._reset_corrupt_db()
                        continue
                    raise
            return []

        missing_vecs: list[tuple[str, str]]
        if already_locked:
            missing_vecs = await _run_sync()
        else:
            # 读前检查是否真的需要拿写锁：如果仅需刷新只读内存快照则不加锁
            if self._db_path.exists() and embedding_provider is None:
                try:
                    conn = self._open_conn()
                    db_rows = conn.execute("SELECT filename, mtime_ns, file_size FROM cards").fetchall()
                    db_stat = {r["filename"]: (int(r["mtime_ns"]), int(r["file_size"])) for r in db_rows}
                    if db_stat == disk_stats:
                        self._synced_stat = dict(disk_stats)
                        self._refresh_in_memory_stats(conn)
                        return
                except sqlite3.DatabaseError:
                    self._reset_corrupt_db()

            async with acquire_scope_locks([self._store.directory], self._process_locks):
                missing_vecs = await _run_sync()

        # 铁律：缺失向量全部在锁外批量计算，完成后再按 content_sha256 幂等写入 embeddings 表
        if missing_vecs and embedding_provider is not None and not already_locked:
            texts = [t for _, t in missing_vecs]
            try:
                res = await embedding_provider.embed(texts)
            except Exception:
                return
            if budget_callback is not None:
                budget_callback(res.usage)
            pairs = list(zip((sha for sha, _ in missing_vecs), res.vectors, strict=False))
            if pairs:
                async with acquire_scope_locks([self._store.directory], self._process_locks):
                    conn = self._open_conn()
                    conn.execute("BEGIN IMMEDIATE;")
                    try:
                        for sha, vec in pairs:
                            conn.execute(
                                """
                                INSERT OR IGNORE INTO embeddings(content_sha256, model, dims, vec)
                                VALUES (?, ?, ?, ?)
                                """,
                                (sha, res.model, res.dims, _pack_vector(vec)),
                            )
                        conn.commit()
                    except BaseException:
                        conn.rollback()
                        raise

    def list_cards(
        self,
        *,
        include_history: bool = False,
        kind: str | None = None,
        ids: Sequence[str] | None = None,
        now_utc: str | None = None,
    ) -> list[MemoryCard]:
        """直接基于 WAL 快照无锁列出符合条件的卡片（按 updated_at DESC）。"""
        now_str = now_utc or utc_now_iso()
        id_set = set(ids) if ids is not None else None
        results: list[MemoryCard] = []
        for card in self._card_cache.values():
            if id_set is not None and card.id not in id_set:
                continue
            if kind is not None and card.kind != kind:
                continue
            if not include_history:
                if card.status != "active":
                    continue
                if card.valid_until and card.valid_until <= now_str:
                    continue
            results.append(card)
        results.sort(key=lambda c: (c.updated_at, c.id), reverse=True)
        return results

    def get_card_by_id(self, card_id: str) -> MemoryCard | None:
        return self._card_cache.get(card_id)

    def _compute_bm25_plus_scores(
        self,
        candidate_ids: Sequence[str],
        query_tokens: Sequence[str],
        single_cjk: Sequence[str],
    ) -> dict[str, float]:
        """规模不变对称 Top-4 平滑 BM25+（01 第四节 4.2 精确公式）。"""
        n_docs = max(1, self._active_count)
        avgdl = max(1.0, self._active_avgdl)
        all_q = [*query_tokens, *single_cjk]
        if not all_q:
            return {}

        idf_1 = math.log(2.0 + max(0, n_docs - 1) / 1.5)
        k_top = min(4, len(all_q))
        k1 = 1.2
        b = 0.75

        den_weights: list[float] = []
        q_info: list[tuple[str, float, bool]] = []
        for tok in all_q:
            is_single = len(tok) == 1 and _is_cjk_token(tok)
            df = self._active_df.get(tok, 0)
            if df >= 1:
                idf = math.log(2.0 + max(0, n_docs - df) / (df + 0.5))
                w_den = idf
            elif is_single:
                idf = idf_1
                w_den = idf_1
            elif len(tok) == 2 and _is_cjk_token(tok):
                idf = idf_1
                w_den = 0.25 * idf_1
            else:
                idf = idf_1
                w_den = 0.60 * idf_1
            den_weights.append(w_den)
            q_info.append((tok, idf, is_single))

        den_top = sum(sorted(den_weights, reverse=True)[:k_top])
        if den_top <= 0.0:
            return {}

        scores: dict[str, float] = {}
        for cid in candidate_ids:
            card = self._card_cache.get(cid)
            if card is None:
                continue
            tc, dl = self._card_token_counts.get(cid, (Counter(), 1))
            term_scores: list[float] = []
            haystack_for_single: str | None = None
            for tok, idf, is_single in q_info:
                if is_single:
                    if haystack_for_single is None:
                        haystack_for_single = f"{card.name} {card.description} {card.body}"
                    tf = haystack_for_single.count(tok)
                else:
                    tf = tc.get(tok, 0)
                if tf > 0:
                    tf_sat = (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl))
                    term_scores.append(idf * tf_sat)
            if not term_scores:
                continue
            num_top = sum(sorted(term_scores, reverse=True)[:k_top])
            ratio = num_top / den_top
            scores[cid] = ratio / (ratio + 0.65)
        return scores

    def search_scope(
        self,
        *,
        query_tokens: Sequence[str],
        single_cjk: Sequence[str],
        query_vector: tuple[float, ...] | None = None,
        embedding_model: str = "",
        embedding_dims: int = 0,
        kind: str | None = None,
        ids: Sequence[str] | None = None,
        include_history: bool = False,
        now_utc: str | None = None,
    ) -> tuple[dict[str, tuple[float, float, float]], int, int, int, dict[str, tuple[float, ...]]]:
        """在当前作用域执行三路检索，返回 `(card_id -> (s_fts, s_vec, s_graph), fts_cnt, vec_cnt, graph_cnt, card_vecs)`。"""
        if self._conn is None or not self._card_cache:
            return {}, 0, 0, 0, {}

        now_str = now_utc or utc_now_iso()
        eligible_ids: set[str] = set()
        id_filter = set(ids) if ids is not None else None
        for cid, card in self._card_cache.items():
            if id_filter is not None and cid not in id_filter:
                continue
            if kind is not None and card.kind != kind:
                continue
            if not include_history:
                if card.status != "active":
                    continue
                if card.valid_until and card.valid_until <= now_str:
                    continue
            eligible_ids.add(cid)

        if not eligible_ids:
            return {}, 0, 0, 0, {}

        # --- 路 1：FTS5 初筛（<= 64 候选）+ 单字 CJK INSTR 精确兜底 ---
        fts_candidates: list[str] = []
        seen_fts: set[str] = set()
        if query_tokens:
            fts_expr = " OR ".join('"' + tok.replace('"', '""') + '"' for tok in query_tokens)
            try:
                rows = self._conn.execute(
                    "SELECT card_id FROM fts_cards WHERE fts_cards MATCH ? ORDER BY rank LIMIT 64",
                    (fts_expr,),
                ).fetchall()
                for r in rows:
                    cid = r["card_id"]
                    if cid in eligible_ids and cid not in seen_fts:
                        seen_fts.add(cid)
                        fts_candidates.append(cid)
            except sqlite3.OperationalError:
                pass

        if single_cjk:
            for ch in single_cjk:
                rows = self._conn.execute(
                    """
                    SELECT id FROM cards
                    WHERE INSTR(name || ' ' || description || ' ' || body, ?) > 0
                    LIMIT 64
                    """,
                    (ch,),
                ).fetchall()
                for r in rows:
                    cid = r["id"]
                    if cid in eligible_ids and cid not in seen_fts:
                        seen_fts.add(cid)
                        fts_candidates.append(cid)

        s_fts_map = self._compute_bm25_plus_scores(fts_candidates, query_tokens, single_cjk)
        fts_count = len(s_fts_map)

        # --- 路 2：可选校准向量检索（math.sumprod 零 NumPy）---
        s_vec_map: dict[str, float] = {}
        card_vecs: dict[str, tuple[float, ...]] = {}
        if query_vector is not None and embedding_model and embedding_dims > 0:
            rows = self._conn.execute(
                """
                SELECT c.id, e.vec
                FROM cards c
                JOIN embeddings e ON e.content_sha256 = c.content_sha256
                WHERE e.model = ? AND e.dims = ?
                """,
                (embedding_model, embedding_dims),
            ).fetchall()
            raw_cos: dict[str, float] = {}
            for r in rows:
                cid = r["id"]
                if cid not in eligible_ids:
                    continue
                vec = _unpack_vector(r["vec"])
                if len(vec) != len(query_vector):
                    continue
                card_vecs[cid] = vec
                raw_cos[cid] = math.sumprod(query_vector, vec)
            if raw_cos:
                floor, ceil = _calibration_bounds(embedding_model, list(raw_cos.values()))
                denom = max(0.10, ceil - floor)
                for cid, cos in raw_cos.items():
                    norm = min(1.0, max(0.0, (cos - floor) / denom))
                    if norm > 0.0:
                        s_vec_map[cid] = norm
        vec_count = len(s_vec_map)

        # --- 路 3：确定性 1 跳代码锚点扩展（仅 N >= 5 启用，枢纽剪枝 + 去自环）---
        s_graph_map: dict[str, float] = {}
        n_active = self._active_count
        if n_active >= 5:
            seed_scores: dict[str, float] = {}
            for cid in set(s_fts_map) | set(s_vec_map):
                sf = s_fts_map.get(cid, 0.0)
                sv = s_vec_map.get(cid, 0.0)
                base = (
                    max(sf, sv) + 0.35 * (1.0 - max(sf, sv)) * min(sf, sv)
                    if query_vector is not None
                    else sf
                )
                if base >= 0.25:
                    seed_scores[cid] = base
            top_seeds = sorted(seed_scores.items(), key=lambda x: x[1], reverse=True)[:5]
            if top_seeds:
                max_df = min(50, max(2, n_active // 4))
                idf_max = math.log(2.0 + n_active / 0.5)
                raw_graph: dict[str, float] = {}
                for seed_id, seed_score in top_seeds:
                    rows = self._conn.execute(
                        """
                        SELECT ca2.card_id AS neighbor_id, ca1.anchor_key,
                               (SELECT COUNT(*) FROM card_anchors ca3 WHERE ca3.anchor_key = ca1.anchor_key) AS anchor_df
                        FROM card_anchors ca1
                        JOIN card_anchors ca2 ON ca1.anchor_key = ca2.anchor_key
                        WHERE ca1.card_id = ?
                          AND ca2.card_id != ?
                        GROUP BY ca2.card_id, ca1.anchor_key
                        """,
                        (seed_id, seed_id),
                    ).fetchall()
                    for r in rows:
                        nid = r["neighbor_id"]
                        adf = int(r["anchor_df"])
                        if nid not in eligible_ids or not (2 <= adf <= max_df):
                            continue
                        anchor_idf = math.log(2.0 + max(0, n_active - adf) / (adf + 0.5))
                        contrib = seed_score * (anchor_idf / max(1e-9, idf_max))
                        raw_graph[nid] = raw_graph.get(nid, 0.0) + contrib
                for nid, g in raw_graph.items():
                    if g > 0.0:
                        s_graph_map[nid] = g / (g + 0.5)
        graph_count = len(s_graph_map)

        combined: dict[str, tuple[float, float, float]] = {}
        for cid in set(s_fts_map) | set(s_vec_map) | set(s_graph_map):
            combined[cid] = (
                s_fts_map.get(cid, 0.0),
                s_vec_map.get(cid, 0.0),
                s_graph_map.get(cid, 0.0),
            )
        return combined, fts_count, vec_count, graph_count, card_vecs


async def hybrid_search_scopes(
    *,
    query: str,
    project_index: ScopeSQLiteIndex | None,
    global_index: ScopeSQLiteIndex | None,
    policy: ScopedMemoryPolicy,
    sandbox: WorkspaceSandbox | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    budget_callback: Any | None = None,
    mode: Literal["passive", "explicit"] = "passive",
    scope: Literal["all", "project", "global"] = "all",
    kind: str | None = None,
    ids: Sequence[str] | None = None,
    include_history: bool = False,
    limit: int = 3,
    now: datetime | None = None,
) -> tuple[list[RecallHit], RecallDebugTrace]:
    """跨 Project / Global 双作用域统一混合检索入口（含短句门控、Noisy-OR、过期校验与冲突覆盖）。"""
    t0 = time.perf_counter()
    now_dt = now or datetime.now(timezone.utc)
    now_iso = now_dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")

    # 1. 被动模式短句零查询门控（0 SQLite、0 向量调用、p95 < 0.2ms）
    if mode == "passive" and is_short_utterance_gated(query):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return [], RecallDebugTrace(
            query=query,
            mode=mode,
            short_utterance_gated=True,
            query_tokens=(),
            fts_candidate_count=0,
            vec_candidate_count=0,
            graph_candidate_count=0,
            scored_items=(),
            dropped=(),
            selected_ids=(),
            latency_ms=elapsed,
        )

    use_project = (
        project_index is not None
        and policy.allow_project_read
        and scope in ("all", "project")
    )
    use_global = (
        global_index is not None
        and policy.include_global
        and scope in ("all", "global")
    )

    if use_project and project_index is not None:
        await project_index.ensure_synced(
            embedding_provider=embedding_provider,
            budget_callback=budget_callback,
        )
    if use_global and global_index is not None:
        await global_index.ensure_synced(
            embedding_provider=embedding_provider,
            budget_callback=budget_callback,
        )

    # 2. 显式模式空查询列表（或按 ids 精准拉取）
    if mode == "explicit" and not query.strip():
        listed: list[MemoryCard] = []
        if use_project and project_index is not None:
            listed.extend(
                project_index.list_cards(
                    include_history=include_history, kind=kind, ids=ids, now_utc=now_iso
                )
            )
        if use_global and global_index is not None:
            listed.extend(
                global_index.list_cards(
                    include_history=include_history, kind=kind, ids=ids, now_utc=now_iso
                )
            )
        listed.sort(key=lambda c: (c.updated_at, c.id), reverse=True)
        hits: list[RecallHit] = []
        traces: list[ScoredCandidateTrace] = []
        for card in listed[: max(1, limit)]:
            if policy.allowed_kinds is not None and card.kind not in policy.allowed_kinds:
                continue
            sf, st_label = verify_file_anchors(card, sandbox)
            tr = ScoredCandidateTrace(
                card_id=card.id,
                name=card.name,
                scope=card.scope,
                kind=card.kind,
                s_fts=1.0,
                s_vec=0.0,
                s_graph=0.0,
                r_base=1.0,
                r_total=1.0,
                stale_factor=sf,
                staleness=st_label,
                s_decayed=sf,
                final_score=sf,
            )
            hits.append(RecallHit(card=card, score=sf, staleness=st_label, stale_factor=sf, trace=tr))
            traces.append(tr)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return hits, RecallDebugTrace(
            query=query,
            mode=mode,
            short_utterance_gated=False,
            query_tokens=(),
            fts_candidate_count=len(listed),
            vec_candidate_count=0,
            graph_candidate_count=0,
            scored_items=tuple(traces),
            dropped=(),
            selected_ids=tuple(h.card.id for h in hits),
            latency_ms=elapsed,
        )

    # 3. 混合检索（BM25+ / 可选校准向量 / 1 跳锚点）
    q_tokens, single_cjk = tokenize_bilingual(query, for_query=True)
    q_vec: tuple[float, ...] | None = None
    em_model = ""
    em_dims = 0
    if embedding_provider is not None and query.strip():
        try:
            em_res = await embedding_provider.embed([query])
            if budget_callback is not None:
                budget_callback(em_res.usage)
            if em_res.vectors:
                q_vec = em_res.vectors[0]
                em_model = em_res.model
                em_dims = em_res.dims
        except Exception:
            q_vec = None

    raw_candidates: list[tuple[MemoryCard, float, float, float, tuple[float, ...] | None]] = []
    fts_total = 0
    vec_total = 0
    graph_total = 0

    for active_flag, idx in ((use_project, project_index), (use_global, global_index)):
        if not active_flag or idx is None:
            continue
        scope_scores, fc, vc, gc, card_vecs = idx.search_scope(
            query_tokens=q_tokens,
            single_cjk=single_cjk,
            query_vector=q_vec,
            embedding_model=em_model,
            embedding_dims=em_dims,
            kind=kind,
            ids=ids,
            include_history=include_history,
            now_utc=now_iso,
        )
        fts_total += fc
        vec_total += vc
        graph_total += gc
        for cid, (sf, sv, sg) in scope_scores.items():
            card = idx.get_card_by_id(cid)
            if card is not None:
                raw_candidates.append((card, sf, sv, sg, card_vecs.get(cid)))

    # 4. 单调 Noisy-OR + 锚点最坏值过期 + 时间衰减 + 新鲜限定项目优先加权
    scored: list[tuple[RecallHit, tuple[float, ...] | None]] = []
    all_traces: list[ScoredCandidateTrace] = []
    dropped: list[dict[str, str]] = []
    min_threshold = PASSIVE_INJECT_THRESHOLD if mode == "passive" else 0.0

    for card, s_fts, s_vec, s_graph, c_vec in raw_candidates:
        if policy.allowed_kinds is not None and card.kind not in policy.allowed_kinds:
            dropped.append({"card_id": card.id, "reason": f"kind_not_allowed:{card.kind}"})
            continue
        if policy.candidate_filter is not None:
            ok, why = policy.candidate_filter(card)
            if not ok:
                dropped.append({"card_id": card.id, "reason": why or "candidate_filter"})
                continue

        if q_vec is not None:
            hi = max(s_fts, s_vec)
            lo = min(s_fts, s_vec)
            r_base = hi + 0.35 * (1.0 - hi) * lo
        else:
            r_base = s_fts
        r_total = 1.0 - (1.0 - r_base) * (1.0 - 0.55 * s_graph)

        stale_factor, staleness = verify_file_anchors(card, sandbox)
        beta_age, tau_days = _KIND_DECAY_PARAMS.get(card.kind, (0.20, 120.0))
        updated_dt = parse_utc_iso(card.updated_at)
        age_days = max(0.0, (now_dt - updated_dt).total_seconds() / 86400.0) if updated_dt else 0.0
        time_factor = (1.0 - beta_age) + beta_age * math.exp(-age_days / tau_days)
        s_decayed = r_total * stale_factor * time_factor

        # 项目域小幅优先加权仅在锚点完全新鲜时生效
        gamma = 0.04 if (card.scope == "project" and stale_factor == 1.0) else 0.0
        final_score = min(1.0, s_decayed * (1.0 + gamma))

        tr = ScoredCandidateTrace(
            card_id=card.id,
            name=card.name,
            scope=card.scope,
            kind=card.kind,
            s_fts=s_fts,
            s_vec=s_vec,
            s_graph=s_graph,
            r_base=r_base,
            r_total=r_total,
            stale_factor=stale_factor,
            staleness=staleness,
            s_decayed=s_decayed,
            final_score=final_score,
        )
        all_traces.append(tr)

        if s_decayed < min_threshold:
            dropped.append({"card_id": card.id, "reason": f"below_threshold:{s_decayed:.3f}"})
            continue

        scored.append(
            (
                RecallHit(
                    card=card,
                    score=final_score,
                    staleness=staleness,
                    stale_factor=stale_factor,
                    trace=tr,
                ),
                c_vec,
            )
        )

    scored.sort(key=lambda item: (item[0].score, item[0].card.updated_at, item[0].card.id), reverse=True)
    all_traces.sort(key=lambda t: t.final_score, reverse=True)

    # 5. 跨作用域冲突覆盖（Project 合法覆盖 Global）与同作用域去重
    selected: list[tuple[RecallHit, tuple[float, ...] | None]] = []
    proj_selected: list[tuple[RecallHit, tuple[float, ...] | None]] = [
        item for item in scored if item[0].card.scope == "project"
    ]

    for hit, vec in scored:
        if len(selected) >= max(1, limit):
            break
        # 若当前是 Global 卡，且存在高分冲突的 Project 卡，则 Project 合法覆盖 Global
        if hit.card.scope == "global":
            overridden_by: str | None = None
            for p_hit, p_vec in proj_selected:
                cos = math.sumprod(vec, p_vec) if (vec is not None and p_vec is not None and len(vec) == len(p_vec)) else None
                if cards_conflict_cross_scope(p_hit.card, hit.card, cos_sim=cos):
                    overridden_by = p_hit.card.id
                    break
            if overridden_by is not None:
                dropped.append({"card_id": hit.card.id, "reason": f"overridden_by_project:{overridden_by}"})
                continue

        # 同作用域重复卡抑制
        dup_of: str | None = None
        for s_hit, s_vec in selected:
            if s_hit.card.scope != hit.card.scope:
                continue
            cos = math.sumprod(vec, s_vec) if (vec is not None and s_vec is not None and len(vec) == len(s_vec)) else None
            if cards_duplicate_same_scope(s_hit.card, hit.card, cos_sim=cos):
                dup_of = s_hit.card.id
                break
        if dup_of is not None:
            dropped.append({"card_id": hit.card.id, "reason": f"duplicate_of:{dup_of}"})
            continue

        selected.append((hit, vec))

    final_hits = [h for h, _ in selected]
    elapsed = (time.perf_counter() - t0) * 1000.0
    trace = RecallDebugTrace(
        query=query,
        mode=mode,
        short_utterance_gated=False,
        query_tokens=tuple([*q_tokens, *single_cjk]),
        fts_candidate_count=fts_total,
        vec_candidate_count=vec_total,
        graph_candidate_count=graph_total,
        scored_items=tuple(all_traces[:20]),
        dropped=tuple(dropped[:30]),
        selected_ids=tuple(h.card.id for h in final_hits),
        latency_ms=elapsed,
    )
    return final_hits, trace
