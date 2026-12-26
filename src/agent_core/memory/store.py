"""L6 L3 长期记忆真源存储（Markdown SSOT ≤10 字段 + stdlib ULID + OCC + 一次性 .v1_backup + 全序锁）。

核心约束：
- Markdown 文件为唯一真源（6 必填 + 4 稀疏可选字段），读路径 100% 零写盘；
- 卡片命名 `<slug>__<id8>.md`，支持原地归档（`status: archived`、`superseded_by`），永不搬移文件；
- 首次在含 v1 旧卡的目录启动时，在锁内一次性复制到 `.v1_backup/`，索引扫描严格忽略 `.v1_backup/` 与 `MEMORY.md`；
- 全序并发锁 `L2 (asyncio.Lock 按规范路径字典序) -> L3 (file_io.async_file_lock <dir>/.lock)`，杜绝 AB-BA 死锁。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import secrets
import shutil
import time
from typing import Any, Literal

import yaml

from ..file_io import async_file_lock, atomic_write_text, sweep_stale_tmps
from ..skills import parse_frontmatter

MemoryKind = Literal["preference", "fact", "procedure", "commitment"]
MemoryProvenance = Literal["user_stated", "verified_fix", "inferred"]
MemoryScope = Literal["project", "global"]
MemoryStatus = Literal["active", "archived"]

MEMORY_KINDS: tuple[MemoryKind, ...] = ("preference", "fact", "procedure", "commitment")
MEMORY_PROVENANCES: tuple[MemoryProvenance, ...] = ("user_stated", "verified_fix", "inferred")
PROVENANCE_RANK: dict[str, int] = {
    "inferred": 0,
    "verified_fix": 1,
    "user_stated": 2,
}

_CROCKFORD_BASE32 = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
_SLUG_CLEAN_RE = re.compile(r"[^\w]+")
_V1_TYPE_TO_KIND: dict[str, MemoryKind] = {
    "user": "preference",
    "feedback": "preference",
    "project": "fact",
    "reference": "fact",
    "preference": "preference",
    "fact": "fact",
    "procedure": "procedure",
    "commitment": "commitment",
}
_KIND_TO_LEGACY_TYPE: dict[str, str] = {
    "preference": "user",
    "fact": "project",
    "procedure": "feedback",
    "commitment": "project",
}


def utc_now_iso() -> str:
    """生成严格 UTC ISO-8601 时间戳（带 Z 尾标）。"""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def parse_utc_iso(raw: str | None) -> datetime | None:
    """安全解析 UTC ISO-8601 字符串，无效或空值返回 None。"""
    if not raw or not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def generate_ulid(timestamp_ms: int | None = None) -> str:
    """纯标准库生成 26 字符 Crockford Base32 ULID（按时间字典序递增）。"""
    ts = int(time.time() * 1000) if timestamp_ms is None else max(0, int(timestamp_ms))
    rand_bits = secrets.randbits(80)
    value = (ts << 80) | rand_bits
    chars = ["0"] * 26
    for i in range(25, -1, -1):
        chars[i] = _CROCKFORD_BASE32[value & 0x1F]
        value >>= 5
    return "".join(chars)


def card_slug(name: str, *, max_len: int = 64) -> str:
    """将卡片标题清洗为安全稳定的文件名 slug（保留中英文与数字）。"""
    slug = _SLUG_CLEAN_RE.sub("-", name.strip().lower()).strip("-_")
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("-_")
    return slug or "memory"


def card_filename(name: str, card_id: str) -> str:
    """生成 `<slug>__<id8>.md` 确定性文件名。"""
    return f"{card_slug(name)}__{card_id[:8].lower()}.md"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class MemoryCard:
    """单张长期记忆卡的不可变领域模型（≤10 Frontmatter 字段 + 正文 + 运行期元信息）。"""

    id: str
    name: str
    description: str
    kind: MemoryKind
    updated_at: str
    provenance: MemoryProvenance
    body: str
    scope: MemoryScope = "project"
    status: MemoryStatus = "active"
    superseded_by: str | None = None
    valid_until: str | None = None
    code_anchors: tuple[str, ...] = ()
    filename: str = ""
    content_sha256: str = ""

    @property
    def is_active(self) -> bool:
        return self.status == "active"

    @property
    def legacy_mem_type(self) -> str:
        return _KIND_TO_LEGACY_TYPE.get(self.kind, "project")

    def to_api_dict(
        self,
        *,
        staleness: str = "fresh",
        score: float | None = None,
    ) -> dict[str, Any]:
        """导出兼容既有 Web UI 字段 + v2 增量字段的字典。"""
        return {
            "filename": self.filename,
            "name": self.name,
            "mem_type": self.legacy_mem_type,
            "description": self.description,
            "body": self.body,
            "id": self.id,
            "kind": self.kind,
            "scope": self.scope,
            "status": self.status,
            "provenance": self.provenance,
            "updated_at": self.updated_at,
            "valid_until": self.valid_until,
            "superseded_by": self.superseded_by,
            "code_anchors": list(self.code_anchors),
            "staleness": staleness,
            "score": round(score, 4) if score is not None else None,
        }


@dataclass(frozen=True, slots=True)
class ScopedMemoryPolicy:
    """逐次调用显式传入的作用域与写权限策略对象（永不篡改共享 MemoryService 状态）。"""

    include_global: bool = True
    allow_global_write: bool = False
    allow_project_read: bool = True
    allow_project_write: bool = True
    allowed_kinds: frozenset[MemoryKind] | None = None
    candidate_filter: Callable[[MemoryCard], tuple[bool, str]] | None = None


def render_card_markdown(card: MemoryCard) -> str:
    """渲染严格 ≤10 字段的 Markdown SSOT（6 必填 + 4 稀疏可选，默认值不落盘）。"""
    fm: dict[str, Any] = {
        "id": card.id,
        "name": card.name.strip(),
        "description": card.description.strip(),
        "kind": card.kind,
        "updated_at": card.updated_at,
        "provenance": card.provenance,
    }
    if card.status != "active":
        fm["status"] = card.status
    if card.superseded_by:
        fm["superseded_by"] = card.superseded_by
    if card.valid_until:
        fm["valid_until"] = card.valid_until
    if card.scope == "project" and card.code_anchors:
        fm["code_anchors"] = list(card.code_anchors[:8])

    header = yaml.safe_dump(fm, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{header}\n---\n\n{card.body.strip()}\n"


def parse_card_markdown(
    raw_text: str,
    *,
    filename: str,
    scope: MemoryScope,
    mtime_ts: float | None = None,
) -> tuple[MemoryCard, bool]:
    """解析 Markdown 卡片（无损兼容 v1 旧卡），返回 `(MemoryCard, is_v1_card)`。"""
    metadata, body = parse_frontmatter(raw_text)
    is_v1 = not bool(metadata.get("id"))

    if is_v1:
        card_id = hashlib.sha256(filename.encode("utf-8")).hexdigest()[:16]
        raw_type = str(metadata.get("type") or metadata.get("kind") or "project").strip().lower()
        kind: MemoryKind = _V1_TYPE_TO_KIND.get(raw_type, "fact")
        provenance: MemoryProvenance = "inferred"
        if mtime_ts is not None:
            updated_at = (
                datetime.fromtimestamp(mtime_ts, tz=timezone.utc)
                .replace(microsecond=0)
                .isoformat()
                .replace("+00:00", "Z")
            )
        else:
            updated_at = utc_now_iso()
    else:
        card_id = str(metadata["id"]).strip()
        raw_kind = str(metadata.get("kind") or metadata.get("type") or "fact").strip().lower()
        kind = _V1_TYPE_TO_KIND.get(raw_kind, "fact")
        raw_prov = str(metadata.get("provenance") or "inferred").strip().lower()
        provenance = raw_prov if raw_prov in MEMORY_PROVENANCES else "inferred"  # type: ignore[assignment]
        updated_at = str(metadata.get("updated_at") or utc_now_iso()).strip()

    name = str(metadata.get("name") or Path(filename).stem).strip()
    description = str(metadata.get("description") or "").strip()
    if not description:
        first_line = next((ln.strip() for ln in body.splitlines() if ln.strip()), name)
        description = first_line[:240]

    raw_status = str(metadata.get("status") or "active").strip().lower()
    status: MemoryStatus = "archived" if raw_status == "archived" else "active"
    superseded_by_raw = metadata.get("superseded_by")
    superseded_by = str(superseded_by_raw).strip() if superseded_by_raw else None
    valid_until_raw = metadata.get("valid_until")
    valid_until = str(valid_until_raw).strip() if valid_until_raw else None

    raw_anchors = metadata.get("code_anchors")
    anchors: tuple[str, ...] = ()
    if scope == "project" and isinstance(raw_anchors, list):
        anchors = tuple(str(a).strip() for a in raw_anchors if str(a).strip())[:8]

    card = MemoryCard(
        id=card_id,
        name=name,
        description=description,
        kind=kind,
        updated_at=updated_at,
        provenance=provenance,
        body=body.strip(),
        scope=scope,
        status=status,
        superseded_by=superseded_by,
        valid_until=valid_until,
        code_anchors=anchors,
        filename=filename,
        content_sha256=sha256_text(raw_text),
    )
    return card, is_v1


class ScopeDirectoryStore:
    """单个持久化作用域目录（Project 或 Global）的纯文件读写与迁移封装。"""

    def __init__(self, directory: str | Path, *, scope: MemoryScope) -> None:
        self._dir = Path(directory)
        self._scope: MemoryScope = scope

    @property
    def directory(self) -> Path:
        return self._dir

    @property
    def scope(self) -> MemoryScope:
        return self._scope

    @property
    def lock_path(self) -> Path:
        return self._dir / ".lock"

    def resolve_card_path(self, filename: str) -> Path:
        if not filename or Path(filename).name != filename or "/" in filename or "\\" in filename:
            raise ValueError(f"Invalid memory card filename: {filename!r}")
        if filename.lower() == "memory.md":
            raise ValueError("MEMORY.md is not a memory card")
        root = self._dir.resolve(strict=False)
        candidate = (root / filename).resolve(strict=False)
        if not os.path.normcase(str(candidate)).startswith(
            os.path.normcase(str(root)) + os.sep
        ):
            raise ValueError(f"Card path escapes scope directory: {filename!r}")
        return candidate

    def iter_card_files(self) -> list[Path]:
        """列出目录顶层全部卡片 .md 文件（严格忽略 .v1_backup/ 与 MEMORY.md）。"""
        if not self._dir.is_dir():
            return []
        files: list[Path] = []
        for entry in sorted(self._dir.iterdir(), key=lambda p: p.name):
            if not entry.is_file():
                continue
            if entry.suffix.lower() != ".md":
                continue
            if entry.name.lower() == "memory.md":
                continue
            files.append(entry)
        return files

    def read_all_cards(self) -> tuple[list[MemoryCard], bool]:
        """只读扫描全部卡片（100% 零写盘），返回 `(cards, has_any_v1)`。"""
        cards: list[MemoryCard] = []
        has_v1 = False
        for path in self.iter_card_files():
            try:
                st = path.stat()
                raw_text = path.read_text(encoding="utf-8")
                card, is_v1 = parse_card_markdown(
                    raw_text,
                    filename=path.name,
                    scope=self._scope,
                    mtime_ts=st.st_mtime,
                )
                cards.append(card)
                if is_v1:
                    has_v1 = True
            except OSError:
                continue
        return cards, has_v1

    def read_card_sha256(self, filename: str) -> str | None:
        try:
            path = self.resolve_card_path(filename)
            if not path.is_file():
                return None
            return sha256_text(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def ensure_v1_backup_locked(self) -> bool:
        """必须在持锁期间调用：若目录内含 v1 旧卡且尚未备份，一次性复制到 .v1_backup/。"""
        backup_dir = self._dir / ".v1_backup"
        if backup_dir.exists() or not self._dir.is_dir():
            return False
        _, has_v1 = self.read_all_cards()
        if not has_v1:
            return False
        backup_dir.mkdir(parents=True, exist_ok=True)
        for md in sorted(self._dir.glob("*.md"), key=lambda p: p.name):
            if md.is_file():
                shutil.copy2(md, backup_dir / md.name)
        return True

    def write_card_locked(self, card: MemoryCard) -> MemoryCard:
        """必须在持锁期间调用：原子写盘单张卡片并返回携带最新 filename 与 content_sha256 的副本。"""
        self._dir.mkdir(parents=True, exist_ok=True)
        sweep_stale_tmps(self._dir, max_age_s=60.0)
        self.ensure_v1_backup_locked()
        fname = card.filename or card_filename(card.name, card.id)
        path = self.resolve_card_path(fname)
        rendered = render_card_markdown(card)
        atomic_write_text(path, rendered)
        return MemoryCard(
            id=card.id,
            name=card.name,
            description=card.description,
            kind=card.kind,
            updated_at=card.updated_at,
            provenance=card.provenance,
            body=card.body,
            scope=self._scope,
            status=card.status,
            superseded_by=card.superseded_by,
            valid_until=card.valid_until,
            code_anchors=card.code_anchors,
            filename=fname,
            content_sha256=sha256_text(rendered),
        )

    @staticmethod
    def synthesize_index_markdown(cards: Sequence[MemoryCard]) -> str:
        """在内存中动态合成兼容旧 UI 的索引摘要（热路径绝不回写 MEMORY.md）。"""
        lines = [
            f"- [{c.name}]({c.filename}) ({c.scope}/{c.kind}) - {c.description}"
            for c in sorted(cards, key=lambda x: (x.scope, x.filename))
            if c.status == "active"
        ]
        return "\n".join(lines)


@asynccontextmanager
async def acquire_scope_locks(
    directories: Sequence[Path],
    process_locks: dict[str, asyncio.Lock],
    *,
    timeout: float = 10.0,
) -> AsyncIterator[None]:
    """按规范化路径字典序全序加锁（L2 进程内 asyncio.Lock -> L3 跨进程 file_io.async_file_lock）。"""
    unique: dict[str, Path] = {}
    for d in directories:
        resolved = d.resolve(strict=False)
        unique[os.path.normcase(str(resolved))] = resolved

    ordered_keys = sorted(unique.keys())
    async with AsyncExitStack() as stack:
        for key in ordered_keys:
            lock = process_locks.setdefault(key, asyncio.Lock())
            await stack.enter_async_context(lock)
        for key in ordered_keys:
            dir_path = unique[key]
            await stack.enter_async_context(async_file_lock(dir_path / ".lock", timeout=timeout))
        yield
