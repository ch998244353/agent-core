"""L6 精简记忆工具（memory_search / memory_save / memory_forget）与被动/置顶渲染器。

安全契约：
- 仅在 enable_memory=True 时注册，strict=False；
- memory_search 自动免审批（read_only=True），内部走 mode="explicit" 且遵守当前 ScopedMemoryPolicy；
- memory_save / memory_forget 入口规范化 scope，透传 ctx.human_approved 与 ctx.run_id，子代理自动排除。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import json
from typing import Any, Literal

from ..budget import RunBudget
from ..context import ModelRetry, RunContext, ToolFailed
from ..redaction import escape_envelope_tags
from ..tools import ToolDefinition, tool
from .index import RecallHit
from .service import MemoryService
from .store import MEMORY_KINDS, MemoryCard, MemoryScope, ScopedMemoryPolicy


def _normalize_scope(raw: str | None) -> MemoryScope:
    val = (raw or "project").strip().lower()
    if val not in ("project", "global"):
        raise ModelRetry(f"Invalid scope {raw!r}: must be 'project' or 'global'.")
    return val  # type: ignore[return-value]


def render_passive_memory_block(hits: Sequence[RecallHit]) -> str:
    """将回合前 Top-3 被动召回渲染为转义防注入的 `<memory>` 紧凑摘要块。"""
    if not hits:
        return ""
    lines = ['<memory authority="conversational-memory-only">']
    for h in hits:
        c = h.card
        badge = ""
        if h.staleness == "stale":
            badge = " [STALE WARNING: anchored file modified; verify before trusting]"
        elif h.staleness == "broken":
            badge = " [BROKEN ANCHOR: anchored file missing; verify before trusting]"
        safe_name = escape_envelope_tags(c.name)
        safe_desc = escape_envelope_tags(c.description)
        anchors_note = f" | anchors: {', '.join(c.code_anchors[:3])}" if c.code_anchors else ""
        lines.append(
            f"- [{c.scope}/{c.kind}|{c.provenance}|id={c.id}] {safe_name}: {safe_desc}{anchors_note}{badge}"
        )
    lines.append("</memory>")
    return "\n".join(lines)


def render_pinned_preferences_block(
    cards: Sequence[MemoryCard],
    *,
    max_chars: int = 300,
) -> str:
    """将 Turn-1 / 压缩后置顶的 user_stated 偏好渲染为 <=300 字符的紧凑单行列表。"""
    if not cards:
        return ""
    items: list[str] = []
    used = 0
    for card in cards:
        safe = escape_envelope_tags(card.description.strip())
        entry = f"- {safe}"
        if items and used + len(entry) + 1 > max_chars:
            break
        items.append(entry)
        used += len(entry) + 1
    if not items:
        return ""
    return '<memory authority="pinned-user-preferences">\n' + "\n".join(items) + "\n</memory>"


def create_memory_tools(
    service: MemoryService,
    *,
    policy_provider: Callable[[], ScopedMemoryPolicy],
    budget_provider: Callable[[], RunBudget | None] | None = None,
    session_id_provider: Callable[[], str] | None = None,
) -> tuple[ToolDefinition, ...]:
    """创建 3 个精简长期记忆工具：memory_search / memory_save / memory_forget（strict=False）。"""

    @tool(name="memory_search", read_only=True, strict=False)
    async def memory_search(
        ctx: RunContext[Any],
        query: str = "",
        ids: list[str] | None = None,
        scope: Literal["all", "project", "global"] = "all",
        kind: str | None = None,
        include_history: bool = False,
        limit: int = 5,
    ) -> str:
        """检索或列出跨会话长期记忆卡片（支持关键词、语义、按 ID 或按分类过滤）。

        Args:
            query: 搜索词或自然语言问题；为空时按更新时间倒序列出记忆卡。
            ids: 可选卡片 ID 列表，仅拉取指定卡片完整正文。
            scope: 检索范围，'all' / 'project' / 'global'。
            kind: 可选分类过滤，'preference' / 'fact' / 'procedure' / 'commitment'。
            include_history: 是否包含已归档或已过期的历史卡片。
            limit: 返回条数上限（默认 5，最大 20）。
        """
        _ = ctx
        norm_scope = (scope or "all").strip().lower()
        if norm_scope not in ("all", "project", "global"):
            raise ModelRetry(f"Invalid scope {scope!r}: expected 'all', 'project', or 'global'.")
        if kind is not None and kind.strip().lower() not in MEMORY_KINDS:
            raise ModelRetry(f"Invalid kind {kind!r}: expected one of {MEMORY_KINDS}.")
        eff_limit = max(1, min(20, int(limit)))
        policy = policy_provider()
        budget = budget_provider() if budget_provider is not None else ctx.run_budget

        hits, _ = await service.recall(
            query,
            policy=policy,
            mode="explicit",
            scope=norm_scope,  # type: ignore[arg-type]
            kind=kind.strip().lower() if kind else None,
            ids=ids,
            include_history=include_history,
            limit=eff_limit,
            budget=budget,
        )
        if not hits:
            return "No matching memories found."
        payload = [
            {
                "id": h.card.id,
                "scope": h.card.scope,
                "kind": h.card.kind,
                "provenance": h.card.provenance,
                "status": h.card.status,
                "name": h.card.name,
                "description": h.card.description,
                "body": h.card.body,
                "updated_at": h.card.updated_at,
                "code_anchors": list(h.card.code_anchors),
                "staleness": h.staleness,
                "score": round(h.score, 4),
            }
            for h in hits
        ]
        return json.dumps(payload, ensure_ascii=False, indent=2)

    @tool(name="memory_save", read_only=False, strict=False)
    async def memory_save(
        ctx: RunContext[Any],
        name: str,
        description: str,
        body: str,
        kind: str = "fact",
        scope: Literal["project", "global"] = "project",
        code_anchors: list[str] | None = None,
        valid_until: str | None = None,
    ) -> str:
        """保存一条可复用的跨会话长期记忆卡（写入全局记忆需人工审批）。

        Args:
            name: 简短清晰的记忆标题。
            description: 一句话摘要（用于快速检索与被动提示）。
            body: 详细内容（支持 Markdown）。
            kind: 分类：preference | fact | procedure | commitment。
            scope: 作用域：project（当前仓库）或 global（跨仓库，需人工审批）。
            code_anchors: 可选关联仓库相对文件路径列表（仅 project 生效，最多 8 条）。
            valid_until: 可选 UTC ISO-8601 到期时间（无明确到期日请留空）。
        """
        norm_scope = _normalize_scope(scope)
        policy = policy_provider()
        if norm_scope == "global" and ctx.human_approved:
            policy = ScopedMemoryPolicy(
                include_global=policy.include_global,
                allow_global_write=True,
                allow_project_read=policy.allow_project_read,
                allow_project_write=policy.allow_project_write,
                allowed_kinds=policy.allowed_kinds,
                candidate_filter=policy.candidate_filter,
            )
        sid = session_id_provider() if session_id_provider is not None else ""
        try:
            saved = await service.save_card(
                name=name,
                description=description,
                body=body,
                kind=kind,
                scope=norm_scope,
                code_anchors=code_anchors or (),
                valid_until=valid_until,
                policy=policy,
                source="tool",
                human_approved=ctx.human_approved,
                explicit_user_action=False,
                run_id=ctx.run_id,
                session_id=sid,
            )
        except PermissionError as exc:
            raise ToolFailed(str(exc)) from exc
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc

        return json.dumps(
            {
                "saved": True,
                "id": saved.id,
                "scope": saved.scope,
                "kind": saved.kind,
                "provenance": saved.provenance,
                "filename": saved.filename,
                "code_anchors": list(saved.code_anchors),
            },
            ensure_ascii=False,
        )

    @tool(name="memory_forget", read_only=False, strict=False)
    async def memory_forget(
        ctx: RunContext[Any],
        id: str,
        scope: Literal["project", "global"] = "project",
        reason: str = "",
    ) -> str:
        """原地归档一条过时或错误的长期记忆卡（删全局或 user_stated 卡需人工审批）。

        Args:
            id: 要归档的卡片 ID。
            scope: 卡片所属作用域：project 或 global。
            reason: 归档原因说明。
        """
        norm_scope = _normalize_scope(scope)
        if not id or not id.strip():
            raise ModelRetry("id must be a non-empty memory card ID.")
        policy = policy_provider()
        if norm_scope == "global" and ctx.human_approved:
            policy = ScopedMemoryPolicy(
                include_global=policy.include_global,
                allow_global_write=True,
                allow_project_read=policy.allow_project_read,
                allow_project_write=policy.allow_project_write,
                allowed_kinds=policy.allowed_kinds,
                candidate_filter=policy.candidate_filter,
            )
        sid = session_id_provider() if session_id_provider is not None else ""
        try:
            archived = await service.forget_card(
                id.strip(),
                scope=norm_scope,
                reason=reason,
                policy=policy,
                human_approved=ctx.human_approved,
                explicit_user_action=False,
                session_id=sid,
            )
        except PermissionError as exc:
            raise ToolFailed(str(exc)) from exc
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc

        if archived is None:
            return json.dumps({"archived": False, "id": id.strip(), "reason": "not found"})
        return json.dumps(
            {"archived": True, "id": archived.id, "scope": archived.scope, "status": archived.status},
            ensure_ascii=False,
        )

    return (memory_search, memory_save, memory_forget)
