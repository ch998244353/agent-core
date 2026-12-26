"""L1 对话历史协议不变量、可行压缩切点阶梯与共享交接渲染纯函数（仅依赖 L0）。

设计目的：
- 把工具配对校验、未读工具定位、加密思考识别、3 级切点阶梯、统一交接渲染与压缩前思考剥离
  沉淀到 L1，让 L4a compaction.py 与 L5 session.py 共用完全一致的纯函数逻辑，
  保证实时内存压缩与重启后 JSONL 回放字节级一致且无任何循环导入。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from .messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ResponsePart,
    RetryPart,
    TextPart,
    ThinkingPart,
    ToolReturnPart,
)
from .redaction import escape_envelope_tags, redact_secrets, strip_invisible_and_bidi

# OpenAI 兼容层借用 ThinkingPart.signature 记录的原始字段名标签（非密码学签名）
_OPENAI_REASONING_FIELD_TAGS: frozenset[str] = frozenset(
    {"reasoning_content", "reasoning", "reasoning_text"}
)


def has_tool_calls(message: ModelMessage) -> bool:
    """判断消息是否为携带至少一个 ToolCallPart 的助手响应。"""
    return isinstance(message, ModelResponse) and bool(message.tool_calls)


def is_tool_feedback_request(message: ModelMessage) -> bool:
    """判断消息是否为承接上一轮工具调用的工具回执请求（含 ToolReturnPart 或带 call_id 的 RetryPart）。"""
    if not isinstance(message, ModelRequest):
        return False
    return any(
        isinstance(part, ToolReturnPart)
        or (isinstance(part, RetryPart) and bool(part.tool_call_id))
        for part in message.parts
    )


def feedback_call_ids(message: ModelRequest) -> set[str]:
    """提取一条 ModelRequest 中全部绑定了 tool_call_id 的回执编号集合。"""
    ids: set[str] = set()
    for part in message.parts:
        if isinstance(part, ToolReturnPart) and part.tool_call_id:
            ids.add(part.tool_call_id)
        elif isinstance(part, RetryPart) and part.tool_call_id:
            ids.add(part.tool_call_id)
    return ids


def assert_tool_pairing_valid(messages: Sequence[ModelMessage]) -> None:
    """协议不变量自检：验证历史中绝不存在悬空孤儿调用或无头孤儿回执。

    若发现违反 OpenAI / Anthropic 工具配对契约的情况，立即抛出 ValueError 并指出精确索引。
    """
    pending_call_ids: set[str] = set()
    for idx, msg in enumerate(messages):
        if pending_call_ids:
            if not isinstance(msg, ModelRequest):
                raise ValueError(
                    f"Message {idx} must be a tool feedback ModelRequest for pending calls {sorted(pending_call_ids)}"
                )
            returned_ids = feedback_call_ids(msg)
            missing = pending_call_ids - returned_ids
            extra = returned_ids - pending_call_ids
            if missing:
                raise ValueError(
                    f"Message {idx} is missing tool feedback for call_ids: {sorted(missing)}"
                )
            if extra:
                raise ValueError(
                    f"Message {idx} contains orphan tool feedback call_ids: {sorted(extra)}"
                )
            pending_call_ids.clear()
            continue

        if isinstance(msg, ModelRequest):
            orphan_ids = feedback_call_ids(msg)
            if orphan_ids:
                raise ValueError(
                    f"Message {idx} contains orphan tool feedback without preceding ToolCallPart: {sorted(orphan_ids)}"
                )
        elif isinstance(msg, ModelResponse) and msg.tool_calls:
            pending_call_ids = {tc.tool_call_id for tc in msg.tool_calls}

    if pending_call_ids:
        raise ValueError(
            f"Conversation ends with unresolved pending ToolCallPart call_ids: {sorted(pending_call_ids)}"
        )


def unseen_tool_return_positions(messages: Sequence[ModelMessage]) -> set[tuple[int, int]]:
    """定位最后一条 ModelResponse 之后、模型尚未阅读过的最新 ToolReturnPart 坐标集合。"""
    last_response_idx = next(
        (idx for idx in range(len(messages) - 1, -1, -1) if isinstance(messages[idx], ModelResponse)),
        -1,
    )
    positions: set[tuple[int, int]] = set()
    for msg_idx in range(last_response_idx + 1, len(messages)):
        msg = messages[msg_idx]
        if not isinstance(msg, ModelRequest):
            continue
        for part_idx, part in enumerate(msg.parts):
            if isinstance(part, ToolReturnPart):
                positions.add((msg_idx, part_idx))
    return positions


def is_cryptographic_thinking(part: ThinkingPart) -> bool:
    """判断 ThinkingPart 是否带有密码学签名或 redacted 密文（不可随意篡改或遮蔽）。

    注意：OpenAI 兼容层在 signature 字段里存入的字段名标签（reasoning_content/reasoning/reasoning_text）
    仅作回传字段提示，不属于密码学签名。
    """
    if part.redacted:
        return True
    sig = (part.signature or "").strip()
    return bool(sig) and sig not in _OPENAI_REASONING_FIELD_TAGS


def strip_thinking_from_message(
    msg: ModelMessage,
    *,
    preserve_cryptographic: bool = True,
) -> ModelMessage:
    """从单条 ModelResponse 中剥离指定类别的 ThinkingPart（绝不产生空 parts 响应）。"""
    if not isinstance(msg, ModelResponse):
        return msg
    kept: list[ResponsePart] = []
    removed = False
    for part in msg.parts:
        if isinstance(part, ThinkingPart):
            if preserve_cryptographic and is_cryptographic_thinking(part):
                kept.append(part)
            else:
                removed = True
                continue
        else:
            kept.append(part)
    if not removed:
        return msg
    if not kept:
        kept.append(TextPart(content=""))
    return replace(msg, parts=tuple(kept))


def strip_pre_compaction_thinking(
    messages: Sequence[ModelMessage],
    *,
    preserve_cryptographic: bool = True,
) -> list[ModelMessage]:
    """实时内存压缩与重启回放共用的压缩前思考链剥离函数（保证 KV Cache 前缀字节级一致）。"""
    return [
        strip_thinking_from_message(msg, preserve_cryptographic=preserve_cryptographic)
        for msg in messages
    ]


@dataclass(frozen=True, slots=True)
class CompactionCut:
    """3 级可行切点阶梯的计算结果。"""

    level: Literal[0, 1, 2]
    cut_index: int | None
    compacted_tokens: int
    kept_tokens: int


def find_compaction_cut_point(
    messages: Sequence[ModelMessage],
    *,
    usable_tokens: int,
    token_estimator: Callable[[ModelMessage], int],
    active_turn_start: int | None = None,
) -> CompactionCut:
    """3 级可行切点阶梯：Level 0（整轮）→ Level 1（轮内安全配对）→ Level 2（全量交接）。

    保证切分后的保留尾段 100% 满足工具配对不变量且绝不劈碎未读工具回执。
    """
    n = len(messages)
    if n == 0:
        return CompactionCut(level=2, cut_index=None, compacted_tokens=0, kept_tokens=0)

    weights = [max(0, int(token_estimator(m))) for m in messages]
    prefix = [0] * (n + 1)
    for i, w in enumerate(weights):
        prefix[i + 1] = prefix[i] + w
    total_tokens = prefix[n]

    # 若末尾存在未读工具回执，定位必须保全的最小末尾下标（不可在 last_resp 与其未读回执之间切割）
    unseen = unseen_tool_return_positions(messages)
    unseen_anchor_idx: int | None = None
    if unseen:
        last_resp = next(
            (i for i in range(n - 1, -1, -1) if isinstance(messages[i], ModelResponse)),
            None,
        )
        if last_resp is not None and last_resp > 0:
            unseen_anchor_idx = last_resp

    if active_turn_start is None:
        active_turn_start = next(
            (
                i
                for i in range(n - 1, -1, -1)
                if isinstance(messages[i], ModelRequest) and not is_tool_feedback_request(messages[i])
            ),
            n,
        )

    tail_cap = max(1, int(0.25 * usable_tokens))
    # 兼容大窗口（固定 4000 保底）与压测小窗口 override（按 30% 可用窗平滑缩放）
    min_compacted = max(min(4_000, int(0.30 * usable_tokens)), int(0.15 * total_tokens))

    # --- Level 0：整轮安全切点（0 < idx <= active_turn_start，非工具 ModelRequest）---
    l0_limit = min(active_turn_start, unseen_anchor_idx if unseen_anchor_idx is not None else active_turn_start)
    for idx in range(1, min(l0_limit, n - 1) + 1):
        msg = messages[idx]
        if not isinstance(msg, ModelRequest) or is_tool_feedback_request(msg):
            continue
        compacted_toks = prefix[idx]
        kept_toks = total_tokens - compacted_toks
        if kept_toks <= tail_cap and compacted_toks >= min_compacted:
            return CompactionCut(
                level=0,
                cut_index=idx,
                compacted_tokens=compacted_toks,
                kept_tokens=kept_toks,
            )

    # --- Level 1：轮内安全切点（切在已完成工具配对之后的 ModelResponse 边界）---
    l1_candidates: list[int] = []
    max_l1_idx = unseen_anchor_idx if unseen_anchor_idx is not None else (n - 1)
    for idx in range(1, min(max_l1_idx, n - 1) + 1):
        if not isinstance(messages[idx], ModelResponse):
            continue
        if has_tool_calls(messages[idx - 1]):
            continue
        compacted_toks = prefix[idx]
        kept_toks = total_tokens - compacted_toks
        if kept_toks <= tail_cap and compacted_toks >= min_compacted:
            return CompactionCut(
                level=1,
                cut_index=idx,
                compacted_tokens=compacted_toks,
                kept_tokens=kept_toks,
            )
        l1_candidates.append(idx)

    # 若存在未读工具回执，强制通过 Level 1 保全最后的 ModelResponse + unseen ToolReturnPart 配对
    if unseen_anchor_idx is not None and unseen_anchor_idx > 0:
        return CompactionCut(
            level=1,
            cut_index=unseen_anchor_idx,
            compacted_tokens=prefix[unseen_anchor_idx],
            kept_tokens=total_tokens - prefix[unseen_anchor_idx],
        )

    # 若无满足双阈值的切点但存在满足最小回收量的最靠右安全轮内切点，退而检查 Level 2
    _ = l1_candidates
    return CompactionCut(level=2, cut_index=None, compacted_tokens=total_tokens, kept_tokens=0)


def post_compaction_window(messages: Sequence[ModelMessage]) -> tuple[ModelMessage, ...]:
    """返回当前模型视图中的有效压缩后消息窗口（供纯函数重锚定扫描）。"""
    return tuple(messages)


def render_compaction_handoff(
    summary: str,
    details: Mapping[str, Any] | None = None,
    *,
    active_request: str = "",
    transcript_path: str | Path | None = None,
    label: str = "Compacted",
) -> str:
    """L1 共享纯函数：统一渲染压缩交接文本（实时内存与重启 JSONL 回放字节级一致）。"""
    clean_summary = redact_secrets(escape_envelope_tags(strip_invisible_and_bidi(summary.strip())))
    lines: list[str] = [f"[{label}]"]
    if active_request and active_request.strip():
        clean_req = strip_invisible_and_bidi(active_request.strip())
        lines.append(f"\nAuthoritative request:\n{clean_req}")

    lines.append("\n<summary authority=\"compacted-reference-only\">")
    lines.append(clean_summary or "(empty summary)")
    lines.append("</summary>")

    if details:
        reanchor_lines: list[str] = []
        modified_files = details.get("modified_files") or ()
        if modified_files:
            files_str = ", ".join(str(f) for f in modified_files[:20])
            reanchor_lines.append(f"- Modified files: {files_str}")
        failed_commands = details.get("failed_commands") or ()
        if failed_commands:
            cmds_str = "; ".join(
                redact_secrets(escape_envelope_tags(str(c))) for c in failed_commands[:8]
            )
            reanchor_lines.append(f"- Recent failures: {cmds_str}")
        active_todos = details.get("active_todos") or ()
        if active_todos:
            todos_str = "; ".join(
                redact_secrets(escape_envelope_tags(str(t))) for t in active_todos[:10]
            )
            reanchor_lines.append(f"- Active tasks/todos: {todos_str}")
        git_snapshot = details.get("git_snapshot")
        if git_snapshot:
            clean_git = redact_secrets(escape_envelope_tags(strip_invisible_and_bidi(str(git_snapshot).strip())))
            if clean_git:
                reanchor_lines.append(f"- Workspace git state:\n{clean_git}")
        extra_notes = details.get("reanchor_notes") or ()
        for note in extra_notes:
            clean_note = redact_secrets(escape_envelope_tags(strip_invisible_and_bidi(str(note).strip())))
            if clean_note:
                reanchor_lines.append(f"- {clean_note}")

        if reanchor_lines:
            lines.append("\n<reanchor authority=\"workspace-ground-truth\">")
            lines.extend(reanchor_lines)
            lines.append("</reanchor>")

    if transcript_path is not None and str(transcript_path).strip():
        lines.append(f"\nFull transcript: {transcript_path}")

    return "\n".join(lines)


def merge_handoff_into_kept(
    handoff_text: str,
    kept_messages: Sequence[ModelMessage],
    *,
    system_prompt: str | None = None,
) -> list[ModelMessage]:
    """将压缩交接块与保留尾段合并，统一覆盖 Level 0/1/2 且严禁产出相邻 ModelRequest。

    - Level 2（kept_messages 为空）：返回单条带 system_prompt 的 ModelRequest；
    - Level 0（kept_messages[0] 为非工具 ModelRequest）：合并交接块到 kept_messages[0].parts 头部；
    - Level 1（kept_messages[0] 为 ModelResponse）：在前面插入交接 ModelRequest，自然保持 user/assistant 交替。
    """
    if not kept_messages:
        return [ModelRequest.user_text(handoff_text, system_prompt=system_prompt)]

    first = kept_messages[0]
    if isinstance(first, ModelRequest) and not is_tool_feedback_request(first):
        merged_first = ModelRequest(
            parts=(TextPart(content=handoff_text), *first.parts),
            system_prompt=system_prompt if system_prompt is not None else first.system_prompt,
        )
        rest: list[ModelMessage] = []
        for msg in kept_messages[1:]:
            if isinstance(msg, ModelRequest) and msg.system_prompt:
                rest.append(ModelRequest(parts=msg.parts, system_prompt=None))
            else:
                rest.append(msg)
        return [merged_first, *rest]

    # Level 1（首条为 ModelResponse）或其他情况：交接块作为首条 ModelRequest，清理后续重复 system_prompt
    handoff_req = ModelRequest.user_text(handoff_text, system_prompt=system_prompt)
    cleaned_tail: list[ModelMessage] = []
    for msg in kept_messages:
        if isinstance(msg, ModelRequest) and msg.system_prompt:
            cleaned_tail.append(ModelRequest(parts=msg.parts, system_prompt=None))
        else:
            cleaned_tail.append(msg)
    return [handoff_req, *cleaned_tail]
