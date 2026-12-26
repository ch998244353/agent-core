"""M01: 发送前历史清洗管道（防 400 协议自愈、跨模型思考剥离、非视觉降级与 ID 归一化）。

对标 pi/packages/ai/src/api/transform-messages.ts 与 pydantic-ai/models/_tool_call_ids.py：
- 纯函数变换，绝不原地篡改原始历史消息；
- 在真正投影为厂商 JSON 之前，把残缺响应、孤儿工具调用、跨模型思考链与不兼容多模态全部洗净。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
import hashlib
import re

from ..messages import (
    ImagePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RequestPart,
    ResponsePart,
    RetryPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
)

NON_VISION_IMAGE_PLACEHOLDER = "(image omitted: model does not support images)"
ORPHAN_TOOL_RESULT_TEXT = "No result provided"

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")
_UNSAFE_CHARS_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass(frozen=True, slots=True)
class ModelCapabilities:
    """目标模型的能力画像，决定发送前历史清洗与协议字段的降级/门控策略。"""

    supports_images: bool = True
    supports_reasoning: bool = True
    max_tool_call_id_length: int | None = None
    strict_alnum_tool_call_id: bool = False
    strict_role_alternation: bool = False
    supports_prompt_cache_key: bool = False
    requires_reasoning_content_on_tool_calls: bool = False


def normalize_tool_call_id(
    tool_call_id: str,
    *,
    max_length: int | None = None,
    strict_alnum: bool = False,
) -> str:
    """按目标厂商约束确定性清洗 tool_call_id（合法且未超长时原样返回以保住 KV Cache）。"""
    needs_char_clean = strict_alnum and not _SAFE_ID_RE.match(tool_call_id)
    needs_len_clean = max_length is not None and len(tool_call_id) > max_length
    if not needs_char_clean and not needs_len_clean:
        return tool_call_id

    digest = hashlib.sha256(tool_call_id.encode("utf-8")).hexdigest()[:12]
    cleaned_prefix = _UNSAFE_CHARS_RE.sub("_", tool_call_id).strip("_") or "call"
    limit = max_length if max_length is not None else 64
    suffix = f"_{digest}"
    if limit <= len(suffix):
        return digest[:limit]
    prefix_budget = limit - len(suffix)
    return f"{cleaned_prefix[:prefix_budget]}{suffix}"


def _is_same_origin_model(
    resp: ModelResponse,
    *,
    target_model: str,
    target_provider: str,
) -> bool:
    """判断历史响应是否与当前目标模型同源（跨模型切换时禁止回传原模型思考链）。"""
    if resp.model and target_model and resp.model != target_model:
        return False
    if resp.provider and target_provider and resp.provider != target_provider:
        return False
    return True


def _downgrade_tool_return_images(part: ToolReturnPart) -> ToolReturnPart:
    """将非视觉模型无法消费的多模态 ToolReturnPart 内部图片降级为纯文本占位。"""
    if isinstance(part.content, str) or not part.has_images:
        return part
    text_pieces: list[str] = []
    prev_was_placeholder = False
    for block in part.content:
        if isinstance(block, ImagePart):
            if not prev_was_placeholder:
                text_pieces.append(NON_VISION_IMAGE_PLACEHOLDER)
                prev_was_placeholder = True
            continue
        text_pieces.append(block.content)
        prev_was_placeholder = block.content == NON_VISION_IMAGE_PLACEHOLDER
    return replace(part, content="\n".join(text_pieces))


def _downgrade_request_images(parts: Sequence[RequestPart]) -> list[RequestPart]:
    """将非视觉模型不支持的 ImagePart（含多模态 ToolReturnPart 内部图片）安全降级为文本占位。"""
    result: list[RequestPart] = []
    prev_was_placeholder = False
    for part in parts:
        if isinstance(part, ImagePart):
            if not prev_was_placeholder:
                result.append(TextPart(content=NON_VISION_IMAGE_PLACEHOLDER))
                prev_was_placeholder = True
            continue
        if isinstance(part, ToolReturnPart):
            result.append(_downgrade_tool_return_images(part))
            prev_was_placeholder = False
            continue
        result.append(part)
        prev_was_placeholder = isinstance(part, TextPart) and part.content == NON_VISION_IMAGE_PLACEHOLDER
    return result


def _merge_usage(left: Usage, right: Usage) -> Usage:
    cost: float | None
    if left.cost_usd is None and right.cost_usd is None:
        cost = None
    else:
        cost = round((left.cost_usd or 0.0) + (right.cost_usd or 0.0), 6)
    return Usage(
        input_tokens=left.input_tokens + right.input_tokens,
        output_tokens=left.output_tokens + right.output_tokens,
        reasoning_tokens=left.reasoning_tokens + right.reasoning_tokens,
        cache_read_tokens=left.cache_read_tokens + right.cache_read_tokens,
        cache_write_tokens=left.cache_write_tokens + right.cache_write_tokens,
        cost_usd=cost,
    )


def _merge_adjacent_same_role(messages: Sequence[ModelMessage]) -> list[ModelMessage]:
    """满足严格交替角色协议（Anthropic / DeepSeek-R1）：合并相邻的同角色消息。"""
    merged: list[ModelMessage] = []
    for msg in messages:
        if not merged:
            merged.append(msg)
            continue
        prev = merged[-1]
        if isinstance(prev, ModelRequest) and isinstance(msg, ModelRequest):
            if prev.system_prompt and msg.system_prompt and prev.system_prompt != msg.system_prompt:
                combined_sys: str | None = f"{prev.system_prompt}\n\n{msg.system_prompt}"
            else:
                combined_sys = prev.system_prompt or msg.system_prompt
            merged[-1] = ModelRequest(
                parts=(*prev.parts, *msg.parts),
                system_prompt=combined_sys,
            )
        elif isinstance(prev, ModelResponse) and isinstance(msg, ModelResponse):
            merged[-1] = replace(
                msg,
                parts=(*prev.parts, *msg.parts),
                usage=_merge_usage(prev.usage, msg.usage),
            )
        else:
            merged.append(msg)
    return merged


def sanitize_messages(
    messages: Sequence[ModelMessage],
    *,
    target_model: str = "",
    target_provider: str = "",
    capabilities: ModelCapabilities | None = None,
) -> list[ModelMessage]:
    """两趟纯函数历史清洗管道，保障发往模型 API 的消息序列 100% 合法不炸 400。

    第一趟：跳过 incomplete/interrupted 残缺响应、按同源策略剥离跨模型思考链、
           对非视觉模型降级图片，并建立一致的 tool_call_id 清洗映射表；
    第二趟：追踪未闭合的 ToolCallPart，在用户插话/新助手回复/历史末尾自动合成占位
           ToolReturnPart，彻底消除“孤儿 tool_call_id”导致的 400 死锁。
    """
    caps = capabilities or ModelCapabilities()
    id_map: dict[str, str] = {}
    dropped_call_ids: set[str] = set()
    first_pass: list[ModelMessage] = []

    # --- 第一趟：残缺过滤、跨模型思考剥离、非视觉图片降级与 ID 归一化 ---
    for msg in messages:
        if isinstance(msg, ModelResponse):
            if msg.state in ("incomplete", "interrupted"):
                # 残缺或中断响应不可回放，同时记录其包含的工具 ID 以便后续丢弃对应悬空返回
                for call in msg.tool_calls:
                    dropped_call_ids.add(call.tool_call_id)
                continue

            same_model = _is_same_origin_model(
                msg,
                target_model=target_model,
                target_provider=target_provider,
            )
            new_resp_parts: list[ResponsePart] = []
            for part in msg.parts:
                if isinstance(part, ThinkingPart):
                    if not caps.supports_reasoning or not same_model:
                        continue
                    if not part.redacted and not part.signature and not part.content.strip():
                        continue
                    new_resp_parts.append(part)
                elif isinstance(part, ToolCallPart):
                    new_id = normalize_tool_call_id(
                        part.tool_call_id,
                        max_length=caps.max_tool_call_id_length,
                        strict_alnum=caps.strict_alnum_tool_call_id,
                    )
                    if new_id != part.tool_call_id:
                        id_map[part.tool_call_id] = new_id
                        part = replace(part, tool_call_id=new_id)
                    new_resp_parts.append(part)
                else:
                    new_resp_parts.append(part)

            if not new_resp_parts:
                continue
            first_pass.append(replace(msg, parts=tuple(new_resp_parts)))

        elif isinstance(msg, ModelRequest):
            req_parts = list(msg.parts)
            if not caps.supports_images:
                req_parts = _downgrade_request_images(req_parts)

            remapped_parts: list[RequestPart] = []
            for part in req_parts:
                if isinstance(part, ToolReturnPart):
                    if part.tool_call_id in dropped_call_ids:
                        continue
                    mapped_id = id_map.get(part.tool_call_id, part.tool_call_id)
                    if mapped_id != part.tool_call_id:
                        part = replace(part, tool_call_id=mapped_id)
                    remapped_parts.append(part)
                elif isinstance(part, RetryPart) and part.tool_call_id:
                    if part.tool_call_id in dropped_call_ids:
                        continue
                    mapped_id = id_map.get(part.tool_call_id, part.tool_call_id)
                    if mapped_id != part.tool_call_id:
                        part = replace(part, tool_call_id=mapped_id)
                    remapped_parts.append(part)
                else:
                    remapped_parts.append(part)

            if remapped_parts or msg.system_prompt:
                first_pass.append(replace(msg, parts=tuple(remapped_parts)))

    # --- 第二趟：检测孤儿 ToolCallPart 并自动合成报错占位 ToolReturnPart ---
    sanitized: list[ModelMessage] = []
    pending_calls: list[ToolCallPart] = []
    answered_ids: set[str] = set()

    def build_orphan_returns() -> list[ToolReturnPart]:
        orphans = [
            ToolReturnPart(
                tool_call_id=tc.tool_call_id,
                tool_name=tc.tool_name,
                content=ORPHAN_TOOL_RESULT_TEXT,
                is_error=True,
            )
            for tc in pending_calls
            if tc.tool_call_id not in answered_ids
        ]
        pending_calls.clear()
        answered_ids.clear()
        return orphans

    for msg in first_pass:
        if isinstance(msg, ModelResponse):
            orphans = build_orphan_returns()
            if orphans:
                sanitized.append(ModelRequest(parts=tuple(orphans)))

            calls = msg.tool_calls
            if calls:
                pending_calls = list(calls)
                answered_ids = set()
            sanitized.append(msg)

        elif isinstance(msg, ModelRequest):
            pending_ids = {tc.tool_call_id for tc in pending_calls}
            tool_side_parts: list[RequestPart] = []
            user_side_parts: list[RequestPart] = []
            for part in msg.parts:
                if isinstance(part, ToolReturnPart):
                    # 丢弃切片/压缩遗留或重复的悬空 ToolReturnPart，彻底杜绝服务端 400
                    if part.tool_call_id not in pending_ids or part.tool_call_id in answered_ids:
                        continue
                    answered_ids.add(part.tool_call_id)
                    tool_side_parts.append(part)
                elif isinstance(part, RetryPart) and part.tool_call_id:
                    if part.tool_call_id not in pending_ids or part.tool_call_id in answered_ids:
                        continue
                    answered_ids.add(part.tool_call_id)
                    tool_side_parts.append(part)
                else:
                    user_side_parts.append(part)

            if user_side_parts and pending_calls:
                # 用户在工具未完全闭环时发起了新输入 -> 先补齐缺失工具返回，再接用户消息
                orphans = build_orphan_returns()
                combined_parts = tuple(tool_side_parts + orphans + user_side_parts)
                sanitized.append(replace(msg, parts=combined_parts))
            else:
                kept_parts = tuple(tool_side_parts + user_side_parts)
                if pending_calls and all(tc.tool_call_id in answered_ids for tc in pending_calls):
                    pending_calls.clear()
                    answered_ids.clear()
                if kept_parts or msg.system_prompt:
                    sanitized.append(replace(msg, parts=kept_parts))

    # 若对话末尾仍留有未闭合的工具调用，合成占位结果保证可直接发给模型继续推进
    tail_orphans = build_orphan_returns()
    if tail_orphans:
        sanitized.append(ModelRequest(parts=tuple(tail_orphans)))

    if caps.strict_role_alternation:
        sanitized = _merge_adjacent_same_role(sanitized)

    return sanitized
