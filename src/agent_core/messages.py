"""M01: 强类型不可变消息契约与无损序列化。

全系统唯一内部消息语言（Single Transcript IR）：
- 业务与循环层全程只操作强类型 Part 与 ModelRequest / ModelResponse；
- 仅在调用厂商 API 的边界做纯函数投影，避免厂商字典格式污染内部逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

# 包装模型畸形工具参数时使用的保留键名（对标 pydantic-ai / Anthropic 推荐约定）
INVALID_JSON_KEY = "INVALID_JSON"

FinishReason = Literal["stop", "length", "content_filter", "tool_call", "error"]
ResponseState = Literal["complete", "incomplete", "suspended", "interrupted"]
ImageDetail = Literal["auto", "low", "high"]


@dataclass(frozen=True, slots=True)
class TextPart:
    """普通文本内容块（可用于用户输入或模型正文回复）。"""

    content: str
    kind: Literal["text"] = "text"


@dataclass(frozen=True, slots=True)
class ImagePart:
    """多模态图片内容块（支持远端 URL 或 base64 编码数据）。"""

    url: str | None = None
    data: str | None = None
    media_type: str = "image/png"
    detail: ImageDetail = "auto"
    kind: Literal["image"] = "image"

    def __post_init__(self) -> None:
        if not self.url and not self.data:
            raise ValueError("ImagePart requires either 'url' or 'data'")

    @property
    def as_data_url(self) -> str:
        """统一输出可供 OpenAI image_url 直接消费的 URL 或 data URI。"""
        if self.url:
            return self.url
        return f"data:{self.media_type};base64,{self.data}"


@dataclass(frozen=True, slots=True)
class ThinkingPart:
    """推理模型的思考链内容块（支持保留跨厂商回放签名与安全脱敏标记）。"""

    content: str
    signature: str | None = None
    redacted: bool = False
    kind: Literal["thinking"] = "thinking"


@dataclass(frozen=True, slots=True)
class ToolCallPart:
    """模型发起的一次工具调用请求。

    若模型吐出的参数不是合法 JSON 对象，不直接崩溃，而是将原文保存在 raw_args、
    在 args 中用 INVALID_JSON_KEY 安全包装并填充 args_error，留给上层触发自愈。
    """

    tool_call_id: str
    tool_name: str
    args: dict[str, Any] = field(default_factory=dict)
    raw_args: str | None = None
    args_error: str | None = None
    kind: Literal["tool_call"] = "tool_call"

    @property
    def is_valid(self) -> bool:
        return self.args_error is None


ToolReturnContentBlock = TextPart | ImagePart


@dataclass(frozen=True, slots=True)
class ToolReturnPart:
    """工具执行完毕后回填给模型的结构化结果块（兼容纯文本与多模态内容块元组）。"""

    tool_call_id: str
    tool_name: str
    content: str | tuple[ToolReturnContentBlock, ...]
    is_error: bool = False
    kind: Literal["tool_return"] = "tool_return"

    def __post_init__(self) -> None:
        if isinstance(self.content, str):
            return
        if isinstance(self.content, (list, tuple)):
            blocks = tuple(self.content)
            for block in blocks:
                if not isinstance(block, (TextPart, ImagePart)):
                    raise TypeError(
                        f"ToolReturnPart content blocks must be TextPart or ImagePart, got {type(block)!r}"
                    )
            object.__setattr__(self, "content", blocks)
            return
        raise TypeError(
            f"ToolReturnPart.content must be str or sequence of TextPart/ImagePart, got {type(self.content)!r}"
        )

    @property
    def text(self) -> str:
        """统一提取文本视图，兼容纯字符串与多模态内容块。"""
        if isinstance(self.content, str):
            return self.content
        return "\n".join(b.content for b in self.content if isinstance(b, TextPart))

    @property
    def has_images(self) -> bool:
        """判断该工具回执是否包含至少一张图片。"""
        return not isinstance(self.content, str) and any(
            isinstance(b, ImagePart) for b in self.content
        )


def tool_return_text(part: ToolReturnPart) -> str:
    """便捷提取 ToolReturnPart 的文本内容（对纯 str 与多模态回执均安全）。"""
    return part.text


@dataclass(frozen=True, slots=True)
class RetryPart:
    """参数校验失败或工具触发自愈时，喂回给模型的修正提示块。"""

    content: str
    tool_call_id: str | None = None
    tool_name: str | None = None
    kind: Literal["retry"] = "retry"


RequestPart = TextPart | ImagePart | ToolReturnPart | RetryPart
ResponsePart = TextPart | ThinkingPart | ToolCallPart
MessagePart = RequestPart | ResponsePart


@dataclass(frozen=True, slots=True)
class Usage:
    """单次模型调用的 Token 与成本统计。

    口径约定：
    - input_tokens 表示总输入 Token 数（已包含 cache_read_tokens 与 cache_write_tokens）；
    - reasoning_tokens 归属 output_tokens 的子集统计；
    - cost_usd 为实时核算美元成本，未知单价模型为 None。
    """

    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_hit_ratio(self) -> float:
        """缓存命中率（cache_read_tokens / input_tokens），无输入时返回 0.0。"""
        if self.input_tokens <= 0:
            return 0.0
        return min(1.0, max(0.0, self.cache_read_tokens / self.input_tokens))


@dataclass(frozen=True, slots=True)
class ModelRequest:
    """发往模型的一条请求消息（由用户输入、工具返回或自愈提示块构成）。"""

    parts: tuple[RequestPart, ...]
    system_prompt: str | None = None
    role: Literal["request"] = "request"

    @classmethod
    def user_text(cls, text: str, system_prompt: str | None = None) -> ModelRequest:
        return cls(parts=(TextPart(content=text),), system_prompt=system_prompt)


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """模型返回的一条完整或受控终止的响应消息（含响应追踪 ID 与耗时遥测）。"""

    parts: tuple[ResponsePart, ...]
    model: str = ""
    finish_reason: FinishReason = "stop"
    state: ResponseState = "complete"
    usage: Usage = field(default_factory=Usage)
    response_id: str | None = None
    provider: str = ""
    ttft_ms: float | None = None
    duration_ms: float | None = None
    role: Literal["response"] = "response"

    @property
    def text(self) -> str:
        return "".join(p.content for p in self.parts if isinstance(p, TextPart))

    @property
    def thinking(self) -> str:
        return "".join(p.content for p in self.parts if isinstance(p, ThinkingPart))

    @property
    def tool_calls(self) -> tuple[ToolCallPart, ...]:
        return tuple(p for p in self.parts if isinstance(p, ToolCallPart))


ModelMessage = ModelRequest | ModelResponse


def part_to_dict(part: MessagePart) -> dict[str, Any]:
    """将任意 Part 转为纯 JSON 兼容字典。"""
    match part:
        case TextPart(content=content):
            return {"kind": "text", "content": content}
        case ImagePart():
            return {
                "kind": "image",
                "url": part.url,
                "data": part.data,
                "media_type": part.media_type,
                "detail": part.detail,
            }
        case ThinkingPart():
            return {
                "kind": "thinking",
                "content": part.content,
                "signature": part.signature,
                "redacted": part.redacted,
            }
        case ToolCallPart():
            return {
                "kind": "tool_call",
                "tool_call_id": part.tool_call_id,
                "tool_name": part.tool_name,
                "args": dict(part.args),
                "raw_args": part.raw_args,
                "args_error": part.args_error,
            }
        case ToolReturnPart():
            serialized_content: str | list[dict[str, Any]] = (
                part.content
                if isinstance(part.content, str)
                else [part_to_dict(b) for b in part.content]
            )
            return {
                "kind": "tool_return",
                "tool_call_id": part.tool_call_id,
                "tool_name": part.tool_name,
                "content": serialized_content,
                "is_error": part.is_error,
            }
        case RetryPart():
            return {
                "kind": "retry",
                "content": part.content,
                "tool_call_id": part.tool_call_id,
                "tool_name": part.tool_name,
            }
        case _:
            raise ValueError(f"Unsupported part type: {type(part)!r}")


def part_from_dict(data: dict[str, Any]) -> MessagePart:
    """根据 kind 标签将字典精准还原为强类型 Part。"""
    kind = data.get("kind")
    match kind:
        case "text":
            return TextPart(content=data["content"])
        case "image":
            return ImagePart(
                url=data.get("url"),
                data=data.get("data"),
                media_type=data.get("media_type", "image/png"),
                detail=data.get("detail", "auto"),
            )
        case "thinking":
            return ThinkingPart(
                content=data["content"],
                signature=data.get("signature"),
                redacted=bool(data.get("redacted", False)),
            )
        case "tool_call":
            return ToolCallPart(
                tool_call_id=data["tool_call_id"],
                tool_name=data["tool_name"],
                args=dict(data.get("args", {})),
                raw_args=data.get("raw_args"),
                args_error=data.get("args_error"),
            )
        case "tool_return":
            raw_content = data["content"]
            if isinstance(raw_content, str):
                parsed_content: str | tuple[ToolReturnContentBlock, ...] = raw_content
            elif isinstance(raw_content, list):
                blocks: list[ToolReturnContentBlock] = []
                for item in raw_content:
                    block = part_from_dict(item)
                    if not isinstance(block, (TextPart, ImagePart)):
                        raise ValueError(
                            f"Part {block.kind!r} is not allowed inside ToolReturnPart.content"
                        )
                    blocks.append(block)
                parsed_content = tuple(blocks)
            else:
                raise ValueError(
                    f"Unsupported ToolReturnPart content type: {type(raw_content)!r}"
                )
            return ToolReturnPart(
                tool_call_id=data["tool_call_id"],
                tool_name=data["tool_name"],
                content=parsed_content,
                is_error=bool(data.get("is_error", False)),
            )
        case "retry":
            return RetryPart(
                content=data["content"],
                tool_call_id=data.get("tool_call_id"),
                tool_name=data.get("tool_name"),
            )
        case _:
            raise ValueError(f"Unknown part kind: {kind!r}")


def message_to_dict(message: ModelMessage) -> dict[str, Any]:
    """将 ModelRequest 或 ModelResponse 序列化为纯字典。"""
    match message:
        case ModelRequest():
            return {
                "role": "request",
                "system_prompt": message.system_prompt,
                "parts": [part_to_dict(p) for p in message.parts],
            }
        case ModelResponse():
            return {
                "role": "response",
                "model": message.model,
                "finish_reason": message.finish_reason,
                "state": message.state,
                "response_id": message.response_id,
                "provider": message.provider,
                "ttft_ms": message.ttft_ms,
                "duration_ms": message.duration_ms,
                "usage": {
                    "input_tokens": message.usage.input_tokens,
                    "output_tokens": message.usage.output_tokens,
                    "reasoning_tokens": message.usage.reasoning_tokens,
                    "cache_read_tokens": message.usage.cache_read_tokens,
                    "cache_write_tokens": message.usage.cache_write_tokens,
                    "cost_usd": message.usage.cost_usd,
                },
                "parts": [part_to_dict(p) for p in message.parts],
            }
        case _:
            raise ValueError(f"Unsupported message type: {type(message)!r}")


def message_from_dict(data: dict[str, Any]) -> ModelMessage:
    """将纯字典反序列化并校验为强类型 ModelRequest 或 ModelResponse。"""
    role = data.get("role")
    raw_parts = data.get("parts", [])
    match role:
        case "request":
            req_parts: list[RequestPart] = []
            for item in raw_parts:
                part = part_from_dict(item)
                if not isinstance(part, (TextPart, ImagePart, ToolReturnPart, RetryPart)):
                    raise ValueError(f"Part {part.kind!r} is not allowed in ModelRequest")
                req_parts.append(part)
            return ModelRequest(
                parts=tuple(req_parts),
                system_prompt=data.get("system_prompt"),
            )
        case "response":
            resp_parts: list[ResponsePart] = []
            for item in raw_parts:
                part = part_from_dict(item)
                if not isinstance(part, (TextPart, ThinkingPart, ToolCallPart)):
                    raise ValueError(f"Part {part.kind!r} is not allowed in ModelResponse")
                resp_parts.append(part)
            usage_data = data.get("usage") or {}
            return ModelResponse(
                parts=tuple(resp_parts),
                model=data.get("model", ""),
                finish_reason=data.get("finish_reason", "stop"),
                state=data.get("state", "complete"),
                response_id=data.get("response_id"),
                provider=data.get("provider", ""),
                ttft_ms=data.get("ttft_ms"),
                duration_ms=data.get("duration_ms"),
                usage=Usage(
                    input_tokens=int(usage_data.get("input_tokens", 0)),
                    output_tokens=int(usage_data.get("output_tokens", 0)),
                    reasoning_tokens=int(usage_data.get("reasoning_tokens", 0)),
                    cache_read_tokens=int(usage_data.get("cache_read_tokens", 0)),
                    cache_write_tokens=int(usage_data.get("cache_write_tokens", 0)),
                    cost_usd=(
                        float(usage_data["cost_usd"])
                        if usage_data.get("cost_usd") is not None
                        else None
                    ),
                ),
            )
        case _:
            raise ValueError(f"Unknown message role: {role!r}")
