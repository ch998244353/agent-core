"""M01: 模型层基础契约与与厂商无关的流式分片累加状态机。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import inspect
import json
import math
import random
import re
import time
from typing import Any, Literal, Protocol, runtime_checkable

import yaml

from ..events import (
    ModelFallbackEvent,
    ModelRetryEvent,
    ModelStreamEvent,
    ResponseCompletedEvent,
    TextDeltaEvent,
    TextEndEvent,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
    ToolCallDeltaEvent,
    ToolCallReadyEvent,
)
from ..messages import (
    INVALID_JSON_KEY,
    FinishReason,
    ImagePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ResponsePart,
    ResponseState,
    RetryPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
)
from .pricing import (
    DEFAULT_PRICING_REGISTRY,
    PricingRegistry,
    calculate_cost,
    resolve_context_window,
)


ReasoningEffort = Literal["low", "medium", "high"]
ToolChoice = Literal["auto", "none", "required"] | str


@dataclass(frozen=True, slots=True)
class ResponseFormat:
    """结构化输出约束配置（支持普通文本、JSON 对象与 strict JSON Schema）。"""

    kind: Literal["text", "json_object", "json_schema"] = "text"
    schema_name: str | None = None
    json_schema: dict[str, Any] | None = None
    strict: bool = True

    def __post_init__(self) -> None:
        if self.kind == "json_schema" and (not self.schema_name or not self.json_schema):
            raise ValueError("ResponseFormat(kind='json_schema') requires both schema_name and json_schema")


@dataclass(frozen=True, slots=True)
class ToolSchema:
    """传递给模型的单个工具标准定义（与具体厂商格式解耦，含三态 strict 开关）。"""

    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    # 三态受限解码开关（对标 pydantic-ai）：True 强制开启 / False 显式关闭 / None 不下发由厂商默认
    strict: bool | None = None


_DEFAULT_MODEL_TIMEOUT = 60.0


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """单次模型调用的工业级全控制面配置（含首包超时与总超时双时钟参数）。"""

    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float = _DEFAULT_MODEL_TIMEOUT
    first_event_timeout: float | None = None
    tool_choice: ToolChoice | None = None
    parallel_tool_calls: bool | None = None
    response_format: ResponseFormat | None = None
    reasoning_effort: ReasoningEffort | None = None
    prompt_cache_key: str | None = None
    extra_body: dict[str, Any] | None = None
    extra_headers: dict[str, str] | None = None
    cache_control: bool | None = None

    def merge(self, override: ModelSettings | None) -> ModelSettings:
        """以当前配置为默认值，按字段级合并单次请求覆写项。"""
        return merge_model_settings(self, override)


def merge_model_settings(
    slot_defaults: ModelSettings | None,
    request_override: ModelSettings | None,
) -> ModelSettings:
    """字段级合并槽位默认配置与单次请求配置（请求显式设置的非默认字段优先覆盖）。"""
    if slot_defaults is None and request_override is None:
        return ModelSettings()
    if slot_defaults is None:
        assert request_override is not None
        return request_override
    if request_override is None:
        return slot_defaults

    merged_extra_body: dict[str, Any] | None
    if slot_defaults.extra_body is not None and request_override.extra_body is not None:
        merged_extra_body = {**slot_defaults.extra_body, **request_override.extra_body}
    else:
        merged_extra_body = (
            dict(request_override.extra_body)
            if request_override.extra_body is not None
            else (dict(slot_defaults.extra_body) if slot_defaults.extra_body is not None else None)
        )

    merged_extra_headers: dict[str, str] | None
    if slot_defaults.extra_headers is not None and request_override.extra_headers is not None:
        merged_extra_headers = {**slot_defaults.extra_headers, **request_override.extra_headers}
    else:
        merged_extra_headers = (
            dict(request_override.extra_headers)
            if request_override.extra_headers is not None
            else (
                dict(slot_defaults.extra_headers)
                if slot_defaults.extra_headers is not None
                else None
            )
        )

    return ModelSettings(
        temperature=(
            request_override.temperature
            if request_override.temperature is not None
            else slot_defaults.temperature
        ),
        max_tokens=(
            request_override.max_tokens
            if request_override.max_tokens is not None
            else slot_defaults.max_tokens
        ),
        timeout=(
            request_override.timeout
            if request_override.timeout != _DEFAULT_MODEL_TIMEOUT
            else slot_defaults.timeout
        ),
        first_event_timeout=(
            request_override.first_event_timeout
            if request_override.first_event_timeout is not None
            else slot_defaults.first_event_timeout
        ),
        tool_choice=(
            request_override.tool_choice
            if request_override.tool_choice is not None
            else slot_defaults.tool_choice
        ),
        parallel_tool_calls=(
            request_override.parallel_tool_calls
            if request_override.parallel_tool_calls is not None
            else slot_defaults.parallel_tool_calls
        ),
        response_format=(
            request_override.response_format
            if request_override.response_format is not None
            else slot_defaults.response_format
        ),
        reasoning_effort=(
            request_override.reasoning_effort
            if request_override.reasoning_effort is not None
            else slot_defaults.reasoning_effort
        ),
        prompt_cache_key=(
            request_override.prompt_cache_key
            if request_override.prompt_cache_key is not None
            else slot_defaults.prompt_cache_key
        ),
        extra_body=merged_extra_body,
        extra_headers=merged_extra_headers,
        cache_control=(
            request_override.cache_control
            if request_override.cache_control is not None
            else slot_defaults.cache_control
        ),
    )


@dataclass(frozen=True, slots=True)
class ModelRequestInput:
    """发送给 ModelProvider.stream() 的标准化只读请求包。"""

    messages: Sequence[ModelMessage]
    model: str = ""
    tools: Sequence[ToolSchema] = ()
    settings: ModelSettings = field(default_factory=ModelSettings)
    cancel_token: Any | None = None
    retry_policy: RetryPolicy | None = None
    input_token_estimate: tuple[int, int] | None = None
    context_window_override: int | None = None


def _count_text_tokens_fast(text: str) -> float:
    """轻量中英文混合估算（CJK / 1.5 + 其他字符 / 3.5）。"""
    if not text:
        return 0.0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf")
    other = len(text) - cjk
    return cjk / 1.5 + other / 3.5


def estimate_request_tokens_fast(
    messages: Sequence[ModelMessage],
    tools: Sequence[ToolSchema] = (),
) -> int:
    """L2 轻量单调快估：用于未锚定或 ModelSlots 切换备用模型时测算输出剩余空间。"""
    tokens = 0.0
    for msg in messages:
        tokens += 4.0  # 消息角色与封包固定开销
        if isinstance(msg, ModelRequest):
            if msg.system_prompt:
                tokens += _count_text_tokens_fast(msg.system_prompt)
            for part in msg.parts:
                if isinstance(part, TextPart):
                    tokens += _count_text_tokens_fast(part.content)
                elif isinstance(part, ImagePart):
                    tokens += 1600.0
                elif isinstance(part, ToolReturnPart):
                    tokens += _count_text_tokens_fast(part.tool_name) + 8.0
                    if isinstance(part.content, str):
                        tokens += _count_text_tokens_fast(part.content)
                    else:
                        for block in part.content:
                            if isinstance(block, TextPart):
                                tokens += _count_text_tokens_fast(block.content)
                            else:
                                tokens += 1600.0
                elif isinstance(part, RetryPart):
                    tokens += _count_text_tokens_fast(part.content) + 8.0
        elif isinstance(msg, ModelResponse):
            for part in msg.parts:
                if isinstance(part, (TextPart, ThinkingPart)):
                    tokens += _count_text_tokens_fast(part.content)
                elif isinstance(part, ToolCallPart):
                    raw = part.raw_args if part.raw_args is not None else json.dumps(part.args, ensure_ascii=False)
                    tokens += _count_text_tokens_fast(part.tool_name) + _count_text_tokens_fast(raw) + 8.0
    if tools:
        schema_chars = sum(
            len(t.name) + len(t.description) + len(json.dumps(t.parameters, ensure_ascii=False))
            for t in tools
        )
        tokens += schema_chars / 2.8
    return math.ceil(tokens)


def fit_output_tokens(
    *,
    context_window: int,
    measured_input: int,
    unmeasured_est: int,
    requested: int | None,
    default_max_output: int = 4096,
    required: bool = False,
) -> tuple[int | None, int]:
    """协同输出预算拟合：根据真实锚定输入与未锚定增量估算剩余可用输出空间。

    返回 `(fitted_max_tokens, room)`：
    - 当 `room < 256` 时常规返回 `(None, 0)`，提醒上层触发压缩或切换更大窗口候选模型；
    - `required=False`（OpenAI）：`requested is None` 时仅当 `room < default_max_output` 才显式收紧；
    - `required=True`（Anthropic）：总是返回 `min(requested or default_max_output, room)`。
    """
    room = math.floor(context_window * 0.99) - max(0, measured_input) - math.ceil(max(0, unmeasured_est) * 1.15)
    if room < 256:
        return None, 0
    if required:
        base = requested if requested is not None else default_max_output
        return min(base, room), room
    if requested is None:
        return (room, room) if room < default_max_output else (None, room)
    return min(requested, room), room


@runtime_checkable
class ModelProvider(Protocol):
    """无状态异步流式模型提供者协议（鸭子类型接口，无需显式继承）。"""

    def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        """接收只读请求包，以异步生成器逐片吐出 ModelStreamEvent，末尾以 ResponseCompletedEvent 收口。"""
        ...


_MARKDOWN_FENCE_RE = re.compile(
    r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\r?\n?(.*?)\r?\n?```\s*$",
    re.DOTALL,
)


def _escape_raw_control_chars_in_strings(text: str) -> str:
    """仅在 JSON 双引号字符串字面量内部转义未转义的裸换行/回车/制表符。"""
    out: list[str] = []
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                out.append(ch)
                escaped = False
                continue
            if ch == "\\":
                out.append(ch)
                escaped = True
                continue
            if ch == '"':
                in_string = False
                out.append(ch)
                continue
            if ch == "\n":
                out.append("\\n")
                continue
            if ch == "\r":
                out.append("\\r")
                continue
            if ch == "\t":
                out.append("\\t")
                continue
            out.append(ch)
        else:
            if ch == '"':
                in_string = True
            out.append(ch)
    return "".join(out)


def _strip_trailing_commas(text: str) -> str:
    """仅在 JSON 字符串外部去除对象/数组闭合括号前的多余尾逗号。"""
    out: list[str] = []
    in_string = False
    escaped = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                # 跳过闭合括号前的尾逗号
                i += 1
                continue

        out.append(ch)
        i += 1
    return "".join(out)


def repair_tool_json(raw: str) -> str:
    """确定性轻量 JSON 修复纯函数（不猜业务逻辑，按安全阶梯修复模型常见格式瑕疵）。

    修复阶梯：
    1. 原文可被 json.loads 解析时原样返回；
    2. 剥离首尾 Markdown 代码围栏（```json ... ```）；
    3. 仅在字符串字面量内部转义裸换行/回车/制表符；
    4. 仅在字符串外部移除对象/数组末尾多余尾逗号。
    """
    stripped = raw.strip()
    if not stripped:
        return ""
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass

    candidate = stripped
    fence_match = _MARKDOWN_FENCE_RE.match(candidate)
    if fence_match:
        candidate = fence_match.group(1).strip()

    candidate = _escape_raw_control_chars_in_strings(candidate)
    candidate = _strip_trailing_commas(candidate)
    return candidate


def parse_tool_arguments(raw_args: str) -> tuple[dict[str, Any], str | None]:
    """安全解析工具参数 JSON 字符串（含确定性轻量自动修复），返回 (参数字典, 错误说明)。

    - 空字符串/纯空白视为无参工具，返回 ({}, None)；
    - 合法 JSON 对象（或经安全修复后合法的对象）返回 (dict, None)；
    - 语法真正损坏或非 dict 类型（如数组/标量）绝不崩溃，返回 ({INVALID_JSON_KEY: raw_args}, error)。
    """
    stripped = raw_args.strip()
    if not stripped:
        return {}, None

    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError as first_exc:
        repaired = repair_tool_json(stripped)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError:
            return {INVALID_JSON_KEY: raw_args}, f"Invalid JSON arguments: {first_exc.msg}"

    if not isinstance(parsed, dict):
        return (
            {INVALID_JSON_KEY: raw_args},
            f"Tool arguments must be a JSON object, got {type(parsed).__name__}",
        )
    return parsed, None


@dataclass(slots=True)
class _ToolCallBuffer:
    """累加器内部可变槽位：按并发 index 隔离单个工具调用的碎片。"""

    tool_call_id: str | None = None
    name_chunks: list[str] = field(default_factory=list)
    args_chunks: list[str] = field(default_factory=list)


class StreamAccumulator:
    """无厂商依赖的流式分片状态机。

    每次模型调用在局部变量中独立新建一个实例：
    - 喂入碎片时实时产出不可变 Delta 事件，并在内部缓冲拼接；
    - 调用 finish() 时执行完整性校验与工具 JSON 安全解析，产出唯一冻结的 ModelResponse。
    """

    def __init__(
        self,
        model: str = "",
        *,
        provider: str = "",
        clock: Callable[[], float] = time.monotonic,
        pricing: PricingRegistry | None = None,
    ) -> None:
        self._model = model
        self._provider = provider
        self._clock = clock
        self._pricing = pricing if pricing is not None else DEFAULT_PRICING_REGISTRY
        self._started_at: float = clock()
        self._first_token_at: float | None = None
        self._response_id: str | None = None
        self._thinking_chunks: list[str] = []
        self._thinking_signature: str | None = None
        self._thinking_redacted: bool = False
        self._thinking_open: bool = False
        self._text_chunks: list[str] = []
        self._tool_buffers: dict[int, _ToolCallBuffer] = {}
        self._index_remap: dict[int, int] = {}
        self._finish_reason: FinishReason | None = None
        self._usage: Usage = Usage()
        self._finalized: bool = False
        self._emitted_any: bool = False

    def _mark_first_token(self) -> None:
        if self._first_token_at is None:
            self._first_token_at = self._clock()
        self._emitted_any = True

    @property
    def has_emitted_content(self) -> bool:
        """是否已对外产出过至少一片有效内容（供上层判断断流后能否安全重放）。"""
        return self._emitted_any

    def set_response_id(self, response_id: str | None) -> None:
        self._ensure_open()
        if response_id and not self._response_id:
            self._response_id = response_id

    def set_thinking_signature(self, signature: str | None, *, redacted: bool = False) -> None:
        self._ensure_open()
        if signature:
            self._thinking_signature = signature
        if redacted:
            self._thinking_redacted = True

    def close_thinking_if_open(self) -> ThinkingEndEvent | None:
        """若思考阶段仍处于开启状态，立即收口并产出 ThinkingEndEvent。"""
        self._ensure_open()
        if not self._thinking_open:
            return None
        self._thinking_open = False
        return ThinkingEndEvent(content="".join(self._thinking_chunks))

    def feed_thinking(self, delta: str) -> ThinkingDeltaEvent | None:
        self._ensure_open()
        if not delta:
            return None
        self._thinking_chunks.append(delta)
        self._thinking_open = True
        self._mark_first_token()
        return ThinkingDeltaEvent(delta=delta)

    def feed_text(self, delta: str) -> TextDeltaEvent | None:
        self._ensure_open()
        if not delta:
            return None
        self._text_chunks.append(delta)
        self._mark_first_token()
        return TextDeltaEvent(delta=delta)

    def feed_tool_call(
        self,
        index: int,
        *,
        tool_call_id: str | None = None,
        tool_name_delta: str = "",
        args_delta: str = "",
    ) -> ToolCallDeltaEvent | None:
        self._ensure_open()
        if not tool_call_id and not tool_name_delta and not args_delta:
            return None

        resolved_index = self._index_remap.get(index, index)
        buf = self._tool_buffers.setdefault(resolved_index, _ToolCallBuffer())
        if tool_call_id:
            if buf.tool_call_id is not None and buf.tool_call_id != tool_call_id:
                # 兼容 Ollama/vLLM/部分代理网关省略或恒发 index=0 的多工具流：
                # 当新碎片开启新工具（携带 tool_name_delta）或原槽位已开始承载参数时，自动分配新槽位；
                # 仅在原槽位尚无参数且新碎片无工具名时保留严格冲突防护。
                if tool_name_delta or buf.args_chunks:
                    resolved_index = max(self._tool_buffers) + 1
                    self._index_remap[index] = resolved_index
                    buf = self._tool_buffers.setdefault(resolved_index, _ToolCallBuffer())
                else:
                    raise ValueError(
                        f"Conflicting tool_call_id for index {index}: "
                        f"{buf.tool_call_id!r} vs {tool_call_id!r}"
                    )
            buf.tool_call_id = tool_call_id

        if tool_name_delta:
            buf.name_chunks.append(tool_name_delta)
        if args_delta:
            buf.args_chunks.append(args_delta)

        self._mark_first_token()
        return ToolCallDeltaEvent(
            index=resolved_index,
            tool_call_id=buf.tool_call_id,
            tool_name_delta=tool_name_delta,
            args_delta=args_delta,
        )

    def set_usage(self, usage: Usage) -> None:
        self._ensure_open()
        self._usage = usage

    def set_finish_reason(self, reason: FinishReason) -> None:
        self._ensure_open()
        self._finish_reason = reason

    def finish(self, *, interrupted: bool = False) -> ResponseCompletedEvent:
        """封口状态机并产出唯一经过完整性校验的 ResponseCompletedEvent。"""
        self._ensure_open()
        self._finalized = True
        self._thinking_open = False

        # 完整性判定：主动取消 -> interrupted；未收到 finish_reason -> incomplete；否则 complete
        if interrupted:
            state: ResponseState = "interrupted"
            reason: FinishReason = self._finish_reason or "error"
        elif self._finish_reason is None:
            state = "incomplete"
            reason = "error"
        else:
            state = "complete"
            reason = self._finish_reason

        parts: list[ResponsePart] = []
        if self._thinking_chunks or self._thinking_signature or self._thinking_redacted:
            parts.append(
                ThinkingPart(
                    content="".join(self._thinking_chunks),
                    signature=self._thinking_signature,
                    redacted=self._thinking_redacted,
                )
            )
        if self._text_chunks:
            parts.append(TextPart(content="".join(self._text_chunks)))

        for idx in sorted(self._tool_buffers):
            buf = self._tool_buffers[idx]
            raw_args = "".join(buf.args_chunks)
            tool_name = "".join(buf.name_chunks)
            call_id = buf.tool_call_id or f"call_{idx}"

            if state != "complete":
                # 断流或被打断的半截工具调用绝不允许被当成合法调用执行
                args: dict[str, Any] = {INVALID_JSON_KEY: raw_args}
                args_error: str | None = f"Stream ended in state '{state}' before completion"
            else:
                args, args_error = parse_tool_arguments(raw_args)

            parts.append(
                ToolCallPart(
                    tool_call_id=call_id,
                    tool_name=tool_name,
                    args=args,
                    raw_args=raw_args,
                    args_error=args_error,
                )
            )

        ended_at = self._clock()
        duration_ms = round((ended_at - self._started_at) * 1000.0, 3)
        ttft_ms = (
            round((self._first_token_at - self._started_at) * 1000.0, 3)
            if self._first_token_at is not None
            else None
        )

        resolved_usage = self._usage
        if resolved_usage.cost_usd is None and self._model:
            computed_cost = calculate_cost(self._model, resolved_usage, registry=self._pricing)
            if computed_cost is not None:
                resolved_usage = Usage(
                    input_tokens=resolved_usage.input_tokens,
                    output_tokens=resolved_usage.output_tokens,
                    reasoning_tokens=resolved_usage.reasoning_tokens,
                    cache_read_tokens=resolved_usage.cache_read_tokens,
                    cache_write_tokens=resolved_usage.cache_write_tokens,
                    cost_usd=computed_cost,
                )

        response = ModelResponse(
            parts=tuple(parts),
            model=self._model,
            finish_reason=reason,
            state=state,
            usage=resolved_usage,
            response_id=self._response_id,
            provider=self._provider,
            ttft_ms=ttft_ms,
            duration_ms=duration_ms,
        )
        return ResponseCompletedEvent(response=response)

    def finalize_events(self, *, interrupted: bool = False) -> list[ModelStreamEvent]:
        """按顺序产出收尾边界事件（ThinkingEnd / TextEnd / ToolCallReady）与最终 ResponseCompletedEvent。"""
        closing: list[ModelStreamEvent] = []
        if self._thinking_open:
            closing.append(ThinkingEndEvent(content="".join(self._thinking_chunks)))
        completed = self.finish(interrupted=interrupted)
        resp = completed.response
        if resp.text:
            closing.append(TextEndEvent(content=resp.text))
        tool_indices = sorted(self._tool_buffers)
        for idx, tool_call in zip(tool_indices, resp.tool_calls, strict=False):
            closing.append(ToolCallReadyEvent(index=idx, tool_call=tool_call))
        closing.append(completed)
        return closing

    def _ensure_open(self) -> None:
        if self._finalized:
            raise RuntimeError("StreamAccumulator is already finalized")


class ModelError(Exception):
    """模型通信层的统一语义异常基类。"""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


class RetryableModelError(ModelError):
    """临时性可重试错误（如 429 限流、5xx/529 服务端过载、网络超时）。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, retryable=True, status_code=status_code)
        self.retry_after = retry_after


class ModelTimeoutError(RetryableModelError):
    """流式调用超时异常，明确区分首包假死（first_event）与整次请求超时（request）。"""

    def __init__(
        self,
        message: str,
        *,
        phase: Literal["first_event", "request"] = "request",
    ) -> None:
        super().__init__(message, status_code=408)
        self.phase = phase


class ContextLengthExceededError(ModelError):
    """输入上下文超过模型窗口上限（专供 M04 捕获并触发被动上下文压缩）。"""

    def __init__(self, message: str, *, status_code: int | None = 400) -> None:
        super().__init__(message, retryable=False, status_code=status_code)


class FatalModelError(ModelError):
    """不可重试的致命调用错误（如 401/403 鉴权失败、非法参数等）。"""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message, retryable=False, status_code=status_code)


_RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504, 529})


def extract_retry_after(
    exc: Exception,
    *,
    now: datetime | None = None,
) -> float | None:
    """从 SDK/HTTP 异常响应头提取 Retry-After（支持秒数、HTTP-Date 与 retry-after-ms）。"""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers or not hasattr(headers, "items"):
        return None

    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items()}
    if "retry-after-ms" in lowered:
        try:
            ms = float(lowered["retry-after-ms"])
            return ms / 1000.0 if ms >= 0 else None
        except ValueError:
            pass
    if "retry-after" in lowered:
        raw_val = lowered["retry-after"]
        try:
            secs = float(raw_val)
            return secs if secs >= 0 else None
        except ValueError:
            try:
                target_dt = parsedate_to_datetime(raw_val)
            except (TypeError, ValueError, IndexError):
                return None
            if target_dt is None:
                return None
            if target_dt.tzinfo is None:
                target_dt = target_dt.replace(tzinfo=timezone.utc)
            ref_now = now if now is not None else datetime.now(timezone.utc)
            if ref_now.tzinfo is None:
                ref_now = ref_now.replace(tzinfo=timezone.utc)
            return max(0.0, (target_dt - ref_now).total_seconds())
    return None


async def sleep_with_cancel(
    delay: float,
    *,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    cancel_token: Any | None = None,
) -> None:
    """支持 CancelToken 毫秒级打断的退避休眠原语。"""
    if cancel_token is None:
        await sleep_fn(delay)
        return
    if getattr(cancel_token, "is_cancelled", False):
        raise asyncio.CancelledError("Retry sleep cancelled")

    sleep_task = asyncio.ensure_future(sleep_fn(delay))
    wait_fn = getattr(cancel_token, "wait", None)
    if not callable(wait_fn):
        await sleep_task
        return

    cancel_task = asyncio.ensure_future(wait_fn())
    try:
        done, pending = await asyncio.wait(
            {sleep_task, cancel_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if cancel_task in done and not sleep_task.done():
            raise asyncio.CancelledError("Retry sleep cancelled")
        if sleep_task in done:
            await sleep_task
    except BaseException:
        for task in (sleep_task, cancel_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(sleep_task, cancel_task, return_exceptions=True)
        raise


def classify_model_error(exc: Exception) -> ModelError:
    """错误分诊纯函数：把杂乱的 SDK/网络异常精准映射为语义异常并提取 Retry-After。"""
    if isinstance(exc, ModelError):
        return exc

    if isinstance(exc, TimeoutError):
        return ModelTimeoutError(str(exc) or "Model request timed out", phase="request")

    status_code = getattr(exc, "status_code", None)
    msg = str(exc)
    msg_lower = msg.lower()
    cls_lower = type(exc).__name__.lower()

    # 第一优先级：精确识别上下文超限（覆盖 HTTP 413 与跨厂商常见超长报错文案），绝不能盲目重试
    if (
        status_code == 413
        or "context_length_exceeded" in msg_lower
        or "maximum context length" in msg_lower
        or "max_context_window" in msg_lower
        or ("prompt" in msg_lower and "too long" in msg_lower)
        or "exceed context limit" in msg_lower
        or "input is too long" in msg_lower
        or "exceeds the maximum number of tokens" in msg_lower
        or "token count exceeds" in msg_lower
        or "too many tokens" in msg_lower
        or "reduce the length of the messages" in msg_lower
        or "request too large" in msg_lower
    ):
        return ContextLengthExceededError(msg, status_code=status_code or 400)

    # 第二优先级：限流、服务端过载或瞬时网络超时 -> 可退避重试（顺手提取 Retry-After）
    if (
        status_code in _RETRYABLE_STATUS_CODES
        or "ratelimit" in cls_lower
        or "timeout" in cls_lower
        or "connection" in cls_lower
        or "overloaded" in msg_lower
        or "429" in msg_lower
        or "529" in msg_lower
    ):
        return RetryableModelError(
            msg,
            status_code=status_code,
            retry_after=extract_retry_after(exc),
        )

    return FatalModelError(msg, status_code=status_code)


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    """指数退避 + 随机抖动（Jitter）重试策略，优先尊重受上限保护的 Retry-After。"""

    max_retries: int = 3
    base_delay: float = 0.5
    max_delay: float = 32.0
    jitter_ratio: float = 0.25

    def compute_delay(
        self,
        attempt: int,
        *,
        retry_after: float | None = None,
        rng: Callable[[], float] = random.random,
    ) -> float:
        """计算第 attempt 次重试等待秒数；若服务端给了合法 Retry-After 则优先尊重并受 max_delay 封顶。"""
        if retry_after is not None and retry_after >= 0:
            return min(retry_after, self.max_delay)
        base = min(self.base_delay * (2**attempt), self.max_delay)
        return base + base * self.jitter_ratio * rng()


async def complete_stream(events: AsyncIterator[ModelStreamEvent]) -> ModelResponse:
    """消费整条模型事件流并安全收口返回唯一 ModelResponse（复用同一流式引擎，零重复逻辑）。"""
    final_response: ModelResponse | None = None
    async with aclosing(events) as stream:
        async for event in stream:
            if isinstance(event, ResponseCompletedEvent):
                final_response = event.response
    if final_response is None:
        raise FatalModelError("Model stream ended without emitting ResponseCompletedEvent")
    return final_response


@dataclass(frozen=True, slots=True)
class ModelSlot:
    """单个语义模型槽位配置（支持单跳 fallback 与多级 fallbacks 降级链及槽位默认设置）。"""

    provider_name: str
    model: str
    fallback: tuple[str, str] | None = None
    fallbacks: tuple[tuple[str, str], ...] = ()
    settings: ModelSettings | None = None

    @property
    def fallback_chain(self) -> tuple[tuple[str, str], ...]:
        """统一展开主模型之后的有序备用降级链（兼容旧单跳 fallback 字段）。"""
        if self.fallbacks:
            return self.fallbacks
        if self.fallback is not None:
            return (self.fallback,)
        return ()


def _parse_model_ref(ref: str) -> tuple[str, str]:
    """解析 'provider:model' 简写引用（对标 OpenMAIC 槽位格式）。"""
    if ":" not in ref:
        raise ValueError(f"Model ref must be '<provider>:<model>', got {ref!r}")
    provider_name, model_name = ref.split(":", 1)
    if not provider_name or not model_name:
        raise ValueError(f"Invalid model ref: {ref!r}")
    return provider_name, model_name


def _parse_slot_settings(raw_settings: dict[str, Any] | None) -> ModelSettings | None:
    """从 YAML 槽位配置段解析默认 ModelSettings。"""
    if not raw_settings:
        return None
    return ModelSettings(
        temperature=raw_settings.get("temperature"),
        max_tokens=raw_settings.get("max_tokens"),
        timeout=float(raw_settings.get("timeout", _DEFAULT_MODEL_TIMEOUT)),
        first_event_timeout=raw_settings.get("first_event_timeout"),
        tool_choice=raw_settings.get("tool_choice"),
        parallel_tool_calls=raw_settings.get("parallel_tool_calls"),
        reasoning_effort=raw_settings.get("reasoning_effort"),
        prompt_cache_key=raw_settings.get("prompt_cache_key"),
        extra_body=raw_settings.get("extra_body"),
        extra_headers=raw_settings.get("extra_headers"),
        cache_control=raw_settings.get("cache_control"),
    )


@dataclass(slots=True)
class _BreakerState:
    consecutive_failures: int = 0
    opened_until: float | None = None


class CircuitBreaker:
    """按 (provider, model) 维度的轻量熔断器（连续失败达阈值后冷却跳过，到期半开探测）。"""

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be > 0")
        if recovery_timeout <= 0:
            raise ValueError("recovery_timeout must be > 0")
        self._failure_threshold = failure_threshold
        self._recovery_timeout = recovery_timeout
        self._clock = clock
        self._states: dict[tuple[str, str], _BreakerState] = {}

    def is_open(self, key: tuple[str, str]) -> bool:
        """节点是否处于熔断冷却期内（冷却到期后自动返回 False 允许半开探测）。"""
        state = self._states.get(key)
        if state is None or state.opened_until is None:
            return False
        return self._clock() < state.opened_until

    def record_success(self, key: tuple[str, str]) -> None:
        """探测或调用成功后立即闭合熔断器并清零连续失败计数。"""
        state = self._states.get(key)
        if state is not None:
            state.consecutive_failures = 0
            state.opened_until = None

    def record_failure(self, key: tuple[str, str]) -> bool:
        """记录一次失败；达到阈值或半开探测失败时进入熔断冷却并返回 True。"""
        state = self._states.setdefault(key, _BreakerState())
        state.consecutive_failures += 1
        if state.consecutive_failures >= self._failure_threshold or state.opened_until is not None:
            state.opened_until = self._clock() + self._recovery_timeout
            return True
        return False

    def consecutive_failures(self, key: tuple[str, str]) -> int:
        state = self._states.get(key)
        return state.consecutive_failures if state is not None else 0

    def reset(self, key: tuple[str, str] | None = None) -> None:
        if key is None:
            self._states.clear()
        else:
            self._states.pop(key, None)


_DEFAULT_FALLBACK_FATAL_CODES: frozenset[int] = frozenset({402, 404, 410})


class ModelSlots:
    """按语义职责路由模型的交换机，支持字段级配置合并、熔断器、输出窗口适配与多级智能降级。"""

    def __init__(
        self,
        providers: dict[str, ModelProvider],
        slots: dict[str, ModelSlot],
        *,
        circuit_breaker: CircuitBreaker | None = None,
        fallback_status_codes: frozenset[int] = _DEFAULT_FALLBACK_FATAL_CODES,
        pricing: PricingRegistry = DEFAULT_PRICING_REGISTRY,
        retry_policy: RetryPolicy | None = None,
    ) -> None:
        self._providers = dict(providers)
        self._slots = dict(slots)
        self._circuit_breaker = circuit_breaker if circuit_breaker is not None else CircuitBreaker()
        self._fallback_status_codes = fallback_status_codes
        self._pricing = pricing
        self._retry_policy = retry_policy

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._circuit_breaker

    @property
    def pricing(self) -> PricingRegistry:
        return self._pricing

    @property
    def slot_names(self) -> tuple[str, ...]:
        return tuple(self._slots.keys())

    def has_slot(self, slot_name: str) -> bool:
        return slot_name in self._slots

    def fork_isolated(
        self,
        *,
        circuit_breaker: CircuitBreaker | None = None,
        retry_policy: RetryPolicy | None = None,
    ) -> ModelSlots:
        """为后台任务派生独立熔断器与重试策略的槽位视图，避免后台超时拖垮前台主对话。"""
        return ModelSlots(
            providers=self._providers,
            slots=self._slots,
            circuit_breaker=circuit_breaker if circuit_breaker is not None else CircuitBreaker(),
            fallback_status_codes=self._fallback_status_codes,
            pricing=self._pricing,
            retry_policy=retry_policy if retry_policy is not None else self._retry_policy,
        )

    @classmethod
    def from_yaml(
        cls,
        yaml_text: str,
        providers: dict[str, ModelProvider],
        *,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> ModelSlots:
        """从 YAML 配置（OpenMAIC slots 风格，支持多级 fallbacks 与槽位级 settings）构建路由器。"""
        raw = yaml.safe_load(yaml_text) or {}
        raw_slots = raw.get("slots", raw)
        parsed_slots: dict[str, ModelSlot] = {}

        for slot_name, entry in raw_slots.items():
            if isinstance(entry, str):
                prov, model = _parse_model_ref(entry)
                parsed_slots[slot_name] = ModelSlot(provider_name=prov, model=model)
            elif isinstance(entry, dict):
                prov, model = _parse_model_ref(entry["primary"])
                raw_fallbacks = entry.get("fallbacks")
                fallback_ref = entry.get("fallback")
                if raw_fallbacks is not None:
                    chain = tuple(_parse_model_ref(item) for item in raw_fallbacks)
                    parsed_slots[slot_name] = ModelSlot(
                        provider_name=prov,
                        model=model,
                        fallbacks=chain,
                        settings=_parse_slot_settings(entry.get("settings")),
                    )
                else:
                    fallback = _parse_model_ref(fallback_ref) if fallback_ref else None
                    parsed_slots[slot_name] = ModelSlot(
                        provider_name=prov,
                        model=model,
                        fallback=fallback,
                        settings=_parse_slot_settings(entry.get("settings")),
                    )
            else:
                raise ValueError(f"Unsupported slot definition for {slot_name!r}")

        return cls(
            providers=providers,
            slots=parsed_slots,
            circuit_breaker=circuit_breaker,
        )

    def resolve(self, slot_name: str = "default") -> tuple[ModelProvider, ModelSlot]:
        """按语义槽位名解析对应的 Provider 与槽位配置。"""
        if slot_name not in self._slots:
            raise KeyError(f"Unknown model slot: {slot_name!r}")
        slot = self._slots[slot_name]
        if slot.provider_name not in self._providers:
            raise KeyError(f"Provider {slot.provider_name!r} for slot {slot_name!r} is not registered")
        return self._providers[slot.provider_name], slot

    def _can_fallback_on_error(self, exc: ModelError) -> bool:
        if isinstance(exc, RetryableModelError):
            return True
        return isinstance(exc, FatalModelError) and exc.status_code in self._fallback_status_codes

    async def stream(
        self,
        request: ModelRequestInput,
        *,
        slot: str = "default",
    ) -> AsyncIterator[ModelStreamEvent]:
        """按语义槽位发起流式调用；支持字段级合并、熔断跳过与首包前多级降级事件广播。"""
        _, slot_cfg = self.resolve(slot)
        candidates: list[tuple[str, str]] = [
            (slot_cfg.provider_name, request.model or slot_cfg.model),
            *slot_cfg.fallback_chain,
        ]
        effective_settings = merge_model_settings(slot_cfg.settings, request.settings)
        effective_retry_policy = request.retry_policy if request.retry_policy is not None else self._retry_policy

        last_err: ModelError | None = None
        for idx, (prov_name, model_name) in enumerate(candidates):
            if prov_name not in self._providers:
                raise KeyError(f"Provider {prov_name!r} is not registered")

            key = (prov_name, model_name)
            if self._circuit_breaker.is_open(key):
                reason = f"Circuit breaker open for {prov_name}:{model_name}"
                last_err = RetryableModelError(reason)
                if idx + 1 < len(candidates):
                    next_prov, next_model = candidates[idx + 1]
                    yield ModelFallbackEvent(
                        slot=slot,
                        from_provider=prov_name,
                        from_model=model_name,
                        to_provider=next_prov,
                        to_model=next_model,
                        reason=reason,
                        skipped_by_circuit_breaker=True,
                    )
                continue

            # 切换备用候选模型时无法沿用主模型真实输入锚点，按 measured=0 重新快估并检查输出空间
            if idx > 0:
                fast_est = estimate_request_tokens_fast(request.messages, request.tools)
                cand_estimate: tuple[int, int] | None = (0, fast_est)
                cand_window = request.context_window_override or resolve_context_window(
                    model_name, registry=self._pricing
                )
                _, room = fit_output_tokens(
                    context_window=cand_window,
                    measured_input=0,
                    unmeasured_est=fast_est,
                    requested=effective_settings.max_tokens,
                    required=False,
                )
                if room < 256:
                    reason = (
                        f"Fallback candidate {prov_name}:{model_name} context window "
                        f"({cand_window}) insufficient for estimated input ({fast_est})"
                    )
                    last_err = ContextLengthExceededError(reason)
                    if idx + 1 < len(candidates):
                        next_prov, next_model = candidates[idx + 1]
                        yield ModelFallbackEvent(
                            slot=slot,
                            from_provider=prov_name,
                            from_model=model_name,
                            to_provider=next_prov,
                            to_model=next_model,
                            reason=reason,
                            skipped_by_circuit_breaker=False,
                        )
                    continue
            else:
                cand_estimate = request.input_token_estimate

            candidate_req = ModelRequestInput(
                messages=request.messages,
                model=model_name,
                tools=request.tools,
                settings=effective_settings,
                cancel_token=request.cancel_token,
                retry_policy=effective_retry_policy,
                input_token_estimate=cand_estimate,
                context_window_override=request.context_window_override,
            )
            emitted_content = False
            try:
                async for event in self._providers[prov_name].stream(candidate_req):
                    if not isinstance(event, (ModelRetryEvent, ModelFallbackEvent)):
                        emitted_content = True
                    yield event
                self._circuit_breaker.record_success(key)
                return
            except ModelError as exc:
                # 严格遵守流式不重放铁律：一旦已吐出内容，绝不切备用模型重说
                if emitted_content or not self._can_fallback_on_error(exc):
                    raise
                self._circuit_breaker.record_failure(key)
                last_err = exc
                if idx + 1 < len(candidates):
                    next_prov, next_model = candidates[idx + 1]
                    yield ModelFallbackEvent(
                        slot=slot,
                        from_provider=prov_name,
                        from_model=model_name,
                        to_provider=next_prov,
                        to_model=next_model,
                        reason=str(exc),
                        skipped_by_circuit_breaker=False,
                    )

        if last_err is not None:
            raise last_err

    async def complete(
        self,
        request: ModelRequestInput,
        *,
        slot: str = "default",
    ) -> ModelResponse:
        """便捷非流式入口：复用同一 stream() 与降级链，直接返回最终 ModelResponse。"""
        return await complete_stream(self.stream(request, slot=slot))

    async def aclose(self) -> None:
        """优雅释放路由器持有的全部底层 ModelProvider 连接池（按对象去重，防止重复关闭）。"""
        seen: set[int] = set()
        for provider in self._providers.values():
            pid = id(provider)
            if pid in seen:
                continue
            seen.add(pid)
            close_fn = getattr(provider, "aclose", None)
            if callable(close_fn):
                res = close_fn()
                if inspect.isawaitable(res):
                    await res


def open_model_stream(
    model: ModelProvider | ModelSlots,
    request: ModelRequestInput,
    *,
    slot: str = "default",
) -> AsyncIterator[ModelStreamEvent]:
    """统一打开 ModelProvider 或 ModelSlots 的流式通道（彻底消除参数顺序写反导致的 B1/B2 缺陷）。"""
    if isinstance(model, ModelSlots):
        resolved_slot = slot if model.has_slot(slot) else ("default" if model.has_slot("default") else slot)
        return model.stream(request, slot=resolved_slot)
    return model.stream(request)
