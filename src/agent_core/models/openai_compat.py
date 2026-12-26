"""M01: 无状态 OpenAI / DeepSeek 兼容流式适配器与纯函数消息投影。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
import inspect
import json
import os
import time
from typing import Any, Literal, Self
from urllib.parse import urlparse

from openai import AsyncOpenAI

from ..events import ModelRetryEvent, ModelStreamEvent, StreamStartEvent
from ..messages import (
    FinishReason,
    ImagePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPart,
    TextPart,
    ToolReturnPart,
    Usage,
)
from .base import (
    ModelRequestInput,
    ModelTimeoutError,
    ResponseFormat,
    RetryPolicy,
    StreamAccumulator,
    ToolChoice,
    ToolSchema,
    classify_model_error,
    complete_stream,
    estimate_request_tokens_fast,
    fit_output_tokens,
    sleep_with_cancel,
)
from .pricing import PricingRegistry, resolve_context_window
from .sanitize import ModelCapabilities, sanitize_messages

# OpenAI prompt_cache_key 硬性长度上限（对标 pi/api/openai-prompt-cache.ts）
OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH = 64

# 兼容各家 OpenAI-compat 厂商的思考链扩展字段优先顺序（DeepSeek / OpenRouter / vLLM / Qwen）
OPENAI_REASONING_FIELDS: tuple[str, ...] = ("reasoning_content", "reasoning", "reasoning_text")

_MAX_COMPLETION_TOKENS_PREFIXES: tuple[str, ...] = ("o1", "o3", "o4", "gpt-5")
_REQUIRES_REASONING_CONTENT_PREFIXES: tuple[str, ...] = (
    "deepseek-reasoner",
    "kimi-k2-thinking",
)


def _uses_max_completion_tokens(model_name: str) -> bool:
    """判断 OpenAI o-series / GPT-5 模型族，需下发 max_completion_tokens 而非 max_tokens。"""
    normalized = model_name.strip().lower()
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    for prefix in _MAX_COMPLETION_TOKENS_PREFIXES:
        if normalized == prefix or normalized.startswith(f"{prefix}-") or normalized.startswith(f"{prefix}."):
            return True
    return False


def _requires_reasoning_content_on_tools(model_name: str) -> bool:
    """判断在工具调用助手消息上要求回填 reasoning_content 字段的推理模型。"""
    normalized = model_name.strip().lower()
    if "/" in normalized:
        normalized = normalized.rsplit("/", 1)[-1]
    for prefix in _REQUIRES_REASONING_CONTENT_PREFIXES:
        if normalized == prefix or normalized.startswith(f"{prefix}-") or normalized.startswith(f"{prefix}."):
            return True
    return False


def _extract_reasoning_delta(delta: Any) -> tuple[str | None, str | None]:
    """按优先顺序从流式 delta 提取思考文本碎片与命中的原始厂商字段名。"""
    for field_name in OPENAI_REASONING_FIELDS:
        value = getattr(delta, field_name, None)
        if isinstance(value, str) and value:
            return value, field_name
    return None, None


def clamp_prompt_cache_key(key: str) -> str:
    """将 prompt_cache_key 安全截断在 64 字符以内，避免服务端 400 拒收。"""
    return key[:OPENAI_PROMPT_CACHE_KEY_MAX_LENGTH]


def project_tool_choice_to_openai(choice: ToolChoice) -> str | dict[str, Any]:
    """将 tool_choice 投影为 OpenAI 协议格式（具体工具名自动包装为强制 function 对象）。"""
    if choice in ("auto", "none", "required"):
        return choice
    return {"type": "function", "function": {"name": choice}}


def project_response_format_to_openai(fmt: ResponseFormat) -> dict[str, Any]:
    """将 ResponseFormat 投影为 OpenAI response_format 结构化输出约束。"""
    if fmt.kind == "text":
        return {"type": "text"}
    if fmt.kind == "json_object":
        return {"type": "json_object"}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": fmt.schema_name,
            "schema": fmt.json_schema,
            "strict": fmt.strict,
        },
    }


def project_tools_to_openai(tools: Sequence[ToolSchema]) -> list[dict[str, Any]]:
    """将标准 ToolSchema 序列投影为 OpenAI Chat Completions tools 协议列表（含三态 strict 透传）。"""
    result: list[dict[str, Any]] = []
    for tool in tools:
        fn_def: dict[str, Any] = {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        }
        # 三态 strict：仅在显式设置为 True/False 时下发，None 时不下发以兼容不支持该字段的厂商
        if tool.strict is not None:
            fn_def["strict"] = tool.strict
        result.append({"type": "function", "function": fn_def})
    return result


def project_messages_to_openai(
    messages: Sequence[ModelMessage],
    *,
    include_reasoning: bool = True,
    requires_reasoning_content_on_tool_calls: bool = False,
) -> list[dict[str, Any]]:
    """仅在调模型边界运行的纯函数：把内部强类型消息列表投影为 OpenAI/DeepSeek JSON 字典。"""
    projected: list[dict[str, Any]] = []

    for msg in messages:
        if isinstance(msg, ModelRequest):
            if msg.system_prompt:
                projected.append({"role": "system", "content": msg.system_prompt})

            user_blocks: list[TextPart | ImagePart] = []
            deferred_tool_images: list[TextPart | ImagePart] = []

            def flush_user_blocks(*, include_deferred: bool = False) -> None:
                blocks: list[TextPart | ImagePart] = []
                if include_deferred and deferred_tool_images:
                    blocks.extend(deferred_tool_images)
                    deferred_tool_images.clear()
                if user_blocks:
                    blocks.extend(user_blocks)
                    user_blocks.clear()
                if not blocks:
                    return
                # 向后兼容策略：纯文本保持简洁字符串；仅当包含 ImagePart 时升级为多模态内容数组
                if all(isinstance(b, TextPart) for b in blocks):
                    content: str | list[dict[str, Any]] = "\n".join(
                        b.content for b in blocks if isinstance(b, TextPart)
                    )
                else:
                    content = []
                    for block in blocks:
                        if isinstance(block, TextPart):
                            content.append({"type": "text", "text": block.content})
                        else:
                            content.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": block.as_data_url,
                                        "detail": block.detail,
                                    },
                                }
                            )
                projected.append({"role": "user", "content": content})

            for part in msg.parts:
                if isinstance(part, (TextPart, ImagePart)):
                    user_blocks.append(part)
                elif isinstance(part, ToolReturnPart):
                    # 仅刷新前置普通 user 块，严禁把前序工具的延后图片插在连续 role="tool" 之间导致 400
                    flush_user_blocks(include_deferred=False)
                    if isinstance(part.content, str):
                        projected.append(
                            {
                                "role": "tool",
                                "tool_call_id": part.tool_call_id,
                                "content": part.content,
                            }
                        )
                    else:
                        # OpenAI Chat Completions 的 role="tool" 不支持直接嵌图片：
                        # 先在 tool 消息放文本说明，所有 tool 回执输出完毕后再统一附带到随后的 user 消息
                        text_summary = part.text
                        images = [b for b in part.content if isinstance(b, ImagePart)]
                        if images:
                            tool_text = (
                                text_summary
                                if text_summary
                                else f"[Tool '{part.tool_name}' returned {len(images)} image(s); attached in next user message]"
                            )
                            projected.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": part.tool_call_id,
                                    "content": tool_text,
                                }
                            )
                            deferred_tool_images.append(
                                TextPart(content=f"[Attached image(s) from tool '{part.tool_name}']")
                            )
                            deferred_tool_images.extend(images)
                        else:
                            projected.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": part.tool_call_id,
                                    "content": text_summary,
                                }
                            )
                elif isinstance(part, RetryPart):
                    if part.tool_call_id:
                        # 针对工具调用的自愈提示必须走 role="tool" 并携带原 tool_call_id，满足协议严格配对
                        flush_user_blocks(include_deferred=False)
                        projected.append(
                            {
                                "role": "tool",
                                "tool_call_id": part.tool_call_id,
                                "content": f"[RETRY] {part.content}",
                            }
                        )
                    else:
                        user_blocks.append(TextPart(content=part.content))
            flush_user_blocks(include_deferred=True)

        elif isinstance(msg, ModelResponse):
            assistant_msg: dict[str, Any] = {"role": "assistant"}
            text = msg.text
            tool_calls = msg.tool_calls

            if text:
                assistant_msg["content"] = text
            elif tool_calls:
                assistant_msg["content"] = None
            else:
                assistant_msg["content"] = ""

            if include_reasoning and msg.thinking:
                # 优先按该思考块原始来源字段名回传（兼容 DeepSeek/OpenRouter/vLLM），默认 reasoning_content
                thinking_parts = [p for p in msg.parts if hasattr(p, "kind") and p.kind == "thinking"]
                first_sig = thinking_parts[0].signature if thinking_parts else None
                reasoning_field = (
                    first_sig if first_sig in OPENAI_REASONING_FIELDS else "reasoning_content"
                )
                assistant_msg[reasoning_field] = msg.thinking
            elif include_reasoning and requires_reasoning_content_on_tool_calls and tool_calls:
                # DeepSeek-Reasoner / Kimi-K2-Thinking 要求带 tool_calls 的助手消息必含 reasoning_content
                assistant_msg["reasoning_content"] = ""

            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": call.tool_call_id,
                        "type": "function",
                        "function": {
                            "name": call.tool_name,
                            # 历史回放防 400：畸形参数（args_error 非空）强制回放合法包装 JSON 对象
                            "arguments": (
                                json.dumps(call.args, ensure_ascii=False)
                                if (call.args_error is not None or call.raw_args is None)
                                else call.raw_args
                            ),
                        },
                    }
                    for call in tool_calls
                ]
            projected.append(assistant_msg)

    return projected


def _normalize_finish_reason(raw: str | None) -> FinishReason | None:
    """将 OpenAI/兼容厂商的 finish_reason 字符串归一化为内部标准值。"""
    if not raw:
        return None
    mapping: dict[str, FinishReason] = {
        "stop": "stop",
        "length": "length",
        "content_filter": "content_filter",
        "tool_calls": "tool_call",
        "function_call": "tool_call",
    }
    return mapping.get(raw, "stop")


def _extract_usage(raw_usage: Any) -> Usage:
    """从 SDK 的 usage 对象中安全提取 Token 统计（兼容缺少子明细字段的厂商）。"""
    completion_details = getattr(raw_usage, "completion_tokens_details", None)
    prompt_details = getattr(raw_usage, "prompt_tokens_details", None)
    return Usage(
        input_tokens=int(getattr(raw_usage, "prompt_tokens", 0) or 0),
        output_tokens=int(getattr(raw_usage, "completion_tokens", 0) or 0),
        reasoning_tokens=int(getattr(completion_details, "reasoning_tokens", 0) or 0),
        cache_read_tokens=int(getattr(prompt_details, "cached_tokens", 0) or 0),
    )


async def _close_stream_safely(raw_stream: Any) -> None:
    """无论底层流是异步关闭还是同步关闭，都在退出时安全释放底层 HTTP 连接。"""
    close_fn = getattr(raw_stream, "aclose", None) or getattr(raw_stream, "close", None)
    if close_fn is None:
        return
    result = close_fn()
    if inspect.isawaitable(result):
        await result


class OpenAICompatProvider:
    """无状态 OpenAI / DeepSeek 兼容流式模型适配器。

    设计铁律：实例内部零会话历史、零流式缓冲；每次 stream() 调用在局部变量中创建独立
    StreamAccumulator，可安全被多个并发会话通过 asyncio.gather 同时共享。
    """

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        provider_name: str = "openai-compat",
        include_reasoning: bool = True,
        include_stream_usage: bool = True,
        capabilities: ModelCapabilities | None = None,
        retry_policy: RetryPolicy | None = None,
        pricing: PricingRegistry | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        client: Any | None = None,
    ) -> None:
        self._default_model = model
        self._provider_name = provider_name
        self._include_reasoning = include_reasoning
        self._include_stream_usage = include_stream_usage
        if capabilities is not None:
            self._capabilities = capabilities
        else:
            effective_base_url = (
                base_url
                or (
                    str(getattr(client, "base_url", "") or "")
                    if client is not None
                    else (os.environ.get("OPENAI_BASE_URL") or "")
                )
            ).strip()
            hostname = (urlparse(effective_base_url).hostname or "").lower() if effective_base_url else ""
            supports_prompt_cache_key = (
                provider_name.lower() in {"openai", "openai-compat"}
                and ((not effective_base_url) or (hostname == "api.openai.com"))
            )
            self._capabilities = ModelCapabilities(
                supports_images=True,
                supports_reasoning=include_reasoning,
                supports_prompt_cache_key=supports_prompt_cache_key,
                requires_reasoning_content_on_tool_calls=_requires_reasoning_content_on_tools(model),
            )
        self._retry_policy = retry_policy or RetryPolicy()
        self._pricing = pricing
        self._sleep = sleep_fn
        self._clock = clock
        # 强制关闭 OpenAI SDK 内置重试（max_retries=0），避免与上层 RetryPolicy 叠加造成双重重试放大
        self._client = (
            client
            if client is not None
            else AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        )

    async def aclose(self) -> None:
        """优雅释放底层 AsyncOpenAI / httpx 连接池资源。"""
        await _close_stream_safely(self._client)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def complete(self, request: ModelRequestInput) -> ModelResponse:
        """便捷非流式入口：复用同一 stream() 通道（保留全部清洗、双超时与重试能力）。"""
        return await complete_stream(self.stream(request))

    async def _await_with_deadline(
        self,
        awaitable: Awaitable[Any],
        *,
        request_deadline: float | None,
        first_event_deadline: float | None,
        has_first_event: bool,
        cancel_token: Any | None = None,
    ) -> Any:
        """对单次网络等待施加双时钟 deadline 与 CancelToken 抢占取消。"""
        deadline = request_deadline
        phase: Literal["first_event", "request"] = "request"
        if not has_first_event and first_event_deadline is not None:
            if deadline is None or first_event_deadline <= deadline:
                deadline = first_event_deadline
                phase = "first_event"

        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            # 若取消信号已点亮，及时关闭未消费协程避免 RuntimeWarning
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise asyncio.CancelledError("Model stream cancelled by token")

        remaining: float | None = None
        if deadline is not None:
            remaining = deadline - self._clock()
            if remaining <= 0:
                if inspect.iscoroutine(awaitable):
                    awaitable.close()
                raise ModelTimeoutError(f"Model timed out during {phase} phase", phase=phase)

        wait_fn = getattr(cancel_token, "wait", None) if cancel_token is not None else None
        if not callable(wait_fn):
            if remaining is None:
                return await awaitable
            try:
                return await asyncio.wait_for(awaitable, timeout=remaining)
            except TimeoutError as exc:
                raise ModelTimeoutError(f"Model timed out during {phase} phase", phase=phase) from exc

        op_task = asyncio.ensure_future(awaitable)
        cancel_task = asyncio.ensure_future(wait_fn())
        try:
            done, pending = await asyncio.wait(
                {op_task, cancel_task},
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            if not done:
                raise ModelTimeoutError(f"Model timed out during {phase} phase", phase=phase)
            if cancel_task in done and op_task not in done:
                raise asyncio.CancelledError("Model stream cancelled by token")
            return await op_task
        except BaseException:
            for task in (op_task, cancel_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(op_task, cancel_task, return_exceptions=True)
            raise

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        """以纯异步流式方式请求大模型，支持清洗、双时钟超时、取消感知退避重试与多厂商思考字段。"""
        model_name = request.model or self._default_model
        settings = request.settings
        cancel_token = request.cancel_token
        effective_retry_policy = (
            request.retry_policy if request.retry_policy is not None else self._retry_policy
        )
        clean_messages = sanitize_messages(
            request.messages,
            target_model=model_name,
            target_provider=self._provider_name,
            capabilities=self._capabilities,
        )
        requires_rc = (
            self._capabilities.requires_reasoning_content_on_tool_calls
            or _requires_reasoning_content_on_tools(model_name)
        )
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": project_messages_to_openai(
                clean_messages,
                include_reasoning=self._include_reasoning and self._capabilities.supports_reasoning,
                requires_reasoning_content_on_tool_calls=requires_rc,
            ),
            "stream": True,
            "timeout": settings.timeout,
        }
        if self._include_stream_usage:
            payload["stream_options"] = {"include_usage": True}
        if request.tools:
            payload["tools"] = project_tools_to_openai(request.tools)
        if settings.temperature is not None:
            payload["temperature"] = settings.temperature

        effective_max_tokens = settings.max_tokens
        if request.input_token_estimate is not None or request.context_window_override is not None:
            context_window = request.context_window_override or resolve_context_window(
                model_name, registry=self._pricing
            )
            if request.input_token_estimate is not None:
                measured_in, unmeasured_est = request.input_token_estimate
            else:
                measured_in, unmeasured_est = 0, estimate_request_tokens_fast(clean_messages, request.tools)
            fitted, room = fit_output_tokens(
                context_window=context_window,
                measured_input=measured_in,
                unmeasured_est=unmeasured_est,
                requested=settings.max_tokens,
                required=False,
            )
            if room >= 256:
                effective_max_tokens = fitted

        if effective_max_tokens is not None:
            # OpenAI o-series / GPT-5 要求使用 max_completion_tokens
            if _uses_max_completion_tokens(model_name):
                payload["max_completion_tokens"] = effective_max_tokens
            else:
                payload["max_tokens"] = effective_max_tokens
        if settings.tool_choice is not None:
            payload["tool_choice"] = project_tool_choice_to_openai(settings.tool_choice)
        if settings.parallel_tool_calls is not None:
            payload["parallel_tool_calls"] = settings.parallel_tool_calls
        if settings.response_format is not None:
            payload["response_format"] = project_response_format_to_openai(settings.response_format)
        if settings.reasoning_effort is not None:
            payload["reasoning_effort"] = settings.reasoning_effort
        if settings.prompt_cache_key is not None and self._capabilities.supports_prompt_cache_key:
            payload["prompt_cache_key"] = clamp_prompt_cache_key(settings.prompt_cache_key)
        if settings.extra_body is not None:
            payload["extra_body"] = dict(settings.extra_body)
        if settings.extra_headers is not None:
            payload["extra_headers"] = dict(settings.extra_headers)

        for attempt in range(effective_retry_policy.max_retries + 1):
            attempt_start = self._clock()
            request_deadline = (
                attempt_start + settings.timeout if settings.timeout > 0 else None
            )
            first_event_deadline = (
                attempt_start + settings.first_event_timeout
                if settings.first_event_timeout is not None
                else None
            )
            acc = StreamAccumulator(
                model=model_name,
                provider=self._provider_name,
                clock=self._clock,
                pricing=self._pricing,
            )
            raw_stream: Any = None
            started_emitted = False
            try:
                raw_stream = await self._await_with_deadline(
                    self._client.chat.completions.create(**payload),
                    request_deadline=request_deadline,
                    first_event_deadline=first_event_deadline,
                    has_first_event=False,
                    cancel_token=cancel_token,
                )
                stream_iter = aiter(raw_stream)
                while True:
                    try:
                        chunk = await self._await_with_deadline(
                            anext(stream_iter),
                            request_deadline=request_deadline,
                            first_event_deadline=first_event_deadline,
                            has_first_event=acc.has_emitted_content,
                            cancel_token=cancel_token,
                        )
                    except StopAsyncIteration:
                        break

                    acc.set_response_id(getattr(chunk, "id", None))

                    raw_usage = getattr(chunk, "usage", None)
                    if raw_usage is not None:
                        acc.set_usage(_extract_usage(raw_usage))

                    choices = getattr(chunk, "choices", None) or ()
                    if not choices:
                        continue

                    choice = choices[0]
                    delta = getattr(choice, "delta", None)
                    if delta is not None:
                        reasoning, reasoning_field = _extract_reasoning_delta(delta)
                        if reasoning:
                            acc.set_thinking_signature(reasoning_field)
                            event = acc.feed_thinking(reasoning)
                            if event is not None:
                                if not started_emitted:
                                    started_emitted = True
                                    yield StreamStartEvent(model=model_name)
                                yield event

                        content = getattr(delta, "content", None)
                        if content:
                            end_ev = acc.close_thinking_if_open()
                            if end_ev is not None:
                                yield end_ev
                            event = acc.feed_text(content)
                            if event is not None:
                                if not started_emitted:
                                    started_emitted = True
                                    yield StreamStartEvent(model=model_name)
                                yield event

                        for tc in getattr(delta, "tool_calls", None) or ():
                            fn = getattr(tc, "function", None)
                            end_ev = acc.close_thinking_if_open()
                            if end_ev is not None:
                                yield end_ev
                            raw_idx = getattr(tc, "index", None)
                            event = acc.feed_tool_call(
                                index=int(raw_idx) if raw_idx is not None else 0,
                                tool_call_id=getattr(tc, "id", None),
                                tool_name_delta=(getattr(fn, "name", None) or "") if fn else "",
                                args_delta=(getattr(fn, "arguments", None) or "") if fn else "",
                            )
                            if event is not None:
                                if not started_emitted:
                                    started_emitted = True
                                    yield StreamStartEvent(model=model_name)
                                yield event

                    finish_reason = _normalize_finish_reason(getattr(choice, "finish_reason", None))
                    if finish_reason is not None:
                        acc.set_finish_reason(finish_reason)

                if not started_emitted:
                    yield StreamStartEvent(model=model_name)
                for final_event in acc.finalize_events():
                    yield final_event
                return
            except asyncio.CancelledError:
                # 取消时先产出 interrupted 终态以保全已生成内容与已计 Usage
                if acc.has_emitted_content or (
                    cancel_token is not None and getattr(cancel_token, "is_cancelled", False)
                ):
                    if not started_emitted:
                        started_emitted = True
                        yield StreamStartEvent(model=model_name)
                    for final_event in acc.finalize_events(interrupted=True):
                        yield final_event
                    return
                raise
            except Exception as exc:
                classified = classify_model_error(exc)
                # 核心流式重试铁律：仅在可重试、未吐出任何有效内容且仍有预算时退避重试
                can_retry = (
                    classified.retryable
                    and not acc.has_emitted_content
                    and attempt < effective_retry_policy.max_retries
                )
                if not can_retry:
                    raise classified from exc
                delay = effective_retry_policy.compute_delay(
                    attempt,
                    retry_after=getattr(classified, "retry_after", None),
                )
                yield ModelRetryEvent(
                    model=model_name,
                    provider=self._provider_name,
                    attempt=attempt + 1,
                    max_retries=effective_retry_policy.max_retries,
                    delay_seconds=delay,
                    reason=str(classified),
                    status_code=classified.status_code,
                )
                try:
                    await sleep_with_cancel(
                        delay,
                        sleep_fn=self._sleep,
                        cancel_token=cancel_token,
                    )
                except asyncio.CancelledError:
                    if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
                        if not started_emitted:
                            started_emitted = True
                            yield StreamStartEvent(model=model_name)
                        for final_event in acc.finalize_events(interrupted=True):
                            yield final_event
                        return
                    raise
            finally:
                if raw_stream is not None:
                    await _close_stream_safely(raw_stream)
