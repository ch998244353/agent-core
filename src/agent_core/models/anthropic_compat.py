"""M01-U01: 原生 Anthropic Messages 流式适配器（基于 httpx SSE，零重型第三方 SDK）。

核心能力：
- 纯函数投影：支持 System / Tools / 末尾 User 消息 3 处 `cache_control: {"type": "ephemeral"}` 断点；
- 完整流式解析：原生处理 `text`、`thinking` + `signature_delta`、`redacted_thinking`、`tool_use` + `input_json_delta`；
- 统一输入口径：将 Anthropic 分开上报的 `input_tokens` + `cache_read_input_tokens` + `cache_creation_input_tokens`
  合并为全框架统一总输入 `Usage.input_tokens`，并自动对接 `PricingRegistry` 核算美元成本；
- 完整工程韧性：发送前强制 `strict_role_alternation=True` 清洗、双时钟超时、取消感知退避重试与 `ModelRetryEvent` 广播。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
import inspect
import json
import math
import time
from typing import Any, Literal, Self

import httpx

from ..events import ModelRetryEvent, ModelStreamEvent, StreamStartEvent
from ..messages import (
    FinishReason,
    ImagePart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPart,
    TextPart,
    ThinkingPart,
    ToolReturnPart,
    Usage,
)
from .base import (
    ModelRequestInput,
    ModelTimeoutError,
    RetryPolicy,
    StreamAccumulator,
    ToolChoice,
    ToolSchema,
    classify_model_error,
    complete_stream,
    estimate_request_tokens_fast,
    sleep_with_cancel,
)
from .pricing import PricingRegistry, resolve_context_window
from .sanitize import ModelCapabilities, sanitize_messages

DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_ANTHROPIC_MAX_TOKENS = 4096
_EPHEMERAL_CACHE_CONTROL: dict[str, str] = {"type": "ephemeral"}

_REASONING_BUDGET_MAP: dict[str, int] = {
    "low": 1024,
    "medium": 4096,
    "high": 10240,
}


class _AnthropicHTTPError(Exception):
    """封装 Anthropic HTTP/SSE 错误，便于 classify_model_error 精准提取 status_code 与 Retry-After。"""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        response: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


def _project_image_to_anthropic(part: ImagePart) -> dict[str, Any]:
    if part.data:
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": part.media_type,
                "data": part.data,
            },
        }
    return {
        "type": "image",
        "source": {
            "type": "url",
            "url": part.url,
        },
    }


def _project_tool_return_content_to_anthropic(
    part: ToolReturnPart,
) -> str | list[dict[str, Any]]:
    if isinstance(part.content, str):
        return part.content
    blocks: list[dict[str, Any]] = []
    for block in part.content:
        if isinstance(block, TextPart):
            blocks.append({"type": "text", "text": block.content})
        else:
            blocks.append(_project_image_to_anthropic(block))
    return blocks


def project_tool_choice_to_anthropic(choice: ToolChoice) -> dict[str, Any]:
    """将标准 ToolChoice 投影为 Anthropic tool_choice 对象。"""
    if choice == "auto":
        return {"type": "auto"}
    if choice == "none":
        return {"type": "none"}
    if choice == "required":
        return {"type": "any"}
    return {"type": "tool", "name": choice}


def project_tools_to_anthropic(
    tools: Sequence[ToolSchema],
    *,
    enable_prompt_caching: bool = True,
) -> list[dict[str, Any]]:
    """将标准 ToolSchema 投影为 Anthropic tools 数组（断点 2：末尾工具挂 ephemeral 缓存）。"""
    projected: list[dict[str, Any]] = []
    for tool in tools:
        projected.append(
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.parameters,
            }
        )
    if enable_prompt_caching and projected:
        projected[-1]["cache_control"] = dict(_EPHEMERAL_CACHE_CONTROL)
    return projected


def project_messages_to_anthropic(
    messages: Sequence[ModelMessage],
    *,
    include_reasoning: bool = True,
    enable_prompt_caching: bool = True,
    reserved_breakpoints: int = 0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """纯函数投影内部强类型消息为 Anthropic (system_blocks, messages)。

    安全与缓存护栏：
    - 过滤空白 TextPart，防空文本块 400 与对空白块打 cache_control；
    - 错误工具回执若携带图片（is_error=True 且含 ImagePart），将图片提升至尾随普通用户内容块；
    - 严格遵守 Anthropic 4-marker 断点预算守卫（BP1 system、BP2 tools、BP3/BP4 最近两条 user）。
    """
    system_texts: list[str] = []
    api_messages: list[dict[str, Any]] = []

    for msg in messages:
        if isinstance(msg, ModelRequest):
            if msg.system_prompt and msg.system_prompt.strip():
                system_texts.append(msg.system_prompt)
            content_blocks: list[dict[str, Any]] = []
            trailing_error_images: list[dict[str, Any]] = []
            for part in msg.parts:
                if isinstance(part, TextPart):
                    if part.content.strip():
                        content_blocks.append({"type": "text", "text": part.content})
                elif isinstance(part, ImagePart):
                    content_blocks.append(_project_image_to_anthropic(part))
                elif isinstance(part, ToolReturnPart):
                    if part.is_error and part.has_images and not isinstance(part.content, str):
                        # Anthropic 不允许在 is_error=True 的 tool_result 中直接嵌图片 -> 提升到尾随用户块
                        err_text = part.text or f"[Tool '{part.tool_name}' failed with image attachment(s)]"
                        content_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": part.tool_call_id,
                                "content": err_text,
                                "is_error": True,
                            }
                        )
                        trailing_error_images.extend(
                            _project_image_to_anthropic(b)
                            for b in part.content
                            if isinstance(b, ImagePart)
                        )
                    else:
                        block: dict[str, Any] = {
                            "type": "tool_result",
                            "tool_use_id": part.tool_call_id,
                            "content": _project_tool_return_content_to_anthropic(part),
                        }
                        if part.is_error:
                            block["is_error"] = True
                        content_blocks.append(block)
                elif isinstance(part, RetryPart):
                    if part.tool_call_id:
                        content_blocks.append(
                            {
                                "type": "tool_result",
                                "tool_use_id": part.tool_call_id,
                                "content": f"[RETRY] {part.content}",
                                "is_error": True,
                            }
                        )
                    elif part.content.strip():
                        content_blocks.append({"type": "text", "text": part.content})
            if trailing_error_images:
                content_blocks.extend(trailing_error_images)
            if content_blocks:
                api_messages.append({"role": "user", "content": content_blocks})

        elif isinstance(msg, ModelResponse):
            resp_blocks: list[dict[str, Any]] = []
            for part in msg.parts:
                if isinstance(part, ThinkingPart):
                    if not include_reasoning:
                        continue
                    if part.redacted:
                        resp_blocks.append(
                            {
                                "type": "redacted_thinking",
                                "data": part.signature or part.content,
                            }
                        )
                    elif part.signature:
                        resp_blocks.append(
                            {
                                "type": "thinking",
                                "thinking": part.content,
                                "signature": part.signature,
                            }
                        )
                elif isinstance(part, TextPart):
                    if part.content.strip():
                        resp_blocks.append({"type": "text", "text": part.content})
                else:
                    # call.args 恒为合法 dict（即便曾出现畸形 JSON 也已安全包装为 {INVALID_JSON_KEY: ...}）
                    resp_blocks.append(
                        {
                            "type": "tool_use",
                            "id": part.tool_call_id,
                            "name": part.tool_name,
                            "input": dict(part.args),
                        }
                    )
            if resp_blocks:
                api_messages.append({"role": "assistant", "content": resp_blocks})

    system_blocks: list[dict[str, Any]] = []
    system_bp_count = 0
    if system_texts:
        merged_system = "\n\n".join(system_texts)
        sys_block: dict[str, Any] = {"type": "text", "text": merged_system}
        if enable_prompt_caching and (4 - max(0, reserved_breakpoints)) >= 1:
            # 断点 1：静态系统提示词块末尾
            sys_block["cache_control"] = dict(_EPHEMERAL_CACHE_CONTROL)
            system_bp_count = 1
        system_blocks.append(sys_block)

    if enable_prompt_caching:
        # 4 断点预算守卫：remaining = 4 - tool_bp - system_bp
        remaining = max(0, 4 - max(0, reserved_breakpoints) - system_bp_count)
        user_msgs = [
            m for m in api_messages if m.get("role") == "user" and m.get("content")
        ]
        if remaining >= 1 and user_msgs:
            user_msgs[-1]["content"][-1]["cache_control"] = dict(_EPHEMERAL_CACHE_CONTROL)
        if remaining >= 2 and len(user_msgs) >= 2:
            user_msgs[-2]["content"][-1]["cache_control"] = dict(_EPHEMERAL_CACHE_CONTROL)

    return system_blocks, api_messages


def _starts_with_thinking(api_assistant_msg: dict[str, Any]) -> bool:
    content = api_assistant_msg.get("content")
    if not isinstance(content, list) or not content:
        return False
    return content[0].get("type") in ("thinking", "redacted_thinking")


def _should_suppress_thinking_for_split_loop(api_messages: Sequence[dict[str, Any]]) -> bool:
    """活跃分裂工具循环全助手思考抑制：最后一条非工具 user 之后的任一 assistant 未以思考块起手则抑制。"""
    last_plain_user_idx = -1
    for idx, msg in enumerate(api_messages):
        if msg.get("role") != "user":
            continue
        blocks = msg.get("content") or ()
        if not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks):
            last_plain_user_idx = idx
    trailing_assistants = [
        m for m in api_messages[last_plain_user_idx + 1 :] if m.get("role") == "assistant"
    ]
    return bool(trailing_assistants) and any(
        not _starts_with_thinking(a) for a in trailing_assistants
    )


def _normalize_anthropic_stop_reason(raw: str | None) -> FinishReason | None:
    if not raw:
        return None
    mapping: dict[str, FinishReason] = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
        "tool_use": "tool_call",
        "refusal": "content_filter",
    }
    return mapping.get(raw, "stop")


async def _iter_sse_events(lines: AsyncIterator[str]) -> AsyncIterator[tuple[str | None, str]]:
    """原生解析标准 WHATWG SSE 行流，产出 (event_name, data_payload)。"""
    event_name: str | None = None
    data_lines: list[str] = []

    async for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            if data_lines:
                yield event_name, "\n".join(data_lines)
                event_name = None
                data_lines.clear()
            else:
                event_name = None
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)

    if data_lines:
        yield event_name, "\n".join(data_lines)


class AnthropicProvider:
    """无状态原生 Anthropic Messages 流式适配器（基于 httpx.AsyncClient，零重包依赖）。"""

    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        base_url: str = DEFAULT_ANTHROPIC_BASE_URL,
        anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
        provider_name: str = "anthropic",
        enable_prompt_caching: bool = True,
        include_reasoning: bool = True,
        default_max_tokens: int = DEFAULT_ANTHROPIC_MAX_TOKENS,
        capabilities: ModelCapabilities | None = None,
        retry_policy: RetryPolicy | None = None,
        pricing: PricingRegistry | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._default_model = model
        self._api_key = api_key or ""
        self._base_url = base_url.rstrip("/")
        self._anthropic_version = anthropic_version
        self._provider_name = provider_name
        self._enable_prompt_caching = enable_prompt_caching
        self._include_reasoning = include_reasoning
        self._default_max_tokens = default_max_tokens
        # Anthropic 协议强制要求严格角色交替与 <=64 字符的字母数字/下划线/连字符 tool_call_id
        base_caps = capabilities or ModelCapabilities(
            supports_images=True,
            supports_reasoning=include_reasoning,
        )
        self._capabilities = ModelCapabilities(
            supports_images=base_caps.supports_images,
            supports_reasoning=base_caps.supports_reasoning,
            max_tool_call_id_length=min(base_caps.max_tool_call_id_length or 64, 64),
            strict_alnum_tool_call_id=True,
            strict_role_alternation=True,
        )
        self._retry_policy = retry_policy or RetryPolicy()
        self._pricing = pricing
        self._sleep = sleep_fn
        self._clock = clock
        self._owns_client = client is None
        self._client = client if client is not None else httpx.AsyncClient()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def complete(self, request: ModelRequestInput) -> ModelResponse:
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
        deadline = request_deadline
        phase: Literal["first_event", "request"] = "request"
        if not has_first_event and first_event_deadline is not None:
            if deadline is None or first_event_deadline <= deadline:
                deadline = first_event_deadline
                phase = "first_event"

        if cancel_token is not None and getattr(cancel_token, "is_cancelled", False):
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise asyncio.CancelledError("Anthropic stream cancelled by token")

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
                raise asyncio.CancelledError("Anthropic stream cancelled by token")
            return await op_task
        except BaseException:
            for task in (op_task, cancel_task):
                if not task.done():
                    task.cancel()
            await asyncio.gather(op_task, cancel_task, return_exceptions=True)
            raise

    def build_request_body(
        self,
        request: ModelRequestInput,
        *,
        model_name: str,
    ) -> dict[str, Any]:
        """构造完整 Anthropic /v1/messages JSON 请求体（纯函数，含 4-BP 守卫、思考钳位与输出预算拟合）。"""
        settings = request.settings
        enable_cache = (
            settings.cache_control
            if settings.cache_control is not None
            else self._enable_prompt_caching
        )
        clean_messages = sanitize_messages(
            request.messages,
            target_model=model_name,
            target_provider=self._provider_name,
            capabilities=self._capabilities,
        )
        tool_bp = 1 if (enable_cache and request.tools) else 0
        system_blocks, api_messages = project_messages_to_anthropic(
            clean_messages,
            include_reasoning=self._include_reasoning and self._capabilities.supports_reasoning,
            enable_prompt_caching=enable_cache,
            reserved_breakpoints=tool_bp,
        )

        # 协同输出预算拟合与思考预算安全钳位（绝不抬高 max_tokens 超过 room，绝不下发 <=0 的 max_tokens）
        context_window = request.context_window_override or resolve_context_window(
            model_name, registry=self._pricing
        )
        if request.input_token_estimate is not None:
            measured_in, unmeasured_est = request.input_token_estimate
        else:
            measured_in, unmeasured_est = 0, estimate_request_tokens_fast(clean_messages, request.tools)
        room = math.floor(context_window * 0.99) - max(0, measured_in) - math.ceil(max(0, unmeasured_est) * 1.15)
        base_max = settings.max_tokens if settings.max_tokens is not None else self._default_max_tokens

        suppress_thinking = _should_suppress_thinking_for_split_loop(api_messages)
        thinking_payload: dict[str, Any] | None = None
        if room < 256:
            # 紧急护栏（含 room <= 0 与 0 < room < 256）：省略 thinking，保证 max_tokens >= 1
            max_tokens = max(1, min(base_max, max(1, room)))
        elif (
            settings.reasoning_effort is not None
            and self._include_reasoning
            and not suppress_thinking
        ):
            budget = _REASONING_BUDGET_MAP.get(settings.reasoning_effort, 4096)
            if room < 2048:
                max_tokens = min(base_max, room)
            else:
                clamped_max = min(max(base_max, budget + 1024), room)
                eff_budget = min(budget, clamped_max - 1024)
                if eff_budget >= 1024:
                    max_tokens = clamped_max
                    thinking_payload = {"type": "enabled", "budget_tokens": eff_budget}
                else:
                    max_tokens = min(base_max, room)
        else:
            max_tokens = min(base_max, room)

        body: dict[str, Any] = {
            "model": model_name,
            "max_tokens": max_tokens,
            "messages": api_messages,
            "stream": True,
        }
        if system_blocks:
            body["system"] = system_blocks
        if request.tools:
            body["tools"] = project_tools_to_anthropic(
                request.tools,
                enable_prompt_caching=enable_cache,
            )
        if thinking_payload is not None:
            body["thinking"] = thinking_payload
        elif settings.temperature is not None:
            # 硬规则：只要下发了 body["thinking"]，无条件省略 body["temperature"] 规避 400 冲突
            body["temperature"] = settings.temperature
        if settings.tool_choice is not None:
            body["tool_choice"] = project_tool_choice_to_anthropic(settings.tool_choice)
        if settings.extra_body:
            body.update(settings.extra_body)
        return body

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        """以原生 SSE 流式调用 Anthropic /v1/messages，支持 3 断点缓存、原生思考签名与重试取消。"""
        model_name = request.model or self._default_model
        settings = request.settings
        cancel_token = request.cancel_token
        effective_retry_policy = (
            request.retry_policy if request.retry_policy is not None else self._retry_policy
        )
        body = self.build_request_body(request, model_name=model_name)

        headers: dict[str, str] = {
            "content-type": "application/json",
            "anthropic-version": self._anthropic_version,
        }
        if self._api_key:
            headers["x-api-key"] = self._api_key
        if settings.extra_headers:
            headers.update(settings.extra_headers)

        endpoint = f"{self._base_url}/v1/messages"

        for attempt in range(effective_retry_policy.max_retries + 1):
            attempt_start = self._clock()
            request_deadline = attempt_start + settings.timeout if settings.timeout > 0 else None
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
            started_emitted = False

            # 跨 SSE 帧维护的增量统计（Anthropic 在 message_start 与 message_delta 分两次给 usage）
            uncached_input = 0
            cache_read = 0
            cache_write = 0
            output_tokens = 0
            block_types: dict[int, str] = {}
            tool_slot_by_block: dict[int, int] = {}
            thinking_sig_chunks: list[str] = []
            next_tool_slot = 0

            def _sync_usage() -> None:
                # 统一口径：全框架 Usage.input_tokens = 总输入（uncached + cache_read + cache_write）
                total_in = uncached_input + cache_read + cache_write
                acc.set_usage(
                    Usage(
                        input_tokens=total_in,
                        output_tokens=output_tokens,
                        cache_read_tokens=cache_read,
                        cache_write_tokens=cache_write,
                    )
                )

            try:
                stream_cm = self._client.stream(
                    "POST",
                    endpoint,
                    headers=headers,
                    json=body,
                    timeout=settings.timeout,
                )
                response = await self._await_with_deadline(
                    stream_cm.__aenter__(),
                    request_deadline=request_deadline,
                    first_event_deadline=first_event_deadline,
                    has_first_event=False,
                    cancel_token=cancel_token,
                )
                try:
                    if response.status_code >= 400:
                        raw_err = await self._await_with_deadline(
                            response.aread(),
                            request_deadline=request_deadline,
                            first_event_deadline=first_event_deadline,
                            has_first_event=False,
                            cancel_token=cancel_token,
                        )
                        err_text = raw_err.decode("utf-8", errors="replace").strip()
                        raise _AnthropicHTTPError(
                            f"Anthropic API error ({response.status_code}): {err_text}",
                            status_code=response.status_code,
                            response=response,
                        )

                    sse_iter = aiter(_iter_sse_events(response.aiter_lines()))
                    while True:
                        try:
                            sse_event, data_str = await self._await_with_deadline(
                                anext(sse_iter),
                                request_deadline=request_deadline,
                                first_event_deadline=first_event_deadline,
                                has_first_event=acc.has_emitted_content,
                                cancel_token=cancel_token,
                            )
                        except StopAsyncIteration:
                            break

                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            payload = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        ev_type = payload.get("type") or sse_event
                        if ev_type == "message_start":
                            msg_obj = payload.get("message") or {}
                            acc.set_response_id(msg_obj.get("id"))
                            raw_usage = msg_obj.get("usage") or {}
                            uncached_input = int(raw_usage.get("input_tokens", 0) or 0)
                            cache_read = int(raw_usage.get("cache_read_input_tokens", 0) or 0)
                            cache_write = int(raw_usage.get("cache_creation_input_tokens", 0) or 0)
                            output_tokens = int(raw_usage.get("output_tokens", 0) or 0)
                            _sync_usage()

                        elif ev_type == "content_block_start":
                            blk_idx = int(payload.get("index", 0))
                            blk = payload.get("content_block") or {}
                            blk_type = str(blk.get("type", ""))
                            block_types[blk_idx] = blk_type

                            if blk_type == "redacted_thinking":
                                acc.set_thinking_signature(
                                    blk.get("data"),
                                    redacted=True,
                                )
                            elif blk_type == "thinking":
                                sig = blk.get("signature")
                                if sig:
                                    thinking_sig_chunks.append(str(sig))
                                    acc.set_thinking_signature("".join(thinking_sig_chunks))
                                initial_thinking = blk.get("thinking") or ""
                                if initial_thinking:
                                    ev = acc.feed_thinking(initial_thinking)
                                    if ev is not None:
                                        if not started_emitted:
                                            started_emitted = True
                                            yield StreamStartEvent(model=model_name)
                                        yield ev
                            elif blk_type == "text":
                                initial_text = blk.get("text") or ""
                                if initial_text:
                                    end_ev = acc.close_thinking_if_open()
                                    if end_ev is not None:
                                        yield end_ev
                                    ev = acc.feed_text(initial_text)
                                    if ev is not None:
                                        if not started_emitted:
                                            started_emitted = True
                                            yield StreamStartEvent(model=model_name)
                                        yield ev
                            elif blk_type == "tool_use":
                                end_ev = acc.close_thinking_if_open()
                                if end_ev is not None:
                                    yield end_ev
                                slot_idx = next_tool_slot
                                next_tool_slot += 1
                                tool_slot_by_block[blk_idx] = slot_idx
                                initial_input = blk.get("input")
                                initial_args_str = (
                                    json.dumps(initial_input, ensure_ascii=False)
                                    if isinstance(initial_input, dict) and initial_input
                                    else ""
                                )
                                ev = acc.feed_tool_call(
                                    index=slot_idx,
                                    tool_call_id=blk.get("id"),
                                    tool_name_delta=str(blk.get("name") or ""),
                                    args_delta=initial_args_str,
                                )
                                if ev is not None:
                                    if not started_emitted:
                                        started_emitted = True
                                        yield StreamStartEvent(model=model_name)
                                    yield ev

                        elif ev_type == "content_block_delta":
                            blk_idx = int(payload.get("index", 0))
                            delta = payload.get("delta") or {}
                            delta_type = delta.get("type")

                            if delta_type == "thinking_delta":
                                ev = acc.feed_thinking(str(delta.get("thinking") or ""))
                                if ev is not None:
                                    if not started_emitted:
                                        started_emitted = True
                                        yield StreamStartEvent(model=model_name)
                                    yield ev
                            elif delta_type == "signature_delta":
                                sig_piece = delta.get("signature")
                                if sig_piece:
                                    thinking_sig_chunks.append(str(sig_piece))
                                    acc.set_thinking_signature("".join(thinking_sig_chunks))
                            elif delta_type == "text_delta":
                                end_ev = acc.close_thinking_if_open()
                                if end_ev is not None:
                                    yield end_ev
                                ev = acc.feed_text(str(delta.get("text") or ""))
                                if ev is not None:
                                    if not started_emitted:
                                        started_emitted = True
                                        yield StreamStartEvent(model=model_name)
                                    yield ev
                            elif delta_type == "input_json_delta":
                                slot_idx = tool_slot_by_block.get(blk_idx, blk_idx)
                                ev = acc.feed_tool_call(
                                    index=slot_idx,
                                    args_delta=str(delta.get("partial_json") or ""),
                                )
                                if ev is not None:
                                    if not started_emitted:
                                        started_emitted = True
                                        yield StreamStartEvent(model=model_name)
                                    yield ev

                        elif ev_type == "content_block_stop":
                            blk_idx = int(payload.get("index", 0))
                            if block_types.get(blk_idx) == "thinking":
                                end_ev = acc.close_thinking_if_open()
                                if end_ev is not None:
                                    yield end_ev

                        elif ev_type == "message_delta":
                            delta = payload.get("delta") or {}
                            stop_reason = _normalize_anthropic_stop_reason(delta.get("stop_reason"))
                            if stop_reason is not None:
                                acc.set_finish_reason(stop_reason)
                            delta_usage = payload.get("usage") or {}
                            if "output_tokens" in delta_usage:
                                output_tokens = int(delta_usage.get("output_tokens", 0) or 0)
                            if "input_tokens" in delta_usage and delta_usage["input_tokens"]:
                                uncached_input = int(delta_usage["input_tokens"])
                            if "cache_read_input_tokens" in delta_usage and delta_usage["cache_read_input_tokens"]:
                                cache_read = int(delta_usage["cache_read_input_tokens"])
                            if "cache_creation_input_tokens" in delta_usage and delta_usage["cache_creation_input_tokens"]:
                                cache_write = int(delta_usage["cache_creation_input_tokens"])
                            _sync_usage()

                        elif ev_type == "error":
                            err_obj = payload.get("error") or {}
                            err_type = str(err_obj.get("type") or "api_error")
                            err_msg = str(err_obj.get("message") or "Anthropic stream error")
                            status = 529 if err_type == "overloaded_error" else (429 if err_type == "rate_limit_error" else None)
                            raise _AnthropicHTTPError(
                                f"{err_type}: {err_msg}",
                                status_code=status,
                            )
                finally:
                    await stream_cm.__aexit__(None, None, None)

                if not started_emitted:
                    yield StreamStartEvent(model=model_name)
                for final_event in acc.finalize_events():
                    yield final_event
                return
            except asyncio.CancelledError:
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
