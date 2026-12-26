"""M02: 原生全异步双层主循环、路径粒度并发调度、实时进度流、抢占取消与死循环/预算熔断。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field, replace
import time
from typing import Any, Literal

from .budget import RunBudget
from .compaction import (
    ContextCompactor,
    LengthRecoveryConfig,
    LengthRecoveryState,
    estimate_messages_chars,
)
from .context import (
    AgentRunResult,
    AgentSpec,
    CancelToken,
    DepsT,
    RunContext,
    RunStopReason,
    SteeringInbox,
    SteeringMessage,
    ToolExecutionMode,
)
from .context_pipeline import ContextPipeline, compute_tools_digest
from .events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    CompactionEvent,
    LengthRecoveryEvent,
    ModelStreamEvent,
    ResponseCompletedEvent,
    RetryScheduledEvent,
    RunPausedEvent,
    SteeringAppliedEvent,
    StuckDetectedEvent,
    TextDeltaEvent,
    ThinkingDeltaEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from .hooks import (
    HookManager,
    PostToolHookContext,
    PreToolDecision,
    PreToolHookContext,
    StopHookContext,
    UserPromptHookContext,
)
from .memory import MemoryBackgroundRunner, MemoryStore
from .messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RequestPart,
    RetryPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
)
from .models.base import (
    ContextLengthExceededError,
    ModelError,
    ModelProvider,
    ModelRequestInput,
    ModelSettings,
    ModelSlots,
    ReasoningEffort,
    open_model_stream,
)
from .permissions import ApprovalDecision, ApprovalRequest
from .prompt_builder import DynamicPromptContext, PromptBuilder
from .session import AgentCheckpoint, JsonlSessionStore
from .stuck_detector import (
    ResourceLockManager,
    StuckDetector,
    StuckSignal,
    extract_resource_keys,
)
from .tools import ToolCallOutcome, ToolRegistry


def _add_usage(total: Usage, delta: Usage) -> Usage:
    """不可变累加多轮模型调用的全维度 Token 与美元成本统计。"""
    total_cost: float | None
    if total.cost_usd is None and delta.cost_usd is None:
        total_cost = None
    else:
        total_cost = round((total.cost_usd or 0.0) + (delta.cost_usd or 0.0), 6)
    return Usage(
        input_tokens=total.input_tokens + delta.input_tokens,
        output_tokens=total.output_tokens + delta.output_tokens,
        reasoning_tokens=total.reasoning_tokens + delta.reasoning_tokens,
        cache_read_tokens=total.cache_read_tokens + delta.cache_read_tokens,
        cache_write_tokens=total.cache_write_tokens + delta.cache_write_tokens,
        cost_usd=total_cost,
    )


def _has_system_prompt(messages: Sequence[ModelMessage]) -> bool:
    return any(isinstance(m, ModelRequest) and bool(m.system_prompt) for m in messages)


def _build_initial_messages(
    spec: AgentSpec,
    user_input: str | Sequence[RequestPart] | ModelRequest | None,
    history: Sequence[ModelMessage],
    *,
    resuming: bool = False,
) -> tuple[list[ModelMessage], list[ModelMessage]]:
    """构造隔离的工作消息列表与本轮净增列表（绝不原地修改调用方传入的 history）。"""
    messages: list[ModelMessage] = list(history)
    new_messages: list[ModelMessage] = []
    default_system = spec.instructions if (spec.instructions and not _has_system_prompt(messages)) else None

    if user_input is not None:
        if isinstance(user_input, ModelRequest):
            req = (
                user_input
                if (user_input.system_prompt is not None or default_system is None)
                else ModelRequest(parts=user_input.parts, system_prompt=default_system)
            )
        elif isinstance(user_input, str):
            req = ModelRequest.user_text(user_input, system_prompt=default_system)
        else:
            parts = tuple(user_input)
            if not parts:
                raise ValueError("user_input sequence must contain at least one RequestPart")
            req = ModelRequest(parts=parts, system_prompt=default_system)
        messages.append(req)
        new_messages.append(req)
    elif not resuming:
        if not messages:
            raise ValueError("Cannot start agent_loop with neither user_input nor history")
        if isinstance(messages[-1], ModelResponse):
            raise ValueError("Cannot continue agent_loop when the last history message is a ModelResponse")

    return messages, new_messages


def _extract_approval_request(tc: ToolCallPart, decision: PreToolDecision) -> ApprovalRequest:
    """从 PreToolDecision 提取标准 ApprovalRequest，便于落盘与前端展示。"""
    raw = decision.metadata.get("approval_request")
    if isinstance(raw, dict):
        return ApprovalRequest.from_dict(raw)
    return ApprovalRequest(
        tool_call_id=tc.tool_call_id,
        tool_name=tc.tool_name,
        args=dict(tc.args),
        reason=decision.reason or f"Tool '{tc.tool_name}' requires human approval",
        risk_level=decision.metadata.get("risk_level", "high"),
    )


def _merge_ordered_feedback(
    original_tool_calls: Sequence[ToolCallPart],
    completed_parts: Sequence[ToolReturnPart | RetryPart],
) -> tuple[list[ToolReturnPart | RetryPart], list[ToolReturnPart], list[RetryPart]]:
    """按原始 tool_calls 顺序严丝合缝对齐合并暂停前与恢复后的全部工具回执。"""
    by_id: dict[str, ToolReturnPart | RetryPart] = {}
    extras: list[ToolReturnPart | RetryPart] = []
    for part in completed_parts:
        if part.tool_call_id:
            by_id[part.tool_call_id] = part
        else:
            extras.append(part)

    ordered: list[ToolReturnPart | RetryPart] = []
    for tc in original_tool_calls:
        matched = by_id.pop(tc.tool_call_id, None)
        if matched is not None:
            ordered.append(matched)
    ordered.extend(by_id.values())
    ordered.extend(extras)

    returns = [p for p in ordered if isinstance(p, ToolReturnPart)]
    retries = [p for p in ordered if isinstance(p, RetryPart)]
    return ordered, returns, retries


def _open_model_stream(
    model: ModelProvider | ModelSlots,
    request: ModelRequestInput,
    slot: str,
) -> AsyncIterator[ModelStreamEvent]:
    """统一兼容直连 ModelProvider 与语义路由器 ModelSlots（委托 L2 open_model_stream）。"""
    return open_model_stream(model, request, slot=slot)


def partition_tool_batches(
    tool_calls: Sequence[ToolCallPart],
    registry: ToolRegistry,
    mode: ToolExecutionMode = "auto",
) -> list[tuple[bool, list[ToolCallPart]]]:
    """按读写安全性、路径资源键与屏障标记切分工具执行批次，返回 [(是否并行, 批次工具列表), ...]。

    - sequential：所有工具各自独占一个串行批次；
    - parallel：除显式声明 sequential=True 的屏障工具外，连续工具合并并行；
    - auto（工业默认）：
      - 连续只读且非 sequential 工具合并并发；
      - 连续显式声明文件路径资源键的非 sequential 写工具合并并发，运行时由 ResourceLockManager
        保障异文件编辑并行、同文件编辑严格串行，同时与只读批保持严格读写阶段屏障；
      - 未知工具、sequential=True 屏障工具与无路径写工具各自独占串行批次。
    """
    if mode == "sequential":
        return [(False, [tc]) for tc in tool_calls]

    batches: list[tuple[bool, list[ToolCallPart]]] = []
    current_group: list[ToolCallPart] = []
    current_kind: Literal["read", "keyed_write", "parallel"] | None = None

    def _flush() -> None:
        nonlocal current_kind
        if current_group:
            batches.append((len(current_group) > 1, list(current_group)))
            current_group.clear()
        current_kind = None

    for tc in tool_calls:
        tool_def = registry.get(tc.tool_name)
        if mode == "parallel":
            if tool_def is None or not tool_def.sequential:
                current_group.append(tc)
                current_kind = "parallel"
            else:
                _flush()
                batches.append((False, [tc]))
            continue

        # auto 模式：按只读 / 带路径键写 / 独占屏障三类切分
        if tool_def is not None and tool_def.read_only and not tool_def.sequential:
            if current_kind != "read":
                _flush()
                current_kind = "read"
            current_group.append(tc)
        elif (
            tool_def is not None
            and not tool_def.sequential
            and extract_resource_keys(tc, tool_def) is not None
        ):
            if current_kind != "keyed_write":
                _flush()
                current_kind = "keyed_write"
            current_group.append(tc)
        else:
            _flush()
            batches.append((False, [tc]))

    _flush()
    return batches


def _extract_active_request_text(messages: Sequence[ModelMessage]) -> str:
    """从消息历史倒序提取最近一条普通用户文本诉求，供压缩管线保活当前目标。"""
    for msg in reversed(messages):
        if not isinstance(msg, ModelRequest):
            continue
        texts = [
            p.content.strip()
            for p in msg.parts
            if isinstance(p, TextPart) and not p.content.startswith("<runtime-context>")
        ]
        joined = "\n".join(t for t in texts if t)
        if joined:
            return joined
    return ""


def _with_reasoning_effort(
    settings: ModelSettings,
    effort: ReasoningEffort | None,
) -> ModelSettings:
    """一次性派生覆写 reasoning_effort 的不可变 ModelSettings，完整保留全部字段。"""
    return replace(settings, reasoning_effort=effort)


def _replace_response_text(response: ModelResponse, merged_text: str) -> ModelResponse:
    """保留响应元数据与思考链，仅将正文替换为截断续写无缝拼接后的完整文本。"""
    non_text = tuple(p for p in response.parts if not isinstance(p, TextPart))
    return replace(response, parts=(*non_text, TextPart(content=merged_text)))


def _resolve_loop_tool_timeout(
    tool_timeout: float | None,
    default_tool_timeout: float | None,
    remaining_time: float | None,
) -> float | None:
    """计算单工具外层兜底超时：取 tool.timeout、spec.default_tool_timeout 与全局剩余时间的最小值。"""
    candidates = [t for t in (tool_timeout, default_tool_timeout, remaining_time) if t is not None]
    if not candidates:
        return None
    return min(candidates)


async def _prepare_turn_context(
    messages: list[ModelMessage],
    new_messages: list[ModelMessage],
    *,
    prompt_builder: PromptBuilder | None,
    dynamic_context: DynamicPromptContext | None,
    memory_store: MemoryStore | None,
    memory_model: ModelProvider | ModelSlots | None,
) -> list[ModelMessage]:
    """回合前组装记忆召回与静/动 Prompt（静态锁头、动态挂尾，零击穿历史 KV Cache）。"""
    mem_catalog = dynamic_context.memory_catalog if dynamic_context is not None else ""
    recalled = dynamic_context.recalled_memories if dynamic_context is not None else ""

    if memory_store is not None:
        if not mem_catalog:
            mem_catalog = memory_store.read_index()
        if not recalled:
            recalled = await memory_store.load_memories(messages, model=memory_model)

    effective_dynamic = DynamicPromptContext(
        current_time=dynamic_context.current_time if dynamic_context is not None else None,
        memory_catalog=mem_catalog,
        recalled_memories=recalled,
        mcp_servers=dynamic_context.mcp_servers if dynamic_context is not None else (),
        extra_sections=dynamic_context.extra_sections if dynamic_context is not None else (),
    )

    if prompt_builder is not None:
        updated = prompt_builder.apply_to_messages(
            messages,
            dynamic_ctx=None if effective_dynamic.is_empty else effective_dynamic,
        )
    elif not effective_dynamic.is_empty:
        dynamic_block = PromptBuilder.render_dynamic_context(effective_dynamic)
        updated = list(messages)
        for idx in range(len(updated) - 1, -1, -1):
            last_msg = updated[idx]
            if isinstance(last_msg, ModelRequest):
                updated[idx] = ModelRequest(
                    parts=(*last_msg.parts, TextPart(content=dynamic_block)),
                    system_prompt=last_msg.system_prompt,
                )
                break
    else:
        return messages

    if (
        new_messages
        and updated
        and isinstance(updated[-1], ModelRequest)
        and isinstance(new_messages[-1], ModelRequest)
    ):
        new_messages[-1] = updated[-1]
    return updated


@dataclass(slots=True)
class _TurnLoopState:
    """集中管理 agent_loop 的全生命周期可变状态，取代零散局部布尔值。"""

    messages: list[ModelMessage]
    new_messages: list[ModelMessage]
    retries_by_tool: dict[str, int]
    total_usage: Usage
    step: int
    consecutive_errors: int
    active_request_text: str
    stuck_detector: StuckDetector
    resource_locks: ResourceLockManager
    tool_semaphore: asyncio.Semaphore
    recovery_state: LengthRecoveryState | None = None
    recovery_chain_msg_count: int = 0
    stop_hook_retries: int = 0
    stop_reason: RunStopReason = "completed"
    error_message: str | None = None
    paused_checkpoint: AgentCheckpoint | None = None
    pending_resume: AgentCheckpoint | None = None
    pending_messages: tuple[SteeringMessage, ...] = ()
    pending_source: Literal["steering", "followup"] = "steering"
    last_final_response: ModelResponse | None = None
    outer_running: bool = True

    def trim_recovery_fragments(self) -> None:
        """截断续写最终拼合收官时，清理本条续写链中途堆积的临时碎片与续写提示。"""
        count = self.recovery_chain_msg_count
        if count <= 0:
            return
        if len(self.messages) >= count:
            del self.messages[-count:]
        if len(self.new_messages) >= count:
            del self.new_messages[-count:]
        self.recovery_chain_msg_count = 0


@dataclass(slots=True)
class _ModelStreamResult:
    final_response: ModelResponse | None = None
    deferred_completed_event: ResponseCompletedEvent | None = None
    cancelled: bool = False
    error_message: str | None = None


@dataclass(slots=True)
class _BatchRunResult:
    outcomes_map: dict[int, ToolCallOutcome] = field(default_factory=dict)
    cancelled: bool = False


def _evaluate_budget(spec: AgentSpec, total_usage: Usage) -> str | None:
    """检查 Token 总量与美元成本预算是否超限；超限返回诊断说明，否则返回 None。"""
    if spec.max_total_tokens is not None and total_usage.total_tokens > spec.max_total_tokens:
        return (
            f"Agent exceeded max_total_tokens budget "
            f"({total_usage.total_tokens}/{spec.max_total_tokens})"
        )
    if (
        spec.max_cost_usd is not None
        and total_usage.cost_usd is not None
        and total_usage.cost_usd >= spec.max_cost_usd
    ):
        return (
            f"Agent exceeded max_cost_usd budget "
            f"(${total_usage.cost_usd:.6f}/${spec.max_cost_usd:.6f})"
        )
    return None


async def _consume_model_stream(
    *,
    state: _TurnLoopState,
    spec: AgentSpec,
    model: ModelProvider | ModelSlots,
    tool_schemas: Sequence[Any],
    effective_settings: ModelSettings,
    cancel_token: CancelToken | None,
    compactor: ContextCompactor | None,
    context_pipeline: ContextPipeline | None,
    hooks: HookManager | None,
    run_id: str,
    deps: Any,
    input_token_estimate: tuple[int, int] | None,
    context_window_override: int | None,
    max_reactive_compactions: int,
    defer_completed_event: bool,
    result: _ModelStreamResult,
) -> AsyncIterator[AgentEvent]:
    """流式消费单轮模型输出：支持抢占式 CancelToken.wait() 竞态、被动压缩重发与收官事件暂缓。"""
    reactive_attempts = 0
    current_estimate = input_token_estimate

    while True:
        req_input = ModelRequestInput(
            messages=tuple(state.messages),
            model=spec.model,
            tools=tuple(tool_schemas),
            settings=effective_settings,
            cancel_token=cancel_token,
            input_token_estimate=current_estimate,
            context_window_override=context_window_override,
        )
        result.final_response = None
        result.deferred_completed_event = None
        result.cancelled = False
        result.error_message = None

        partial_text: list[str] = []
        partial_thinking: list[str] = []

        try:
            async with aclosing(_open_model_stream(model, req_input, spec.model_slot)) as stream:
                stream_iter = aiter(stream)
                cancel_task: asyncio.Task[str] | None = (
                    asyncio.create_task(cancel_token.wait())
                    if (cancel_token is not None and not cancel_token.is_cancelled)
                    else None
                )
                try:
                    while True:
                        if cancel_token is not None and cancel_token.is_cancelled:
                            result.cancelled = True
                            break

                        next_task = asyncio.create_task(anext(stream_iter))
                        if cancel_task is None:
                            try:
                                model_event = await next_task
                            except StopAsyncIteration:
                                break
                        else:
                            done, _ = await asyncio.wait(
                                {next_task, cancel_task},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if cancel_task in done and next_task not in done:
                                next_task.cancel()
                                await asyncio.gather(next_task, return_exceptions=True)
                                result.cancelled = True
                                break
                            try:
                                model_event = next_task.result()
                            except StopAsyncIteration:
                                break

                        if isinstance(model_event, TextDeltaEvent):
                            partial_text.append(model_event.delta)
                        elif isinstance(model_event, ThinkingDeltaEvent):
                            partial_thinking.append(model_event.delta)

                        if isinstance(model_event, ResponseCompletedEvent):
                            result.final_response = model_event.response
                            if model_event.response.state == "interrupted" and (
                                cancel_token is not None and cancel_token.is_cancelled
                            ):
                                result.cancelled = True
                                yield model_event
                                break
                            if defer_completed_event:
                                result.deferred_completed_event = model_event
                            else:
                                yield model_event
                        else:
                            yield model_event
                finally:
                    if cancel_task is not None and not cancel_task.done():
                        cancel_task.cancel()
                        await asyncio.gather(cancel_task, return_exceptions=True)

            # 若抢占取消打断了未自带 interrupted 终态的底层流，但已产出部分文本/思考，构造并广播保留记录
            if result.cancelled and result.final_response is None and (partial_text or partial_thinking):
                parts: list[Any] = []
                if partial_thinking:
                    parts.append(ThinkingPart(content="".join(partial_thinking)))
                if partial_text:
                    parts.append(TextPart(content="".join(partial_text)))
                result.final_response = ModelResponse(
                    parts=tuple(parts),
                    model=spec.model,
                    finish_reason="error",
                    state="interrupted",
                )
                yield ResponseCompletedEvent(response=result.final_response)
            return

        except ContextLengthExceededError as exc:
            if context_pipeline is not None and reactive_attempts < max_reactive_compactions:
                reactive_attempts += 1
                ov = await context_pipeline.on_context_overflow(
                    state.messages,
                    step=state.step,
                    active_request=state.active_request_text,
                    model_name=spec.model,
                    hooks=hooks,
                    run_id=run_id,
                    deps=deps,
                )
                state.messages = list(ov.messages)
                current_estimate = None
                if ov.compaction_event is not None:
                    yield ov.compaction_event
                continue
            if compactor is not None and reactive_attempts < max_reactive_compactions:
                reactive_attempts += 1
                before_msgs = len(state.messages)
                before_ch = estimate_messages_chars(state.messages)
                compacted, reactive_path = await compactor.reactive_compact(
                    state.messages,
                    active_request=state.active_request_text,
                )
                state.messages = list(compacted)
                current_estimate = None
                yield CompactionEvent(
                    step=state.step,
                    tiers_applied=("reactive_compact",),
                    before_messages=before_msgs,
                    after_messages=len(state.messages),
                    before_chars=before_ch,
                    after_chars=estimate_messages_chars(state.messages),
                    transcript_paths=(str(reactive_path),),
                    reactive=True,
                )
                continue
            result.error_message = str(exc)
            return
        except ModelError as exc:
            result.error_message = str(exc)
            return


async def _execute_tool_batch_live(
    *,
    step: int,
    is_parallel: bool,
    effective_calls: Sequence[ToolCallPart],
    batch_ctxs: Sequence[RunContext[DepsT]],
    runnable_indices: Sequence[int],
    pre_blocked: Mapping[int, ToolCallOutcome],
    active_registry: ToolRegistry,
    spec: AgentSpec,
    resource_locks: ResourceLockManager,
    tool_semaphore: asyncio.Semaphore,
    cancel_token: CancelToken | None,
    clock: Callable[[], float],
    result_holder: _BatchRunResult,
) -> AsyncIterator[AgentEvent]:
    """执行单个工具批次：实时 asyncio.Queue 进度流 + 资源锁 + 信号量限流 + 单工具超时 + 抢占取消。"""
    result_holder.outcomes_map = dict(pre_blocked)
    result_holder.cancelled = False
    if not runnable_indices:
        return

    progress_q: asyncio.Queue[tuple[int, Any]] = asyncio.Queue()

    # 为每个可执行工具注入直连队列的进度回调，实现毫秒级实时 ToolExecutionUpdateEvent
    live_ctxs: dict[int, RunContext[DepsT]] = {}
    resource_keys_by_idx: dict[int, tuple[str, ...]] = {}
    for i in runnable_indices:
        tc = effective_calls[i]
        tool_def = active_registry.get(tc.tool_name)
        keys = extract_resource_keys(tc, tool_def)
        resource_keys_by_idx[i] = keys if keys is not None else ()
        base_ctx = batch_ctxs[i]
        live_ctxs[i] = base_ctx.with_tool_call(
            tool_call_id=tc.tool_call_id,
            tool_name=tc.tool_name,
            retry=base_ctx.retry,
            max_retries=base_ctx.max_retries,
            progress_callback=lambda payload, idx=i: progress_q.put_nowait((idx, payload)),
        )

    async def _run_one(i: int) -> tuple[int, ToolCallOutcome]:
        tc = effective_calls[i]
        ctx = live_ctxs[i]
        tool_def = active_registry.get(tc.tool_name)
        outer_timeout = _resolve_loop_tool_timeout(
            tool_def.timeout if tool_def is not None else None,
            spec.default_tool_timeout,
            ctx.remaining_time(),
        )
        # 当工具自身配置了更小超时时，让 execute_tool_call 内部先行精确触发并保留重试语义；
        # 当工具未配置超时或默认兜底更紧时，由外层 wait_for 强制兜底防止挂死。
        apply_outer_guard = outer_timeout is not None and (
            tool_def is None or tool_def.timeout is None or outer_timeout < tool_def.timeout
        )

        async with tool_semaphore:
            async with resource_locks.acquire(resource_keys_by_idx[i]):
                started_at = clock()
                coro = active_registry.execute_tool_call(
                    tc,
                    ctx,
                    allowed_tools=spec.allowed_tools,
                    default_max_retries=spec.max_retries,
                    clock=clock,
                )
                try:
                    outcome = (
                        await asyncio.wait_for(coro, timeout=outer_timeout)
                        if apply_outer_guard and outer_timeout is not None
                        else await coro
                    )
                    return i, outcome
                except TimeoutError:
                    dur = round((clock() - started_at) * 1000.0, 2)
                    return i, ToolCallOutcome(
                        tool_call_id=tc.tool_call_id,
                        tool_name=tc.tool_name,
                        status="error",
                        content=f"Tool '{tc.tool_name}' timed out after {outer_timeout:.2f}s",
                        is_error=True,
                        duration_ms=dur,
                    )
                except asyncio.CancelledError:
                    raise
                except BaseException as exc:
                    return i, ToolCallOutcome(
                        tool_call_id=tc.tool_call_id,
                        tool_name=tc.tool_name,
                        status="error",
                        content=f"Unexpected error in tool '{tc.tool_name}': {type(exc).__name__}: {exc}",
                        is_error=True,
                        duration_ms=None,
                    )

    async def _run_sequential_all() -> list[tuple[int, ToolCallOutcome]]:
        collected: list[tuple[int, ToolCallOutcome]] = []
        for i in runnable_indices:
            collected.append(await _run_one(i))
        return collected

    async def _run_parallel_all() -> list[tuple[int, ToolCallOutcome]]:
        return list(await asyncio.gather(*worker_tasks))

    if is_parallel and len(runnable_indices) > 1:
        worker_tasks = [asyncio.create_task(_run_one(i)) for i in runnable_indices]
        batch_task: asyncio.Task[Any] = asyncio.create_task(_run_parallel_all())
    else:
        worker_tasks = []
        batch_task = asyncio.create_task(_run_sequential_all())

    cancel_task: asyncio.Task[str] | None = (
        asyncio.create_task(cancel_token.wait())
        if (cancel_token is not None and not cancel_token.is_cancelled)
        else None
    )

    try:
        while not batch_task.done():
            if cancel_token is not None and cancel_token.is_cancelled:
                result_holder.cancelled = True
                break

            q_task = asyncio.create_task(progress_q.get())
            wait_set: set[asyncio.Task[Any]] = {batch_task, q_task}
            if cancel_task is not None:
                wait_set.add(cancel_task)

            done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)

            if q_task in done:
                idx, payload = q_task.result()
                tc = effective_calls[idx]
                yield ToolExecutionUpdateEvent(
                    step=step,
                    tool_call_id=tc.tool_call_id,
                    tool_name=tc.tool_name,
                    payload=payload,
                )
            else:
                q_task.cancel()
                await asyncio.gather(q_task, return_exceptions=True)

            if cancel_task is not None and cancel_task in done and not batch_task.done():
                result_holder.cancelled = True
                break

        # 排空队列中残余的实时进度事件
        while not progress_q.empty():
            idx, payload = progress_q.get_nowait()
            tc = effective_calls[idx]
            yield ToolExecutionUpdateEvent(
                step=step,
                tool_call_id=tc.tool_call_id,
                tool_name=tc.tool_name,
                payload=payload,
            )

        if result_holder.cancelled:
            batch_task.cancel()
            for wt in worker_tasks:
                if not wt.done():
                    wt.cancel()
            await asyncio.gather(batch_task, *worker_tasks, return_exceptions=True)
            reason = (cancel_token.reason if cancel_token else None) or "Run cancelled"
            for i in runnable_indices:
                if i not in result_holder.outcomes_map:
                    tc = effective_calls[i]
                    result_holder.outcomes_map[i] = ToolCallOutcome(
                        tool_call_id=tc.tool_call_id,
                        tool_name=tc.tool_name,
                        status="error",
                        content=f"Tool '{tc.tool_name}' cancelled: {reason}",
                        is_error=True,
                        duration_ms=None,
                    )
            return

        pairs: list[tuple[int, ToolCallOutcome]] = await batch_task
        for i, outcome in pairs:
            result_holder.outcomes_map[i] = outcome
    finally:
        if cancel_task is not None and not cancel_task.done():
            cancel_task.cancel()
            await asyncio.gather(cancel_task, return_exceptions=True)
        if not batch_task.done():
            batch_task.cancel()
            for wt in worker_tasks:
                if not wt.done():
                    wt.cancel()
            await asyncio.gather(batch_task, *worker_tasks, return_exceptions=True)


@dataclass(slots=True)
class _LengthRecoveryOutcome:
    handled: bool = False
    should_continue_loop: bool = False
    has_more_tool_calls: bool = False
    final_response: ModelResponse | None = None


async def _handle_length_recovery(
    *,
    state: _TurnLoopState,
    final_response: ModelResponse,
    effective_effort: ReasoningEffort | None,
    deferred_completed_event: ResponseCompletedEvent | None,
    session_store: JsonlSessionStore | None,
    inbox: SteeringInbox | None,
    outcome: _LengthRecoveryOutcome,
) -> AsyncIterator[AgentEvent]:
    """处理推理模型 finish_reason='length' 截断自愈与最终拼合收官（只发 1 次规范化完成事件）。"""
    recovery_state = state.recovery_state
    outcome.final_response = final_response

    if recovery_state is not None and final_response.finish_reason == "length":
        outcome.handled = True
        decision = recovery_state.record_truncation(
            final_response,
            effective_effort=effective_effort,
        )
        yield LengthRecoveryEvent(
            step=state.step,
            recovery_kind=decision.kind,
            attempt=decision.attempt,
            max_recoveries=decision.max_recoveries,
            action=decision.action,
            next_effort_override=decision.next_effort_override,
        )

        if decision.should_retry:
            if deferred_completed_event is not None:
                yield deferred_completed_event
            if decision.persist_assistant:
                persisted_resp = (
                    replace(
                        final_response,
                        parts=tuple(
                            p for p in final_response.parts if not isinstance(p, ToolCallPart)
                        ),
                    )
                    if decision.kind == "tool_call"
                    else final_response
                )
                state.messages.append(persisted_resp)
                state.new_messages.append(persisted_resp)
                state.recovery_chain_msg_count += 1
                # B9 修复：截断中间碎片绝不落盘进 session_store，仅在最终拼合收官时落盘唯一完整回答
                state.last_final_response = persisted_resp

            recovery_req = ModelRequest.user_text(decision.recovery_prompt)
            state.messages.append(recovery_req)
            state.new_messages.append(recovery_req)
            state.recovery_chain_msg_count += 1
            yield TurnEndEvent(step=state.step, response=final_response)
            outcome.should_continue_loop = True
            outcome.has_more_tool_calls = True
            if inbox is not None:
                state.pending_messages = inbox.drain_steering()
                state.pending_source = "steering"
            return

        # 重试配额耗尽：拼合已交付片段，仅发 1 次规范化 ResponseCompletedEvent 并清理中间碎片
        if recovery_state.has_parts:
            merged_resp = _replace_response_text(
                final_response, recovery_state.recovered_text
            )
            state.trim_recovery_fragments()
            state.messages.append(merged_resp)
            state.new_messages.append(merged_resp)
            if session_store is not None:
                session_store.append_message(merged_resp)
            state.last_final_response = merged_resp
            outcome.final_response = merged_resp
            yield ResponseCompletedEvent(response=merged_resp)
        elif deferred_completed_event is not None:
            yield deferred_completed_event
        recovery_state.reset()
        state.recovery_chain_msg_count = 0
        outcome.should_continue_loop = True
        outcome.has_more_tool_calls = False
        yield TurnEndEvent(
            step=state.step, response=state.last_final_response or final_response
        )
        if inbox is not None:
            state.pending_messages = inbox.drain_steering()
            state.pending_source = "steering"
        return

    # 正常收官拼合：仅发 1 次规范化完成事件并清理历史中间碎片
    if recovery_state is not None and recovery_state.has_parts and not final_response.tool_calls:
        merged_text = recovery_state.join_with_final(final_response.text, final_response.text)
        merged_resp = _replace_response_text(final_response, merged_text)
        state.trim_recovery_fragments()
        recovery_state.reset()
        outcome.final_response = merged_resp
        yield ResponseCompletedEvent(response=merged_resp)
        return

    if deferred_completed_event is not None:
        yield deferred_completed_event
    if recovery_state is not None and final_response.tool_calls:
        recovery_state.reset()
        state.recovery_chain_msg_count = 0


async def _reject_truncated_tool_calls(
    *,
    state: _TurnLoopState,
    spec: AgentSpec,
    final_response: ModelResponse,
    tool_calls_to_run: Sequence[ToolCallPart],
    session_store: JsonlSessionStore | None,
    inbox: SteeringInbox | None,
) -> AsyncIterator[AgentEvent]:
    """未启用 length_recovery 时的截断工具防呆：拒跑全部半截工具并计入连续错误。"""
    truncated_returns: list[ToolReturnPart] = []
    for tc in tool_calls_to_run:
        yield ToolExecutionStartEvent(
            step=state.step,
            tool_call_id=tc.tool_call_id,
            tool_name=tc.tool_name,
            args=dict(tc.args),
        )
        msg = (
            f"Tool call '{tc.tool_name}' was not executed because the model response hit the "
            "output token limit (finish_reason='length') and arguments may be truncated. "
            "Please re-issue the tool call with complete arguments."
        )
        yield ToolExecutionEndEvent(
            step=state.step,
            tool_call_id=tc.tool_call_id,
            tool_name=tc.tool_name,
            content=msg,
            is_error=True,
            duration_ms=None,
        )
        truncated_returns.append(
            ToolReturnPart(
                tool_call_id=tc.tool_call_id,
                tool_name=tc.tool_name,
                content=msg,
                is_error=True,
            )
        )
    feedback_msg = ModelRequest(parts=tuple(truncated_returns))
    state.messages.append(feedback_msg)
    state.new_messages.append(feedback_msg)
    if session_store is not None:
        session_store.append_message(feedback_msg)
    yield TurnEndEvent(
        step=state.step,
        response=final_response,
        tool_returns=tuple(truncated_returns),
    )
    state.consecutive_errors += 1
    if spec.max_consecutive_errors > 0 and state.consecutive_errors >= spec.max_consecutive_errors:
        state.stop_reason = "consecutive_errors"
        state.error_message = (
            f"Agent exceeded max_consecutive_errors limit "
            f"({state.consecutive_errors}/{spec.max_consecutive_errors})"
        )
        state.outer_running = False
        return
    if inbox is not None:
        state.pending_messages = inbox.drain_steering()
        state.pending_source = "steering"


async def _evaluate_stuck_and_errors(
    *,
    state: _TurnLoopState,
    spec: AgentSpec,
    tool_calls: Sequence[ToolCallPart],
    turn_outcomes: Sequence[ToolCallOutcome],
    session_store: JsonlSessionStore | None,
) -> AsyncIterator[AgentEvent]:
    """工具回合收口后依次检查连续错误熔断与多模式死循环检测（首击 Nudge / 二次硬停）。"""
    if turn_outcomes and all(o.is_error for o in turn_outcomes):
        state.consecutive_errors += 1
        if spec.max_consecutive_errors > 0 and state.consecutive_errors >= spec.max_consecutive_errors:
            state.stop_reason = "consecutive_errors"
            state.error_message = (
                f"Agent exceeded max_consecutive_errors limit "
                f"({state.consecutive_errors}/{spec.max_consecutive_errors})"
            )
            state.outer_running = False
            return
    else:
        state.consecutive_errors = 0

    stuck_signal = state.stuck_detector.record_tool_step(
        state.step,
        tool_calls,
        turn_outcomes,
    )
    if stuck_signal is not None:
        async with aclosing(
            _apply_stuck_signal(
                state=state,
                signal=stuck_signal,
                session_store=session_store,
            )
        ) as stuck_events:
            async for stuck_ev in stuck_events:
                yield stuck_ev


async def _apply_stuck_signal(
    *,
    state: _TurnLoopState,
    signal: StuckSignal,
    session_store: JsonlSessionStore | None,
) -> AsyncIterator[AgentEvent]:
    """统一处理死循环信号：首击发 nudge 软轻推注入诊断提示，二次硬熔断 stop_reason='stuck_loop'。"""
    yield StuckDetectedEvent(
        step=signal.step,
        pattern=signal.pattern,
        action=signal.action,
        summary=signal.summary,
    )
    if signal.action == "nudge" and signal.nudge_prompt:
        nudge_req = ModelRequest.user_text(signal.nudge_prompt)
        state.messages.append(nudge_req)
        state.new_messages.append(nudge_req)
        if session_store is not None:
            session_store.append_message(nudge_req)
        return

    state.stop_reason = "stuck_loop"
    state.error_message = f"Agent stuck loop detected ({signal.pattern}): {signal.summary}"
    state.outer_running = False


async def agent_loop(
    spec: AgentSpec,
    model: ModelProvider | ModelSlots,
    user_input: str | Sequence[RequestPart] | ModelRequest | None = None,
    *,
    registry: ToolRegistry | None = None,
    history: Sequence[ModelMessage] = (),
    deps: DepsT = None,  # type: ignore[assignment]
    cancel_token: CancelToken | None = None,
    inbox: SteeringInbox | None = None,
    hooks: HookManager | None = None,
    session_store: JsonlSessionStore | None = None,
    resume_checkpoint: AgentCheckpoint | None = None,
    approval_decisions: Mapping[str, ApprovalDecision] | None = None,
    prompt_builder: PromptBuilder | None = None,
    dynamic_context: DynamicPromptContext | None = None,
    compactor: ContextCompactor | None = None,
    max_reactive_compactions: int = 1,
    length_recovery: LengthRecoveryConfig | None = None,
    memory_store: MemoryStore | None = None,
    memory_runner: MemoryBackgroundRunner | None = None,
    memory_model: ModelProvider | ModelSlots | None = None,
    context_pipeline: ContextPipeline | None = None,
    run_budget: RunBudget | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> AsyncIterator[AgentEvent]:
    """工业级原生全异步双层主循环：实时进度流、路径锁并发、抢占取消、死循环/预算熔断与断点恢复。"""
    started_at = clock()
    active_registry = registry if registry is not None else ToolRegistry()
    active_approvals: dict[str, ApprovalDecision] = dict(approval_decisions or {})

    if resume_checkpoint is not None:
        if not resume_checkpoint.is_awaiting_approval or resume_checkpoint.assistant_message is None:
            raise ValueError("resume_checkpoint must be an awaiting_tools checkpoint with assistant_message")

    messages, new_messages = _build_initial_messages(
        spec, user_input, history, resuming=resume_checkpoint is not None
    )
    deadline = (
        started_at + spec.max_wall_time_seconds
        if spec.max_wall_time_seconds is not None
        else None
    )

    has_external_budget = (run_budget is not None) or (
        context_pipeline is not None and context_pipeline.run_budget is not None
    )
    active_budget = (
        run_budget
        if run_budget is not None
        else (
            context_pipeline.run_budget
            if (context_pipeline is not None and context_pipeline.run_budget is not None)
            else RunBudget()
        )
    )
    fg_start = active_budget.foreground
    # 跨进程恢复检查点时若当前账本尚未记入暂停前用量，将其纳入本次前台预算基线（防止重启绕过限额）
    if (
        resume_checkpoint is not None
        and resume_checkpoint.usage.total_tokens > 0
        and active_budget.foreground.total_tokens == 0
    ):
        active_budget.record_foreground(resume_checkpoint.usage)

    root_ctx: RunContext[DepsT] = RunContext(
        deps=deps,
        run_id=resume_checkpoint.run_id if resume_checkpoint is not None else RunContext(deps=None).run_id,
        max_retries=spec.max_retries,
        deadline=deadline,
        cancel_token=cancel_token,
        clock=clock,
        run_budget=active_budget,
    )

    state = _TurnLoopState(
        messages=messages,
        new_messages=new_messages,
        retries_by_tool=dict(resume_checkpoint.retries_by_tool) if resume_checkpoint is not None else {},
        total_usage=resume_checkpoint.usage if resume_checkpoint is not None else Usage(),
        step=resume_checkpoint.step if resume_checkpoint is not None else 0,
        consecutive_errors=resume_checkpoint.consecutive_errors if resume_checkpoint is not None else 0,
        active_request_text="",
        stuck_detector=StuckDetector(spec.stuck_config),
        resource_locks=ResourceLockManager(),
        tool_semaphore=asyncio.Semaphore(spec.max_tool_concurrency),
        recovery_state=(
            LengthRecoveryState(length_recovery)
            if (length_recovery is not None and length_recovery.enabled)
            else None
        ),
        pending_resume=resume_checkpoint,
        pending_messages=inbox.drain_steering() if inbox is not None else (),
        last_final_response=resume_checkpoint.assistant_message if resume_checkpoint is not None else None,
    )

    if resume_checkpoint is not None and resume_checkpoint.assistant_message is not None:
        if not state.messages or state.messages[-1] != resume_checkpoint.assistant_message:
            state.messages.append(resume_checkpoint.assistant_message)
        if session_store is not None and active_approvals:
            for tc_id, dec in active_approvals.items():
                session_store.append_approval_decision(tc_id, dec)

    yield AgentStartEvent(run_id=root_ctx.run_id, agent_name=spec.name)

    # 切面 1：UserPromptSubmit
    if hooks is not None and user_input is not None and state.new_messages:
        initial_req = state.new_messages[-1]
        assert isinstance(initial_req, ModelRequest)
        prompt_decision = await hooks.run_user_prompt(
            UserPromptHookContext(
                run_id=root_ctx.run_id,
                request=initial_req,
                messages=tuple(state.messages[:-1]),
                deps=deps,
            )
        )
        if prompt_decision.action == "deny":
            state.messages.pop()
            state.new_messages.pop()
            state.stop_reason = "hook_blocked"
            state.error_message = prompt_decision.reason or "Blocked by UserPromptSubmit hook"
            state.outer_running = False
        elif prompt_decision.updated_request is not None:
            state.messages[-1] = prompt_decision.updated_request
            state.new_messages[-1] = prompt_decision.updated_request

    pending_runtime_delta: str | None = None
    clean_turn_request: ModelRequest | None = None

    if state.outer_running and resume_checkpoint is None:
        if context_pipeline is not None:
            turn_prep = await context_pipeline.before_turn(
                state.messages,
                model_name=spec.model,
                dynamic_context=dynamic_context,
                resuming=False,
            )
            state.messages = turn_prep.model_messages
            clean_turn_request = turn_prep.clean_user_request
            pending_runtime_delta = turn_prep.runtime_delta
            if state.new_messages and clean_turn_request is not None:
                state.new_messages[-1] = clean_turn_request
        else:
            active_memory_store = memory_store or (
                memory_runner.store if memory_runner is not None else None
            )
            if prompt_builder is not None or dynamic_context is not None or active_memory_store is not None:
                state.messages = await _prepare_turn_context(
                    state.messages,
                    state.new_messages,
                    prompt_builder=prompt_builder,
                    dynamic_context=dynamic_context,
                    memory_store=active_memory_store,
                    memory_model=memory_model,
                )

    if state.outer_running and session_store is not None and state.new_messages:
        if context_pipeline is not None and clean_turn_request is not None:
            if len(state.new_messages) > 1:
                session_store.append_messages(state.new_messages[:-1])
            # B10 修复：将纯净用户请求与冻结 runtime_delta 分离写入树状 JSONL 信封，绝不污染消息正文
            session_store.append_message(clean_turn_request, runtime_delta=pending_runtime_delta)
        else:
            session_store.append_messages(state.new_messages)

    state.active_request_text = _extract_active_request_text(state.messages)

    # 外层循环：内层自然收工时检查 FollowUp 队列与 Stop Hook
    while state.outer_running:
        has_more_tool_calls = True

        # 内层循环：驱动多轮 tool_use、断点恢复与运行间隙插入的 Steering 消息
        while has_more_tool_calls or state.pending_messages or state.pending_resume is not None:
            if state.pending_resume is not None:
                cp = state.pending_resume
                state.pending_resume = None
                assert cp.assistant_message is not None
                final_response = cp.assistant_message
                state.last_final_response = final_response
                step_ctx = root_ctx.with_step(
                    step=state.step,
                    messages=state.messages,
                    retries_by_tool=state.retries_by_tool,
                )
                tool_calls_to_run: tuple[ToolCallPart, ...] = cp.pending_tool_calls
                completed_parts: list[ToolReturnPart | RetryPart] = list(cp.completed_tool_results)
                has_more_tool_calls = False
            else:
                if cancel_token is not None and cancel_token.is_cancelled:
                    state.stop_reason = "cancelled"
                    state.error_message = cancel_token.reason or "Run cancelled"
                    state.outer_running = False
                    break

                if spec.max_steps > 0 and state.step >= spec.max_steps:
                    state.stop_reason = "max_steps"
                    state.error_message = f"Agent exceeded max_steps limit ({state.step}/{spec.max_steps})"
                    state.outer_running = False
                    break

                if deadline is not None and clock() >= deadline:
                    elapsed = clock() - started_at
                    state.stop_reason = "wall_time"
                    state.error_message = (
                        f"Agent exceeded wall time limit ({elapsed:.2f}s/{spec.max_wall_time_seconds:.2f}s)"
                    )
                    state.outer_running = False
                    break

                state.step += 1

                # 消费待处理的 Steering / FollowUp 消息，并重置死循环与截断续写窗口
                if state.pending_messages:
                    if state.recovery_state is not None:
                        state.recovery_state.reset()
                        state.recovery_chain_msg_count = 0
                    state.stuck_detector.reset_on_user_input()
                    injected_reqs = tuple(ModelRequest(parts=m.parts) for m in state.pending_messages)
                    state.messages.extend(injected_reqs)
                    state.new_messages.extend(injected_reqs)
                    latest_text = _extract_active_request_text(injected_reqs)
                    if latest_text:
                        state.active_request_text = latest_text
                    if session_store is not None:
                        session_store.append_messages(injected_reqs)
                    yield SteeringAppliedEvent(
                        step=state.step,
                        source=state.pending_source,
                        messages=injected_reqs,
                    )
                    state.pending_messages = ()

                # 挂接点 2：每轮调模型前准备工具 Schema、执行上下文预算与多阶压缩管线
                step_ctx = root_ctx.with_step(
                    step=state.step,
                    messages=state.messages,
                    retries_by_tool=state.retries_by_tool,
                )
                tool_schemas = await active_registry.prepare_schemas(
                    step_ctx,
                    allowed_tools=spec.allowed_tools,
                    sort_by_name=(context_pipeline is not None),
                )
                effective_settings = spec.model_settings
                input_token_estimate: tuple[int, int] | None = None
                context_window_override: int | None = None

                if context_pipeline is not None:
                    prep_call = await context_pipeline.before_model_call(
                        state.messages,
                        step=state.step,
                        tools=tool_schemas,
                        settings=effective_settings,
                        active_request=state.active_request_text,
                        model_name=spec.model,
                        hooks=hooks,
                        run_id=root_ctx.run_id,
                        deps=deps,
                    )
                    state.messages = prep_call.messages
                    effective_settings = prep_call.settings
                    input_token_estimate = prep_call.input_token_estimate
                    context_window_override = prep_call.context_window_override
                    if prep_call.compaction_event is not None:
                        yield prep_call.compaction_event
                    step_ctx = root_ctx.with_step(
                        step=state.step,
                        messages=state.messages,
                        retries_by_tool=state.retries_by_tool,
                    )
                elif compactor is not None:
                    compaction_outcome = await compactor.prepare(
                        state.messages,
                        active_request=state.active_request_text,
                    )
                    if compaction_outcome.changed:
                        state.messages = list(compaction_outcome.messages)
                        yield CompactionEvent(
                            step=state.step,
                            tiers_applied=compaction_outcome.tiers_applied,
                            before_messages=compaction_outcome.before_messages,
                            after_messages=compaction_outcome.after_messages,
                            before_chars=compaction_outcome.before_chars,
                            after_chars=compaction_outcome.after_chars,
                            transcript_paths=tuple(
                                str(p) for p in compaction_outcome.transcript_paths
                            ),
                            reactive=False,
                        )
                        step_ctx = root_ctx.with_step(
                            step=state.step,
                            messages=state.messages,
                            retries_by_tool=state.retries_by_tool,
                        )

                yield TurnStartEvent(step=state.step)

                if state.recovery_state is not None:
                    effort_override = state.recovery_state.take_effort_override()
                    if effort_override is not None:
                        effective_settings = _with_reasoning_effort(
                            effective_settings, effort_override
                        )

                # 阶段 1：抢占式流消费模型响应
                defer_completed = (
                    state.recovery_state is not None and state.recovery_state.has_parts
                )
                stream_result = _ModelStreamResult()
                async with aclosing(
                    _consume_model_stream(
                        state=state,
                        spec=spec,
                        model=model,
                        tool_schemas=tool_schemas,
                        effective_settings=effective_settings,
                        cancel_token=cancel_token,
                        compactor=compactor,
                        context_pipeline=context_pipeline,
                        hooks=hooks,
                        run_id=root_ctx.run_id,
                        deps=deps,
                        input_token_estimate=input_token_estimate,
                        context_window_override=context_window_override,
                        max_reactive_compactions=max_reactive_compactions,
                        defer_completed_event=defer_completed,
                        result=stream_result,
                    )
                ) as model_events:
                    async for ev in model_events:
                        yield ev

                if stream_result.error_message is not None:
                    state.stop_reason = "model_error"
                    state.error_message = stream_result.error_message
                    state.outer_running = False
                    break

                if stream_result.cancelled:
                    if stream_result.final_response is not None:
                        state.total_usage = _add_usage(state.total_usage, stream_result.final_response.usage)
                        active_budget.record_foreground(stream_result.final_response.usage)
                        if stream_result.final_response.parts:
                            state.last_final_response = stream_result.final_response
                    state.stop_reason = "cancelled"
                    state.error_message = (cancel_token.reason if cancel_token else None) or "Run cancelled"
                    state.outer_running = False
                    break

                final_response = stream_result.final_response
                if final_response is None:
                    state.stop_reason = "model_error"
                    state.error_message = "Model stream ended without emitting ResponseCompletedEvent"
                    state.outer_running = False
                    break

                sent_messages_snapshot = tuple(state.messages)
                state.total_usage = _add_usage(state.total_usage, final_response.usage)
                if context_pipeline is not None:
                    context_pipeline.on_step_completed(
                        sent_messages_snapshot,
                        final_response,
                        model_name=final_response.model or spec.model,
                        provider_name=final_response.provider or "",
                        tools_digest=compute_tools_digest(tool_schemas),
                        record_budget=(context_pipeline.run_budget is active_budget),
                    )
                    if context_pipeline.run_budget is not active_budget:
                        active_budget.record_foreground(final_response.usage)
                else:
                    active_budget.record_foreground(final_response.usage)

                if final_response.state != "complete":
                    if stream_result.deferred_completed_event is not None:
                        yield stream_result.deferred_completed_event
                    state.messages.append(final_response)
                    state.new_messages.append(final_response)
                    if session_store is not None:
                        session_store.append_message(final_response)
                    state.last_final_response = final_response
                    state.stop_reason = "model_error"
                    state.error_message = f"Model response ended in non-complete state: {final_response.state}"
                    yield TurnEndEvent(step=state.step, response=final_response)
                    state.outer_running = False
                    break

                # Bug 修复 ④：finish_reason='content_filter' 不再静默伪装为 completed
                if final_response.finish_reason == "content_filter" and not final_response.tool_calls:
                    if stream_result.deferred_completed_event is not None:
                        yield stream_result.deferred_completed_event
                    if final_response.parts:
                        state.messages.append(final_response)
                        state.new_messages.append(final_response)
                        if session_store is not None:
                            session_store.append_message(final_response)
                        state.last_final_response = final_response
                    state.stop_reason = "model_error"
                    state.error_message = "Model response blocked by content_filter"
                    yield TurnEndEvent(step=state.step, response=final_response)
                    state.outer_running = False
                    break

                # 费用/Token 预算熔断检查（基于 RunBudget 前台增量，涵盖主循环 + 同步压缩 + 子代理，隔离后台记忆）
                fg_used = active_budget.foreground_since(fg_start)
                budget_error = _evaluate_budget(spec, fg_used)
                if budget_error is not None:
                    if stream_result.deferred_completed_event is not None:
                        yield stream_result.deferred_completed_event
                    state.messages.append(final_response)
                    state.new_messages.append(final_response)
                    if session_store is not None:
                        session_store.append_message(final_response)
                    state.last_final_response = final_response
                    state.stop_reason = "budget_exceeded"
                    state.error_message = budget_error
                    yield TurnEndEvent(step=state.step, response=final_response)
                    state.outer_running = False
                    break

                # 阶段 2：推理模型超长截断自愈与无重复收官拼合
                lr_outcome = _LengthRecoveryOutcome()
                async with aclosing(
                    _handle_length_recovery(
                        state=state,
                        final_response=final_response,
                        effective_effort=effective_settings.reasoning_effort,
                        deferred_completed_event=stream_result.deferred_completed_event,
                        session_store=session_store,
                        inbox=inbox,
                        outcome=lr_outcome,
                    )
                ) as lr_events:
                    async for ev in lr_events:
                        yield ev

                if lr_outcome.handled:
                    has_more_tool_calls = lr_outcome.has_more_tool_calls
                    continue

                assert lr_outcome.final_response is not None
                final_response = lr_outcome.final_response

                state.messages.append(final_response)
                state.new_messages.append(final_response)
                if session_store is not None:
                    session_store.append_message(final_response)
                state.last_final_response = final_response

                tool_calls_to_run = final_response.tool_calls
                completed_parts = []
                has_more_tool_calls = False

                if not tool_calls_to_run:
                    state.consecutive_errors = 0
                    yield TurnEndEvent(step=state.step, response=final_response)
                    if inbox is not None:
                        state.pending_messages = inbox.drain_steering()
                        state.pending_source = "steering"
                    continue

                # 长度截断防呆（未启用 length_recovery 时）：全批拒跑并计入连续错误
                if final_response.finish_reason == "length":
                    async with aclosing(
                        _reject_truncated_tool_calls(
                            state=state,
                            spec=spec,
                            final_response=final_response,
                            tool_calls_to_run=tool_calls_to_run,
                            session_store=session_store,
                            inbox=inbox,
                        )
                    ) as reject_events:
                        async for ev in reject_events:
                            yield ev
                    if not state.outer_running:
                        break
                    has_more_tool_calls = True
                    continue

            # 阶段 3：路径粒度分批并发调度 + 实时进度流 + 批间 Steering 抢占 + 审批暂停
            batches = partition_tool_batches(
                tool_calls_to_run, active_registry, spec.tool_execution_mode
            )
            turn_outcomes: list[ToolCallOutcome] = []
            paused_this_turn = False
            cancelled_in_tools = False
            steered_skip_occurred = False

            for batch_idx, (is_parallel, batch_calls) in enumerate(batches):
                batch_ctxs: list[RunContext[DepsT]] = []
                batch_max_retries: list[int] = []
                effective_calls: list[ToolCallPart] = []
                pre_blocked: dict[int, ToolCallOutcome] = {}
                batch_approvals: list[ApprovalRequest] = []

                for idx, tc in enumerate(batch_calls):
                    effective_tc = tc
                    if hooks is not None:
                        pre_decision = await hooks.run_pre_tool(
                            PreToolHookContext(
                                run_id=root_ctx.run_id,
                                step=state.step,
                                tool_call=tc,
                                args=dict(tc.args),
                                deps=deps,
                                approval_decisions=active_approvals,
                            )
                        )
                        if pre_decision.action == "deny":
                            pre_blocked[idx] = ToolCallOutcome(
                                tool_call_id=tc.tool_call_id,
                                tool_name=tc.tool_name,
                                status="error",
                                content=pre_decision.reason or f"Tool '{tc.tool_name}' blocked by hook",
                                is_error=True,
                                duration_ms=0.0,
                            )
                        elif pre_decision.action == "require_approval":
                            batch_approvals.append(_extract_approval_request(tc, pre_decision))
                        elif pre_decision.updated_args is not None:
                            effective_tc = ToolCallPart(
                                tool_call_id=tc.tool_call_id,
                                tool_name=tc.tool_name,
                                args=dict(pre_decision.updated_args),
                                raw_args=tc.raw_args,
                                args_error=tc.args_error,
                            )
                    effective_calls.append(effective_tc)

                if batch_approvals:
                    remaining_calls: list[ToolCallPart] = list(batch_calls)
                    for _, later_calls in batches[batch_idx + 1 :]:
                        remaining_calls.extend(later_calls)

                    state.paused_checkpoint = AgentCheckpoint(
                        run_id=root_ctx.run_id,
                        phase="awaiting_tools",
                        step=state.step,
                        assistant_message=final_response,
                        completed_tool_results=tuple(completed_parts),
                        pending_tool_calls=tuple(remaining_calls),
                        approval_requests=tuple(batch_approvals),
                        retries_by_tool=dict(state.retries_by_tool),
                        consecutive_errors=state.consecutive_errors,
                        usage=state.total_usage,
                    )
                    if session_store is not None:
                        session_store.append_checkpoint(state.paused_checkpoint)
                    yield RunPausedEvent(
                        step=state.step,
                        checkpoint=state.paused_checkpoint,
                        approval_requests=state.paused_checkpoint.approval_requests,
                    )
                    state.stop_reason = "paused_for_approval"
                    state.error_message = batch_approvals[0].reason
                    state.outer_running = False
                    paused_this_turn = True
                    break

                for effective_tc in effective_calls:
                    yield ToolExecutionStartEvent(
                        step=state.step,
                        tool_call_id=effective_tc.tool_call_id,
                        tool_name=effective_tc.tool_name,
                        args=dict(effective_tc.args),
                    )
                    tool_def = active_registry.get(effective_tc.tool_name)
                    eff_max = (
                        tool_def.max_retries
                        if (tool_def is not None and tool_def.max_retries is not None)
                        else spec.max_retries
                    )
                    cur_retry = state.retries_by_tool.get(effective_tc.tool_name, 0)
                    approval_dec = active_approvals.get(effective_tc.tool_call_id)
                    was_human_approved = bool(approval_dec is not None and approval_dec.approved)
                    batch_max_retries.append(eff_max)
                    batch_ctxs.append(
                        step_ctx.with_tool_call(
                            tool_call_id=effective_tc.tool_call_id,
                            tool_name=effective_tc.tool_name,
                            retry=cur_retry,
                            max_retries=eff_max,
                            human_approved=was_human_approved,
                        )
                    )

                runnable_indices = [i for i in range(len(effective_calls)) if i not in pre_blocked]
                batch_run = _BatchRunResult()
                async with aclosing(
                    _execute_tool_batch_live(
                        step=state.step,
                        is_parallel=is_parallel,
                        effective_calls=effective_calls,
                        batch_ctxs=batch_ctxs,
                        runnable_indices=runnable_indices,
                        pre_blocked=pre_blocked,
                        active_registry=active_registry,
                        spec=spec,
                        resource_locks=state.resource_locks,
                        tool_semaphore=state.tool_semaphore,
                        cancel_token=cancel_token,
                        clock=clock,
                        result_holder=batch_run,
                    )
                ) as progress_events:
                    async for progress_event in progress_events:
                        yield progress_event

                batch_outcomes = [batch_run.outcomes_map[i] for i in range(len(effective_calls))]
                if batch_run.cancelled:
                    cancelled_in_tools = True

                # Bug 修复 ②：按批次逐项递增聚合 retries_by_tool，杜绝同批并行同名工具覆写计数
                batch_retried_tools: set[str] = set()
                batch_ok_tools: set[str] = set()

                for tc, outcome, eff_max in zip(
                    effective_calls,
                    batch_outcomes,
                    batch_max_retries,
                    strict=True,
                ):
                    if hooks is not None:
                        post_decision = await hooks.run_post_tool(
                            PostToolHookContext(
                                run_id=root_ctx.run_id,
                                step=state.step,
                                tool_call=tc,
                                args=dict(tc.args),
                                content=outcome.content,
                                is_error=outcome.is_error,
                                duration_ms=outcome.duration_ms,
                                deps=deps,
                            )
                        )
                        if (
                            post_decision.updated_content is not None
                            or post_decision.updated_is_error is not None
                        ):
                            new_content = (
                                post_decision.updated_content
                                if post_decision.updated_content is not None
                                else outcome.content
                            )
                            new_is_error = (
                                post_decision.updated_is_error
                                if post_decision.updated_is_error is not None
                                else outcome.is_error
                            )
                            new_status = (
                                outcome.status
                                if outcome.status == "retry"
                                else ("error" if new_is_error else "ok")
                            )
                            outcome = ToolCallOutcome(
                                tool_call_id=outcome.tool_call_id,
                                tool_name=outcome.tool_name,
                                status=new_status,
                                content=new_content,
                                is_error=new_is_error,
                                duration_ms=outcome.duration_ms,
                            )

                    if outcome.status == "retry":
                        next_retry = state.retries_by_tool.get(tc.tool_name, 0) + 1
                        state.retries_by_tool[tc.tool_name] = next_retry
                        batch_retried_tools.add(tc.tool_name)
                        yield RetryScheduledEvent(
                            step=state.step,
                            tool_call_id=tc.tool_call_id,
                            tool_name=tc.tool_name,
                            retry=next_retry,
                            max_retries=eff_max,
                            reason=outcome.content,
                        )
                    elif outcome.status == "ok":
                        batch_ok_tools.add(tc.tool_name)

                    yield ToolExecutionEndEvent(
                        step=state.step,
                        tool_call_id=tc.tool_call_id,
                        tool_name=tc.tool_name,
                        content=outcome.content,
                        is_error=outcome.is_error,
                        duration_ms=outcome.duration_ms,
                    )

                    completed_parts.append(outcome.to_message_part())
                    turn_outcomes.append(outcome)

                for ok_tool in batch_ok_tools - batch_retried_tools:
                    state.retries_by_tool[ok_tool] = 0
                for tc in effective_calls:
                    active_approvals.pop(tc.tool_call_id, None)

                if cancelled_in_tools:
                    # 为剩余未执行批次补齐取消回执，防止历史留孤儿 tool_call_id
                    reason = (cancel_token.reason if cancel_token else None) or "Run cancelled"
                    for _, later_calls in batches[batch_idx + 1 :]:
                        for later_tc in later_calls:
                            msg = f"Tool '{later_tc.tool_name}' cancelled: {reason}"
                            yield ToolExecutionEndEvent(
                                step=state.step,
                                tool_call_id=later_tc.tool_call_id,
                                tool_name=later_tc.tool_name,
                                content=msg,
                                is_error=True,
                                duration_ms=0.0,
                            )
                            completed_parts.append(
                                ToolReturnPart(
                                    tool_call_id=later_tc.tool_call_id,
                                    tool_name=later_tc.tool_name,
                                    content=msg,
                                    is_error=True,
                                )
                            )
                    break

                # 批间 Steering 抢占：用户中途插话到达时立即跳过剩余未跑批次并生成明确跳过回执
                if batch_idx + 1 < len(batches) and inbox is not None and inbox.has_steering:
                    steered_skip_occurred = True
                    skip_msg = "Skipped due to user steering interruption"
                    for _, later_calls in batches[batch_idx + 1 :]:
                        for later_tc in later_calls:
                            yield ToolExecutionEndEvent(
                                step=state.step,
                                tool_call_id=later_tc.tool_call_id,
                                tool_name=later_tc.tool_name,
                                content=skip_msg,
                                is_error=True,
                                duration_ms=0.0,
                            )
                            completed_parts.append(
                                ToolReturnPart(
                                    tool_call_id=later_tc.tool_call_id,
                                    tool_name=later_tc.tool_name,
                                    content=skip_msg,
                                    is_error=True,
                                )
                            )
                    break

            if paused_this_turn:
                break

            # 按原始 tool_calls 顺序合并全部回执，严守配对不变量
            ordered_parts, turn_returns, turn_retries = _merge_ordered_feedback(
                final_response.tool_calls, completed_parts
            )
            feedback_msg = ModelRequest(parts=tuple(ordered_parts))
            # B7 Steering 修复：入口 Tier 1 在追加 JSONL 之前执行，防止插队消息掩盖大输出
            if context_pipeline is not None:
                fb_res = context_pipeline.on_tool_feedback(
                    feedback_msg,
                    step=state.step,
                    model_name=spec.model,
                )
                feedback_msg = fb_res.feedback_msg
                if fb_res.compaction_event is not None:
                    yield fb_res.compaction_event
            state.messages.append(feedback_msg)
            state.new_messages.append(feedback_msg)
            if session_store is not None:
                session_store.append_message(feedback_msg)
                session_store.append_checkpoint(
                    AgentCheckpoint(
                        run_id=root_ctx.run_id,
                        phase="tools_completed",
                        step=state.step,
                        assistant_message=final_response,
                        retries_by_tool=dict(state.retries_by_tool),
                        consecutive_errors=state.consecutive_errors,
                        usage=state.total_usage,
                    )
                )
            yield TurnEndEvent(
                step=state.step,
                response=final_response,
                tool_returns=tuple(turn_returns),
                retries=tuple(turn_retries),
            )

            if cancelled_in_tools or (cancel_token is not None and cancel_token.is_cancelled):
                state.stop_reason = "cancelled"
                state.error_message = (cancel_token.reason if cancel_token else None) or "Run cancelled"
                state.outer_running = False
                break

            if not steered_skip_occurred:
                async with aclosing(
                    _evaluate_stuck_and_errors(
                        state=state,
                        spec=spec,
                        tool_calls=final_response.tool_calls,
                        turn_outcomes=turn_outcomes,
                        session_store=session_store,
                    )
                ) as guard_events:
                    async for guard_ev in guard_events:
                        yield guard_ev
                if not state.outer_running:
                    break

            has_more_tool_calls = True
            if inbox is not None:
                state.pending_messages = inbox.drain_steering()
                state.pending_source = "steering"

        if not state.outer_running:
            break

        # 外层检查：排队的 FollowUp 追问
        if inbox is not None:
            followups = inbox.drain_followup()
            if followups:
                state.pending_messages = followups
                state.pending_source = "followup"
                continue

        # 切面 4：Stop（带独立 max_stop_hook_retries 熔断上限与无进展独白死循环检测）
        if hooks is not None:
            stop_decision = await hooks.run_stop(
                StopHookContext(
                    run_id=root_ctx.run_id,
                    step=state.step,
                    stop_reason="completed",
                    messages=tuple(state.messages),
                    new_messages=tuple(state.new_messages),
                    final_response=state.last_final_response,
                    deps=deps,
                )
            )
            if not stop_decision.allow_stop and stop_decision.continue_prompt:
                if state.stop_hook_retries < spec.max_stop_hook_retries:
                    state.stop_hook_retries += 1
                    if state.last_final_response is not None:
                        mono_signal = state.stuck_detector.record_monologue_step(
                            state.step,
                            state.last_final_response.text,
                        )
                        if mono_signal is not None:
                            async with aclosing(
                                _apply_stuck_signal(
                                    state=state,
                                    signal=mono_signal,
                                    session_store=session_store,
                                )
                            ) as stuck_events:
                                async for stuck_ev in stuck_events:
                                    yield stuck_ev
                            if not state.outer_running:
                                break
                            # 首击 Nudge 后继续下一轮，无需再覆盖为纯 continue_prompt
                            continue

                    # 注意：Stop 钩子续跑不应被视作人类新输入重置 monologue 窗口，直接压入历史继续
                    continue_req = ModelRequest.user_text(stop_decision.continue_prompt)
                    state.messages.append(continue_req)
                    state.new_messages.append(continue_req)
                    if session_store is not None:
                        session_store.append_message(continue_req)
                    yield SteeringAppliedEvent(
                        step=state.step + 1,
                        source="followup",
                        messages=(continue_req,),
                    )
                    continue

        state.stop_reason = "completed"
        if session_store is not None:
            session_store.append_checkpoint(
                AgentCheckpoint(
                    run_id=root_ctx.run_id,
                    phase="final_response",
                    step=state.step,
                    assistant_message=state.last_final_response,
                    retries_by_tool=dict(state.retries_by_tool),
                    consecutive_errors=state.consecutive_errors,
                    usage=state.total_usage,
                )
            )
        if context_pipeline is not None:
            context_pipeline.after_turn(
                state.stop_reason,
                messages=state.messages,
                run_budget=active_budget,
            )
        elif memory_runner is not None:
            memory_runner.schedule_extract_and_consolidate(
                state.messages,
                model=memory_model or model,
            )
        break

    duration_ms = round((clock() - started_at) * 1000.0, 2)
    bg_delta = active_budget.drain_background_delta()
    emitted_bg = bg_delta if (has_external_budget or bg_delta.total_tokens > 0) else None
    yield AgentEndEvent(
        run_id=root_ctx.run_id,
        stop_reason=state.stop_reason,
        new_messages=tuple(state.new_messages),
        usage=state.total_usage,
        steps=state.step,
        duration_ms=duration_ms,
        error_message=state.error_message,
        checkpoint=state.paused_checkpoint,
        background_usage=emitted_bg,
    )


async def run_agent(
    spec: AgentSpec,
    model: ModelProvider | ModelSlots,
    user_input: str | Sequence[RequestPart] | ModelRequest | None = None,
    *,
    registry: ToolRegistry | None = None,
    history: Sequence[ModelMessage] = (),
    deps: DepsT = None,  # type: ignore[assignment]
    cancel_token: CancelToken | None = None,
    inbox: SteeringInbox | None = None,
    hooks: HookManager | None = None,
    session_store: JsonlSessionStore | None = None,
    resume_checkpoint: AgentCheckpoint | None = None,
    approval_decisions: Mapping[str, ApprovalDecision] | None = None,
    prompt_builder: PromptBuilder | None = None,
    dynamic_context: DynamicPromptContext | None = None,
    compactor: ContextCompactor | None = None,
    max_reactive_compactions: int = 1,
    length_recovery: LengthRecoveryConfig | None = None,
    memory_store: MemoryStore | None = None,
    memory_runner: MemoryBackgroundRunner | None = None,
    memory_model: ModelProvider | ModelSlots | None = None,
    context_pipeline: ContextPipeline | None = None,
    run_budget: RunBudget | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> AgentRunResult:
    """消费完整 agent_loop 事件流并返回聚合后的 AgentRunResult。"""
    final_response: ModelResponse | None = None
    end_event: AgentEndEvent | None = None

    async with aclosing(
        agent_loop(
            spec,
            model,
            user_input,
            registry=registry,
            history=history,
            deps=deps,
            cancel_token=cancel_token,
            inbox=inbox,
            hooks=hooks,
            session_store=session_store,
            resume_checkpoint=resume_checkpoint,
            approval_decisions=approval_decisions,
            prompt_builder=prompt_builder,
            dynamic_context=dynamic_context,
            compactor=compactor,
            max_reactive_compactions=max_reactive_compactions,
            length_recovery=length_recovery,
            memory_store=memory_store,
            memory_runner=memory_runner,
            memory_model=memory_model,
            context_pipeline=context_pipeline,
            run_budget=run_budget,
            clock=clock,
        )
    ) as stream:
        async for event in stream:
            if isinstance(event, ResponseCompletedEvent):
                final_response = event.response
            elif isinstance(event, AgentEndEvent):
                end_event = event

    assert end_event is not None, "agent_loop must always emit AgentEndEvent"
    return AgentRunResult(
        stop_reason=end_event.stop_reason,  # type: ignore[arg-type]
        new_messages=end_event.new_messages,
        final_response=final_response,
        usage=end_event.usage,
        steps=end_event.steps,
        duration_ms=end_event.duration_ms,
        error_message=end_event.error_message,
        checkpoint=end_event.checkpoint,
        background_usage=end_event.background_usage,
    )
