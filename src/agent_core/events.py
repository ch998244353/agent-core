"""M01/M02: 流式模型事件与 Agent 全生命周期运行事件协议。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
)


@dataclass(frozen=True, slots=True)
class StreamStartEvent:
    """流式输出正式启动事件（仅在建连并准备吐出首个内容或收口时发出一次）。"""

    model: str
    kind: Literal["stream_start"] = "stream_start"


@dataclass(frozen=True, slots=True)
class ThinkingDeltaEvent:
    """模型实时吐出的一片推理思考链增量。"""

    delta: str
    kind: Literal["thinking_delta"] = "thinking_delta"


@dataclass(frozen=True, slots=True)
class ThinkingEndEvent:
    """推理思考阶段结束事件（供前端即时收起思考折叠面板）。"""

    content: str
    kind: Literal["thinking_end"] = "thinking_end"


@dataclass(frozen=True, slots=True)
class TextDeltaEvent:
    """模型实时吐出的一片正文文本增量。"""

    delta: str
    kind: Literal["text_delta"] = "text_delta"


@dataclass(frozen=True, slots=True)
class TextEndEvent:
    """正文阶段结束事件。"""

    content: str
    kind: Literal["text_end"] = "text_end"


@dataclass(frozen=True, slots=True)
class ToolCallDeltaEvent:
    """模型实时吐出的某个工具调用增量碎片（按 index 区分并发工具槽位）。"""

    index: int
    tool_call_id: str | None = None
    tool_name_delta: str = ""
    args_delta: str = ""
    kind: Literal["tool_call_delta"] = "tool_call_delta"


@dataclass(frozen=True, slots=True)
class ToolCallReadyEvent:
    """某个工具调用参数已全部拼装并安全解析完毕的边界事件。"""

    index: int
    tool_call: ToolCallPart
    kind: Literal["tool_call_ready"] = "tool_call_ready"


@dataclass(frozen=True, slots=True)
class ModelRetryEvent:
    """模型调用遇到可重试错误准备退避重试前发出的可观测事件。"""

    model: str
    provider: str
    attempt: int
    max_retries: int
    delay_seconds: float
    reason: str
    status_code: int | None = None
    kind: Literal["model_retry"] = "model_retry"


@dataclass(frozen=True, slots=True)
class ModelFallbackEvent:
    """模型槽位从失败或已熔断节点自动降级切换到下一候选时发出的可观测事件。"""

    slot: str
    from_provider: str
    from_model: str
    to_provider: str
    to_model: str
    reason: str
    skipped_by_circuit_breaker: bool = False
    kind: Literal["model_fallback"] = "model_fallback"


@dataclass(frozen=True, slots=True)
class ResponseCompletedEvent:
    """流式传输收口事件：携带经完整性校验后的唯一不可变 ModelResponse。"""

    response: ModelResponse
    kind: Literal["response_completed"] = "response_completed"


ModelStreamEvent = (
    StreamStartEvent
    | ThinkingDeltaEvent
    | ThinkingEndEvent
    | TextDeltaEvent
    | TextEndEvent
    | ToolCallDeltaEvent
    | ToolCallReadyEvent
    | ModelRetryEvent
    | ModelFallbackEvent
    | ResponseCompletedEvent
)


@dataclass(frozen=True, slots=True)
class AgentStartEvent:
    """Agent 单次运行开始事件。"""

    run_id: str
    agent_name: str
    kind: Literal["agent_start"] = "agent_start"


@dataclass(frozen=True, slots=True)
class TurnStartEvent:
    """进入新一轮模型推理的开始事件（step 从 1 开始递增）。"""

    step: int
    kind: Literal["turn_start"] = "turn_start"


@dataclass(frozen=True, slots=True)
class ToolExecutionStartEvent:
    """某个工具即将开始校验或执行。"""

    step: int
    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    kind: Literal["tool_execution_start"] = "tool_execution_start"


@dataclass(frozen=True, slots=True)
class ToolExecutionUpdateEvent:
    """工具通过 ctx.report_progress() 上报的实时局部进展。"""

    step: int
    tool_call_id: str
    tool_name: str
    payload: Any
    kind: Literal["tool_execution_update"] = "tool_execution_update"


@dataclass(frozen=True, slots=True)
class ToolExecutionEndEvent:
    """单个工具结束事件（含正常结果、阻塞拦截或异常转化后的统一结果）。"""

    step: int
    tool_call_id: str
    tool_name: str
    content: str
    is_error: bool
    duration_ms: float | None = None
    kind: Literal["tool_execution_end"] = "tool_execution_end"


@dataclass(frozen=True, slots=True)
class RetryScheduledEvent:
    """参数校验失败或工具抛出 ModelRetry，已排入下一轮自愈重试。"""

    step: int
    tool_call_id: str
    tool_name: str
    retry: int
    max_retries: int
    reason: str
    kind: Literal["retry_scheduled"] = "retry_scheduled"


@dataclass(frozen=True, slots=True)
class SteeringAppliedEvent:
    """运行间隙成功消费并注入了用户的中途插话或收尾追问。"""

    step: int
    source: Literal["steering", "followup"]
    messages: tuple[ModelRequest, ...]
    kind: Literal["steering_applied"] = "steering_applied"


@dataclass(frozen=True, slots=True)
class TurnEndEvent:
    """单轮推理与工具批次（若有）全部收口事件。"""

    step: int
    response: ModelResponse
    tool_returns: tuple[ToolReturnPart, ...] = ()
    retries: tuple[RetryPart, ...] = ()
    kind: Literal["turn_end"] = "turn_end"


@dataclass(frozen=True, slots=True)
class CompactionEvent:
    """上下文压缩管线实际触发并缩减历史时发出的可观测审计事件。"""

    step: int
    tiers_applied: tuple[str, ...]
    before_messages: int
    after_messages: int
    before_chars: int
    after_chars: int
    transcript_paths: tuple[str, ...] = ()
    reactive: bool = False
    before_tokens: int | None = None
    after_tokens: int | None = None
    kind: Literal["compaction"] = "compaction"


@dataclass(frozen=True, slots=True)
class LengthRecoveryEvent:
    """推理模型触发 finish_reason='length' 截断自愈时发出的状态转移事件。"""

    step: int
    recovery_kind: Literal["text", "empty", "tool_call"]
    attempt: int
    max_recoveries: int
    action: str
    next_effort_override: str | None = None
    kind: Literal["length_recovery"] = "length_recovery"


@dataclass(frozen=True, slots=True)
class StuckDetectedEvent:
    """死循环/空转检测器命中时发出的可观测事件（区分首击软轻推 nudge 与硬熔断 abort）。"""

    step: int
    pattern: Literal[
        "repeating_call_result",
        "repeating_error",
        "oscillation_cycle",
        "monologue_loop",
    ]
    action: Literal["nudge", "abort"]
    summary: str
    kind: Literal["stuck_detected"] = "stuck_detected"


@dataclass(frozen=True, slots=True)
class RunPausedEvent:
    """工具触发人工审批时发出的暂停检查点事件（支持跨进程无损恢复）。"""

    step: int
    checkpoint: Any
    approval_requests: tuple[Any, ...] = ()
    kind: Literal["run_paused"] = "run_paused"


@dataclass(frozen=True, slots=True)
class AgentEndEvent:
    """Agent 本次运行彻底收尾事件（携带完整新增消息、累计用量与终止原因）。"""

    run_id: str
    stop_reason: str
    new_messages: tuple[ModelMessage, ...]
    usage: Usage
    steps: int
    duration_ms: float
    error_message: str | None = None
    checkpoint: Any = None
    background_usage: Usage | None = None
    kind: Literal["agent_end"] = "agent_end"


AgentLifecycleEvent = (
    AgentStartEvent
    | TurnStartEvent
    | CompactionEvent
    | LengthRecoveryEvent
    | StuckDetectedEvent
    | ToolExecutionStartEvent
    | ToolExecutionUpdateEvent
    | ToolExecutionEndEvent
    | RetryScheduledEvent
    | SteeringAppliedEvent
    | TurnEndEvent
    | RunPausedEvent
    | AgentEndEvent
)

AgentEvent = ModelStreamEvent | AgentLifecycleEvent
