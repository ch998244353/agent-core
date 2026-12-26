"""M02: 不可变运行配方、泛型依赖注入上下文、协作取消、插话队列与运行控制异常。"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
import inspect
import time
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeVar
from uuid import uuid4

from .messages import ModelMessage, ModelResponse, RequestPart, TextPart, Usage
from .models.base import ModelSettings
from .stuck_detector import StuckConfig

if TYPE_CHECKING:
    from .budget import RunBudget

DepsT = TypeVar("DepsT")

ToolExecutionMode = Literal["auto", "sequential", "parallel"]
RunStopReason = Literal[
    "completed",
    "cancelled",
    "hook_blocked",
    "paused_for_approval",
    "max_steps",
    "wall_time",
    "consecutive_errors",
    "stuck_loop",
    "budget_exceeded",
    "model_error",
]
ProgressCallback = Callable[[Any], Awaitable[None] | None]


class AgentError(Exception):
    """Agent 运行时控制与异常基类。"""


class ModelRetry(AgentError):
    """工具或业务校验器主动抛出的可自愈重试异常。

    主循环捕获后不会终止运行，而是在配额内转为 RetryPart 喂回下一轮模型修正。
    """

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, ModelRetry) and self.message == other.message

    def __hash__(self) -> int:
        return hash((ModelRetry, self.message))


class ToolFailed(AgentError):
    """确定性终态工具失败异常（重试无意义，直接作为 is_error=True 回传模型）。"""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class RunCancelledError(AgentError):
    """协作式取消令牌触发后抛出的受控中断异常。"""

    def __init__(self, reason: str = "Run cancelled") -> None:
        self.reason = reason
        super().__init__(reason)


class LoopLimitError(AgentError):
    """主循环熔断器基类（步数、墙钟时间、连续错误、死循环或费用/Token 预算超限时触发）。"""

    def __init__(
        self,
        message: str,
        *,
        limit_kind: Literal[
            "max_steps",
            "wall_time",
            "consecutive_errors",
            "stuck_loop",
            "budget_exceeded",
        ],
        limit_value: float | int,
        observed_value: float | int,
    ) -> None:
        self.limit_kind = limit_kind
        self.limit_value = limit_value
        self.observed_value = observed_value
        super().__init__(message)


class StepLimitExceeded(LoopLimitError):
    """超过单次运行最大推理步数上限。"""

    def __init__(self, max_steps: int, observed_steps: int) -> None:
        super().__init__(
            f"Agent exceeded max_steps limit ({observed_steps}/{max_steps})",
            limit_kind="max_steps",
            limit_value=max_steps,
            observed_value=observed_steps,
        )


class WallTimeExceeded(LoopLimitError):
    """超过单次运行墙钟时间预算上限。"""

    def __init__(self, max_wall_time_seconds: float, elapsed_seconds: float) -> None:
        super().__init__(
            f"Agent exceeded wall time limit ({elapsed_seconds:.2f}s/{max_wall_time_seconds:.2f}s)",
            limit_kind="wall_time",
            limit_value=max_wall_time_seconds,
            observed_value=elapsed_seconds,
        )


class ConsecutiveErrorLimitExceeded(LoopLimitError):
    """连续多轮工具全部失败/重试，触发防空转熔断。"""

    def __init__(self, max_consecutive_errors: int, observed_errors: int) -> None:
        super().__init__(
            f"Agent exceeded max_consecutive_errors limit ({observed_errors}/{max_consecutive_errors})",
            limit_kind="consecutive_errors",
            limit_value=max_consecutive_errors,
            observed_value=observed_errors,
        )


class BudgetExceededError(LoopLimitError):
    """费用（USD）或总 Token 消耗超过预算上限时触发的熔断异常。"""

    def __init__(
        self,
        *,
        budget_kind: Literal["cost_usd", "total_tokens"],
        limit_value: float | int,
        observed_value: float | int,
    ) -> None:
        self.budget_kind = budget_kind
        if budget_kind == "cost_usd":
            msg = f"Agent exceeded max_cost_usd budget (${observed_value:.6f}/${limit_value:.6f})"
        else:
            msg = f"Agent exceeded max_total_tokens budget ({observed_value}/{limit_value})"
        super().__init__(
            msg,
            limit_kind="budget_exceeded",
            limit_value=limit_value,
            observed_value=observed_value,
        )


class StuckLoopDetectedError(LoopLimitError):
    """多模式死循环/空转检测器触发硬熔断时抛出的异常。"""

    def __init__(self, pattern: str, summary: str, *, step: int = 0) -> None:
        self.pattern = pattern
        super().__init__(
            f"Agent stuck loop detected ({pattern}): {summary}",
            limit_kind="stuck_loop",
            limit_value=step,
            observed_value=step,
        )


@dataclass(frozen=True, slots=True)
class AgentSpec:
    """不可变的 Agent 静态运行配方（无运行时可变状态，可安全跨请求复用）。"""

    name: str = "agent"
    instructions: str = ""
    model: str = ""
    model_slot: str = "default"
    model_settings: ModelSettings = field(default_factory=ModelSettings)
    allowed_tools: tuple[str, ...] | None = None
    tool_execution_mode: ToolExecutionMode = "auto"
    max_steps: int = 20
    max_wall_time_seconds: float | None = 300.0
    max_consecutive_errors: int = 3
    max_retries: int = 2
    max_cost_usd: float | None = None
    max_total_tokens: int | None = None
    max_tool_concurrency: int = 8
    default_tool_timeout: float | None = 120.0
    max_stop_hook_retries: int = 3
    stuck_config: StuckConfig = field(default_factory=StuckConfig)

    def __post_init__(self) -> None:
        if self.allowed_tools is not None and not isinstance(self.allowed_tools, tuple):
            object.__setattr__(self, "allowed_tools", tuple(self.allowed_tools))
        if self.max_steps < 0:
            raise ValueError(f"max_steps must be >= 0, got {self.max_steps}")
        if self.max_wall_time_seconds is not None and self.max_wall_time_seconds <= 0:
            raise ValueError(
                f"max_wall_time_seconds must be > 0 or None, got {self.max_wall_time_seconds}"
            )
        if self.max_consecutive_errors < 0:
            raise ValueError(
                f"max_consecutive_errors must be >= 0, got {self.max_consecutive_errors}"
            )
        if self.max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {self.max_retries}")
        if self.max_cost_usd is not None and self.max_cost_usd <= 0:
            raise ValueError(f"max_cost_usd must be > 0 or None, got {self.max_cost_usd}")
        if self.max_total_tokens is not None and self.max_total_tokens <= 0:
            raise ValueError(
                f"max_total_tokens must be > 0 or None, got {self.max_total_tokens}"
            )
        if self.max_tool_concurrency < 1:
            raise ValueError(
                f"max_tool_concurrency must be >= 1, got {self.max_tool_concurrency}"
            )
        if self.default_tool_timeout is not None and self.default_tool_timeout <= 0:
            raise ValueError(
                f"default_tool_timeout must be > 0 or None, got {self.default_tool_timeout}"
            )
        if self.max_stop_hook_retries < 0:
            raise ValueError(
                f"max_stop_hook_retries must be >= 0, got {self.max_stop_hook_retries}"
            )


class CancelToken:
    """基于 asyncio.Event 的协作式取消信号灯。"""

    def __init__(self) -> None:
        self._event = asyncio.Event()
        self._reason: str | None = None

    def cancel(self, reason: str = "Cancelled by caller") -> None:
        """点亮取消红灯（幂等，保留首次触发原因）。"""
        if self._reason is None:
            self._reason = reason
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        return self._reason

    def raise_if_cancelled(self) -> None:
        """若已取消则立即抛出 RunCancelledError，用于关键检查点主动退场。"""
        if self._event.is_set():
            raise RunCancelledError(self._reason or "Run cancelled")

    async def wait(self) -> str:
        """异步等待直到取消事件被触发，并返回取消原因。"""
        await self._event.wait()
        return self._reason or "Run cancelled"


@dataclass(frozen=True, slots=True)
class SteeringMessage:
    """运行过程中由外部投递的实时插话（steering）或收尾追问（followup）。"""

    parts: tuple[RequestPart, ...]
    source: Literal["steering", "followup"] = "steering"

    @classmethod
    def text(
        cls,
        content: str,
        *,
        source: Literal["steering", "followup"] = "steering",
    ) -> SteeringMessage:
        return cls(parts=(TextPart(content=content),), source=source)


class SteeringInbox:
    """双通道异步控制收件箱：隔离中途插话（steering）与收尾追问（followup）。"""

    def __init__(self, *, mode: Literal["all", "one_at_a_time"] = "all") -> None:
        if mode not in ("all", "one_at_a_time"):
            raise ValueError(f"Unsupported inbox mode: {mode!r}")
        self._mode = mode
        self._steering: deque[SteeringMessage] = deque()
        self._followup: deque[SteeringMessage] = deque()

    @property
    def mode(self) -> Literal["all", "one_at_a_time"]:
        return self._mode

    @staticmethod
    def _coerce_message(
        content: str | Sequence[RequestPart],
        source: Literal["steering", "followup"],
    ) -> SteeringMessage:
        if isinstance(content, str):
            return SteeringMessage.text(content, source=source)
        parts = tuple(content)
        if not parts:
            raise ValueError("SteeringMessage requires at least one RequestPart")
        return SteeringMessage(parts=parts, source=source)

    def push_steering(self, content: str | Sequence[RequestPart]) -> SteeringMessage:
        """投递一条中途插话：当前工具批次一结束立刻介入下一轮。"""
        msg = self._coerce_message(content, "steering")
        self._steering.append(msg)
        return msg

    def push_followup(self, content: str | Sequence[RequestPart]) -> SteeringMessage:
        """投递一条追问：等当前主循环全部自然收工后再续跑一轮。"""
        msg = self._coerce_message(content, "followup")
        self._followup.append(msg)
        return msg

    def _drain(self, queue: deque[SteeringMessage]) -> tuple[SteeringMessage, ...]:
        if not queue:
            return ()
        if self._mode == "one_at_a_time":
            return (queue.popleft(),)
        items = tuple(queue)
        queue.clear()
        return items

    def drain_steering(self) -> tuple[SteeringMessage, ...]:
        return self._drain(self._steering)

    def drain_followup(self) -> tuple[SteeringMessage, ...]:
        return self._drain(self._followup)

    @property
    def has_steering(self) -> bool:
        return bool(self._steering)

    @property
    def has_followup(self) -> bool:
        return bool(self._followup)

    def clear(self) -> None:
        self._steering.clear()
        self._followup.clear()


@dataclass(frozen=True, slots=True)
class RunContext(Generic[DepsT]):
    """泛型运行期上下文（不可变派生设计，确保并发工具间永不串台）。"""

    deps: DepsT
    run_id: str = field(default_factory=lambda: uuid4().hex)
    step: int = 0
    messages: tuple[ModelMessage, ...] = ()
    tool_call_id: str | None = None
    tool_name: str | None = None
    retry: int = 0
    max_retries: int = 2
    retries_by_tool: dict[str, int] = field(default_factory=dict)
    deadline: float | None = None
    cancel_token: CancelToken | None = None
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    _progress_callback: ProgressCallback | None = field(default=None, repr=False)
    run_budget: RunBudget | None = None
    human_approved: bool = False

    def remaining_time(self) -> float | None:
        """返回距离单次运行总截止时间还剩多少秒（无上限则返回 None）。"""
        if self.deadline is None:
            return None
        return max(0.0, self.deadline - self.clock())

    @property
    def is_cancelled(self) -> bool:
        return self.cancel_token is not None and self.cancel_token.is_cancelled

    def raise_if_cancelled(self) -> None:
        if self.cancel_token is not None:
            self.cancel_token.raise_if_cancelled()

    async def report_progress(self, payload: Any) -> None:
        """供长耗时工具在执行途中上报增量进度，由主循环转为 ToolExecutionUpdateEvent。"""
        if self._progress_callback is None:
            return
        result = self._progress_callback(payload)
        if inspect.isawaitable(result):
            await result

    def with_step(
        self,
        *,
        step: int,
        messages: Sequence[ModelMessage],
        retries_by_tool: dict[str, int] | None = None,
    ) -> RunContext[DepsT]:
        """为新推理回合生成只读历史快照上下文（透传 run_budget 并重置 human_approved=False 防跨步泄漏）。"""
        return RunContext(
            deps=self.deps,
            run_id=self.run_id,
            step=step,
            messages=tuple(messages),
            tool_call_id=None,
            tool_name=None,
            retry=0,
            max_retries=self.max_retries,
            retries_by_tool=dict(self.retries_by_tool if retries_by_tool is None else retries_by_tool),
            deadline=self.deadline,
            cancel_token=self.cancel_token,
            clock=self.clock,
            _progress_callback=None,
            run_budget=self.run_budget,
            human_approved=False,
        )

    def with_tool_call(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        retry: int,
        max_retries: int,
        progress_callback: ProgressCallback | None = None,
        human_approved: bool | None = None,
    ) -> RunContext[DepsT]:
        """为单次工具执行派生独立子上下文，避免并发工具互相覆盖 call_id、retry 与审批状态。"""
        return RunContext(
            deps=self.deps,
            run_id=self.run_id,
            step=self.step,
            messages=self.messages,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            retry=retry,
            max_retries=max_retries,
            retries_by_tool=dict(self.retries_by_tool),
            deadline=self.deadline,
            cancel_token=self.cancel_token,
            clock=self.clock,
            _progress_callback=progress_callback,
            run_budget=self.run_budget,
            human_approved=self.human_approved if human_approved is None else human_approved,
        )


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """run_agent() 聚合消费完整事件流后返回的结构化结果。"""

    stop_reason: RunStopReason
    new_messages: tuple[ModelMessage, ...]
    final_response: ModelResponse | None = None
    usage: Usage = field(default_factory=Usage)
    steps: int = 0
    duration_ms: float = 0.0
    error_message: str | None = None
    checkpoint: Any = None
    background_usage: Usage | None = None

    @property
    def text(self) -> str:
        return self.final_response.text if self.final_response is not None else ""
