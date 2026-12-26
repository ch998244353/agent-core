"""M06-L02: 异步事件扇出总线与 WHATWG SSE 编解码器。

职责边界：
- 将 agent_core 的全部 20 类 AgentEvent 无损编码为纯 JSON 安全的 WebStreamEvent；
- 提供单调序号、有界历史、同步快照防重防漏重放、跨事件循环安全投递与哨兵关流；
- 输出符合 WHATWG 规范的 SSE 帧（含多行 data 拆行兜底与心跳保活注释帧）。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
import json
import math
from pathlib import Path
import time
from typing import Any

from agent_core.events import (
    AgentEndEvent,
    AgentEvent,
    AgentStartEvent,
    CompactionEvent,
    LengthRecoveryEvent,
    ModelFallbackEvent,
    ModelRetryEvent,
    ResponseCompletedEvent,
    RetryScheduledEvent,
    RunPausedEvent,
    SteeringAppliedEvent,
    StreamStartEvent,
    StuckDetectedEvent,
    TextDeltaEvent,
    TextEndEvent,
    ThinkingDeltaEvent,
    ThinkingEndEvent,
    ToolCallDeltaEvent,
    ToolCallReadyEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    ToolExecutionUpdateEvent,
    TurnEndEvent,
    TurnStartEvent,
)
from agent_core.messages import Usage, message_to_dict, part_to_dict

# 冒号开头的 SSE 注释行：客户端自动忽略，但能防止浏览器与反向代理因长沉默掐断连接
SSE_KEEPALIVE_FRAME = ": keep-alive\n\n"

_Subscriber = tuple[asyncio.Queue["WebStreamEvent | None"], asyncio.AbstractEventLoop]


@dataclass(frozen=True, slots=True)
class WebStreamEvent:
    """面向 Web 层的不可变统一事件信封。"""

    event: str
    data: dict[str, Any] = field(default_factory=dict)
    seq: int = 0
    session_id: str = ""
    turn_id: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "event": self.event,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "data": self.data,
            "timestamp": self.timestamp,
        }


def _to_json_safe(value: Any) -> Any:
    """递归将任意 Python 对象安全转为严格 RFC-8259 JSON 兼容值。

    避免直接使用 dataclasses.asdict（其内部会 copy.deepcopy，遇到锁或自定义对象易报错），
    并把 NaN/Infinity 转为 None，防止浏览器端 JSON.parse 抛 SyntaxError。
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_to_json_safe(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _to_json_safe(to_dict())
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: _to_json_safe(getattr(value, f.name)) for f in fields(value)}
    return str(value)


def _usage_to_dict(usage: Usage) -> dict[str, int | float | None]:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "cache_read_tokens": usage.cache_read_tokens,
        "cache_write_tokens": usage.cache_write_tokens,
        "cost_usd": _to_json_safe(usage.cost_usd),
        "total_tokens": usage.total_tokens,
    }


def encode_agent_event(
    event: AgentEvent,
    *,
    session_id: str = "",
    turn_id: str = "",
    timestamp: float | None = None,
) -> WebStreamEvent:
    """将 agent_core 的全部 20 类 AgentEvent 无损编码为 WebStreamEvent。"""
    match event:
        case StreamStartEvent(model=model):
            data: dict[str, Any] = {"model": model}
        case ThinkingDeltaEvent(delta=delta):
            data = {"delta": delta}
        case ThinkingEndEvent(content=content):
            data = {"content": content}
        case TextDeltaEvent(delta=delta):
            data = {"delta": delta}
        case TextEndEvent(content=content):
            data = {"content": content}
        case ToolCallDeltaEvent():
            data = {
                "index": event.index,
                "tool_call_id": event.tool_call_id,
                "tool_name_delta": event.tool_name_delta,
                "args_delta": event.args_delta,
            }
        case ToolCallReadyEvent():
            data = {
                "index": event.index,
                "tool_call": _to_json_safe(part_to_dict(event.tool_call)),
            }
        case ModelRetryEvent():
            data = {
                "model": event.model,
                "provider": event.provider,
                "attempt": event.attempt,
                "max_retries": event.max_retries,
                "delay_seconds": _to_json_safe(event.delay_seconds),
                "reason": event.reason,
                "status_code": event.status_code,
            }
        case ModelFallbackEvent():
            data = {
                "slot": event.slot,
                "from_provider": event.from_provider,
                "from_model": event.from_model,
                "to_provider": event.to_provider,
                "to_model": event.to_model,
                "reason": event.reason,
                "skipped_by_circuit_breaker": event.skipped_by_circuit_breaker,
            }
        case ResponseCompletedEvent():
            data = {"response": _to_json_safe(message_to_dict(event.response))}
        case AgentStartEvent():
            data = {"run_id": event.run_id, "agent_name": event.agent_name}
        case TurnStartEvent(step=step):
            data = {"step": step}
        case ToolExecutionStartEvent():
            data = {
                "step": event.step,
                "tool_call_id": event.tool_call_id,
                "tool_name": event.tool_name,
                "args": _to_json_safe(event.args),
            }
        case ToolExecutionUpdateEvent():
            data = {
                "step": event.step,
                "tool_call_id": event.tool_call_id,
                "tool_name": event.tool_name,
                "payload": _to_json_safe(event.payload),
            }
        case ToolExecutionEndEvent():
            data = {
                "step": event.step,
                "tool_call_id": event.tool_call_id,
                "tool_name": event.tool_name,
                "content": event.content,
                "is_error": event.is_error,
                "duration_ms": _to_json_safe(event.duration_ms),
            }
        case RetryScheduledEvent():
            data = {
                "step": event.step,
                "tool_call_id": event.tool_call_id,
                "tool_name": event.tool_name,
                "retry": event.retry,
                "max_retries": event.max_retries,
                "reason": event.reason,
            }
        case SteeringAppliedEvent():
            data = {
                "step": event.step,
                "source": event.source,
                "messages": [_to_json_safe(message_to_dict(m)) for m in event.messages],
            }
        case TurnEndEvent():
            data = {
                "step": event.step,
                "response": _to_json_safe(message_to_dict(event.response)),
                "tool_returns": [_to_json_safe(part_to_dict(p)) for p in event.tool_returns],
                "retries": [_to_json_safe(part_to_dict(p)) for p in event.retries],
            }
        case CompactionEvent():
            data = {
                "step": event.step,
                "tiers_applied": list(event.tiers_applied),
                "before_messages": event.before_messages,
                "after_messages": event.after_messages,
                "before_chars": event.before_chars,
                "after_chars": event.after_chars,
                "transcript_paths": list(event.transcript_paths),
                "reactive": event.reactive,
                "before_tokens": event.before_tokens,
                "after_tokens": event.after_tokens,
            }
        case LengthRecoveryEvent():
            data = {
                "step": event.step,
                "recovery_kind": event.recovery_kind,
                "attempt": event.attempt,
                "max_recoveries": event.max_recoveries,
                "action": event.action,
                "next_effort_override": event.next_effort_override,
            }
        case StuckDetectedEvent():
            data = {
                "step": event.step,
                "pattern": event.pattern,
                "action": event.action,
                "summary": event.summary,
            }
        case RunPausedEvent():
            data = {
                "step": event.step,
                "checkpoint": _to_json_safe(event.checkpoint),
                "approval_requests": [_to_json_safe(r) for r in event.approval_requests],
            }
        case AgentEndEvent():
            data = {
                "run_id": event.run_id,
                "stop_reason": event.stop_reason,
                "new_messages": [_to_json_safe(message_to_dict(m)) for m in event.new_messages],
                "usage": _usage_to_dict(event.usage),
                "background_usage": (
                    _usage_to_dict(event.background_usage)
                    if event.background_usage is not None
                    else None
                ),
                "steps": event.steps,
                "duration_ms": _to_json_safe(event.duration_ms),
                "error_message": event.error_message,
                "checkpoint": _to_json_safe(event.checkpoint),
            }
        case _:
            raise TypeError(f"Unsupported AgentEvent type: {type(event)!r}")

    return WebStreamEvent(
        event=event.kind,
        data=data,
        seq=0,
        session_id=session_id,
        turn_id=turn_id,
        timestamp=time.time() if timestamp is None else timestamp,
    )


def encode_sse_frame(
    data: str,
    *,
    event: str | None = None,
    event_id: int | str | None = None,
) -> str:
    """将原始文本编码为标准 WHATWG SSE 帧（逐行加 data: 前缀防换行破坏边界）。"""
    lines: list[str] = []
    if event_id is not None:
        safe_id = str(event_id).replace("\r", "").replace("\n", "")
        if safe_id:
            lines.append(f"id: {safe_id}")
    if event:
        safe_event = event.replace("\r", "").replace("\n", "")
        if safe_event:
            lines.append(f"event: {safe_event}")
    # 统一换行为 LF 后用 split("\n") 保留尾随空行与连续空行，确保无损还原
    normalized = data.replace("\r\n", "\n").replace("\r", "\n")
    for line in normalized.split("\n"):
        lines.append(f"data: {line}")
    return "\n".join(lines) + "\n\n"


def format_sse_frame(event: WebStreamEvent) -> str:
    """将 WebStreamEvent 序列化为标准 SSE 帧（仅在 seq > 0 时写入 id 字段）。"""
    payload = json.dumps(
        _to_json_safe(event.to_dict()),
        ensure_ascii=False,
        allow_nan=False,
    )
    return encode_sse_frame(
        payload,
        event=event.event,
        event_id=event.seq if event.seq > 0 else None,
    )


def _put_drop_oldest(
    queue: asyncio.Queue[WebStreamEvent | None],
    item: WebStreamEvent | None,
) -> None:
    """向订阅者队列非阻塞写入；若配置了有限上限且已满，丢弃最旧一条后再入队（含 None 关流哨兵）。"""
    if queue.maxsize > 0 and queue.full():
        try:
            queue.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        queue.put_nowait(item)
    except asyncio.QueueFull:
        pass


def _dispatch_to_subscriber(
    subscriber: _Subscriber,
    item: WebStreamEvent | None,
    current_loop: asyncio.AbstractEventLoop | None,
) -> None:
    """向单个订阅者队列安全投递事件或哨兵（兼容同/跨事件循环及有界队列丢最旧策略）。"""
    queue, loop = subscriber
    if loop.is_closed():
        return
    try:
        if loop is current_loop:
            _put_drop_oldest(queue, item)
        elif loop.is_running():
            loop.call_soon_threadsafe(_put_drop_oldest, queue, item)
        else:
            _put_drop_oldest(queue, item)
    except RuntimeError:
        return


class StreamBus:
    """单回合或长生命周期的异步事件扇出总线。"""

    def __init__(
        self,
        *,
        max_history: int | None = 2000,
        subscriber_queue_maxsize: int = 0,
    ) -> None:
        if max_history is not None and max_history < 0:
            raise ValueError("max_history must be >= 0 or None")
        if subscriber_queue_maxsize < 0:
            raise ValueError("subscriber_queue_maxsize must be >= 0")
        self._subscribers: list[_Subscriber] = []
        self._history: list[WebStreamEvent] = []
        self._max_history = max_history
        self._subscriber_queue_maxsize = subscriber_queue_maxsize
        self._next_seq = 1
        self._closed = False

    @property
    def latest_seq(self) -> int:
        return self._next_seq - 1

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def history_size(self) -> int:
        return len(self._history)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    async def emit(self, event: WebStreamEvent) -> WebStreamEvent | None:
        """为事件分配单调序号、写入有界历史并扇出给所有在线订阅者。"""
        if self._closed:
            return None
        stamped = replace(event, seq=self._next_seq)
        self._next_seq += 1
        if self._max_history is None or self._max_history > 0:
            self._history.append(stamped)
            if self._max_history is not None and len(self._history) > self._max_history:
                del self._history[: len(self._history) - self._max_history]
        current_loop = asyncio.get_running_loop()
        for subscriber in list(self._subscribers):
            _dispatch_to_subscriber(subscriber, stamped, current_loop)
        return stamped

    def _register_subscriber(self, after_seq: int) -> tuple[_Subscriber, list[WebStreamEvent]]:
        """在同一个同步步骤内完成队列登记与历史切片快照，杜绝重放期间重发或漏发。"""
        queue: asyncio.Queue[WebStreamEvent | None] = asyncio.Queue(
            maxsize=self._subscriber_queue_maxsize
        )
        subscriber: _Subscriber = (queue, asyncio.get_running_loop())
        self._subscribers.append(subscriber)
        replay_count = len(self._history)
        replay = [ev for ev in self._history[:replay_count] if ev.seq > after_seq]
        return subscriber, replay

    def _unregister_subscriber(self, subscriber: _Subscriber) -> None:
        try:
            self._subscribers.remove(subscriber)
        except ValueError:
            pass

    async def subscribe(self, *, after_seq: int = 0) -> AsyncIterator[WebStreamEvent]:
        """按 after_seq 补发历史并持续接收实时事件，直至总线关闭。"""
        subscriber, replay = self._register_subscriber(after_seq)
        queue = subscriber[0]
        try:
            for old in replay:
                yield old
            if self._closed and queue.empty():
                return
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            self._unregister_subscriber(subscriber)

    async def iter_sse_frames(
        self,
        *,
        after_seq: int = 0,
        heartbeat_seconds: float | None = 15.0,
        event_filter: Callable[[WebStreamEvent], bool] | None = None,
    ) -> AsyncIterator[str]:
        """持续输出标准 SSE 文本帧；超时无事件时发送心跳注释帧。

        直接对 queue.get() 调用 wait_for（而非对 subscribe() 生成器的 anext），
        避免 wait_for 超时取消协程时把整个 subscribe() 生成器误关闭。
        """
        if heartbeat_seconds is not None and heartbeat_seconds <= 0:
            raise ValueError("heartbeat_seconds must be > 0 or None")
        subscriber, replay = self._register_subscriber(after_seq)
        queue = subscriber[0]
        try:
            for old in replay:
                if event_filter is None or event_filter(old):
                    yield format_sse_frame(old)
            if self._closed and queue.empty():
                return
            while True:
                if heartbeat_seconds is None:
                    event = await queue.get()
                else:
                    try:
                        event = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                    except TimeoutError:
                        yield SSE_KEEPALIVE_FRAME
                        continue
                if event is None:
                    break
                if event_filter is None or event_filter(event):
                    yield format_sse_frame(event)
        finally:
            self._unregister_subscriber(subscriber)

    def mark_closed(self) -> None:
        """同步关闭总线（幂等），向所有订阅者投递哨兵 None。"""
        if self._closed:
            return
        self._closed = True
        try:
            current_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        for subscriber in list(self._subscribers):
            _dispatch_to_subscriber(subscriber, None, current_loop)

    async def close(self) -> None:
        """异步关闭总线并通知全部订阅者结束。"""
        self.mark_closed()
