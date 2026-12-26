"""M02-U02: 多模式死循环/空转检测器（StuckDetector）与路径粒度并发资源锁（ResourceLockManager）。

设计对标 OpenHands StuckDetector、Gemini CLI LoopDetectionService 与 FeedbackEval 3 轮饱和规律：
- 在最近 window_size 步滑动窗口内检测 4 类确定性死循环模式：
  1. repeating_call_result：相同 (tool, args, result) 跨步重复 >= repeat_threshold；
  2. repeating_error：相同 (tool_name, error_sig) 跨步连续出现 >= error_threshold（同步并行折叠防误判）；
  3. oscillation_cycle：k=2..4 周期工具调用序列重复 >= 2 整轮（如 A->B->A->B）；
  4. monologue_loop：连续无工具高度相似空转独白 >= monologue_threshold。
- 首击软轻推（Nudge）：首次命中注入诊断提示让模型换思路；再次命中硬熔断 stop_reason='stuck_loop'；
- 用户新输入或 Steering 到达后立刻重置窗口，绝不跨任务误伤。
- ResourceLockManager 按排序路径资源键加 asyncio.Lock，实现异文件编辑并行、同文件编辑严格串行且数学无死锁。
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from difflib import SequenceMatcher
import hashlib
import json
import os
import re
from typing import TYPE_CHECKING, Any, Literal

from .messages import ToolCallPart

if TYPE_CHECKING:
    from .tools import ToolCallOutcome, ToolDefinition

StuckPattern = Literal[
    "repeating_call_result",
    "repeating_error",
    "oscillation_cycle",
    "monologue_loop",
]
StuckAction = Literal["nudge", "abort"]

_WS_RE = re.compile(r"\s+")
_PATH_ARG_KEYS: tuple[str, ...] = (
    "path",
    "file_path",
    "filepath",
    "target_path",
    "source_path",
    "dest_path",
    "destination",
    "filename",
)
_PATHS_LIST_KEYS: tuple[str, ...] = ("paths", "file_paths", "files")


@dataclass(frozen=True, slots=True)
class StuckConfig:
    """死循环/空转检测器配置（不可变）。"""

    enabled: bool = True
    window_size: int = 20
    repeat_threshold: int = 3
    error_threshold: int = 3
    oscillation_min_period: int = 2
    oscillation_max_period: int = 4
    oscillation_min_cycles: int = 2
    monologue_threshold: int = 3
    monologue_similarity: float = 0.85
    enable_nudge: bool = True

    def __post_init__(self) -> None:
        if self.window_size < 4:
            raise ValueError(f"window_size must be >= 4, got {self.window_size}")
        if self.repeat_threshold < 2:
            raise ValueError(f"repeat_threshold must be >= 2, got {self.repeat_threshold}")
        if self.error_threshold < 2:
            raise ValueError(f"error_threshold must be >= 2, got {self.error_threshold}")
        if self.oscillation_min_period < 2 or self.oscillation_max_period < self.oscillation_min_period:
            raise ValueError("Invalid oscillation period bounds")
        if self.oscillation_min_cycles < 2:
            raise ValueError("oscillation_min_cycles must be >= 2")
        if self.monologue_threshold < 2:
            raise ValueError(f"monologue_threshold must be >= 2, got {self.monologue_threshold}")
        if not 0.5 <= self.monologue_similarity <= 1.0:
            raise ValueError("monologue_similarity must be in [0.5, 1.0]")


@dataclass(frozen=True, slots=True)
class StuckSignal:
    """检测到死循环/空转时返回的结构化决策信号。"""

    pattern: StuckPattern
    action: StuckAction
    step: int
    summary: str
    nudge_prompt: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _normalize_text(text: str, *, max_chars: int = 512) -> str:
    return _WS_RE.sub(" ", text.strip()).lower()[:max_chars]


def _compute_call_sig(tool_name: str, args: dict[str, Any]) -> str:
    return _sha256_short(f"{tool_name}:{_canonical_json(args)}")


def _compute_result_sig(content: str, is_error: bool) -> str:
    return _sha256_short(f"{int(is_error)}:{_normalize_text(content, max_chars=512)}")


def _compute_error_sig(content: str) -> str:
    return _sha256_short(_normalize_text(content, max_chars=256))


@dataclass(frozen=True, slots=True)
class _ToolStepRecord:
    step: int
    # 同一 step 内按集合折叠，避免单轮并行多次相同调用/报错被误算为跨多轮连续重复
    call_result_pairs: frozenset[tuple[str, str]]
    error_pairs: frozenset[tuple[str, str]]
    step_call_fingerprint: str
    tool_names: tuple[str, ...]


class StuckDetector:
    """四模式滑动窗口死循环/空转检测器（带批次折叠、首击软轻推与用户介入重置）。"""

    def __init__(self, config: StuckConfig | None = None) -> None:
        self._config = config or StuckConfig()
        self._tool_steps: deque[_ToolStepRecord] = deque(maxlen=self._config.window_size)
        self._monologues: deque[str] = deque(maxlen=self._config.window_size)
        self._nudge_sent: bool = False

    @property
    def config(self) -> StuckConfig:
        return self._config

    @property
    def nudge_sent(self) -> bool:
        return self._nudge_sent

    def reset_on_user_input(self) -> None:
        """用户新输入或 Steering 插话到达后清空检测窗口并重置轻推状态。"""
        self._tool_steps.clear()
        self._monologues.clear()
        self._nudge_sent = False

    def _build_nudge_prompt(self, pattern: StuckPattern, summary: str) -> str:
        return (
            f"[Loop Guard Warning: {pattern}] {summary}\n"
            "You appear to be repeating actions without making progress. "
            "Stop repeating the same tool call or strategy. Either switch to a genuinely different "
            "approach, inspect a different artifact, or explain the blocker clearly to the user."
        )

    def _emit_decision(
        self,
        *,
        pattern: StuckPattern,
        step: int,
        summary: str,
        details: dict[str, Any] | None = None,
    ) -> StuckSignal:
        if self._config.enable_nudge and not self._nudge_sent:
            self._nudge_sent = True
            return StuckSignal(
                pattern=pattern,
                action="nudge",
                step=step,
                summary=summary,
                nudge_prompt=self._build_nudge_prompt(pattern, summary),
                details=details or {},
            )
        return StuckSignal(
            pattern=pattern,
            action="abort",
            step=step,
            summary=summary,
            nudge_prompt=None,
            details=details or {},
        )

    def record_tool_step(
        self,
        step: int,
        calls: Sequence[ToolCallPart],
        outcomes: Sequence[ToolCallOutcome],
    ) -> StuckSignal | None:
        """记录单步工具调用与结果并执行 3 条工具侧死循环检测规则。"""
        if not self._config.enabled or not calls or not outcomes:
            return None

        # 有实际工具执行时重置连续独白计数
        self._monologues.clear()

        call_by_id = {tc.tool_call_id: tc for tc in calls}
        cr_pairs: set[tuple[str, str]] = set()
        err_pairs: set[tuple[str, str]] = set()
        call_sigs_ordered: list[str] = []
        tool_names: list[str] = []

        for outcome in outcomes:
            tc = call_by_id.get(outcome.tool_call_id)
            args = tc.args if tc is not None else {}
            c_sig = _compute_call_sig(outcome.tool_name, args)
            r_sig = _compute_result_sig(outcome.content, outcome.is_error)
            cr_pairs.add((c_sig, r_sig))
            call_sigs_ordered.append(c_sig)
            tool_names.append(outcome.tool_name)
            if outcome.is_error:
                e_sig = _compute_error_sig(outcome.content)
                err_pairs.add((outcome.tool_name, e_sig))

        step_fp = _sha256_short("|".join(call_sigs_ordered))
        record = _ToolStepRecord(
            step=step,
            call_result_pairs=frozenset(cr_pairs),
            error_pairs=frozenset(err_pairs),
            step_call_fingerprint=step_fp,
            tool_names=tuple(tool_names),
        )
        self._tool_steps.append(record)

        # 规则 1（最高诊断精度）：相同 (tool_name, error_sig) 跨步连续出现 >= error_threshold（按步折叠防并行误判）
        for err_pair in record.error_pairs:
            streak = 0
            for rec in reversed(self._tool_steps):
                if err_pair in rec.error_pairs:
                    streak += 1
                else:
                    break
            if streak >= self._config.error_threshold:
                tool_name = err_pair[0]
                summary = (
                    f"Tool '{tool_name}' hit the same error {streak} consecutive steps in a row."
                )
                return self._emit_decision(
                    pattern="repeating_error",
                    step=step,
                    summary=summary,
                    details={"tool": tool_name, "streak": streak},
                )

        # 规则 2：相同 (call_sig, result_sig) 在滑窗内跨步重复 >= repeat_threshold
        # 仅检查当前步刚产生的签名，确保 Nudge 后模型切换新方案不会被旧窗口误杀
        for pair in record.call_result_pairs:
            count = sum(1 for rec in self._tool_steps if pair in rec.call_result_pairs)
            if count >= self._config.repeat_threshold:
                summary = (
                    f"Identical tool call and result repeated {count} times within "
                    f"last {len(self._tool_steps)} steps (tools={list(record.tool_names)})."
                )
                return self._emit_decision(
                    pattern="repeating_call_result",
                    step=step,
                    summary=summary,
                    details={"count": count, "tools": list(record.tool_names)},
                )

        # 规则 3：k=2..4 周期调用振荡检测（如 A->B->A->B，要求周期内不全是同一步骤）
        fps = [rec.step_call_fingerprint for rec in self._tool_steps]
        n = len(fps)
        min_cycles = self._config.oscillation_min_cycles
        for period in range(self._config.oscillation_min_period, self._config.oscillation_max_period + 1):
            needed = period * min_cycles
            if n < needed:
                continue
            segment = fps[-needed:]
            unit = segment[:period]
            if len(set(unit)) < 2:
                continue
            if all(segment[i * period : (i + 1) * period] == unit for i in range(1, min_cycles)):
                recent_tools = [list(rec.tool_names) for rec in list(self._tool_steps)[-needed:]]
                summary = (
                    f"Detected period-{period} tool call oscillation repeated {min_cycles} cycles "
                    f"(recent={recent_tools})."
                )
                return self._emit_decision(
                    pattern="oscillation_cycle",
                    step=step,
                    summary=summary,
                    details={"period": period, "cycles": min_cycles},
                )

        return None

    def record_monologue_step(self, step: int, text: str) -> StuckSignal | None:
        """记录连续无工具空转独白（如 Stop Hook 打回后原地复读），达阈值时触发检测。"""
        if not self._config.enabled:
            return None
        normalized = _normalize_text(text, max_chars=512)
        if not normalized:
            return None

        self._monologues.append(normalized)
        threshold = self._config.monologue_threshold
        if len(self._monologues) < threshold:
            return None

        recent = list(self._monologues)[-threshold:]
        anchor = recent[-1]
        all_similar = all(
            item == anchor
            or SequenceMatcher(None, item, anchor).ratio() >= self._config.monologue_similarity
            for item in recent[:-1]
        )
        if all_similar:
            summary = (
                f"Detected {threshold} consecutive near-identical no-tool responses without progress."
            )
            return self._emit_decision(
                pattern="monologue_loop",
                step=step,
                summary=summary,
                details={"consecutive": threshold},
            )
        return None


def _normalize_resource_path(raw_path: str) -> str:
    cleaned = raw_path.strip()
    if not cleaned:
        return ""
    return os.path.normcase(os.path.normpath(cleaned))


def extract_resource_keys(
    tool_call: ToolCallPart,
    tool_def: ToolDefinition | None,
) -> tuple[str, ...] | None:
    """提取工具调用的并发资源锁键：

    返回值语义：
    - `()`（空元组）：纯只读工具（read_only=True 且非 sequential），无写互斥，可直接并发；
    - `("file:<norm_path>", ...)`：显式声明文件路径的非只读工具，支持按路径粒度锁并发（异文件并行、同文件串行）；
    - `None`：未知工具、显式 `sequential=True` 屏障工具或未声明文件路径的副作用写工具，必须走独占串行屏障。
    """
    if tool_def is None or tool_def.sequential:
        return None
    if tool_def.read_only:
        return ()

    keys: set[str] = set()
    args = tool_call.args or {}
    for key_name in _PATH_ARG_KEYS:
        val = args.get(key_name)
        if isinstance(val, str) and val.strip():
            norm = _normalize_resource_path(val)
            if norm:
                keys.add(f"file:{norm}")

    for list_key in _PATHS_LIST_KEYS:
        val = args.get(list_key)
        if isinstance(val, (list, tuple)):
            for item in val:
                if isinstance(item, str) and item.strip():
                    norm = _normalize_resource_path(item)
                    if norm:
                        keys.add(f"file:{norm}")

    if not keys:
        return None
    return tuple(sorted(keys))


class ResourceLockManager:
    """按资源键字典序加锁的异步并发锁管理器（排序全序加锁，数学保证绝无死锁）。"""

    def __init__(self) -> None:
        self._locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[key] = lock
        return lock

    @asynccontextmanager
    async def acquire(self, keys: Sequence[str]) -> AsyncIterator[None]:
        """按去重后的字典序依次获取所有资源锁，退出时逆序释放。"""
        ordered_keys = sorted(set(keys))
        if not ordered_keys:
            yield
            return

        acquired: list[asyncio.Lock] = []
        try:
            for key in ordered_keys:
                lock = self._get_lock(key)
                await lock.acquire()
                acquired.append(lock)
            yield
        finally:
            for lock in reversed(acquired):
                lock.release()
