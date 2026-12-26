"""M05-L01: 上下文隔离 Subagent（空白历史重入主循环、预设白名单、防套娃、非交互安全与取消传播）。"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from contextlib import aclosing, suppress
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
import hashlib
from pathlib import Path
import time
from typing import Any
from uuid import uuid4

from .compaction import CompactionConfig, ContextCompactor
from .context import (
    AgentSpec,
    CancelToken,
    ModelRetry,
    RunContext,
    RunStopReason,
    ToolExecutionMode,
    ToolFailed,
)
from .context_pipeline import ContextPipeline
from .events import (
    AgentEndEvent,
    ToolExecutionEndEvent,
    ToolExecutionStartEvent,
    TurnStartEvent,
)
from .hooks import HookManager
from .loop import agent_loop
from .messages import ModelMessage, ModelResponse, Usage
from .models.base import ModelProvider, ModelSettings, ModelSlots
from .permissions import PermissionGateway, PermissionPolicy, install_permission_hook
from .token_budget import TokenBudgetEstimator
from .tools import ToolDefinition, ToolRegistry, ToolResult, tool

_SUBAGENT_FORBIDDEN_TOOLS: frozenset[str] = frozenset({"memory_save", "memory_forget"})

DEFAULT_SUBAGENT_SYSTEM_PROMPT = (
    "You are an isolated subagent delegated a focused subtask by a parent agent. "
    "Use your allowed tools efficiently to gather exact evidence, perform analysis, "
    "and return a concise, self-contained factual summary for the parent agent. "
    "Do not ask the user follow-up questions; work autonomously within your tool permissions."
)

# 协程上下文变量：并发兄弟子代理各自隔离，嵌套子代理逐层递增
_CURRENT_SUBAGENT_DEPTH: ContextVar[int] = ContextVar("agent_core_subagent_depth", default=0)


@dataclass(frozen=True, slots=True)
class SubagentPreset:
    """不可变子代理角色预设：约束系统提示词、工具白名单、模型槽位与资源预算。"""

    name: str = "explore"
    description: str = "Read-only exploration and analysis worker."
    system_prompt: str = DEFAULT_SUBAGENT_SYSTEM_PROMPT
    allowed_tools: tuple[str, ...] | None = ("read_file", "glob_search")
    model: str = ""
    model_slot: str = "default"
    model_settings: ModelSettings = field(default_factory=ModelSettings)
    max_steps: int = 12
    max_wall_time_seconds: float | None = 120.0
    max_consecutive_errors: int = 3
    max_retries: int = 2
    tool_execution_mode: ToolExecutionMode = "auto"
    read_only: bool = True
    allow_nested: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("SubagentPreset.name must be a non-empty string")
        if self.allowed_tools is not None and not isinstance(self.allowed_tools, tuple):
            object.__setattr__(self, "allowed_tools", tuple(self.allowed_tools))
        if self.max_steps <= 0:
            raise ValueError(f"SubagentPreset.max_steps must be > 0, got {self.max_steps}")
        if self.max_wall_time_seconds is not None and self.max_wall_time_seconds <= 0:
            raise ValueError(
                "SubagentPreset.max_wall_time_seconds must be > 0 or None, "
                f"got {self.max_wall_time_seconds}"
            )


DEFAULT_EXPLORE_PRESET = SubagentPreset()


@dataclass(frozen=True, slots=True)
class SubagentResult:
    """子代理收口后的结构化回执（正文返回给父模型，用量与元数据透传给审计/UI）。"""

    preset: str
    summary: str
    stop_reason: RunStopReason
    steps: int
    usage: Usage
    duration_ms: float
    depth: int
    error_message: str | None = None

    @property
    def is_error(self) -> bool:
        return self.stop_reason in (
            "cancelled",
            "model_error",
            "consecutive_errors",
            "hook_blocked",
            "paused_for_approval",
            "stuck_loop",
            "budget_exceeded",
        )

    def to_details(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "stop_reason": self.stop_reason,
            "steps": self.steps,
            "duration_ms": self.duration_ms,
            "depth": self.depth,
            "error_message": self.error_message,
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
                "reasoning_tokens": self.usage.reasoning_tokens,
                "cache_read_tokens": self.usage.cache_read_tokens,
            },
        }


def _extract_subagent_summary(
    new_messages: Sequence[ModelMessage],
    *,
    stop_reason: RunStopReason,
    steps: int,
    error_message: str | None,
) -> str:
    """从子代理产出的消息中提炼最后一条有效正文，异常终止时保留上下文并标注停止原因。"""
    last_text = ""
    for msg in reversed(new_messages):
        if isinstance(msg, ModelResponse):
            text = msg.text.strip()
            if text:
                last_text = text
                break

    if stop_reason == "completed":
        return last_text or "(subagent finished without a text summary)"

    detail = f": {error_message}" if error_message else ""
    header = f"[Subagent stopped: {stop_reason} after {steps} step(s){detail}]"
    if last_text:
        return f"{header}\n{last_text}"
    return header


def _resolve_child_wall_time(
    preset_limit: float | None,
    parent_remaining: float | None,
) -> float | None:
    """子代理墙钟时间绝不超过父级剩余预算。"""
    if preset_limit is None:
        return parent_remaining
    if parent_remaining is None:
        return preset_limit
    return min(preset_limit, parent_remaining)


def _compute_child_allowed_tools(
    registry: ToolRegistry,
    preset: SubagentPreset,
    *,
    tool_name: str,
    next_depth: int,
    max_depth: int,
) -> tuple[str, ...]:
    """按预设白名单裁剪子代理可见工具，并在不允许嵌套或达深度上限时剥离派生工具本身。"""
    if preset.allowed_tools is None:
        candidates = list(registry.names())
    else:
        available = set(registry.names())
        candidates = [name for name in preset.allowed_tools if name in available]

    allow_spawn = preset.allow_nested and next_depth < max_depth
    if not allow_spawn:
        candidates = [name for name in candidates if name != tool_name]

    # 硬隔离：子代理绝不允许直接写入或删除长期记忆（防止噪音/越权污染主库）
    candidates = [name for name in candidates if name not in _SUBAGENT_FORBIDDEN_TOOLS]

    return tuple(dict.fromkeys(candidates))


def _build_child_hooks(
    permission_policy: PermissionPolicy | None,
    hooks_factory: Callable[[SubagentPreset, int], HookManager] | None,
    preset: SubagentPreset,
    depth: int,
) -> HookManager:
    """强制为子代理装配非交互权限网关（interactive=False），防止后台卡死在人工审批上。"""
    hooks = hooks_factory(preset, depth) if hooks_factory is not None else HookManager()
    base_policy = permission_policy if permission_policy is not None else PermissionPolicy(interactive=False)
    # 无论外部传入策略为何，子代理均强制降级为非交互 fail-closed 模式
    non_interactive_policy = replace(base_policy, interactive=False)
    install_permission_hook(hooks, PermissionGateway(non_interactive_policy), priority=10)
    return hooks


async def _bridge_parent_cancel(parent: CancelToken, child: CancelToken) -> None:
    """监听父级取消信号并毫秒级传播到子代理取消令牌。"""
    reason = await parent.wait()
    child.cancel(f"Parent cancelled: {reason}")


class SubagentRunner:
    """上下文隔离的子代理执行器：复用同一个 M02 agent_loop 隔离中间检索噪音。"""

    def __init__(
        self,
        model: ModelProvider | ModelSlots,
        registry: ToolRegistry,
        *,
        presets: Sequence[SubagentPreset] = (DEFAULT_EXPLORE_PRESET,),
        default_preset: str | None = None,
        permission_policy: PermissionPolicy | None = None,
        hooks_factory: Callable[[SubagentPreset, int], HookManager] | None = None,
        max_depth: int = 1,
        tool_name: str = "spawn_subagent",
        workspace_root: Path | None = None,
        state_dir: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not presets:
            raise ValueError("SubagentRunner requires at least one SubagentPreset")
        if max_depth <= 0:
            raise ValueError(f"max_depth must be > 0, got {max_depth}")

        preset_map: dict[str, SubagentPreset] = {}
        for item in presets:
            if item.name in preset_map:
                raise ValueError(f"Duplicate SubagentPreset name: {item.name!r}")
            preset_map[item.name] = item

        resolved_default = default_preset if default_preset is not None else presets[0].name
        if resolved_default not in preset_map:
            raise ValueError(f"default_preset {resolved_default!r} not found in presets")

        self._model = model
        self._registry = registry
        self._presets = preset_map
        self._default_preset = resolved_default
        self._permission_policy = permission_policy
        self._hooks_factory = hooks_factory
        self._max_depth = max_depth
        self._tool_name = tool_name
        self._workspace_root = Path(workspace_root).resolve() if workspace_root is not None else None
        self._state_dir = Path(state_dir) if state_dir is not None else None
        self._clock = clock

    @property
    def default_preset(self) -> str:
        return self._default_preset

    @property
    def preset_names(self) -> tuple[str, ...]:
        return tuple(self._presets.keys())

    @property
    def all_presets_read_only(self) -> bool:
        return all(item.read_only for item in self._presets.values())

    def get_preset(self, name: str | None = None) -> SubagentPreset:
        target = self._default_preset if not name else name.strip()
        preset = self._presets.get(target)
        if preset is None:
            available = ", ".join(self._presets)
            raise ModelRetry(f"Unknown subagent preset '{target}'. Available presets: {available}")
        return preset

    async def run(
        self,
        prompt: str,
        *,
        parent_ctx: RunContext[Any] | None = None,
        deps: Any = None,
        preset_name: str | None = None,
        cancel_token: CancelToken | None = None,
    ) -> SubagentResult:
        """在全新空白上下文中重入 agent_loop 执行子任务，并只提炼最终结论回传。"""
        task_prompt = prompt.strip()
        if not task_prompt:
            raise ModelRetry("Subagent prompt must be a non-empty task description.")

        preset = self.get_preset(preset_name)
        current_depth = _CURRENT_SUBAGENT_DEPTH.get()
        if current_depth >= self._max_depth:
            raise ToolFailed(
                f"Subagent recursion depth limit ({self._max_depth}) reached; nested spawning is blocked."
            )
        next_depth = current_depth + 1

        parent_token = cancel_token or (parent_ctx.cancel_token if parent_ctx is not None else None)
        if parent_token is not None and parent_token.is_cancelled:
            return SubagentResult(
                preset=preset.name,
                summary=f"[Subagent stopped: cancelled before start: {parent_token.reason or 'Parent cancelled'}]",
                stop_reason="cancelled",
                steps=0,
                usage=Usage(),
                duration_ms=0.0,
                depth=next_depth,
                error_message=parent_token.reason or "Parent cancelled",
            )

        parent_remaining = parent_ctx.remaining_time() if parent_ctx is not None else None
        effective_wall_time = _resolve_child_wall_time(preset.max_wall_time_seconds, parent_remaining)
        if effective_wall_time is not None and effective_wall_time <= 0:
            return SubagentResult(
                preset=preset.name,
                summary="[Subagent stopped: wall_time: parent run time budget exhausted]",
                stop_reason="wall_time",
                steps=0,
                usage=Usage(),
                duration_ms=0.0,
                depth=next_depth,
                error_message="Parent run time budget exhausted",
            )

        effective_deps = deps if deps is not None else (parent_ctx.deps if parent_ctx is not None else None)
        child_allowed = _compute_child_allowed_tools(
            self._registry,
            preset,
            tool_name=self._tool_name,
            next_depth=next_depth,
            max_depth=self._max_depth,
        )
        ws_label = str(self._workspace_root or "")
        if not ws_label and effective_deps is not None:
            sb = getattr(effective_deps, "sandbox", None)
            if sb is not None and getattr(sb, "root", None) is not None:
                ws_label = str(sb.root)
        ws_hash = hashlib.sha256(ws_label.encode("utf-8")).hexdigest()[:12] if ws_label else "default"
        cache_key = f"subagent:{preset.name}:{ws_hash}"[:64]
        child_settings = (
            replace(preset.model_settings, prompt_cache_key=cache_key)
            if preset.model_settings.prompt_cache_key is None
            else preset.model_settings
        )

        # 预设指令固定放在偏移 0（系统提示词首位），保持独立缓存前缀最大化复用
        child_spec = AgentSpec(
            name=f"subagent:{preset.name}",
            instructions=preset.system_prompt,
            model=preset.model,
            model_slot=preset.model_slot,
            model_settings=child_settings,
            allowed_tools=child_allowed,
            tool_execution_mode=preset.tool_execution_mode,
            max_steps=preset.max_steps,
            max_wall_time_seconds=effective_wall_time,
            max_consecutive_errors=preset.max_consecutive_errors,
            max_retries=preset.max_retries,
        )
        child_hooks = _build_child_hooks(self._permission_policy, self._hooks_factory, preset, next_depth)
        shared_budget = parent_ctx.run_budget if parent_ctx is not None else None

        child_pipeline: ContextPipeline | None = None
        if self._state_dir is not None:
            child_run_tag = f"sub_{uuid4().hex[:8]}"
            child_tb = TokenBudgetEstimator()
            child_compactor = ContextCompactor(
                self._state_dir / "transcripts" / child_run_tag,
                self._state_dir / "tool_results",
                model=self._model,
                config=CompactionConfig(session_subdir=child_run_tag),
                token_budget_estimator=child_tb,
            )
            child_pipeline = ContextPipeline(
                compactor=child_compactor,
                token_budget=child_tb,
                run_budget=shared_budget,
                cache_key_prefix=cache_key,
                clock=self._clock,
            )

        child_token = CancelToken()
        cancel_watcher: asyncio.Task[None] | None = None
        if parent_token is not None:
            cancel_watcher = asyncio.create_task(_bridge_parent_cancel(parent_token, child_token))

        depth_token = _CURRENT_SUBAGENT_DEPTH.set(next_depth)
        started_at = self._clock()
        end_event: AgentEndEvent | None = None
        try:
            async with aclosing(
                agent_loop(
                    child_spec,
                    self._model,
                    task_prompt,
                    registry=self._registry,
                    # 铁律：永远传入空历史，彻底隔离父对话与子过程噪音
                    history=(),
                    deps=effective_deps,
                    cancel_token=child_token,
                    hooks=child_hooks,
                    context_pipeline=child_pipeline,
                    run_budget=shared_budget,
                    clock=self._clock,
                )
            ) as stream:
                async for event in stream:
                    if isinstance(event, AgentEndEvent):
                        end_event = event
                    elif parent_ctx is not None:
                        await self._forward_progress(parent_ctx, preset.name, next_depth, event)
        finally:
            _CURRENT_SUBAGENT_DEPTH.reset(depth_token)
            if cancel_watcher is not None:
                cancel_watcher.cancel()
                with suppress(asyncio.CancelledError):
                    await cancel_watcher

        duration_ms = round((self._clock() - started_at) * 1000.0, 2)
        if end_event is None:
            return SubagentResult(
                preset=preset.name,
                summary="[Subagent stopped: model_error: loop ended without AgentEndEvent]",
                stop_reason="model_error",
                steps=0,
                usage=Usage(),
                duration_ms=duration_ms,
                depth=next_depth,
                error_message="Subagent loop ended without emitting AgentEndEvent",
            )

        summary = _extract_subagent_summary(
            end_event.new_messages,
            stop_reason=end_event.stop_reason,  # type: ignore[arg-type]
            steps=end_event.steps,
            error_message=end_event.error_message,
        )
        return SubagentResult(
            preset=preset.name,
            summary=summary,
            stop_reason=end_event.stop_reason,  # type: ignore[arg-type]
            steps=end_event.steps,
            usage=end_event.usage,
            duration_ms=end_event.duration_ms,
            depth=next_depth,
            error_message=end_event.error_message,
        )

    @staticmethod
    async def _forward_progress(
        parent_ctx: RunContext[Any],
        preset_name: str,
        depth: int,
        event: Any,
    ) -> None:
        """将子代理关键进度（回合推进、子工具起止）透传给父级事件流，方便实时观测。"""
        if isinstance(event, TurnStartEvent):
            await parent_ctx.report_progress(
                {"subagent": preset_name, "depth": depth, "event": "turn_start", "step": event.step}
            )
        elif isinstance(event, ToolExecutionStartEvent):
            await parent_ctx.report_progress(
                {
                    "subagent": preset_name,
                    "depth": depth,
                    "event": "tool_start",
                    "step": event.step,
                    "tool_name": event.tool_name,
                }
            )
        elif isinstance(event, ToolExecutionEndEvent):
            await parent_ctx.report_progress(
                {
                    "subagent": preset_name,
                    "depth": depth,
                    "event": "tool_end",
                    "step": event.step,
                    "tool_name": event.tool_name,
                    "is_error": event.is_error,
                    "duration_ms": event.duration_ms,
                }
            )


def create_subagent_tool(
    runner: SubagentRunner,
    *,
    name: str | None = None,
    description: str | None = None,
) -> ToolDefinition:
    """将 SubagentRunner 包装为可注册进 ToolRegistry 的标准 spawn_subagent 工具。"""
    tool_name = name or runner._tool_name
    preset_catalog = ", ".join(
        f"{p.name} ({p.description})" for p in runner._presets.values()
    )
    tool_desc = description or (
        "Delegate a focused subtask to an isolated subagent with fresh conversation history "
        "and receive only its concise summary back. "
        f"Available presets: {preset_catalog}."
    )

    @tool(
        name=tool_name,
        description=tool_desc,
        read_only=runner.all_presets_read_only,
        sequential=not runner.all_presets_read_only,
    )
    async def spawn_subagent(
        ctx: RunContext[Any],
        prompt: str,
        preset: str = runner.default_preset,
    ) -> ToolResult:
        """Delegate a subtask to an isolated subagent and return its concise summary.

        Args:
            prompt: Clear, self-contained instructions for the subagent to execute.
            preset: Optional subagent role preset name.
        """
        result = await runner.run(prompt, parent_ctx=ctx, preset_name=preset)
        return ToolResult(
            content=result.summary,
            is_error=result.is_error,
            details=result.to_details(),
        )

    return spawn_subagent
