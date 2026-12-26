"""M03-L01: 四切面异步 Hook 管道（UserPromptSubmit / PreToolUse / PostToolUse / Stop）。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
import inspect
import logging
from typing import Any, Literal, TypeVar

from .messages import ModelMessage, ModelRequest, ModelResponse, ToolCallPart

logger = logging.getLogger(__name__)

HookPoint = Literal[
    "UserPromptSubmit",
    "PreToolUse",
    "PostToolUse",
    "Stop",
    "PreCompact",
    "PostCompact",
]
HookCallbackT = TypeVar("HookCallbackT", bound=Callable[..., Any])


@dataclass(frozen=True, slots=True)
class UserPromptHookContext:
    """UserPromptSubmit 切面上下文：在用户输入首次送入模型前触发。"""

    run_id: str
    request: ModelRequest
    messages: tuple[ModelMessage, ...]
    deps: Any = None


@dataclass(frozen=True, slots=True)
class UserPromptDecision:
    """UserPromptSubmit 切面决策：支持放行、改写请求或直接拦截。"""

    action: Literal["allow", "deny"] = "allow"
    updated_request: ModelRequest | None = None
    reason: str | None = None

    @classmethod
    def allow(cls, *, updated_request: ModelRequest | None = None) -> UserPromptDecision:
        return cls(action="allow", updated_request=updated_request)

    @classmethod
    def deny(cls, reason: str) -> UserPromptDecision:
        return cls(action="deny", reason=reason)


@dataclass(frozen=True, slots=True)
class PreToolHookContext:
    """PreToolUse 切面上下文：在单个工具真正执行前触发。"""

    run_id: str
    step: int
    tool_call: ToolCallPart
    args: dict[str, Any]
    deps: Any = None
    approval_decisions: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class PreToolDecision:
    """PreToolUse 切面决策：支持放行（可改写参数）、硬拒绝或触发人工审批暂停。"""

    action: Literal["allow", "deny", "require_approval"] = "allow"
    updated_args: dict[str, Any] | None = None
    reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def allow(cls, *, updated_args: dict[str, Any] | None = None) -> PreToolDecision:
        return cls(action="allow", updated_args=updated_args)

    @classmethod
    def deny(cls, reason: str, *, metadata: dict[str, Any] | None = None) -> PreToolDecision:
        return cls(action="deny", reason=reason, metadata=dict(metadata or {}))

    @classmethod
    def require_approval(
        cls,
        reason: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> PreToolDecision:
        return cls(action="require_approval", reason=reason, metadata=dict(metadata or {}))


@dataclass(frozen=True, slots=True)
class PostToolHookContext:
    """PostToolUse 切面上下文：在工具产出结果后、回填模型前触发。"""

    run_id: str
    step: int
    tool_call: ToolCallPart
    args: dict[str, Any]
    content: str
    is_error: bool
    duration_ms: float | None = None
    deps: Any = None


@dataclass(frozen=True, slots=True)
class PostToolDecision:
    """PostToolUse 切面决策：支持观测放行或改写输出文本与错误状态。"""

    updated_content: str | None = None
    updated_is_error: bool | None = None

    @classmethod
    def keep(cls) -> PostToolDecision:
        return cls()

    @classmethod
    def modify(
        cls,
        *,
        content: str | None = None,
        is_error: bool | None = None,
    ) -> PostToolDecision:
        return cls(updated_content=content, updated_is_error=is_error)


@dataclass(frozen=True, slots=True)
class StopHookContext:
    """Stop 切面上下文：主循环即将自然收尾前触发。"""

    run_id: str
    step: int
    stop_reason: str
    messages: tuple[ModelMessage, ...]
    new_messages: tuple[ModelMessage, ...]
    final_response: ModelResponse | None = None
    deps: Any = None


@dataclass(frozen=True, slots=True)
class StopDecision:
    """Stop 切面决策：允许正常收尾，或阻断收尾并注入续跑提示词。"""

    allow_stop: bool = True
    continue_prompt: str | None = None
    reason: str | None = None

    @classmethod
    def allow(cls) -> StopDecision:
        return cls(allow_stop=True)

    @classmethod
    def block(cls, continue_prompt: str, *, reason: str | None = None) -> StopDecision:
        if not continue_prompt.strip():
            raise ValueError("continue_prompt must be non-empty when blocking stop")
        return cls(allow_stop=False, continue_prompt=continue_prompt, reason=reason)


@dataclass(frozen=True, slots=True)
class PreCompactHookContext:
    """PreCompact 切面上下文：在 Tier 4 摘要压缩真正开始前触发（用于记忆抢救或策略控制）。"""

    run_id: str
    step: int
    messages: tuple[ModelMessage, ...]
    is_reactive: bool = False
    cut_entry_id: str | None = None
    deps: Any = None


@dataclass(frozen=True, slots=True)
class PreCompactDecision:
    """PreCompact 切面决策：允许压缩或取消主动压缩（反应式急救压缩忽略 cancel）。"""

    action: Literal["allow", "cancel"] = "allow"
    reason: str | None = None

    @classmethod
    def allow(cls) -> PreCompactDecision:
        return cls(action="allow")

    @classmethod
    def cancel(cls, reason: str) -> PreCompactDecision:
        return cls(action="cancel", reason=reason)


@dataclass(frozen=True, slots=True)
class PostCompactHookContext:
    """PostCompact 切面上下文：在 Tier 4 摘要完成后触发（可追加工作区实时重锚定事实，如 git 状态）。"""

    run_id: str
    step: int
    summary: str
    is_reactive: bool = False
    details: Mapping[str, Any] = field(default_factory=dict)
    deps: Any = None


@dataclass(frozen=True, slots=True)
class PostCompactDecision:
    """PostCompact 切面决策：保持或向重锚定区块追加实时工作区事实。"""

    reanchor_notes: tuple[str, ...] = ()
    git_snapshot: str | None = None

    @classmethod
    def keep(cls) -> PostCompactDecision:
        return cls()

    @classmethod
    def inject(
        cls,
        *,
        notes: tuple[str, ...] = (),
        git_snapshot: str | None = None,
    ) -> PostCompactDecision:
        return cls(reanchor_notes=tuple(notes), git_snapshot=git_snapshot)


UserPromptHook = Callable[
    [UserPromptHookContext],
    UserPromptDecision | None | Awaitable[UserPromptDecision | None],
]
PreToolHook = Callable[
    [PreToolHookContext],
    PreToolDecision | None | Awaitable[PreToolDecision | None],
]
PostToolHook = Callable[
    [PostToolHookContext],
    PostToolDecision | None | Awaitable[PostToolDecision | None],
]
StopHook = Callable[
    [StopHookContext],
    StopDecision | None | Awaitable[StopDecision | None],
]
PreCompactHook = Callable[
    [PreCompactHookContext],
    PreCompactDecision | None | Awaitable[PreCompactDecision | None],
]
PostCompactHook = Callable[
    [PostCompactHookContext],
    PostCompactDecision | None | Awaitable[PostCompactDecision | None],
]


@dataclass(frozen=True, slots=True)
class _HookEntry:
    """单条已注册钩子的内部元数据（按 priority 升序 + order 稳定排序）。"""

    name: str
    callback: Callable[[Any], Any]
    priority: int
    order: int
    fail_closed: bool


async def _invoke_hook(callback: Callable[[Any], Any], ctx: Any) -> Any:
    """统一执行同步或异步 Hook 回调。"""
    result = callback(ctx)
    if inspect.isawaitable(result):
        return await result
    return result


class HookManager:
    """四切面异步钩子管理器：按优先级链式触发、支持短路拦截与安全异常隔离。"""

    def __init__(self) -> None:
        self._hooks: dict[HookPoint, list[_HookEntry]] = {
            "UserPromptSubmit": [],
            "PreToolUse": [],
            "PostToolUse": [],
            "Stop": [],
            "PreCompact": [],
            "PostCompact": [],
        }
        self._seq = 0

    def _register(
        self,
        point: HookPoint,
        callback: HookCallbackT,
        *,
        name: str | None = None,
        priority: int = 100,
        fail_closed: bool = False,
    ) -> HookCallbackT:
        self._seq += 1
        entry = _HookEntry(
            name=name or getattr(callback, "__name__", repr(callback)),
            callback=callback,
            priority=priority,
            order=self._seq,
            fail_closed=fail_closed,
        )
        entries = self._hooks[point]
        entries.append(entry)
        entries.sort(key=lambda item: (item.priority, item.order))
        return callback

    def on_user_prompt(
        self,
        callback: UserPromptHook | None = None,
        *,
        name: str | None = None,
        priority: int = 100,
        fail_closed: bool = False,
    ) -> Any:
        """注册 UserPromptSubmit 钩子（支持直接传参或作为装饰器使用）。"""
        if callback is not None:
            return self._register(
                "UserPromptSubmit", callback, name=name, priority=priority, fail_closed=fail_closed
            )

        def decorator(fn: UserPromptHook) -> UserPromptHook:
            return self._register(
                "UserPromptSubmit", fn, name=name, priority=priority, fail_closed=fail_closed
            )

        return decorator

    def on_pre_tool(
        self,
        callback: PreToolHook | None = None,
        *,
        name: str | None = None,
        priority: int = 100,
        fail_closed: bool = False,
    ) -> Any:
        """注册 PreToolUse 钩子（权限类安全钩子应设 fail_closed=True）。"""
        if callback is not None:
            return self._register(
                "PreToolUse", callback, name=name, priority=priority, fail_closed=fail_closed
            )

        def decorator(fn: PreToolHook) -> PreToolHook:
            return self._register(
                "PreToolUse", fn, name=name, priority=priority, fail_closed=fail_closed
            )

        return decorator

    def on_post_tool(
        self,
        callback: PostToolHook | None = None,
        *,
        name: str | None = None,
        priority: int = 100,
        fail_closed: bool = False,
    ) -> Any:
        """注册 PostToolUse 钩子。"""
        if callback is not None:
            return self._register(
                "PostToolUse", callback, name=name, priority=priority, fail_closed=fail_closed
            )

        def decorator(fn: PostToolHook) -> PostToolHook:
            return self._register(
                "PostToolUse", fn, name=name, priority=priority, fail_closed=fail_closed
            )

        return decorator

    def on_stop(
        self,
        callback: StopHook | None = None,
        *,
        name: str | None = None,
        priority: int = 100,
        fail_closed: bool = False,
    ) -> Any:
        """注册 Stop 钩子。"""
        if callback is not None:
            return self._register(
                "Stop", callback, name=name, priority=priority, fail_closed=fail_closed
            )

        def decorator(fn: StopHook) -> StopHook:
            return self._register(
                "Stop", fn, name=name, priority=priority, fail_closed=fail_closed
            )

        return decorator

    def on_pre_compact(
        self,
        callback: PreCompactHook | None = None,
        *,
        name: str | None = None,
        priority: int = 100,
        fail_closed: bool = False,
    ) -> Any:
        """注册 PreCompact 钩子。"""
        if callback is not None:
            return self._register(
                "PreCompact", callback, name=name, priority=priority, fail_closed=fail_closed
            )

        def decorator(fn: PreCompactHook) -> PreCompactHook:
            return self._register(
                "PreCompact", fn, name=name, priority=priority, fail_closed=fail_closed
            )

        return decorator

    def on_post_compact(
        self,
        callback: PostCompactHook | None = None,
        *,
        name: str | None = None,
        priority: int = 100,
        fail_closed: bool = False,
    ) -> Any:
        """注册 PostCompact 钩子。"""
        if callback is not None:
            return self._register(
                "PostCompact", callback, name=name, priority=priority, fail_closed=fail_closed
            )

        def decorator(fn: PostCompactHook) -> PostCompactHook:
            return self._register(
                "PostCompact", fn, name=name, priority=priority, fail_closed=fail_closed
            )

        return decorator

    def count(self, point: HookPoint | None = None) -> int:
        if point is not None:
            return len(self._hooks[point])
        return sum(len(items) for items in self._hooks.values())

    def clone(self) -> HookManager:
        """浅拷贝当前已注册钩子，便于按会话追加局部钩子而不污染共享模板。"""
        copied = HookManager()
        copied._seq = self._seq
        for point, entries in self._hooks.items():
            copied._hooks[point] = list(entries)
        return copied

    async def run_user_prompt(self, ctx: UserPromptHookContext) -> UserPromptDecision:
        """链式触发 UserPromptSubmit：支持接力改写请求，遇 deny 或 fail_closed 异常立即短路。"""
        current_request = ctx.request
        modified = False

        for entry in self._hooks["UserPromptSubmit"]:
            step_ctx = UserPromptHookContext(
                run_id=ctx.run_id,
                request=current_request,
                messages=ctx.messages,
                deps=ctx.deps,
            )
            try:
                decision = await _invoke_hook(entry.callback, step_ctx)
            except Exception as exc:
                logger.warning("UserPromptSubmit hook %r raised %s: %s", entry.name, type(exc).__name__, exc)
                if entry.fail_closed:
                    return UserPromptDecision.deny(
                        f"UserPromptSubmit hook '{entry.name}' failed closed: {type(exc).__name__}: {exc}"
                    )
                continue

            if decision is None:
                continue
            if not isinstance(decision, UserPromptDecision):
                raise TypeError(
                    f"UserPromptSubmit hook '{entry.name}' must return UserPromptDecision | None, "
                    f"got {type(decision).__name__}"
                )
            if decision.action == "deny":
                return decision
            if decision.updated_request is not None:
                current_request = decision.updated_request
                modified = True

        return UserPromptDecision.allow(updated_request=current_request if modified else None)

    async def run_pre_tool(self, ctx: PreToolHookContext) -> PreToolDecision:
        """链式触发 PreToolUse：支持接力改写参数，遇 deny / require_approval 立即短路。"""
        current_args = dict(ctx.args)
        modified = False

        for entry in self._hooks["PreToolUse"]:
            step_ctx = PreToolHookContext(
                run_id=ctx.run_id,
                step=ctx.step,
                tool_call=ctx.tool_call,
                args=dict(current_args),
                deps=ctx.deps,
                approval_decisions=ctx.approval_decisions,
            )
            try:
                decision = await _invoke_hook(entry.callback, step_ctx)
            except Exception as exc:
                logger.warning("PreToolUse hook %r raised %s: %s", entry.name, type(exc).__name__, exc)
                if entry.fail_closed:
                    return PreToolDecision.deny(
                        f"PreToolUse hook '{entry.name}' failed closed: {type(exc).__name__}: {exc}"
                    )
                continue

            if decision is None:
                continue
            if not isinstance(decision, PreToolDecision):
                raise TypeError(
                    f"PreToolUse hook '{entry.name}' must return PreToolDecision | None, "
                    f"got {type(decision).__name__}"
                )
            if decision.action in ("deny", "require_approval"):
                return decision
            if decision.updated_args is not None:
                current_args = dict(decision.updated_args)
                modified = True

        return PreToolDecision.allow(updated_args=current_args if modified else None)

    async def run_post_tool(self, ctx: PostToolHookContext) -> PostToolDecision:
        """链式触发 PostToolUse：依次传递改写后的输出与错误状态。"""
        current_content = ctx.content
        current_is_error = ctx.is_error
        content_modified = False
        error_modified = False

        for entry in self._hooks["PostToolUse"]:
            step_ctx = PostToolHookContext(
                run_id=ctx.run_id,
                step=ctx.step,
                tool_call=ctx.tool_call,
                args=dict(ctx.args),
                content=current_content,
                is_error=current_is_error,
                duration_ms=ctx.duration_ms,
                deps=ctx.deps,
            )
            try:
                decision = await _invoke_hook(entry.callback, step_ctx)
            except Exception as exc:
                logger.warning("PostToolUse hook %r raised %s: %s", entry.name, type(exc).__name__, exc)
                if entry.fail_closed:
                    current_content = (
                        f"PostToolUse hook '{entry.name}' failed closed: {type(exc).__name__}: {exc}"
                    )
                    current_is_error = True
                    content_modified = True
                    error_modified = True
                    break
                continue

            if decision is None:
                continue
            if not isinstance(decision, PostToolDecision):
                raise TypeError(
                    f"PostToolUse hook '{entry.name}' must return PostToolDecision | None, "
                    f"got {type(decision).__name__}"
                )
            if decision.updated_content is not None:
                current_content = decision.updated_content
                content_modified = True
            if decision.updated_is_error is not None:
                current_is_error = decision.updated_is_error
                error_modified = True

        return PostToolDecision(
            updated_content=current_content if content_modified else None,
            updated_is_error=current_is_error if error_modified else None,
        )

    async def run_stop(self, ctx: StopHookContext) -> StopDecision:
        """链式触发 Stop：任一钩子要求阻止收尾时立即短路并返回续跑提示词。"""
        for entry in self._hooks["Stop"]:
            try:
                decision = await _invoke_hook(entry.callback, ctx)
            except Exception as exc:
                logger.warning("Stop hook %r raised %s: %s", entry.name, type(exc).__name__, exc)
                if entry.fail_closed:
                    return StopDecision.allow()
                continue

            if decision is None:
                continue
            if not isinstance(decision, StopDecision):
                raise TypeError(
                    f"Stop hook '{entry.name}' must return StopDecision | None, "
                    f"got {type(decision).__name__}"
                )
            if not decision.allow_stop:
                return decision

        return StopDecision.allow()

    async def run_pre_compact(self, ctx: PreCompactHookContext) -> PreCompactDecision:
        """链式触发 PreCompact：反应式急救压缩（is_reactive=True）无视 cancel 决策。"""
        for entry in self._hooks["PreCompact"]:
            try:
                decision = await _invoke_hook(entry.callback, ctx)
            except Exception as exc:
                logger.warning("PreCompact hook %r raised %s: %s", entry.name, type(exc).__name__, exc)
                if entry.fail_closed and not ctx.is_reactive:
                    return PreCompactDecision.cancel(
                        f"PreCompact hook '{entry.name}' failed closed: {type(exc).__name__}: {exc}"
                    )
                continue

            if decision is None:
                continue
            if not isinstance(decision, PreCompactDecision):
                raise TypeError(
                    f"PreCompact hook '{entry.name}' must return PreCompactDecision | None, "
                    f"got {type(decision).__name__}"
                )
            if decision.action == "cancel" and not ctx.is_reactive:
                return decision

        return PreCompactDecision.allow()

    async def run_post_compact(self, ctx: PostCompactHookContext) -> PostCompactDecision:
        """链式触发 PostCompact：聚合所有钩子追加的重锚定说明与最新 git 快照。"""
        collected_notes: list[str] = []
        latest_git: str | None = None
        for entry in self._hooks["PostCompact"]:
            try:
                decision = await _invoke_hook(entry.callback, ctx)
            except Exception as exc:
                logger.warning("PostCompact hook %r raised %s: %s", entry.name, type(exc).__name__, exc)
                continue

            if decision is None:
                continue
            if not isinstance(decision, PostCompactDecision):
                raise TypeError(
                    f"PostCompact hook '{entry.name}' must return PostCompactDecision | None, "
                    f"got {type(decision).__name__}"
                )
            if decision.reanchor_notes:
                collected_notes.extend(decision.reanchor_notes)
            if decision.git_snapshot is not None:
                latest_git = decision.git_snapshot

        return PostCompactDecision(
            reanchor_notes=tuple(collected_notes),
            git_snapshot=latest_git,
        )
