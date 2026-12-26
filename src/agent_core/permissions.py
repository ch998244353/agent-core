"""M03-L03: 分层权限审批网关（四道安检门 + 词边界正则 + 交互/非交互路由）。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import re
from typing import Any, Literal

from .hooks import HookManager, PreToolDecision, PreToolHookContext
from .workspace_tools import SandboxViolationError, WorkspaceDeps, WorkspaceSandbox

RiskLevel = Literal["low", "medium", "high"]
McpPolicy = Literal["confirm", "allow", "deny"]

DEFAULT_DENY_COMMAND_PATTERNS: tuple[str, ...] = (
    "rm -rf /",
    "rm -rf /*",
    "sudo",
    "shutdown",
    "reboot",
    "mkfs",
    "dd if=",
    "> /dev/sda",
    "format c:",
)

DEFAULT_DESTRUCTIVE_SUBSTRINGS: tuple[str, ...] = (
    "> /etc/",
    "chmod 777",
    "chown -r /",
    "rd /s /q",
    "del /f /s /q",
)

# 仅匹配命令开头或分隔符（; & | ( ) \n）之后的破坏性动词，避免误杀 remove_prefix / format_str 等普通词
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del|rmdir|rd|erase|format)(?=\s|$|[;&|()])"
)


def contains_destructive_command(command: str) -> bool:
    """判断 Shell 命令是否包含破坏性删除/格式化命令动词。"""
    return bool(DESTRUCTIVE_COMMAND_WORD.search(command))


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """触发人工审批暂停时，对外暴露并落盘到 Checkpoint 的结构化审批请求。"""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    reason: str
    risk_level: RiskLevel = "high"

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "tool_name": self.tool_name,
            "args": dict(self.args),
            "reason": self.reason,
            "risk_level": self.risk_level,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ApprovalRequest:
        return cls(
            tool_call_id=str(data["tool_call_id"]),
            tool_name=str(data["tool_name"]),
            args=dict(data.get("args", {})),
            reason=str(data["reason"]),
            risk_level=data.get("risk_level", "high"),
        )


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """人类审批决议（恢复续跑时按 tool_call_id 传入，也可写入 JSONL 审计）。"""

    approved: bool
    reason: str | None = None
    decided_by: str = "user"

    @classmethod
    def approve(cls, *, reason: str | None = None, decided_by: str = "user") -> ApprovalDecision:
        return cls(approved=True, reason=reason, decided_by=decided_by)

    @classmethod
    def deny(cls, reason: str = "Permission denied by user", *, decided_by: str = "user") -> ApprovalDecision:
        return cls(approved=False, reason=reason, decided_by=decided_by)

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "reason": self.reason,
            "decided_by": self.decided_by,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ApprovalDecision:
        return cls(
            approved=bool(data["approved"]),
            reason=data.get("reason"),
            decided_by=str(data.get("decided_by", "user")),
        )


@dataclass(frozen=True, slots=True)
class PermissionPolicy:
    """不可变权限策略配置。"""

    read_only_tools: frozenset[str] = frozenset({"read_file", "glob_search", "memory_search"})
    approval_required_tools: frozenset[str] = frozenset({"write_file", "edit_file", "run_shell"})
    path_checked_tools: frozenset[str] = frozenset({"read_file", "write_file", "edit_file"})
    deny_command_patterns: tuple[str, ...] = DEFAULT_DENY_COMMAND_PATTERNS
    destructive_substrings: tuple[str, ...] = DEFAULT_DESTRUCTIVE_SUBSTRINGS
    mcp_default_policy: McpPolicy = "confirm"
    mcp_tool_policies: dict[str, McpPolicy] = field(default_factory=dict)
    unknown_tool_policy: McpPolicy = "allow"
    interactive: bool = True


def _resolve_sandbox(ctx: PreToolHookContext, fallback: WorkspaceSandbox | None) -> WorkspaceSandbox | None:
    if isinstance(ctx.deps, WorkspaceDeps):
        return ctx.deps.sandbox
    if isinstance(ctx.deps, WorkspaceSandbox):
        return ctx.deps
    nested = getattr(ctx.deps, "sandbox", None)
    if isinstance(nested, WorkspaceSandbox):
        return nested
    return fallback


def _coerce_decision(raw: Any) -> ApprovalDecision | None:
    if isinstance(raw, ApprovalDecision):
        return raw
    if isinstance(raw, bool):
        return ApprovalDecision.approve() if raw else ApprovalDecision.deny()
    if isinstance(raw, dict) and "approved" in raw:
        return ApprovalDecision.from_dict(raw)
    return None


MemoryMetaResolver = Callable[[str, str], Mapping[str, Any] | None]


class PermissionGateway:
    """四道安检门权限网关：参数防呆 -> 黑名单/越界硬拒 -> 分层规则 -> 审批路由。"""

    def __init__(
        self,
        policy: PermissionPolicy | None = None,
        *,
        sandbox: WorkspaceSandbox | None = None,
        memory_meta_resolver: MemoryMetaResolver | None = None,
    ) -> None:
        self.policy = policy or PermissionPolicy()
        self._fallback_sandbox = sandbox
        self._memory_meta_resolver = memory_meta_resolver

    def set_memory_meta_resolver(self, resolver: MemoryMetaResolver | None) -> None:
        self._memory_meta_resolver = resolver

    @staticmethod
    def _normalize_memory_scope(args: Mapping[str, Any]) -> str | None:
        raw = args.get("scope", "project")
        if raw is None:
            return "project"
        if not isinstance(raw, str):
            return None
        norm = raw.strip().lower()
        return norm if norm in ("project", "global") else None

    def _check_deny_list(self, command: str) -> str | None:
        lowered = command.lower()
        for pattern in self.policy.deny_command_patterns:
            if pattern.lower() in lowered:
                return f"Permission denied: '{pattern}' is on the hard deny list"
        return None

    def _match_approval_rule(self, tool_name: str, args: dict[str, Any]) -> tuple[RiskLevel, str] | None:
        if tool_name == "memory_save":
            scope = self._normalize_memory_scope(args)
            if scope == "global":
                name = str(args.get("name", "")).strip()
                return ("high", f"Saving global long-term memory '{name}' requires approval")
            return None

        if tool_name == "memory_forget":
            scope = self._normalize_memory_scope(args) or "project"
            card_id = str(args.get("id", "")).strip()
            if scope == "global":
                return ("high", f"Forgetting global long-term memory '{card_id}' requires approval")
            if self._memory_meta_resolver is not None and card_id:
                try:
                    meta = self._memory_meta_resolver(card_id, scope)
                except Exception:
                    meta = None
                if meta is not None:
                    if str(meta.get("scope", "")).lower() == "global":
                        return ("high", f"Forgetting global long-term memory '{card_id}' requires approval")
                    if str(meta.get("provenance", "")).lower() == "user_stated":
                        return (
                            "high",
                            f"Forgetting user-stated memory '{card_id}' requires explicit approval",
                        )
            return None

        if tool_name == "run_shell":
            command = str(args.get("command", ""))
            lowered = command.lower()
            if contains_destructive_command(command) or any(
                sub.lower() in lowered for sub in self.policy.destructive_substrings
            ):
                return ("high", f"Potentially destructive shell command: {command}")
            if tool_name in self.policy.approval_required_tools:
                return ("high", f"Shell command requires approval: {command}")
            return None

        if tool_name in self.policy.approval_required_tools:
            target = args.get("path", "")
            detail = f" on '{target}'" if target else ""
            return ("medium", f"Tool '{tool_name}' modifies workspace state{detail}")

        if tool_name.startswith("mcp__"):
            mcp_rule = self.policy.mcp_tool_policies.get(tool_name, self.policy.mcp_default_policy)
            if mcp_rule == "confirm":
                return ("high", f"External MCP tool '{tool_name}' requires approval")
            return None

        if tool_name not in self.policy.read_only_tools and self.policy.unknown_tool_policy == "confirm":
            return ("medium", f"Tool '{tool_name}' requires approval")
        return None

    def evaluate(self, ctx: PreToolHookContext) -> PreToolDecision:
        """对单次工具调用执行四道安检门判定，返回放行、硬拒绝或需人类审批决策。"""
        tool_name = ctx.tool_call.tool_name
        args = ctx.args

        # Gate 0: 关键参数类型防呆（含 memory_save/memory_forget scope 规范化）
        if tool_name == "run_shell":
            command = args.get("command")
            if not isinstance(command, str) or not command.strip():
                return PreToolDecision.deny("Permission denied: shell command must be a non-empty string")
        if tool_name in self.policy.path_checked_tools:
            path = args.get("path")
            if not isinstance(path, str) or not path.strip():
                return PreToolDecision.deny(f"Permission denied: '{tool_name}' requires a valid path string")
        if tool_name in ("memory_save", "memory_forget"):
            norm_scope = self._normalize_memory_scope(args)
            if norm_scope is None:
                return PreToolDecision.deny(
                    f"Permission denied: '{tool_name}' requires scope in ('project', 'global')"
                )
            if args.get("scope") != norm_scope:
                args = {**args, "scope": norm_scope}

        # Gate 1: 硬黑名单与越界路径（绝不允许人工审批绕过）
        if tool_name == "run_shell":
            denied_reason = self._check_deny_list(str(args["command"]))
            if denied_reason is not None:
                return PreToolDecision.deny(denied_reason, metadata={"gate": "deny_list", "risk_level": "high"})

        if tool_name in self.policy.path_checked_tools:
            sandbox = _resolve_sandbox(ctx, self._fallback_sandbox)
            if sandbox is not None:
                try:
                    is_read = tool_name == "read_file"
                    sandbox.resolve_path(
                        str(args["path"]),
                        must_exist=False,
                        mode="read" if is_read else "write",
                        allow_extra_roots=is_read,
                    )
                except SandboxViolationError as exc:
                    return PreToolDecision.deny(
                        f"Permission denied: {exc}",
                        metadata={"gate": "sandbox", "risk_level": "high"},
                    )

        # Gate 2: 只读白名单放行 / MCP 显式策略 / 敏感规则判定
        if tool_name in self.policy.read_only_tools:
            return PreToolDecision.allow()

        if tool_name.startswith("mcp__"):
            mcp_rule = self.policy.mcp_tool_policies.get(tool_name, self.policy.mcp_default_policy)
            if mcp_rule == "deny":
                return PreToolDecision.deny(
                    f"Permission denied: MCP tool '{tool_name}' is disabled by policy",
                    metadata={"gate": "mcp_policy", "risk_level": "high"},
                )
            if mcp_rule == "allow":
                return PreToolDecision.allow()

        if tool_name not in self.policy.approval_required_tools and not tool_name.startswith("mcp__"):
            if self.policy.unknown_tool_policy == "deny":
                return PreToolDecision.deny(
                    f"Permission denied: tool '{tool_name}' is not allowed by policy",
                    metadata={"gate": "unknown_tool", "risk_level": "medium"},
                )

        matched = self._match_approval_rule(tool_name, args)
        if matched is None:
            return PreToolDecision.allow()

        # Gate 3: 查找已有审批决议，或按交互/非交互模式分流
        risk_level, reason = matched
        existing = _coerce_decision(ctx.approval_decisions.get(ctx.tool_call.tool_call_id))
        if existing is not None:
            if existing.approved:
                return PreToolDecision.allow()
            return PreToolDecision.deny(
                existing.reason or f"Permission denied by {existing.decided_by}",
                metadata={"gate": "approval_denied", "risk_level": risk_level},
            )

        if not self.policy.interactive:
            return PreToolDecision.deny(
                f"Permission denied: interactive approval is unavailable for '{tool_name}' ({reason})",
                metadata={"gate": "non_interactive_fail_closed", "risk_level": risk_level},
            )

        req = ApprovalRequest(
            tool_call_id=ctx.tool_call.tool_call_id,
            tool_name=tool_name,
            args=dict(args),
            reason=reason,
            risk_level=risk_level,
        )
        return PreToolDecision.require_approval(
            reason,
            metadata={"approval_request": req.to_dict(), "risk_level": risk_level},
        )


def install_permission_hook(
    hooks: HookManager,
    gateway: PermissionGateway,
    *,
    priority: int = 10,
) -> None:
    """将权限网关以高优先级 + fail_closed=True 注册为标准 PreToolUse 钩子。"""
    hooks.on_pre_tool(
        gateway.evaluate,
        name="permission_gateway",
        priority=priority,
        fail_closed=True,
    )
