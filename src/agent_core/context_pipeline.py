"""L7 薄上下文编排层（ContextPipeline）：统一串联记忆召回、静动组装、预算估算、多阶压缩与树状持久化。

核心设计契约（对照 02 第七节）：
- 动态解析 `prompt_builder_provider()`，永不在构造函数中冻结旧引用（保障 `agent_harness` 覆盖基线 PromptBuilder 生效）；
- 6 个显式生命周期钩子：
  1. `before_turn`：惰性冷缓存检测、短句门控被动 Top-3 召回、Turn-1/压缩后偏好置顶、模型切换 `<model_switch>` 增量与无污染 `runtime_delta` 拆分；
  2. `before_model_call`：工具摘要指纹、量化批次遮蔽、宽滞回 Tier 4 压缩、持久化 `context_edit`/`compaction`、输出预算探测与 `prompt_cache_key` 装配；
  3. `on_tool_feedback`：入口 Tier 1 落盘与并行批次总预算限流（在追加 JSONL 之前执行，关闭 B7 Steering 漏检）；
  4. `on_context_overflow`：3 级反应式紧急溢出兜底并落盘防重启复活；
  5. `on_step_completed`：在 `len(sent_messages)` 处锚定 `TokenBudgetEstimator` 并记入 `RunBudget` 前台账本；
  6. `after_turn`：严格仅在 `stop_reason == "completed"` 时调度单飞后台记忆提取。
- 提供纯函数 `extract_reanchor_facts()`（零 LLM 成本）与可观测诊断快照 `ContextDiagnostics`。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json
import re
import time
from typing import Any

from .budget import RunBudget
from .compaction import CompactionOutcome, ContextCompactor, estimate_messages_chars
from .events import CompactionEvent
from .hooks import HookManager
from .memory import (
    MemoryBackgroundRunner,
    MemoryService,
    MemoryStore,
    ScopedMemoryPolicy,
    render_passive_memory_block,
    render_pinned_preferences_block,
)
from .messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    tool_return_text,
)
from .models.base import (
    ModelProvider,
    ModelSettings,
    ModelSlots,
    ToolSchema,
    fit_output_tokens,
)
from .prompt_builder import DynamicPromptContext, PromptBuilder, PromptSection
from .redaction import redact_secrets, strip_invisible_and_bidi
from .session import JsonlSessionStore
from .token_budget import (
    TokenBudgetEstimator,
    TokenBudgetSnapshot,
    estimate_message_tokens,
    estimate_messages_tokens,
)
from .transcript_invariants import post_compaction_window

_EXIT_CODE_RE = re.compile(r"\[exit_code=(\d+)\]")


def _sha256_short(text: str) -> str:
    if not text:
        return ""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def compute_tools_digest(tools: Sequence[ToolSchema]) -> str:
    """计算工具 Schema 列表的确定性内容指纹（配合 sort_by_name=True 稳定 KV Cache）。"""
    if not tools:
        return ""
    h = hashlib.sha256()
    for t in tools:
        h.update(t.name.encode("utf-8"))
        h.update(b"\x00")
        h.update(t.description.encode("utf-8"))
        h.update(b"\x00")
        h.update(json.dumps(t.parameters, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _extract_user_query_text(request: ModelRequest | None) -> str:
    if request is None:
        return ""
    chunks = [
        p.content.strip()
        for p in request.parts
        if isinstance(p, TextPart) and p.content.strip()
    ]
    return "\n".join(chunks)


def extract_reanchor_facts(
    prev_compaction_details: Mapping[str, Any] | None,
    messages: Sequence[ModelMessage],
    *,
    todo_manager: Any | None = None,
    task_store: Any | None = None,
) -> dict[str, Any]:
    """零 LLM 成本纯函数：从上轮压缩记录 + 压缩后消息窗口 + Todo/Task 提炼精确防遗忘事实。"""
    prev = prev_compaction_details or {}
    modified_files: list[str] = [
        redact_secrets(strip_invisible_and_bidi(str(p)))
        for p in (prev.get("modified_files") or ())
        if str(p).strip()
    ]
    seen_files: set[str] = set(modified_files)

    failed_commands: list[str] = [
        redact_secrets(strip_invisible_and_bidi(str(cmd)))
        for cmd in (prev.get("failed_commands") or ())
        if str(cmd).strip()
    ]
    seen_failed: set[str] = set(failed_commands)

    window = post_compaction_window(messages)
    calls_by_id: dict[str, ToolCallPart] = {}
    for msg in window:
        if isinstance(msg, ModelResponse):
            for tc in msg.tool_calls:
                calls_by_id[tc.tool_call_id] = tc
        elif isinstance(msg, ModelRequest):
            for part in msg.parts:
                if not isinstance(part, ToolReturnPart):
                    continue
                tc = calls_by_id.get(part.tool_call_id)
                args = tc.args if tc is not None else {}
                if part.tool_name in ("edit_file", "write_file") and not part.is_error:
                    raw_path = str(args.get("path") or "").strip().replace("\\", "/")
                    safe_path = redact_secrets(strip_invisible_and_bidi(raw_path))
                    if safe_path and safe_path not in seen_files:
                        seen_files.add(safe_path)
                        modified_files.append(safe_path)
                elif part.tool_name == "run_shell":
                    out_txt = tool_return_text(part)
                    m_exit = _EXIT_CODE_RE.search(out_txt)
                    exit_code = int(m_exit.group(1)) if m_exit else (1 if part.is_error else 0)
                    if exit_code != 0:
                        cmd = str(args.get("command") or "").strip()
                        safe_cmd = redact_secrets(strip_invisible_and_bidi(cmd))[:100]
                        entry = f"{safe_cmd} (exit={exit_code})" if safe_cmd else f"run_shell (exit={exit_code})"
                        if entry not in seen_failed:
                            seen_failed.add(entry)
                            failed_commands.append(entry)

    active_todos: list[str] = []
    if todo_manager is not None:
        raw_items = getattr(todo_manager, "items", None)
        if callable(raw_items):
            raw_items = raw_items()
        if isinstance(raw_items, Sequence):
            for item in raw_items:
                status = getattr(item, "status", None) or (
                    item.get("status") if isinstance(item, Mapping) else None
                )
                content = getattr(item, "content", None) or (
                    item.get("content") if isinstance(item, Mapping) else None
                )
                if status in ("pending", "in_progress") and content:
                    safe_todo = redact_secrets(strip_invisible_and_bidi(str(content)))[:160]
                    active_todos.append(f"[{status}] {safe_todo}")

    if task_store is not None and hasattr(task_store, "list_tasks"):
        try:
            for t in task_store.list_tasks():
                t_status = getattr(t, "status", "")
                if t_status in ("pending", "in_progress"):
                    subj = redact_secrets(strip_invisible_and_bidi(str(getattr(t, "subject", ""))))[:120]
                    tid = getattr(t, "id", "")
                    if subj:
                        active_todos.append(f"[task:{tid}/{t_status}] {subj}")
        except Exception:
            pass

    details: dict[str, Any] = {}
    if modified_files:
        details["modified_files"] = modified_files[-24:]
    if failed_commands:
        details["failed_commands"] = failed_commands[-8:]
    if active_todos:
        details["active_todos"] = active_todos[:12]
    return details


@dataclass(frozen=True, slots=True)
class ContextDiagnostics:
    """面向 `/context` 与 `GET /api/sessions/{sid}` 的 17 字段标准上下文诊断快照。"""

    model: str
    context_window: int
    output_reserve_tokens: int
    usable_tokens: int
    measured_input_tokens: int
    unmeasured_est_tokens: int
    total_estimated_tokens: int
    fill_ratio: float
    anchor_valid: bool
    fixed_overhead_tokens: int
    fixed_overhead_warning: bool
    reclaimable_tokens: int
    masked_tool_count: int
    compaction_count: int
    foreground_usage: dict[str, Any]
    background_usage: dict[str, Any]
    cache_hit_ratio: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "context_window": self.context_window,
            "output_reserve_tokens": self.output_reserve_tokens,
            "usable_tokens": self.usable_tokens,
            "measured_input_tokens": self.measured_input_tokens,
            "unmeasured_est_tokens": self.unmeasured_est_tokens,
            "total_estimated_tokens": self.total_estimated_tokens,
            "fill_ratio": round(self.fill_ratio, 4),
            "anchor_valid": self.anchor_valid,
            "fixed_overhead_tokens": self.fixed_overhead_tokens,
            "fixed_overhead_warning": self.fixed_overhead_warning,
            "reclaimable_tokens": self.reclaimable_tokens,
            "masked_tool_count": self.masked_tool_count,
            "compaction_count": self.compaction_count,
            "foreground_usage": dict(self.foreground_usage),
            "background_usage": dict(self.background_usage),
            "cache_hit_ratio": (
                round(self.cache_hit_ratio, 4) if self.cache_hit_ratio is not None else None
            ),
        }


@dataclass(frozen=True, slots=True)
class TurnPrepResult:
    """`before_turn` 钩子返回值：分离模型推理视图与纯净持久化请求（彻底根治 B10）。"""

    model_messages: list[ModelMessage]
    clean_user_request: ModelRequest | None
    runtime_delta: str | None


@dataclass(frozen=True, slots=True)
class ModelCallPrepResult:
    """`before_model_call` 钩子返回值（含输出拟合直传字段）。"""

    messages: list[ModelMessage]
    settings: ModelSettings
    compaction_event: CompactionEvent | None = None
    input_token_estimate: tuple[int, int] | None = None
    context_window_override: int | None = None


@dataclass(frozen=True, slots=True)
class ToolFeedbackResult:
    """`on_tool_feedback` 钩子返回值：入口 Tier 1 落盘瘦身后的工具回执。"""

    feedback_msg: ModelRequest
    compaction_event: CompactionEvent | None = None


@dataclass(frozen=True, slots=True)
class OverflowResult:
    """`on_context_overflow` 钩子返回值：3 级反应式紧急溢出恢复后的消息列表。"""

    messages: list[ModelMessage]
    compaction_event: CompactionEvent | None = None


class ContextPipeline:
    """薄上下文编排层（L7）：统一协调静动提示词、长期记忆、Token 预算、五阶压缩与树状账本。"""

    def __init__(
        self,
        *,
        prompt_builder: PromptBuilder | None = None,
        prompt_builder_provider: Callable[[], PromptBuilder | None] | None = None,
        dynamic_context_provider: Callable[[], DynamicPromptContext | None] | None = None,
        compactor: ContextCompactor | None = None,
        token_budget: TokenBudgetEstimator | None = None,
        memory_service: MemoryService | None = None,
        memory_policy_provider: Callable[[], ScopedMemoryPolicy] | None = None,
        legacy_memory_store: MemoryStore | None = None,
        legacy_memory_runner: MemoryBackgroundRunner | None = None,
        legacy_memory_model: ModelProvider | ModelSlots | None = None,
        session_store: JsonlSessionStore | None = None,
        run_budget: RunBudget | None = None,
        todo_manager: Any | None = None,
        task_store: Any | None = None,
        session_id: str = "",
        cache_key_prefix: str = "",
        workspace_trusted: bool | None = None,
        project_instructions_meta: Mapping[str, Any] | None = None,
        session_idle_ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._static_prompt_builder = prompt_builder
        self._prompt_builder_provider = prompt_builder_provider
        self._dynamic_context_provider = dynamic_context_provider
        self._compactor = compactor
        self._token_budget = token_budget
        self._memory_service = memory_service
        self._memory_policy_provider = memory_policy_provider
        self._legacy_memory_store = legacy_memory_store
        self._legacy_memory_runner = legacy_memory_runner
        self._legacy_memory_model = legacy_memory_model
        self._session_store = session_store
        self._run_budget = run_budget
        self._todo_manager = todo_manager
        self._task_store = task_store
        self._session_id = session_id
        self._cache_key_prefix = cache_key_prefix
        self._workspace_trusted = workspace_trusted
        self._project_instructions_meta = dict(project_instructions_meta or {})
        self._session_idle_ttl_seconds = session_idle_ttl_seconds
        self._clock = clock

        self._last_model_name: str | None = None
        self._last_step_completed_at: float | None = None
        self._cold_cache_compact_next: bool = False
        self._just_compacted: bool = False
        self._turn_count: int = 0
        self._last_compaction_summary: str = ""
        self._last_compaction_details: dict[str, Any] = {}
        self._last_provider_name: str = ""
        self._last_system_hash: str = ""
        self._last_tools_digest: str = ""

    @property
    def token_budget(self) -> TokenBudgetEstimator | None:
        return self._token_budget

    @property
    def run_budget(self) -> RunBudget | None:
        return self._run_budget

    @property
    def compactor(self) -> ContextCompactor | None:
        return self._compactor

    def _resolve_prompt_builder(self) -> PromptBuilder | None:
        if self._prompt_builder_provider is not None:
            return self._prompt_builder_provider()
        return self._static_prompt_builder

    def _resolve_memory_policy(self) -> ScopedMemoryPolicy:
        if self._memory_policy_provider is not None:
            return self._memory_policy_provider()
        return ScopedMemoryPolicy()

    def is_session_idle_expired(self) -> bool:
        """判断当前会话距离上次模型步完成是否已超过服务端 KV-Cache 有效期。"""
        if self._last_step_completed_at is None or self._session_idle_ttl_seconds <= 0:
            return False
        return (self._clock() - self._last_step_completed_at) >= self._session_idle_ttl_seconds

    def reset_for_branch_or_clear(self) -> None:
        """在 /clear、/fork、/rewind 后重置预算器锚点与压缩状态缓存。"""
        if self._token_budget is not None:
            self._token_budget.reset()
        self._last_compaction_summary = ""
        self._last_compaction_details = {}
        self._just_compacted = False
        self._cold_cache_compact_next = False
        self._last_step_completed_at = None

    def _aligned_entry_ids(self, messages: Sequence[ModelMessage]) -> tuple[str | None, ...] | None:
        if self._session_store is None:
            return None
        try:
            snap = self._session_store.load()
            eids = snap.model_message_entry_ids
            if len(eids) == len(messages):
                return eids
        except Exception:
            pass
        return None

    def _persist_compaction_outcome(self, outcome: CompactionOutcome) -> str | None:
        """将 V2 产生的 context_edit 与 compaction 节点持久化到树状 JSONL，并同步状态。"""
        entry_id: str | None = None
        if self._session_store is not None:
            if outcome.context_edit_record is not None:
                self._session_store.append_context_edit(
                    masked_replacements=outcome.context_edit_record.get("masked_replacements", {}),
                    stripped_thinking_before_entry_id=outcome.context_edit_record.get(
                        "stripped_thinking_before_entry_id"
                    ),
                    watermark_entry_id=outcome.context_edit_record.get("watermark_entry_id"),
                )
            if outcome.compaction_record is not None:
                rec = outcome.compaction_record
                entry_id = self._session_store.append_compaction(
                    summary=str(rec.get("summary") or ""),
                    first_kept_entry_id=rec.get("first_kept_entry_id"),
                    tokens_before=rec.get("tokens_before"),
                    tokens_after=rec.get("tokens_after"),
                    details=rec.get("details"),
                    active_request=str(rec.get("active_request") or ""),
                    transcript_path=rec.get("transcript_path"),
                    label=str(rec.get("label") or "Compacted"),
                    reactive=bool(rec.get("reactive", False)),
                )
        if outcome.compaction_record is not None:
            self._last_compaction_summary = str(outcome.compaction_record.get("summary") or "")
            self._last_compaction_details = dict(outcome.compaction_record.get("details") or {})
            self._just_compacted = True
        if self._token_budget is not None and outcome.changed:
            self._token_budget.invalidate_anchor(invalidate_fixed_overhead=False)
        return entry_id

    def _make_pre_compact_drain(
        self,
        messages: Sequence[ModelMessage],
        entry_ids: Sequence[str | None] | None,
    ) -> Callable[[str | None], Any] | None:
        if self._memory_service is None:
            return None
        sid = self._session_id or (self._session_store.session_id if self._session_store is not None else "default")

        async def _drain(cut_entry_id: str | None) -> bool:
            assert self._memory_service is not None
            display_msgs: Sequence[ModelMessage] = messages
            display_eids: Sequence[str] | None = None
            if self._session_store is not None:
                try:
                    snap = self._session_store.load()
                    if snap.messages:
                        display_msgs = snap.messages
                        display_eids = snap.message_entry_ids
                except Exception:
                    pass
            elif entry_ids is not None:
                display_eids = tuple(e for e in entry_ids if e is not None)
            return await self._memory_service.drain_up_to(
                sid,
                cut_entry_id,
                messages=display_msgs,
                entry_ids=display_eids,
                policy=self._resolve_memory_policy(),
                timeout=10.0,
                budget=self._run_budget,
            )

        return _drain

    # ------------------------------------------------------------------
    # Hook 1: before_turn
    # ------------------------------------------------------------------

    async def before_turn(
        self,
        messages: Sequence[ModelMessage],
        *,
        model_name: str = "",
        dynamic_context: DynamicPromptContext | None = None,
        resuming: bool = False,
    ) -> TurnPrepResult:
        """回合前钩子：冷缓存探测、被动记忆与偏好置顶、模型切换增量与纯净请求拆分。"""
        working = list(messages)
        if not working:
            return TurnPrepResult(model_messages=[], clean_user_request=None, runtime_delta=None)

        if not resuming:
            self._turn_count += 1

        # 1) 惰性冷缓存压缩检查（5 行核心逻辑：缓存已过 TTL 且填充 >= 50% 则顺势下调当轮触发阈值）
        if not resuming and self.is_session_idle_expired() and self._token_budget is not None:
            quick_snap = self._token_budget.estimate(working, model=model_name)
            if quick_snap.fill_ratio >= 0.50:
                self._cold_cache_compact_next = True

        # 2) 动态解析 PromptBuilder 并锁定静态系统前缀（首次写 session_meta，后续复用冻结值）
        pb = self._resolve_prompt_builder()
        first_req_idx = next((i for i, m in enumerate(working) if isinstance(m, ModelRequest)), None)
        if first_req_idx is not None:
            first_req = working[first_req_idx]
            assert isinstance(first_req, ModelRequest)
            if not first_req.system_prompt:
                frozen_sys: str | None = None
                if self._session_store is not None and self._session_store.system_prompt:
                    frozen_sys = self._session_store.system_prompt
                elif pb is not None:
                    frozen_sys = pb.build_static_system_prompt()
                if frozen_sys:
                    working[first_req_idx] = ModelRequest(
                        parts=first_req.parts,
                        system_prompt=frozen_sys,
                    )
                    if self._session_store is not None and self._session_store.root_entry_id is None:
                        self._session_store.ensure_session_meta(
                            system_prompt=frozen_sys,
                            workspace_trusted=self._workspace_trusted,
                            project_instructions=self._project_instructions_meta or None,
                        )

        clean_user_request: ModelRequest | None = None
        if not resuming and isinstance(working[-1], ModelRequest):
            clean_user_request = working[-1]

        if resuming:
            return TurnPrepResult(
                model_messages=working,
                clean_user_request=None,
                runtime_delta=None,
            )

        # 3) 汇总动态上下文（外部提供 + L3 被动召回 + Turn-1/压缩后偏好置顶 + 模型切换增量）
        base_dyn = (
            dynamic_context
            if dynamic_context is not None
            else (self._dynamic_context_provider() if self._dynamic_context_provider is not None else None)
        )
        mem_catalog = base_dyn.memory_catalog if base_dyn is not None else ""
        recalled_blocks: list[str] = []
        if base_dyn is not None and base_dyn.recalled_memories.strip():
            recalled_blocks.append(base_dyn.recalled_memories.strip())

        if self._memory_service is not None:
            policy = self._resolve_memory_policy()
            # Turn-1 或刚完成压缩后，置顶 user_stated 偏好（<=300 字符）
            if self._turn_count == 1 or self._just_compacted:
                try:
                    pref_hits, _ = await self._memory_service.recall(
                        "",
                        policy=policy,
                        mode="explicit",
                        kind="preference",
                        include_history=False,
                        limit=10,
                        budget=self._run_budget,
                    )
                    pinned_cards = [
                        h.card for h in pref_hits if h.card.provenance == "user_stated"
                    ][:5]
                    pinned_block = render_pinned_preferences_block(pinned_cards, max_chars=300)
                    if pinned_block:
                        recalled_blocks.append(pinned_block)
                except Exception:
                    pass
                self._just_compacted = False

            # 回合前短句门控被动 Top-3 召回
            user_query = _extract_user_query_text(clean_user_request)
            if user_query:
                try:
                    hits, _ = await self._memory_service.recall(
                        user_query,
                        policy=policy,
                        mode="passive",
                        limit=3,
                        budget=self._run_budget,
                    )
                    passive_block = render_passive_memory_block(hits)
                    if passive_block:
                        recalled_blocks.append(passive_block)
                except Exception:
                    pass
        elif self._legacy_memory_store is not None:
            if not mem_catalog:
                mem_catalog = self._legacy_memory_store.read_index()
            if not recalled_blocks:
                legacy_rec = await self._legacy_memory_store.load_memories(
                    working,
                    model=self._legacy_memory_model,
                )
                if legacy_rec:
                    recalled_blocks.append(legacy_rec)

        extra_sections: list[PromptSection] = list(base_dyn.extra_sections) if base_dyn is not None else []
        eff_model = model_name.strip()
        if eff_model and self._last_model_name and eff_model != self._last_model_name:
            extra_sections.append(
                PromptSection(
                    title="Model transition",
                    content=(
                        f'<model_switch from="{self._last_model_name}" to="{eff_model}">'
                        "Model switched for this turn; continue seamlessly from the current state."
                        "</model_switch>"
                    ),
                )
            )
            if self._token_budget is not None:
                self._token_budget.invalidate_anchor(invalidate_fixed_overhead=True)
        if eff_model:
            self._last_model_name = eff_model

        effective_dyn = DynamicPromptContext(
            current_time=base_dyn.current_time if base_dyn is not None else None,
            memory_catalog=mem_catalog,
            recalled_memories="\n".join(recalled_blocks),
            mcp_servers=base_dyn.mcp_servers if base_dyn is not None else (),
            extra_sections=tuple(extra_sections),
        )

        runtime_delta: str | None = None
        if not effective_dyn.is_empty:
            runtime_delta = (
                pb.build_runtime_delta(effective_dyn)
                if pb is not None
                else (PromptBuilder.render_dynamic_context(effective_dyn) or None)
            )

        # 4) 仅在模型内存视图最后一条请求追加 runtime_delta；clean_user_request 始终保持零污染
        if runtime_delta and clean_user_request is not None:
            working[-1] = ModelRequest(
                parts=(*clean_user_request.parts, TextPart(content=runtime_delta)),
                system_prompt=clean_user_request.system_prompt,
            )

        return TurnPrepResult(
            model_messages=working,
            clean_user_request=clean_user_request,
            runtime_delta=runtime_delta,
        )

    # ------------------------------------------------------------------
    # Hook 2: before_model_call
    # ------------------------------------------------------------------

    async def before_model_call(
        self,
        messages: Sequence[ModelMessage],
        *,
        step: int,
        tools: Sequence[ToolSchema],
        settings: ModelSettings,
        active_request: str,
        model_name: str = "",
        provider_name: str = "",
        hooks: HookManager | None = None,
        run_id: str = "",
        deps: Any = None,
    ) -> ModelCallPrepResult:
        """发模型前钩子：稳定缓存键、预算估算、量化批次遮蔽、宽滞回 Tier 4 与树状持久化。"""
        working = list(messages)
        eff_settings = settings
        if eff_settings.prompt_cache_key is None and self._cache_key_prefix:
            eff_settings = replace(eff_settings, prompt_cache_key=self._cache_key_prefix[:64])

        sys_prompt = (
            working[0].system_prompt
            if (working and isinstance(working[0], ModelRequest) and working[0].system_prompt)
            else ""
        )
        sys_hash = _sha256_short(sys_prompt)
        tools_digest = compute_tools_digest(tools)
        self._last_provider_name = provider_name
        self._last_system_hash = sys_hash
        self._last_tools_digest = tools_digest

        compaction_event: CompactionEvent | None = None
        snap: TokenBudgetSnapshot | None = None

        if self._token_budget is not None:
            snap = self._token_budget.estimate(
                working,
                model=model_name,
                provider=provider_name,
                system_hash=sys_hash,
                tools_digest=tools_digest,
                tools=tools,
            )

        if self._compactor is not None:
            use_v2 = self._token_budget is not None and self._compactor.token_budget_estimator is not None
            if use_v2:
                assert self._token_budget is not None and snap is not None
                before_msgs = len(working)
                before_chars = estimate_messages_chars(working)
                before_tokens = snap.total_estimated_tokens
                tiers_applied: list[str] = []
                transcript_paths: list[str] = []
                entry_ids = self._aligned_entry_ids(working)

                # 2a) V2 量化批次遮蔽（>= 60% 触发）
                if snap.fill_ratio >= self._compactor.config.mask_trigger_ratio:
                    masked_msgs, edit_record = self._compactor.quantized_mask_v2(
                        working,
                        entry_ids=entry_ids,
                        usable_tokens=snap.usable_tokens,
                        total_tokens=snap.total_estimated_tokens,
                    )
                    if edit_record is not None:
                        working = masked_msgs
                        tiers_applied.append("quantized_mask_v2")
                        if self._session_store is not None:
                            self._session_store.append_context_edit(
                                masked_replacements=edit_record.get("masked_replacements", {}),
                                stripped_thinking_before_entry_id=edit_record.get(
                                    "stripped_thinking_before_entry_id"
                                ),
                                watermark_entry_id=edit_record.get("watermark_entry_id"),
                            )
                        self._token_budget.invalidate_anchor(invalidate_fixed_overhead=False)
                        snap = self._token_budget.estimate(
                            working,
                            model=model_name,
                            provider=provider_name,
                            system_hash=sys_hash,
                            tools_digest=tools_digest,
                            tools=tools,
                        )
                        entry_ids = self._aligned_entry_ids(working)

                # 2b) 宽滞回 Tier 4（常规 80% / 冷缓存 50% / 剩余输出空间 < 256）
                trigger_ratio = (
                    0.50
                    if self._cold_cache_compact_next
                    else self._compactor.config.proactive_trigger_ratio
                )
                self._cold_cache_compact_next = False

                _, room = fit_output_tokens(
                    context_window=snap.context_window,
                    measured_input=snap.measured_input_tokens,
                    unmeasured_est=snap.unmeasured_est_tokens,
                    requested=eff_settings.max_tokens,
                    required=False,
                )
                needs_tier4 = (
                    TokenBudgetEstimator.should_trigger_proactive_compaction(
                        snap, trigger_ratio=trigger_ratio
                    )
                    or (room < 256 and snap.reclaimable_tokens >= 512)
                )
                if needs_tier4:
                    outcome = await self._compactor.compact_v2(
                        working,
                        entry_ids=entry_ids,
                        usable_tokens=snap.usable_tokens,
                        active_request=active_request,
                        previous_summary=self._last_compaction_summary,
                        hooks=hooks,
                        run_id=run_id,
                        step=step,
                        reactive=False,
                        pre_compact_drain=self._make_pre_compact_drain(working, entry_ids),
                        reanchor_facts_provider=lambda msgs: extract_reanchor_facts(
                            self._last_compaction_details,
                            msgs,
                            todo_manager=self._todo_manager,
                            task_store=self._task_store,
                        ),
                        budget=self._run_budget,
                        deps=deps,
                    )
                    if outcome.changed:
                        working = list(outcome.messages)
                        tiers_applied.extend(outcome.tiers_applied)
                        transcript_paths.extend(str(p) for p in outcome.transcript_paths)
                        self._persist_compaction_outcome(outcome)
                        snap = self._token_budget.estimate(
                            working,
                            model=model_name,
                            provider=provider_name,
                            system_hash=sys_hash,
                            tools_digest=tools_digest,
                            tools=tools,
                        )

                if tiers_applied:
                    compaction_event = CompactionEvent(
                        step=step,
                        tiers_applied=tuple(tiers_applied),
                        before_messages=before_msgs,
                        after_messages=len(working),
                        before_chars=before_chars,
                        after_chars=estimate_messages_chars(working),
                        transcript_paths=tuple(transcript_paths),
                        reactive=False,
                        before_tokens=before_tokens,
                        after_tokens=snap.total_estimated_tokens,
                    )
            else:
                # 遗留字符模式完全兼容
                outcome = await self._compactor.prepare(
                    working,
                    active_request=active_request,
                )
                if outcome.changed:
                    working = list(outcome.messages)
                    compaction_event = CompactionEvent(
                        step=step,
                        tiers_applied=outcome.tiers_applied,
                        before_messages=outcome.before_messages,
                        after_messages=outcome.after_messages,
                        before_chars=outcome.before_chars,
                        after_chars=outcome.after_chars,
                        transcript_paths=tuple(str(p) for p in outcome.transcript_paths),
                        reactive=False,
                        before_tokens=outcome.before_tokens,
                        after_tokens=outcome.after_tokens,
                    )

        return ModelCallPrepResult(
            messages=working,
            settings=eff_settings,
            compaction_event=compaction_event,
            input_token_estimate=snap.input_token_estimate if snap is not None else None,
            context_window_override=(
                self._token_budget.context_window_override if self._token_budget is not None else None
            ),
        )

    # ------------------------------------------------------------------
    # Hook 3: on_tool_feedback（入口 Tier 1，早于 JSONL 落盘，关闭 B7 Steering）
    # ------------------------------------------------------------------

    def on_tool_feedback(
        self,
        feedback_msg: ModelRequest,
        *,
        step: int,
        model_name: str = "",
    ) -> ToolFeedbackResult:
        """工具回执刚生成时立刻执行入口 Tier 1 落盘瘦身与单批上限裁切（早于持久化与 Steering）。"""
        if self._compactor is None:
            return ToolFeedbackResult(feedback_msg=feedback_msg, compaction_event=None)

        usable_tokens = (
            self._token_budget.resolve_window(model_name)[2]
            if self._token_budget is not None
            else 128_000
        )
        before_chars = estimate_messages_chars([feedback_msg])
        before_tokens = estimate_message_tokens(feedback_msg)
        shrunk, changed = self._compactor.ingest_tool_feedback(
            feedback_msg,
            usable_tokens=usable_tokens,
        )
        if not changed:
            return ToolFeedbackResult(feedback_msg=feedback_msg, compaction_event=None)

        ev = CompactionEvent(
            step=step,
            tiers_applied=("ingest_tool_feedback",),
            before_messages=1,
            after_messages=1,
            before_chars=before_chars,
            after_chars=estimate_messages_chars([shrunk]),
            reactive=False,
            before_tokens=before_tokens,
            after_tokens=estimate_message_tokens(shrunk),
        )
        return ToolFeedbackResult(feedback_msg=shrunk, compaction_event=ev)

    # ------------------------------------------------------------------
    # Hook 4: on_context_overflow（3 级紧急溢出兜底）
    # ------------------------------------------------------------------

    async def on_context_overflow(
        self,
        messages: Sequence[ModelMessage],
        *,
        step: int,
        active_request: str,
        model_name: str = "",
        hooks: HookManager | None = None,
        run_id: str = "",
        deps: Any = None,
    ) -> OverflowResult:
        """捕获 ContextLengthExceededError 后执行 3 级反应式紧急溢出恢复并落盘。"""
        if self._compactor is None:
            return OverflowResult(messages=list(messages), compaction_event=None)

        if self._token_budget is not None and self._compactor.token_budget_estimator is not None:
            _, _, usable = self._token_budget.resolve_window(model_name)
            entry_ids = self._aligned_entry_ids(messages)
            outcome = await self._compactor.reactive_overflow_v2(
                messages,
                entry_ids=entry_ids,
                usable_tokens=usable,
                active_request=active_request,
                previous_summary=self._last_compaction_summary,
                hooks=hooks,
                run_id=run_id,
                step=step,
                pre_compact_drain=self._make_pre_compact_drain(messages, entry_ids),
                reanchor_facts_provider=lambda msgs: extract_reanchor_facts(
                    self._last_compaction_details,
                    msgs,
                    todo_manager=self._todo_manager,
                    task_store=self._task_store,
                ),
                budget=self._run_budget,
                deps=deps,
            )
            self._persist_compaction_outcome(outcome)
            ev = CompactionEvent(
                step=step,
                tiers_applied=outcome.tiers_applied or ("reactive_compact_v2",),
                before_messages=outcome.before_messages,
                after_messages=outcome.after_messages,
                before_chars=outcome.before_chars,
                after_chars=outcome.after_chars,
                transcript_paths=tuple(str(p) for p in outcome.transcript_paths),
                reactive=True,
                before_tokens=outcome.before_tokens,
                after_tokens=outcome.after_tokens,
            )
            return OverflowResult(messages=list(outcome.messages), compaction_event=ev)

        # 遗留字符模式反应式压缩回退
        before_msgs = len(messages)
        before_ch = estimate_messages_chars(messages)
        compacted, reactive_path = await self._compactor.reactive_compact(
            messages,
            active_request=active_request,
        )
        ev = CompactionEvent(
            step=step,
            tiers_applied=("reactive_compact",),
            before_messages=before_msgs,
            after_messages=len(compacted),
            before_chars=before_ch,
            after_chars=estimate_messages_chars(compacted),
            transcript_paths=(str(reactive_path),),
            reactive=True,
        )
        return OverflowResult(messages=list(compacted), compaction_event=ev)

    # ------------------------------------------------------------------
    # Hook 5: on_step_completed
    # ------------------------------------------------------------------

    def on_step_completed(
        self,
        sent_messages: Sequence[ModelMessage],
        response: ModelResponse,
        *,
        model_name: str = "",
        provider_name: str = "",
        tools_digest: str = "",
        record_budget: bool = True,
    ) -> None:
        """模型步完成后刷新冷缓存时钟、记入前台账本并在 len(sent_messages) 锚定预算器。"""
        self._last_step_completed_at = self._clock()
        if record_budget and self._run_budget is not None:
            self._run_budget.record_foreground(response.usage)
        if (
            self._token_budget is not None
            and response.state == "complete"
            and response.usage.input_tokens > 0
        ):
            sys_prompt = (
                sent_messages[0].system_prompt
                if (sent_messages and isinstance(sent_messages[0], ModelRequest) and sent_messages[0].system_prompt)
                else ""
            )
            self._token_budget.record_measured(
                response.usage,
                sent_messages=sent_messages,
                provider=provider_name or self._last_provider_name,
                model=model_name or (self._last_model_name or ""),
                system_hash=_sha256_short(sys_prompt),
                tools_digest=tools_digest or self._last_tools_digest,
            )

    # ------------------------------------------------------------------
    # Hook 6: after_turn
    # ------------------------------------------------------------------

    def after_turn(
        self,
        stop_reason: str,
        *,
        session_id: str = "",
        messages: Sequence[ModelMessage] = (),
        entry_ids: Sequence[str] = (),
        run_budget: RunBudget | None = None,
    ) -> None:
        """回合结束钩子：严格仅在 stop_reason=='completed' 时调度后台记忆提取。"""
        if stop_reason != "completed":
            return
        if self._memory_service is not None:
            sid = session_id or self._session_id or (
                self._session_store.session_id if self._session_store is not None else "default"
            )
            display_msgs: Sequence[ModelMessage] = messages
            display_eids: Sequence[str] | None = entry_ids or None
            if self._session_store is not None:
                try:
                    snap = self._session_store.load()
                    if snap.messages:
                        display_msgs = snap.messages
                        display_eids = snap.message_entry_ids
                except Exception:
                    pass
            self._memory_service.schedule_extract(
                sid,
                messages=display_msgs,
                entry_ids=display_eids,
                policy=self._resolve_memory_policy(),
                budget=run_budget or self._run_budget,
            )
        elif self._legacy_memory_runner is not None:
            self._legacy_memory_runner.schedule_extract_and_consolidate(
                messages,
                model=self._legacy_memory_model,
            )

    # ------------------------------------------------------------------
    # 手动压缩（供 CLI /compact 与 Web POST /compact）与可观测诊断
    # ------------------------------------------------------------------

    async def manual_compact(
        self,
        messages: Sequence[ModelMessage],
        *,
        model_name: str = "",
        instructions: str = "",
        hooks: HookManager | None = None,
        run_id: str = "",
        deps: Any = None,
    ) -> tuple[CompactionOutcome, str | None]:
        """由用户显式触发手动压缩并持久化 compaction 节点，返回 `(outcome, entry_id)`。"""
        if self._compactor is None or not messages:
            empty = CompactionOutcome(
                messages=tuple(messages),
                before_messages=len(messages),
                after_messages=len(messages),
                before_chars=estimate_messages_chars(messages),
                after_chars=estimate_messages_chars(messages),
                before_tokens=estimate_messages_tokens(messages),
                after_tokens=estimate_messages_tokens(messages),
            )
            return empty, None

        usable = (
            self._token_budget.resolve_window(model_name)[2]
            if self._token_budget is not None
            else 128_000
        )
        entry_ids = self._aligned_entry_ids(messages)
        # 手动压缩允许突破连续失败熔断器计数并执行一次真实压缩
        self._compactor.reset_circuit_breaker()
        outcome = await self._compactor.compact_v2(
            messages,
            entry_ids=entry_ids,
            usable_tokens=usable,
            active_request="",
            previous_summary=self._last_compaction_summary,
            hooks=hooks,
            run_id=run_id,
            step=0,
            reactive=True,
            pre_compact_drain=self._make_pre_compact_drain(messages, entry_ids),
            reanchor_facts_provider=lambda msgs: extract_reanchor_facts(
                self._last_compaction_details,
                msgs,
                todo_manager=self._todo_manager,
                task_store=self._task_store,
            ),
            budget=self._run_budget,
            instructions=instructions,
            deps=deps,
        )
        eid = self._persist_compaction_outcome(outcome) if outcome.changed else None
        return outcome, eid

    def get_diagnostics(
        self,
        messages: Sequence[ModelMessage],
        *,
        model_name: str = "",
        tools: Sequence[ToolSchema] = (),
    ) -> ContextDiagnostics:
        """组装 17 字段标准上下文诊断快照（供 CLI /context 与 Web 会话详情共用）。"""
        estimator = self._token_budget or TokenBudgetEstimator()
        eff_model = model_name or (self._last_model_name or "")
        sys_prompt = (
            messages[0].system_prompt
            if (messages and isinstance(messages[0], ModelRequest) and messages[0].system_prompt)
            else ""
        )
        snap = estimator.estimate(
            messages,
            model=eff_model,
            provider=self._last_provider_name,
            system_hash=_sha256_short(sys_prompt),
            tools_digest=compute_tools_digest(tools) if tools else self._last_tools_digest,
            tools=tools,
        )
        budget_dict = (
            self._run_budget.to_dict()
            if self._run_budget is not None
            else RunBudget().to_dict()
        )
        fg = self._run_budget.foreground if self._run_budget is not None else None
        cache_hit_ratio = (
            (fg.cache_read_tokens / fg.input_tokens)
            if (fg is not None and fg.input_tokens > 0)
            else None
        )
        return ContextDiagnostics(
            model=eff_model,
            context_window=snap.context_window,
            output_reserve_tokens=snap.output_reserve_tokens,
            usable_tokens=snap.usable_tokens,
            measured_input_tokens=snap.measured_input_tokens,
            unmeasured_est_tokens=snap.unmeasured_est_tokens,
            total_estimated_tokens=snap.total_estimated_tokens,
            fill_ratio=snap.fill_ratio,
            anchor_valid=snap.anchor_valid,
            fixed_overhead_tokens=snap.fixed_overhead_tokens,
            fixed_overhead_warning=snap.fixed_overhead_warning,
            reclaimable_tokens=snap.reclaimable_tokens,
            masked_tool_count=self._compactor.masked_tool_count if self._compactor is not None else 0,
            compaction_count=self._compactor.compaction_count if self._compactor is not None else 0,
            foreground_usage=budget_dict["foreground"],
            background_usage=budget_dict["background"],
            cache_hit_ratio=cache_hit_ratio,
        )


__all__ = [
    "ContextDiagnostics",
    "ContextPipeline",
    "ModelCallPrepResult",
    "OverflowResult",
    "ToolFeedbackResult",
    "TurnPrepResult",
    "compute_tools_digest",
    "extract_reanchor_facts",
]
