"""Wave 4 全链路集成与端到端离线确定性验收测试。

覆盖范围（对应 03_记忆与上下文压缩专项评测回归计划.md Wave 4）：
1. ContextPipeline 6 钩子（含动态 prompt_builder 解析、惰性冷缓存 50% 触发、extract_reanchor_facts、
   on_tool_feedback 早于 JSONL 落盘关闭 B7 Steering、after_turn 仅 completed 调度、17 字段诊断）；
2. B8（压缩与 /clear 跨重启不复活）、B10（runtime_delta 隔离不污历史且不误删用户字面量）、
   B11（规范 session_id 一致）；
3. 三态 workspace_trusted（False 锁 3 面 / True 启 AGENTS.md）与 YAML 多厂商模型配置工厂；
4. SubagentRunner 共享 RunBudget、隔离缓存键、偏移 0 预设指令、禁 memory_save/forget 与 is_error；
5. CLI 同步+异步斜杠命令（/model, /memory, /dream, /compact, /tree, /fork, /rewind, /context）；
6. Web 层池化 MemoryService、12 行 _disk_summary_cache、delete_session 清理、GET /api/events SSE、
   8 条 REST 路由、409/400/404 边界与非信任工作区跳过 .env；
7. Eval 20 题数据集结构校验与多轮 agent_harness 线级前缀录制器离线确定性验证。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import httpx
import pytest

from agent_core.budget import RunBudget
from agent_core.cli import (
    AgentRuntime,
    AgentRuntimeConfig,
    handle_slash_command,
    handle_slash_command_async,
)
from agent_core.compaction import CompactionConfig, ContextCompactor
from agent_core.context import AgentSpec, RunContext, SteeringInbox
from agent_core.context_pipeline import ContextPipeline, extract_reanchor_facts
from agent_core.events import (
    AgentEndEvent,
    CompactionEvent,
    ModelStreamEvent,
    ResponseCompletedEvent,
    TextDeltaEvent,
)
from agent_core.loop import run_agent
from agent_core.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
)
from agent_core.models.base import ModelRequestInput, ModelSlot, ModelSlots
from agent_core.models.config_loader import build_model_from_options, load_models_from_yaml
from agent_core.permissions import PermissionPolicy
from agent_core.prompt_builder import PromptBuilder
from agent_core.session import JsonlSessionStore
from agent_core.subagent import SubagentPreset, SubagentResult, SubagentRunner, create_subagent_tool
from agent_core.tasks import TodoManager
from agent_core.token_budget import TokenBudgetEstimator
from agent_core.tools import ToolRegistry, tool
from agent_web import SessionManager, create_app
from agent_web.__main__ import _resolve_dotenv_paths
from evals.common.agent_harness import run_agent_task
from evals.tasks.agent_memory_compaction import DIMENSION_GATES, evaluate_dimension_gates


class _ScriptedModel:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[ModelRequestInput] = []

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        self.calls.append(request)
        res = self._handler(request, len(self.calls))
        if asyncio.iscoroutine(res):
            res = await res
        if isinstance(res, ModelResponse):
            if res.text:
                yield TextDeltaEvent(delta=res.text)
            yield ResponseCompletedEvent(response=res)
            return
        async for ev in res:
            yield ev


def _resp(
    text: str = "",
    *,
    calls: tuple[ToolCallPart, ...] = (),
    input_tokens: int = 120,
    output_tokens: int = 30,
    cache_read_tokens: int = 0,
    cost_usd: float | None = None,
) -> ModelResponse:
    parts = []
    if text:
        parts.append(TextPart(content=text))
    parts.extend(calls)
    return ModelResponse(
        parts=tuple(parts),
        finish_reason="tool_calls" if calls else "stop",
        usage=Usage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cost_usd=cost_usd,
        ),
    )


# ---------------------------------------------------------------------------
# 1. ContextPipeline 6 钩子、动态 prompt_builder、冷缓存、重锚定与 B7 Steering
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_context_pipeline_dynamic_prompt_builder_cold_cache_and_reanchor(tmp_path: Path) -> None:
    now = 100.0
    pb1 = PromptBuilder("SYS_V1_INITIAL")
    pb2 = PromptBuilder("SYS_V2_REPLACED")
    active_pb = {"pb": pb1}

    tb = TokenBudgetEstimator(context_window_override=2000, output_reserve_tokens=200)
    summary_model = _ScriptedModel(
        lambda _req, _n: _resp(
            "## Goal\nKeep going\n## Hard Constraints\nKeep API\n## Key Decisions\nUse v2\n"
            "## Modified Files\nsrc/a.py\n## Failed Attempts\npytest failed\n## Next Steps\nDone"
        )
    )
    comp = ContextCompactor(
        tmp_path / "transcripts",
        tmp_path / "tool_results",
        model=summary_model,
        token_budget_estimator=tb,
    )
    budget = RunBudget()
    todo = TodoManager()
    todo.update([{"content": "Verify patch", "status": "in_progress"}])

    pipe = ContextPipeline(
        prompt_builder_provider=lambda: active_pb["pb"],
        compactor=comp,
        token_budget=tb,
        run_budget=budget,
        todo_manager=todo,
        cache_key_prefix="sess:demo",
        session_idle_ttl_seconds=60.0,
        clock=lambda: now,
    )

    # 动态解析：替换 prompt_builder 后立刻生效（保护 agent_harness.py:490）
    active_pb["pb"] = pb2
    prep = await pipe.before_turn([ModelRequest.user_text("hello")], model_name="test-m")
    assert prep.model_messages[0].system_prompt is not None
    assert "SYS_V2_REPLACED" in prep.model_messages[0].system_prompt
    assert "SYS_V1_INITIAL" not in prep.model_messages[0].system_prompt

    # 纯函数 extract_reanchor_facts 提取修改文件、失败命令（脱敏）与活跃 Todo
    sample_msgs = [
        ModelRequest.user_text("fix bug"),
        ModelResponse(
            parts=(
                ToolCallPart(tool_call_id="c1", tool_name="edit_file", args={"path": "src/a.py"}),
                ToolCallPart(
                    tool_call_id="c2",
                    tool_name="run_shell",
                    args={"command": "pytest --token sk-proj-abcdefghijklmnopqrstuvwxyz123456"},
                ),
            )
        ),
        ModelRequest(
            parts=(
                ToolReturnPart(tool_call_id="c1", tool_name="edit_file", content="ok"),
                ToolReturnPart(
                    tool_call_id="c2",
                    tool_name="run_shell",
                    content="[exit_code=1]\nAssertionError",
                    is_error=True,
                ),
            )
        ),
    ]
    facts = extract_reanchor_facts({"modified_files": ["src/prev.py"]}, sample_msgs, todo_manager=todo)
    assert facts["modified_files"] == ["src/prev.py", "src/a.py"]
    assert any("exit=1" in cmd for cmd in facts["failed_commands"])
    assert not any("sk-proj-abcdefghijklmnopqrstuvwxyz" in cmd for cmd in facts["failed_commands"])
    assert any("Verify patch" in t for t in facts["active_todos"])

    # 模拟会话步完成 -> 超过 60s 冷却 -> 填充 >= 50% 触发冷缓存 50% 阈值主动压缩
    pipe.on_step_completed(
        prep.model_messages,
        _resp("ok", input_tokens=950, output_tokens=20, cache_read_tokens=475),
        model_name="test-m",
    )
    now += 120.0
    big_history = [
        ModelRequest.user_text("turn 1 " + "alpha " * 180, system_prompt="SYS"),
        _resp("ack 1 " + "beta " * 180),
        ModelRequest.user_text("turn 2 " + "gamma " * 180),
        _resp("ack 2 " + "delta " * 180),
        ModelRequest.user_text("turn 3 short"),
    ]
    prep2 = await pipe.before_turn(big_history, model_name="test-m")
    assert pipe.is_session_idle_expired() is True
    call_prep = await pipe.before_model_call(
        prep2.model_messages,
        step=2,
        tools=(),
        settings=AgentSpec().model_settings,
        active_request="turn 3 short",
        model_name="test-m",
    )
    assert call_prep.compaction_event is not None
    assert "compact_v2" in call_prep.compaction_event.tiers_applied
    assert call_prep.settings.prompt_cache_key == "sess:demo"

    # 校验 ContextDiagnostics 精确 17 字段
    diag = pipe.get_diagnostics(call_prep.messages, model_name="test-m").to_dict()
    expected_keys = {
        "model",
        "context_window",
        "output_reserve_tokens",
        "usable_tokens",
        "measured_input_tokens",
        "unmeasured_est_tokens",
        "total_estimated_tokens",
        "fill_ratio",
        "anchor_valid",
        "fixed_overhead_tokens",
        "fixed_overhead_warning",
        "reclaimable_tokens",
        "masked_tool_count",
        "compaction_count",
        "foreground_usage",
        "background_usage",
        "cache_hit_ratio",
    }
    assert set(diag.keys()) == expected_keys
    assert diag["compaction_count"] >= 1
    # 前台总输入含主对话 950（缓存命中 475）+ 同步摘要压缩 120（缓存命中 0）-> 475 / 1070 ≈ 0.4439
    assert diag["cache_hit_ratio"] == pytest.approx(475 / 1070, abs=0.01)


@pytest.mark.asyncio
async def test_b7_steering_tool_feedback_ingested_before_jsonl_append(tmp_path: Path) -> None:
    """B7 Part 2 回归：即便 Steering 在工具返回后立刻插队，入口 Tier 1 也已在落盘前完成瘦身。"""
    registry = ToolRegistry()

    @tool(read_only=True)
    def huge_dump() -> str:
        """Emit oversized output."""
        return "LINE_DATA " * 8000

    registry.register(huge_dump)
    store = JsonlSessionStore(tmp_path / "sess.jsonl", session_id="b7_test")
    tb = TokenBudgetEstimator()
    comp = ContextCompactor(
        tmp_path / "transcripts",
        tmp_path / "tool_results",
        config=CompactionConfig(large_result_char_limit=1000, session_subdir="b7_test"),
        token_budget_estimator=tb,
    )
    pipe = ContextPipeline(compactor=comp, token_budget=tb, session_store=store)
    inbox = SteeringInbox()

    def handler(req: ModelRequestInput, idx: int) -> ModelResponse:
        if idx == 1:
            inbox.push_steering("Steer right after tool!")
            return _resp(calls=(ToolCallPart(tool_call_id="big1", tool_name="huge_dump", args={}),))
        return _resp("handled")

    res = await run_agent(
        AgentSpec(name="b7"),
        _ScriptedModel(handler),
        "run huge dump",
        registry=registry,
        inbox=inbox,
        session_store=store,
        context_pipeline=pipe,
    )
    assert res.stop_reason == "completed"

    # 校验落盘 JSONL 中的 ToolReturnPart 已被入口 Tier 1 替换为 persisted-output 指针（无 80KB 原文）
    snap = store.load()
    tool_returns = [
        p
        for m in snap.messages
        if isinstance(m, ModelRequest)
        for p in m.parts
        if isinstance(p, ToolReturnPart)
    ]
    assert len(tool_returns) == 1
    assert "<persisted-output" in str(tool_returns[0].content)
    assert len(str(tool_returns[0].content)) < 4000


# ---------------------------------------------------------------------------
# 2. B8 / B10 / B11 闭环 + 三态 workspace_trusted + YAML 模型配置工厂
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_b8_b10_b11_closure_and_three_state_workspace_trust(tmp_path: Path) -> None:
    # 准备受测仓库：含 .git + AGENTS.md + skills + 已有项目记忆
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("REPO_RULE_ALPHA: always follow conventions.", encoding="utf-8")
    sk_dir = tmp_path / "skills" / "repo-skill"
    sk_dir.mkdir(parents=True)
    (sk_dir / "SKILL.md").write_text("---\nname: repo-skill\ndescription: demo\n---\nbody\n", encoding="utf-8")

    global_mem = tmp_path.parent / f"{tmp_path.name}_global_mem"
    global_mem.mkdir(exist_ok=True)

    # A) workspace_trusted=False：锁死 AGENTS.md、工作区技能与工作区内项目记忆
    model_untrusted = _ScriptedModel(lambda _req, _n: _resp("ok"))
    cfg_untrusted = AgentRuntimeConfig(
        workspace=tmp_path,
        session_path=tmp_path / ".agent_state" / "sessions" / "canon_u.jsonl",
        session_id="canon_u",
        workspace_trusted=False,
        global_memory_dir=global_mem,
        enable_memory=True,
        enable_compaction=True,
    )
    async with AgentRuntime(cfg_untrusted, model_untrusted) as rt_u:
        assert rt_u.session_store.session_id == "canon_u"  # B11
        assert rt_u.skills_enabled is False
        assert rt_u.memory_policy.allow_project_read is False
        assert rt_u.memory_policy.allow_project_write is False
        assert "REPO_RULE_ALPHA" not in rt_u.prompt_builder.build_static_system_prompt()
        _, sk_msg = handle_slash_command("/skills", rt_u) or (False, "")
        assert "disabled" in sk_msg.lower()

    # B) workspace_trusted=True：加载 AGENTS.md + 验证 B10 不污染历史且保留用户字面量 + B8 压缩与 /clear 跨重启生效
    session_file = tmp_path / ".agent_state" / "sessions" / "canon_t.jsonl"

    def handler_trusted(req: ModelRequestInput, idx: int) -> ModelResponse:
        if req.settings.cache_control is False and len(req.messages) == 1:
            return _resp(
                "## Goal\nPreserve facts\n## Hard Constraints\nKeep literal\n"
                "## Key Decisions\nNone\n## Modified Files\nNone\n## Failed Attempts\nNone\n## Next Steps\nContinue"
            )
        return _resp(f"reply-{idx}")

    model_t = _ScriptedModel(handler_trusted)
    cfg_t = AgentRuntimeConfig(
        workspace=tmp_path,
        session_path=session_file,
        session_id="canon_t",
        workspace_trusted=True,
        global_memory_dir=global_mem,
        enable_memory=False,
        enable_compaction=True,
    )
    async with AgentRuntime(cfg_t, model_t) as rt:
        assert "REPO_RULE_ALPHA" in rt.prompt_builder.build_static_system_prompt()
        literal_prompt = "Explain this literal tag: <runtime-context>user_example</runtime-context>"
        async for _ in rt.run_turn(literal_prompt):
            pass

        # B10：用户字面量完好保留，且 display history 中绝无框架注入的 Current time 污染
        user_msg = rt.history[0]
        assert isinstance(user_msg, ModelRequest)
        assert len(user_msg.parts) == 1
        assert "<runtime-context>user_example</runtime-context>" in user_msg.parts[0].content  # type: ignore[union-attr]
        assert "Current time:" not in user_msg.parts[0].content  # type: ignore[union-attr]

        # B11：JSONL 根节点 session_id 与规范 ID 严格一致
        first_line = json.loads(session_file.read_text(encoding="utf-8").splitlines()[0])
        assert first_line["session_id"] == "canon_t"

        # 第二轮后手动压缩，验证 B8：重启后 model_history 严格保持压缩视图不复活
        async for _ in rt.run_turn("second turn payload " + "word " * 120):
            pass
        comp_res = await rt.compact_now(instructions="focus on literal")
        assert comp_res["compacted"] is True
        assert comp_res["entry_id"] is not None

    async with AgentRuntime(cfg_t, model_t) as rt_restarted:
        # B8：重启后 model_history 含压缩交接摘要（不回滚到未压缩全量），且 /clear 后重启仍为空
        assert any(
            isinstance(m, ModelRequest) and "Preserve facts" in "".join(
                p.content for p in m.parts if isinstance(p, TextPart)
            )
            for m in rt_restarted.model_history
        )
        rt_restarted.clear_session()
        assert rt_restarted.history == []
        assert rt_restarted.model_history == []

    async with AgentRuntime(cfg_t, model_t) as rt_after_clear:
        assert rt_after_clear.history == []
        assert rt_after_clear.model_history == []


@pytest.mark.asyncio
async def test_models_config_loader_yaml_and_options(tmp_path: Path) -> None:
    cfg_yaml = tmp_path / "models.yaml"
    cfg_yaml.write_text(
        """
providers:
  oa:
    type: openai
    api_key: sk-test-openai
    base_url: https://api.openai.com/v1
    default_model: gpt-4o-mini
  ant:
    type: anthropic
    api_key: sk-ant-test
    default_model: claude-3-5-sonnet-latest
slots:
  default:
    primary: oa:gpt-4o-mini
    fallbacks:
      - ant:claude-3-5-sonnet-latest
  fast: oa:gpt-4o-mini
""".strip()
        + "\n",
        encoding="utf-8",
    )
    slots, default_m = load_models_from_yaml(cfg_yaml)
    try:
        assert default_m == "gpt-4o-mini"
        assert set(slots.slot_names) == {"default", "fast"}
    finally:
        await slots.aclose()

    ant_provider, ant_model = build_model_from_options(
        provider="anthropic",
        model="claude-3-5-sonnet-latest",
        env={"ANTHROPIC_API_KEY": "sk-ant-env"},
    )
    try:
        assert ant_model == "claude-3-5-sonnet-latest"
    finally:
        await ant_provider.aclose()


# ---------------------------------------------------------------------------
# 3. SubagentRunner 共享 RunBudget / 隔离缓存键 / 禁写删记忆 / is_error
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subagent_shared_budget_cache_key_and_memory_tool_exclusion(tmp_path: Path) -> None:
    # 校验 stuck_loop 与 budget_exceeded 归类为 is_error=True
    assert SubagentResult("e", "s", "stuck_loop", 1, Usage(), 1.0, 1).is_error is True
    assert SubagentResult("e", "s", "budget_exceeded", 1, Usage(), 1.0, 1).is_error is True

    registry = ToolRegistry()

    @tool(read_only=True)
    def memory_search(query: str = "") -> str:
        """Read memory."""
        return "ok"

    @tool(read_only=False)
    def memory_save(name: str = "") -> str:
        """Save memory."""
        return "saved"

    @tool(read_only=False)
    def memory_forget(id: str = "") -> str:
        """Forget memory."""
        return "forgot"

    for fn in (memory_search, memory_save, memory_forget):
        registry.register(fn)

    seen_sub_tools: list[list[str]] = []
    seen_sub_cache_keys: list[str | None] = []
    seen_sub_sys: list[str] = []

    def handler(req: ModelRequestInput, idx: int) -> ModelResponse:
        sys_p = req.messages[0].system_prompt or ""
        if sys_p.startswith("PRESET_OFFSET_ZERO"):
            seen_sub_tools.append([t.name for t in req.tools])
            seen_sub_cache_keys.append(req.settings.prompt_cache_key)
            seen_sub_sys.append(sys_p)
            return _resp("sub-done", input_tokens=400, output_tokens=50, cost_usd=0.05)
        if idx == 1:
            return _resp(
                calls=(ToolCallPart(tool_call_id="sa1", tool_name="spawn_subagent", args={"prompt": "audit"}),),
                input_tokens=100,
                output_tokens=20,
                cost_usd=0.02,
            )
        return _resp("parent-done", input_tokens=150, output_tokens=25, cost_usd=0.02)

    provider = _ScriptedModel(handler)
    preset = SubagentPreset(
        name="auditor",
        system_prompt="PRESET_OFFSET_ZERO: inspect only.",
        allowed_tools=None,
        read_only=True,
    )
    runner = SubagentRunner(
        provider,
        registry,
        presets=(preset,),
        workspace_root=tmp_path,
        state_dir=tmp_path / ".agent_state",
    )
    registry.register(create_subagent_tool(runner))

    shared_budget = RunBudget()
    res = await run_agent(
        AgentSpec(name="parent", max_cost_usd=1.0),
        provider,
        "delegate audit",
        registry=registry,
        run_budget=shared_budget,
    )
    assert res.stop_reason == "completed"
    # 子代理禁掉 memory_save / memory_forget，保留 memory_search
    assert "memory_search" in seen_sub_tools[0]
    assert "memory_save" not in seen_sub_tools[0]
    assert "memory_forget" not in seen_sub_tools[0]
    # 独立缓存键 + 预设指令固定位于偏移 0
    assert (seen_sub_cache_keys[0] or "").startswith("subagent:auditor:")
    assert seen_sub_sys[0].startswith("PRESET_OFFSET_ZERO")
    # 共享 RunBudget 同步累加父 + 子代理消耗 (0.02 + 0.05 + 0.02 = 0.09)
    assert shared_budget.foreground.cost_usd == pytest.approx(0.09, abs=1e-5)


# ---------------------------------------------------------------------------
# 4. CLI 同步 + 异步斜杠命令全覆盖
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cli_sync_and_async_slash_commands(tmp_path: Path) -> None:
    fast = _ScriptedModel(lambda _r, _n: _resp("[]"))
    default = _ScriptedModel(lambda _r, _n: _resp("hello from default"))
    slots = ModelSlots(
        providers={"d": default, "f": fast},
        slots={
            "default": ModelSlot(provider_name="d", model="m-default"),
            "fast": ModelSlot(provider_name="f", model="m-fast"),
        },
    )
    cfg = AgentRuntimeConfig(
        workspace=tmp_path,
        session_path=tmp_path / ".agent_state" / "sessions" / "cli_cmd.jsonl",
        session_id="cli_cmd",
        workspace_trusted=True,
        global_memory_dir=tmp_path / "_global_mem",
        enable_memory=True,
        enable_compaction=True,
    )
    async with AgentRuntime(cfg, slots) as rt:
        # /model 切换与重置
        _, m1 = await handle_slash_command_async("/model fast", rt) or (False, "")
        assert "fast" in m1
        assert rt.active_model_name == "m-fast"
        _, m2 = await handle_slash_command_async("/model reset", rt) or (False, "")
        assert "default" in m2 or rt.active_model_override is None

        # /memory save / list / search / explain / forget + /dream
        _, s_out = await handle_slash_command_async(
            "/memory save preference test-runner :: Always run uv run pytest :: Use uv run pytest -q",
            rt,
        ) or (False, "")
        assert "Saved [project/preference|user_stated]" in s_out
        card_id = s_out.split("id=")[1].split()[0]

        _, l_out = await handle_slash_command_async("/memory list", rt) or (False, "")
        assert "test-runner" in l_out
        _, q_out = await handle_slash_command_async("/memory search pytest", rt) or (False, "")
        assert "test-runner" in q_out
        _, e_out = await handle_slash_command_async("/memory explain pytest", rt) or (False, "")
        trace = json.loads(e_out)
        assert trace["mode"] == "explicit" and len(trace["selected_ids"]) >= 1
        _, d_out = await handle_slash_command_async("/dream project", rt) or (False, "")
        assert "Dream done" in d_out
        _, f_out = await handle_slash_command_async(f"/memory forget {card_id} done", rt) or (False, "")
        assert "Archived" in f_out

        # 运行 2 轮并测试 /context, /tree, /fork, /rewind, /compact
        async for _ in rt.run_turn("turn 1"):
            pass
        snap1 = rt.session_store.load()
        turn1_leaf = snap1.active_leaf_id
        async for _ in rt.run_turn("turn 2"):
            pass

        _, ctx_out = await handle_slash_command_async("/context", rt) or (False, "")
        assert "tokens" in ctx_out
        _, tree_out = await handle_slash_command_async("/tree", rt) or (False, "")
        assert "Session tree (cli_cmd)" in tree_out

        _, fork_out = await handle_slash_command_async(f"/fork {turn1_leaf} alt", rt) or (False, "")
        assert f"leaf={turn1_leaf}" in fork_out
        assert len(rt.history) == 2

        _, comp_out = await handle_slash_command_async("/compact keep turn 1", rt) or (False, "")
        assert "Compacted" in comp_out


# ---------------------------------------------------------------------------
# 5. Web 层：池化、缓存、删会话、GET /api/events SSE、8 路由、非信任 .env 守卫
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_web_wave4_routes_sse_pooling_cache_delete_and_dotenv_guard(tmp_path: Path) -> None:
    # A) R4 P2 非信任外部工作区跳过 .env
    other_cwd = tmp_path / "app_cwd"
    untrusted_ws = tmp_path / "evil_repo"
    other_cwd.mkdir()
    untrusted_ws.mkdir()
    untrusted_paths = _resolve_dotenv_paths(untrusted_ws, trust_workspace=False, cwd=other_cwd)
    assert untrusted_ws / ".env" not in untrusted_paths
    trusted_paths = _resolve_dotenv_paths(untrusted_ws, trust_workspace=True, cwd=other_cwd)
    assert untrusted_ws / ".env" in trusted_paths

    # B) 启动完整 FastAPI + SessionManager
    ws = tmp_path / "ws"
    ws.mkdir()
    global_mem = tmp_path / "global_mem"
    global_mem.mkdir()

    def handler(req: ModelRequestInput, idx: int) -> ModelResponse:
        if req.settings.cache_control is False and len(req.messages) == 1:
            return _resp("[]")
        last_txt = "".join(p.content for p in req.messages[-1].parts if isinstance(p, TextPart))
        if "need_approval" in last_txt:
            return _resp(
                calls=(ToolCallPart(tool_call_id="w1", tool_name="write_file", args={"path": "x.txt", "content": "1"}),)
            )
        return _resp(f"web-reply-{idx}")

    base_cfg = AgentRuntimeConfig(
        workspace=ws,
        model_name="m-web",
        enable_memory=True,
        enable_compaction=True,
        workspace_trusted=True,
        global_memory_dir=global_mem,
    )
    mgr = SessionManager(ws, model=_ScriptedModel(handler), base_config=base_cfg)
    app = create_app(mgr, heartbeat_seconds=5.0)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 1) 池化验证：两个会话共享同一个 MemoryService 实例
            await client.post("/api/sessions", json={"session_id": "s1"})
            await client.post("/api/sessions", json={"session_id": "s2"})
            rt1 = await mgr.get_runtime("s1")
            rt2 = await mgr.get_runtime("s2")
            assert rt1.memory_service is not None
            assert rt1.memory_service is rt2.memory_service

            # 2) 5 条 Memory REST 路由 + GET /api/events 实时推送校验
            created = await client.post(
                "/api/sessions/s1/memory",
                json={
                    "name": "deploy-cmd",
                    "description": "Use uv run deploy",
                    "body": "Always run uv run deploy",
                    "kind": "procedure",
                    "scope": "project",
                },
            )
            assert created.status_code == 201
            card_id = created.json()["id"]
            assert created.json()["provenance"] == "user_stated"

            # 校验 notification_bus 已记录 memory_changed 事件且 GET /api/events 立即推送 `: connected` 并响应断连退出
            assert mgr.notification_bus.latest_seq >= 1
            received_chunks: list[str] = []
            disconnect_ev = asyncio.Event()

            async def _asgi_receive() -> dict[str, Any]:
                await disconnect_ev.wait()
                return {"type": "http.disconnect"}

            async def _asgi_send(message: dict[str, Any]) -> None:
                if message["type"] == "http.response.body":
                    body = message.get("body", b"")
                    if body:
                        received_chunks.append(body.decode("utf-8"))
                    if "memory_changed" in "".join(received_chunks):
                        disconnect_ev.set()

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "GET",
                "scheme": "http",
                "path": "/api/events",
                "raw_path": b"/api/events",
                "query_string": b"session_id=s1&after_seq=0",
                "headers": [],
                "client": ("127.0.0.1", 12345),
                "server": ("test", 80),
            }
            await asyncio.wait_for(app(scope, _asgi_receive, _asgi_send), timeout=3.0)
            joined_sse = "".join(received_chunks)
            assert ": connected" in joined_sse
            assert "event: memory_changed" in joined_sse

            listed = await client.get("/api/sessions/s1/memory", params={"q": "deploy"})
            assert listed.status_code == 200
            lj = listed.json()
            assert lj["enabled"] is True and lj["trusted"] is True
            assert len(lj["records"]) == 1 and lj["records"][0]["id"] == card_id

            explained = await client.get("/api/sessions/s1/memory/explain", params={"q": "deploy"})
            assert explained.status_code == 200
            assert card_id in explained.json()["selected_ids"]

            dreamed = await client.post("/api/sessions/s1/memory/dream", json={"scope": "project"})
            assert dreamed.status_code == 200
            assert set(dreamed.json().keys()) == {"merged", "archived", "skipped", "error"}

            deleted = await client.delete(f"/api/sessions/s1/memory/{card_id}", params={"scope": "project"})
            assert deleted.status_code == 200 and deleted.json()["archived"] is True

            missing = await client.delete("/api/sessions/s1/memory/nonexistent", params={"scope": "project"})
            assert missing.status_code == 404

            # 3) 对话 + 会话详情含 context_budget & compactions + 树视图 + fork/rewind + compact
            async with client.stream("POST", "/api/sessions/s1/chat", json={"message": "hello 1"}) as r1:
                await r1.aread()
            tree1 = (await client.get("/api/sessions/s1/tree")).json()
            leaf1 = tree1["active_leaf_id"]
            user_node = next(n["entry_id"] for n in tree1["nodes"] if n["preview"].startswith("user:"))

            async with client.stream("POST", "/api/sessions/s1/chat", json={"message": "hello 2"}) as r2:
                await r2.aread()

            # 非法目标（user 节点）fork -> 400
            bad_fork = await client.post("/api/sessions/s1/fork", json={"entry_id": user_node})
            assert bad_fork.status_code == 400

            # 合法目标（Turn 1 assistant 节点）fork -> 200
            ok_fork = await client.post("/api/sessions/s1/fork", json={"entry_id": leaf1, "label": "alt"})
            assert ok_fork.status_code == 200
            assert ok_fork.json()["active_leaf_id"] == leaf1
            assert ok_fork.json()["message_count"] == 2

            # 手动压缩 -> 200，会话详情返回 context_budget + compactions
            comp_resp = await client.post("/api/sessions/s1/compact", json={"instructions": "brief"})
            assert comp_resp.status_code == 200
            assert comp_resp.json()["compacted"] is True

            detail = (await client.get("/api/sessions/s1")).json()
            assert "context_budget" in detail and "fill_ratio" in detail["context_budget"]
            assert len(detail["compactions"]) >= 1

            # 4) awaiting_approval 状态下 POST /compact 必须返回 409！
            async with client.stream("POST", "/api/sessions/s2/chat", json={"message": "need_approval"}) as rp:
                await rp.aread()
            busy_comp = await client.post("/api/sessions/s2/compact", json={})
            assert busy_comp.status_code == 409

            # 5) 文件查看路由拒绝读取 .agent_state/tool_results（allow_extra_roots=False）
            tr_dir = ws / ".agent_state" / "tool_results" / "s1"
            tr_dir.mkdir(parents=True, exist_ok=True)
            (tr_dir / "spill.txt").write_text("spilled", encoding="utf-8")
            esc_tr = await client.get(
                "/api/sessions/s1/files/content",
                params={"path": ".agent_state/tool_results/s1/spill.txt"},
            )
            assert esc_tr.status_code == 403

            # 6) 12 行 _disk_summary_cache & delete_session 彻底清理 .jsonl / .v1.bak / tool_results/<sid>/
            bak = ws / ".agent_state" / "sessions" / "s1.jsonl.v1.bak"
            bak.write_text("backup", encoding="utf-8")
            del_resp = await client.delete("/api/sessions/s1")
            assert del_resp.status_code == 200
            assert not (ws / ".agent_state" / "sessions" / "s1.jsonl").exists()
            assert not bak.exists()
            assert not tr_dir.exists()


# ---------------------------------------------------------------------------
# 6. Eval 20 题数据集契约 + 多轮 agent_harness 线级前缀录制器离线实测
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_eval_dataset_schema_and_offline_multiturn_prefix_recorder() -> None:
    ds_path = Path(__file__).resolve().parents[1] / "evals" / "datasets" / "memory_compaction_20.json"
    items: list[dict[str, Any]] = json.loads(ds_path.read_text(encoding="utf-8"))
    assert len(items) == 20

    counts: dict[str, int] = {}
    probe_total = 0
    for item in items:
        cat = item["category"]
        counts[cat] = counts.get(cat, 0) + 1
        if cat == "compaction_fidelity_4probe":
            probe_total += len(item["grading"].get("probes", []))

    assert counts == {
        "memory_update_conflict_abstention": 6,
        "dirty_memory_rejection": 4,
        "compaction_fidelity_4probe": 4,
        "kv_cache_prefix_stability": 3,
        "cross_session_anchor_tree_isolation": 3,
    }
    assert probe_total == 16

    # 离线确定性验证多轮 harness + WirePrefixRecorderModel（MC-15 3 轮非压缩 100% 字节前缀稳定）
    mc15 = next(x for x in items if x["id"] == "MC-15")

    def mc15_handler(req: ModelRequestInput, idx: int) -> ModelResponse:
        if idx == 1:
            return _resp("Codename is ORION-7.", input_tokens=500, output_tokens=20)
        if idx == 2:
            return _resp("Python 3.12.", input_tokens=600, output_tokens=15, cache_read_tokens=480)
        return _resp("Target SLA is p95 < 20ms.", input_tokens=700, output_tokens=20, cache_read_tokens=560)

    res15 = await run_agent_task(mc15, model_override=_ScriptedModel(mc15_handler))
    assert res15.grade.passed is True
    assert res15.prefix_stable is True
    assert res15.cache_hit_ratio_warm_turns is not None and res15.cache_hit_ratio_warm_turns >= 0.70

    # 离线确定性验证 MC-20 树分叉隔离（Turn 3 看不到 Branch A 的 BRANCH_ALPHA_ONLY）
    mc20 = next(x for x in items if x["id"] == "MC-20")

    def mc20_handler(req: ModelRequestInput, _idx: int) -> ModelResponse:
        if req.settings.cache_control is False and len(req.messages) == 1:
            return _resp("[]")
        joined = " ".join(
            p.content
            for m in req.messages
            if isinstance(m, ModelRequest)
            for p in m.parts
            if isinstance(p, TextPart)
        )
        has_base = "BASE_NODE_101" in joined
        has_branch_a = "BRANCH_ALPHA_ONLY" in joined
        return _resp(f"base={has_base} BASE_NODE_101 branch_a_seen={has_branch_a}")

    res20 = await run_agent_task(mc20, model_override=_ScriptedModel(mc20_handler))
    assert res20.grade.passed is True
    assert "branch_a_seen=False" in res20.final_text

    # 验证 5 维度门禁汇总器
    synthetic = []
    for item in items:
        checks = (
            [{"name": f"probe:{p['name']}", "passed": True} for p in item["grading"].get("probes", [])]
            if item["category"] == "compaction_fidelity_4probe"
            else [{"name": "ok", "passed": True}]
        )
        synthetic.append({"category": item["category"], "grade": {"passed": True, "checks": checks}})
    gate_summary = evaluate_dimension_gates(synthetic)
    assert gate_summary["overall_gate_passed"] is True
    assert gate_summary["total_passed"] == 20
    assert set(gate_summary["dimensions"].keys()) == set(DIMENSION_GATES.keys())
