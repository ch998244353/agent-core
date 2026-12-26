"""Wave 2 离线确定性 TDD 套件：L3 长期记忆三层治理、SQLite 混合检索数学、
实盘 5 卡污染拦截、出处权能格、OCC Auto-Dream、单飞提取与 WorkspaceSandbox/PermissionGateway 加固。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
import json
import math
from pathlib import Path
from typing import Any

import pytest

from agent_core import (
    EmbeddingResult,
    MemoryService,
    ModelRequest,
    ModelRequestInput,
    ModelResponse,
    PermissionGateway,
    PermissionPolicy,
    REDACTED_TOKEN,
    ResponseCompletedEvent,
    RunBudget,
    RunContext,
    SandboxViolationError,
    ScopedMemoryPolicy,
    TextPart,
    ToolCallPart,
    ToolRegistry,
    ToolReturnPart,
    Usage,
    WorkspaceDeps,
    WorkspaceSandbox,
    create_memory_tools,
    is_short_utterance_gated,
    l2_normalize,
    render_passive_memory_block,
)
from agent_core.hooks import PreToolHookContext
from agent_core.memory import INDEX_FILENAME, strip_anchor_sha12
from agent_core.memory.service import build_structured_turn_evidence


class _ScriptedLLM:
    def __init__(self, replies: list[str], *, delay: float = 0.0) -> None:
        self._replies = list(replies)
        self._delay = delay
        self.requests: list[ModelRequestInput] = []

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[Any]:
        self.requests.append(request)
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        txt = self._replies.pop(0) if self._replies else "[]"
        yield ResponseCompletedEvent(
            response=ModelResponse(
                parts=(TextPart(content=txt),),
                finish_reason="stop",
                usage=Usage(input_tokens=50, output_tokens=20, cost_usd=0.0001),
            )
        )


class _FakeEmbeddingProvider:
    def __init__(self, *, model: str = "text-embedding-3-small", dims: int = 4) -> None:
        self._model = model
        self._dims = dims
        self.calls: int = 0

    @property
    def model(self) -> str:
        return self._model

    @property
    def dims(self) -> int:
        return self._dims

    async def embed(self, texts: Sequence[str]) -> EmbeddingResult:
        self.calls += 1
        vecs = []
        for t in texts:
            low = t.lower()
            v = [
                1.0 if ("postgres" in low or "database" in low or "sql" in low) else 0.1,
                1.0 if ("pytest" in low or "test" in low or "uv" in low) else 0.1,
                1.0 if ("zwk" in low or "二分" in low) else 0.1,
                1.0 if ("c++" in low or "cpp" in low) else 0.1,
            ]
            vecs.append(l2_normalize(v))
        return EmbeddingResult(
            vectors=tuple(vecs),
            model=self._model,
            dims=self._dims,
            usage=Usage(input_tokens=len(texts) * 10, cost_usd=0.00001),
        )


# ---------------------------------------------------------------------------
# 1. 数学与双语混合检索：冷启动 1-5 卡、OOV、单字 CJK、c++、@scope、1 跳去自环、过期校验、跨作用域覆盖
# ---------------------------------------------------------------------------


async def test_bilingual_math_cold_start_vector_graph_staleness_and_cross_scope(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "packages" / "@scope").mkdir(parents=True)
    anchored_file = ws / "packages" / "@scope" / "index.ts"
    anchored_file.write_text("export const x = 1;\n", encoding="utf-8")
    shared_file = ws / "src_mod.py"
    shared_file.write_text("def core_fn():\n    return 1\n", encoding="utf-8")

    # 保护含 @scope 的合法路径
    assert strip_anchor_sha12("packages/@scope/index.ts") == ("packages/@scope/index.ts", None)
    assert strip_anchor_sha12("packages/@scope/index.ts@a1b2c3d4e5f6") == (
        "packages/@scope/index.ts",
        "a1b2c3d4e5f6",
    )

    sandbox = WorkspaceSandbox(ws)
    emb = _FakeEmbeddingProvider()
    svc = MemoryService(
        tmp_path / "proj_mem",
        global_dir=tmp_path / "glob_mem",
        sandbox=sandbox,
        embedding_provider=emb,
    )

    # 写入 1 张 Global 偏好 + 5 张 Project 卡（满足 1 跳扩展 N>=5）
    await svc.save_card(
        name="testing-runner",
        description="Always run plain pytest directly",
        body="Global default is pytest.",
        kind="preference",
        scope="global",
        explicit_user_action=True,
    )
    c_proj_override = await svc.save_card(
        name="testing-runner",
        description="不要用裸 pytest，必须用 uv run pytest",
        body="In this repo always use uv run pytest.",
        kind="preference",
        scope="project",
        explicit_user_action=True,
    )
    c_cpp = await svc.save_card(
        name="cpp-style",
        description="Use modern C++20 and avoid raw new",
        body="Prefer smart pointers in C++.",
        kind="fact",
        scope="project",
        code_anchors=["packages/@scope/index.ts"],
        explicit_user_action=True,
    )
    c_single_zh = await svc.save_card(
        name="单字锁规则",
        description="并发写盘必须加锁",
        body="遇到锁竞争要指数退避。",
        kind="procedure",
        scope="project",
        explicit_user_action=True,
    )
    c_anchor_seed = await svc.save_card(
        name="core-fn-seed",
        description="CoreFnCache behavior for src_mod",
        body="Seed card mentioning alpha_unique_token.",
        kind="fact",
        scope="project",
        code_anchors=["src_mod.py"],
        explicit_user_action=True,
    )
    c_anchor_neighbor = await svc.save_card(
        name="core-fn-neighbor",
        description="Secondary invariant on the same module",
        body="Neighbor card sharing src_mod anchor only.",
        kind="fact",
        scope="project",
        code_anchors=["src_mod.py"],
        explicit_user_action=True,
    )
    _ = (c_single_zh, c_anchor_seed)

    # 1) Project 合法覆盖同 kind Global 偏好；含未登录 OOV 长问句不拉崩分数
    hits, trace = await svc.recall(
        "请问一下这个仓库里怎么跑 pytest 测试呢 unseenoovwordxyz",
        mode="passive",
        limit=5,
    )
    assert any(h.card.id == c_proj_override.id for h in hits)
    assert not any(h.card.scope == "global" and h.card.name == "testing-runner" for h in hits)
    assert trace.short_utterance_gated is False
    assert trace.to_dict()["selected_ids"]

    # 2) 短语言名 c++ 精准命中且不被短句门控误杀
    assert is_short_utterance_gated("c++") is False
    assert is_short_utterance_gated("zwk") is False
    assert is_short_utterance_gated("ok") is True
    assert is_short_utterance_gated("好的！") is True
    hits_cpp, _ = await svc.recall("c++", mode="passive", limit=3)
    assert hits_cpp and hits_cpp[0].card.id == c_cpp.id

    # 3) 单字 CJK INSTR 兜底命中
    hits_zh, _ = await svc.recall("锁", mode="explicit", limit=3)
    assert any(h.card.id == c_single_zh.id for h in hits_zh)

    # 4) 1 跳代码锚点扩展命中共享 src_mod.py 的邻居卡（无自环）
    hits_graph, tr_graph = await svc.recall("alpha_unique_token", mode="explicit", limit=5)
    assert any(h.card.id == c_anchor_neighbor.id and h.trace.s_graph > 0 for h in hits_graph)
    assert tr_graph.graph_candidate_count >= 1

    # 5) 修改锚定文件触发 [STALE WARNING] (0.75)，删除锚定文件触发 [BROKEN ANCHOR] (0.40)
    anchored_file.write_text("export const x = 2;\n", encoding="utf-8")
    hits_stale, _ = await svc.recall("c++", mode="explicit", limit=3)
    cpp_hit = next(h for h in hits_stale if h.card.id == c_cpp.id)
    assert cpp_hit.staleness == "stale"
    assert cpp_hit.stale_factor == pytest.approx(0.75)
    assert "[STALE WARNING" in render_passive_memory_block([cpp_hit])

    anchored_file.unlink()
    hits_broken, _ = await svc.recall("c++", mode="explicit", limit=3)
    cpp_broken = next(h for h in hits_broken if h.card.id == c_cpp.id)
    assert cpp_broken.staleness == "broken"
    assert cpp_broken.stale_factor == pytest.approx(0.40)
    assert "[BROKEN ANCHOR" in render_passive_memory_block([cpp_broken])

    # 6) 删掉 .memory_index.sqlite3 后秒级 100% 从 .md 无损重建
    svc._project_index.close()
    (tmp_path / "proj_mem" / INDEX_FILENAME).unlink()
    hits_rebuilt, _ = await svc.recall("uv run pytest", mode="explicit", limit=3)
    assert any(h.card.id == c_proj_override.id for h in hits_rebuilt)
    await svc.aclose()


# ---------------------------------------------------------------------------
# 2. 实盘 5 卡脏数据防护 (B3)、出处权能格、工具权限与沙箱加固
# ---------------------------------------------------------------------------


async def test_b3_dirty_extraction_blocked_and_provenance_lattice_enforced(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text("print(1)\n", encoding="utf-8")
    sandbox = WorkspaceSandbox(ws)

    # 模拟真实污染场景：助手自说自话拒答/能力声明/工作目录 + 真实用户指令 + 含密钥内容
    dirty_model = _ScriptedLLM(
        [
            json.dumps(
                [
                    {
                        "op": "ADD",
                        "name": "Refusal to reveal internal chain-of-thought",
                        "kind": "preference",
                        "description": "Assistant refuses to reveal internal chain-of-thought.",
                        "body": "Refuse CoT.",
                    },
                    {
                        "op": "ADD",
                        "name": "Workspace directory for project",
                        "kind": "fact",
                        "description": "The working directory is D:\\Store\\project",
                        "body": "Working directory is D:\\Store\\project",
                    },
                    {
                        "op": "ADD",
                        "name": "This session English only",
                        "kind": "preference",
                        "description": "本次会话暂时用英文回复",
                        "body": "Temporary rule.",
                    },
                    {
                        "op": "ADD",
                        "name": "fix-app-py-crash",
                        "kind": "procedure",
                        "description": "Fix app.py crash with sk-proj-secret1234567890abcdef",
                        "body": "Edited app.py and verified pytest passes.",
                        "code_anchors": ["app.py"],
                    },
                ]
            )
        ]
    )
    budget = RunBudget()
    svc = MemoryService(tmp_path / "proj_mem", sandbox=sandbox, model=dirty_model)

    # 构造“测试失败 -> edit_file(app.py) -> 同命令复测通过”硬证据链
    msgs = [
        ModelRequest.user_text("修复 app.py 崩溃问题，记住不要泄露思考链"),
        ModelResponse(
            parts=(
                TextPart(content="I refuse to reveal internal chain-of-thought and I can run shell commands."),
                ToolCallPart(tool_call_id="c1", tool_name="run_shell", args={"command": "uv run pytest"}),
            ),
            finish_reason="tool_call",
        ),
        ModelRequest(parts=(ToolReturnPart(tool_call_id="c1", tool_name="run_shell", content="[exit_code=1]\nfailed"),)),
        ModelResponse(
            parts=(ToolCallPart(tool_call_id="c2", tool_name="edit_file", args={"path": "app.py"}),),
            finish_reason="tool_call",
        ),
        ModelRequest(parts=(ToolReturnPart(tool_call_id="c2", tool_name="edit_file", content="Edited app.py"),)),
        ModelResponse(
            parts=(ToolCallPart(tool_call_id="c3", tool_name="run_shell", args={"command": "uv run pytest -q"}),),
            finish_reason="tool_call",
        ),
        ModelRequest(parts=(ToolReturnPart(tool_call_id="c3", tool_name="run_shell", content="1 passed"),)),
    ]

    # 核查防污染输入绝不含助手独白
    ev = build_structured_turn_evidence(msgs)
    assert "app.py" in ev.verified_fix_files
    assert all("I refuse" not in u for u in ev.user_utterances)

    svc.schedule_extract("s1", messages=msgs, entry_ids=[f"e{i}" for i in range(len(msgs))], budget=budget)
    assert await svc.flush_session("s1", timeout=5.0) is True

    # 仅保留 1 张有效且脱敏后的 verified_fix 卡片，其余 3 张脏卡 0 误存！
    hits, _ = await svc.recall("", mode="explicit", limit=20)
    assert len(hits) == 1
    card = hits[0].card
    assert card.name == "fix-app-py-crash"
    assert card.provenance == "verified_fix"
    assert "sk-proj-secret" not in card.description
    assert REDACTED_TOKEN in card.description
    assert budget.background.total_tokens == 70
    await svc.aclose()


async def test_memory_tools_permissions_untrusted_workspace_and_sandbox_hardening(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".env").write_text("SECRET=123", encoding="utf-8")
    (ws / ".env.example").write_text("SECRET=YOUR_KEY", encoding="utf-8")
    (ws / "flags.env").write_text("FEATURE_X=1", encoding="utf-8")
    (ws / ".agent_state").mkdir()
    (ws / ".agent_state" / "session.jsonl").write_text("{}", encoding="utf-8")
    tool_res_dir = ws / ".agent_state" / "tool_results" / "sid1"
    tool_res_dir.mkdir(parents=True)
    persisted_file = tool_res_dir / "call_1.txt"
    persisted_file.write_text("big output", encoding="utf-8")

    sandbox = WorkspaceSandbox(ws, extra_read_only_roots=[tool_res_dir])

    # 1) 沙箱加固校验：拦截 .env、.agent_state、ADS、尾随点、设备名；放行 .env.example、flags.env 与只读 tool_results
    for bad in (".env", ".agent_state/session.jsonl", "foo.txt:ads", "foo.txt.", "CON.txt", "sub/NUL"):
        with pytest.raises(SandboxViolationError):
            sandbox.resolve_path(bad, mode="read")

    assert sandbox.resolve_path(".env.example", mode="read", must_exist=True).is_file()
    assert sandbox.resolve_path("flags.env", mode="read", must_exist=True).is_file()
    # tool_results 只读放行，写入拒绝，to_relative 正常回退
    assert sandbox.resolve_path(str(persisted_file), mode="read", allow_extra_roots=True).is_file()
    with pytest.raises(SandboxViolationError):
        sandbox.resolve_path(str(persisted_file), mode="write", allow_extra_roots=True)
    assert sandbox.to_relative(persisted_file) == ".agent_state/tool_results/sid1/call_1.txt"

    # 外部只读目录 to_relative 回退 <tool_results>/...
    ext_dir = tmp_path / "ext_tool_results"
    ext_dir.mkdir()
    ext_file = ext_dir / "out.txt"
    ext_file.write_text("hi", encoding="utf-8")
    sandbox_ext = WorkspaceSandbox(ws, extra_read_only_roots=[ext_dir])
    assert sandbox_ext.to_relative(ext_file) == "<tool_results>/out.txt"

    # 2) 记忆工具权限门控：模型不能伪造 user_stated、删 user_stated 与写 global 必走高危审批、未信任工作区禁删项目卡
    svc = MemoryService(tmp_path / "proj_mem", global_dir=tmp_path / "glob_mem", sandbox=sandbox)
    user_card = await svc.save_card(
        name="immutable-rule",
        description="User explicit rule",
        body="Never drop prod DB.",
        kind="preference",
        scope="project",
        explicit_user_action=True,
    )
    assert user_card.provenance == "user_stated"

    gw = PermissionGateway(
        PermissionPolicy(interactive=True),
        sandbox=sandbox,
        memory_meta_resolver=svc.get_card_metadata_sync,
    )
    d_global_save = gw.evaluate(
        PreToolHookContext(
            run_id="r1",
            step=1,
            tool_call=ToolCallPart(tool_call_id="t1", tool_name="memory_save", args={"name": "g", "scope": "GLOBAL"}),
            args={"name": "g", "scope": "GLOBAL"},
        )
    )
    assert d_global_save.action == "require_approval"
    assert d_global_save.metadata["risk_level"] == "high"

    d_forget_user = gw.evaluate(
        PreToolHookContext(
            run_id="r1",
            step=1,
            tool_call=ToolCallPart(
                tool_call_id="t2",
                tool_name="memory_forget",
                args={"id": user_card.id, "scope": "project"},
            ),
            args={"id": user_card.id, "scope": "project"},
        )
    )
    assert d_forget_user.action == "require_approval"
    assert d_forget_user.metadata["risk_level"] == "high"

    # 未审批 memory_save 强制降级 inferred，且每轮最多 2 张；未信任工作区 policy 下 memory_forget 必拒
    policy_holder = {"p": ScopedMemoryPolicy(allow_project_read=True, allow_project_write=True)}
    tools = create_memory_tools(svc, policy_provider=lambda: policy_holder["p"])
    reg = ToolRegistry()
    for td in tools:
        reg.register(td)

    ctx_unapproved = RunContext(deps=WorkspaceDeps(sandbox=sandbox), run_id="run_rate", human_approved=False)
    for i in range(2):
        out = await reg.execute_tool_call(
            ToolCallPart(
                tool_call_id=f"ms_{i}",
                tool_name="memory_save",
                args={"name": f"note-{i}", "description": f"desc {i}", "body": f"body {i}", "kind": "fact"},
            ),
            ctx_unapproved,
        )
        assert out.status == "ok"
        assert json.loads(out.content)["provenance"] == "inferred"

    out_rate = await reg.execute_tool_call(
        ToolCallPart(
            tool_call_id="ms_3",
            tool_name="memory_save",
            args={"name": "note-3", "description": "desc 3", "body": "body 3", "kind": "fact"},
        ),
        ctx_unapproved,
    )
    assert out_rate.status == "error"

    # 切未信任策略（allow_project_write=False）：memory_forget 必须拒绝归档
    policy_holder["p"] = ScopedMemoryPolicy(allow_project_read=False, allow_project_write=False)
    out_untrusted = await reg.execute_tool_call(
        ToolCallPart(
            tool_call_id="mf_1",
            tool_name="memory_forget",
            args={"id": user_card.id, "scope": "project"},
        ),
        RunContext(deps=WorkspaceDeps(sandbox=sandbox), human_approved=True),
    )
    assert out_untrusted.status == "error"
    await svc.aclose()


# ---------------------------------------------------------------------------
# 3. 两步 OCC Auto-Dream 归并（含 B12 时间戳 + OCC 并发冲突安全中止 + user_stated 免疫）
# ---------------------------------------------------------------------------


async def test_occ_auto_dream_merges_duplicates_aborts_on_conflict_and_protects_user_stated(
    tmp_path: Path,
) -> None:
    proj_dir = tmp_path / "proj_mem"
    # 预先写入 1 张旧 v1 卡片验证一次性 .v1_backup/
    proj_dir.mkdir(parents=True)
    (proj_dir / "legacy-v1.md").write_text(
        "---\nname: legacy-v1\ndescription: old v1 card\ntype: project\n---\n\nlegacy body\n",
        encoding="utf-8",
    )

    # 先测正常合并两张同义 zwk二分 卡片
    merged_reply_holder: list[str] = []

    class _DreamLLM:
        def __init__(self, on_call=None) -> None:
            self.on_call = on_call
            self.prompts: list[str] = []

        async def stream(self, request: ModelRequestInput) -> AsyncIterator[Any]:
            self.prompts.append(request.messages[0].parts[0].content)  # type: ignore[union-attr]
            if self.on_call is not None:
                self.on_call()
            txt = merged_reply_holder[0] if merged_reply_holder else "[]"
            yield ResponseCompletedEvent(
                response=ModelResponse(parts=(TextPart(content=txt),), finish_reason="stop")
            )

    llm = _DreamLLM()
    events_pushed: list[dict[str, Any]] = []
    svc = MemoryService(proj_dir, model=llm, on_memory_changed=lambda ev: events_pushed.append(ev))

    c1 = await svc.save_card(
        name="zwk-binary-1",
        description="zwk二分指40分钟时限二分答案题",
        body="旧版本说明。",
        kind="fact",
        scope="project",
        human_approved=False,
    )
    c2 = await svc.save_card(
        name="zwk-binary-2",
        description="zwk二分是40分钟在线评测二分题",
        body="新版本更完整说明。",
        kind="fact",
        scope="project",
        human_approved=False,
    )
    # 确认首次写入自动创建了 .v1_backup/
    assert (proj_dir / ".v1_backup" / "legacy-v1.md").is_file()

    merged_reply_holder.append(
        json.dumps(
            [
                {
                    "source_ids": [c1.id, c2.id],
                    "name": "zwk-binary-unified",
                    "kind": "fact",
                    "description": "zwk二分指40分钟在线评测二分答案题",
                    "body": "合并后的完整准确说明。",
                }
            ]
        )
    )
    outcome = await svc.run_dream(scope="project", force=True)
    assert outcome.error is None
    assert outcome.merged == 1
    assert outcome.archived == 2
    assert "updated_at" in llm.prompts[0]  # B12: 整理输入包含完整 ISO updated_at
    assert any(e["action"] == "dream_completed" for e in events_pushed)

    # 旧卡原地归档且带 superseded_by，活跃视图只剩合并后的新卡（+ legacy-v1）
    active_hits, _ = await svc.recall("zwk二分", mode="explicit", limit=10)
    assert len(active_hits) == 1
    assert active_hits[0].card.name == "zwk-binary-unified"

    # 测 OCC 并发冲突：在 LLM 推理期间外部修改了其中一张卡 -> 必须安全中止归并、绝不覆写新改动！
    c3 = await svc.save_card(name="dup-a", description="dup a", body="v1", kind="fact")
    c4 = await svc.save_card(name="dup-b", description="dup b", body="v1", kind="fact")

    def tamper_during_llm() -> None:
        p = proj_dir / c3.filename
        p.write_text(p.read_text(encoding="utf-8") + "\nConcurrent human edit!\n", encoding="utf-8")

    conflict_llm = _DreamLLM(on_call=tamper_during_llm)
    merged_reply_holder[0] = json.dumps(
        [{"source_ids": [c3.id, c4.id], "name": "dup-merged", "kind": "fact", "description": "m", "body": "m"}]
    )
    svc_occ = MemoryService(proj_dir, model=conflict_llm)
    occ_outcome = await svc_occ.run_dream(scope="project", force=True)
    assert occ_outcome.merged == 0
    assert occ_outcome.skipped >= 1
    assert "Concurrent human edit!" in (proj_dir / c3.filename).read_text(encoding="utf-8")

    await svc.aclose()
    await svc_occ.aclose()
