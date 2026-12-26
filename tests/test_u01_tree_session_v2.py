"""Wave 1 离线确定性 TDD 套件：Tree JSONL v2+ 7 类记录、写时 ftruncate、.v1.bak 保护、
双视图投影、Level 0/1/2 统一合并、强校验 fork/rewind/clear 与 LCA 计算。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_core import (
    AgentCheckpoint,
    ApprovalDecision,
    JsonlSessionStore,
    ModelRequest,
    ModelResponse,
    SessionTreeError,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    assert_tool_pairing_valid,
)


def test_readonly_load_and_zero_byte_no_v1_bak(tmp_path: Path) -> None:
    """__init__/load 必须 100% 只读，且刚 touch 的 0 字节文件绝不生成 .v1.bak。"""
    p = tmp_path / "empty.jsonl"
    p.touch()
    mtime_before = p.stat().st_mtime_ns

    store = JsonlSessionStore(p, session_id="canon_sid")
    snap = store.load()
    assert snap.session_id == "canon_sid"
    assert snap.messages == ()
    assert p.stat().st_size == 0
    assert p.stat().st_mtime_ns == mtime_before
    assert not (tmp_path / "empty.jsonl.v1.bak").exists()

    # 对 0 字节文件首次写入 v2 记录，仍不应生成 .v1.bak
    store.append_message(ModelRequest.user_text("hello", system_prompt="SYS"))
    assert not (tmp_path / "empty.jsonl.v1.bak").exists()


def test_v1_upgrade_creates_single_backup_and_preserves_canonical_sid(tmp_path: Path) -> None:
    """真实 v1 文件只读加载不建备份；首次写入时创建一次性 .v1.bak，并尊重显式规范 session_id（B11）。"""
    p = tmp_path / "97d6de68f496.jsonl"
    v1_lines = [
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "session_meta",
                "timestamp": "2026-12-20T13:43:50+00:00",
                "session_id": "mismatched_old_uuid",
                "payload": {"session_id": "mismatched_old_uuid"},
            }
        ),
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "message",
                "timestamp": "2026-12-20T13:43:51+00:00",
                "session_id": "mismatched_old_uuid",
                "payload": {"role": "request", "system_prompt": "V1_SYS", "parts": [{"kind": "text", "content": "hi v1"}]},
            }
        ),
        json.dumps(
            {
                "schema_version": 1,
                "record_type": "message",
                "timestamp": "2026-12-20T13:43:52+00:00",
                "session_id": "mismatched_old_uuid",
                "payload": {"role": "response", "parts": [{"kind": "text", "content": "hello v1"}]},
            }
        ),
    ]
    p.write_text("\n".join(v1_lines) + "\n", encoding="utf-8")

    # 只读 load：不建 .v1.bak，显式 session_id 保持规范
    reader = JsonlSessionStore(p, session_id="97d6de68f496")
    snap = reader.load()
    assert snap.session_id == "97d6de68f496"
    assert len(snap.messages) == 2
    assert not (tmp_path / "97d6de68f496.jsonl.v1.bak").exists()

    # 首次写入 v2：创建 .v1.bak 并无损衔接
    reader.append_message(ModelRequest.user_text("turn 2"))
    bak = tmp_path / "97d6de68f496.jsonl.v1.bak"
    assert bak.exists()
    assert len(bak.read_text(encoding="utf-8").splitlines()) == 3

    snap2 = JsonlSessionStore(p, session_id="97d6de68f496").load()
    assert len(snap2.messages) == 3
    assert isinstance(snap2.messages[2], ModelRequest)


def test_write_time_ftruncate_repairs_corrupted_tail_line(tmp_path: Path) -> None:
    """load() 只读容错跳过坏尾行；下一次写入在锁内 ftruncate 清理半行，后续重放 corrupted_lines == 0。"""
    p = tmp_path / "crash_tail.jsonl"
    store = JsonlSessionStore(p, session_id="s_crash")
    store.append_message(ModelRequest.user_text("u1"))
    store.append_message(ModelResponse(parts=(TextPart(content="a1"),)))

    # 模拟断电半截行
    with p.open("ab") as fp:
        fp.write(b'{"schema_version":2,"record_type":"message","payload":{"role":')

    # 只读 load 绝不改文件
    snap_corrupt = JsonlSessionStore(p).load()
    assert snap_corrupt.corrupted_lines == 1
    assert len(snap_corrupt.messages) == 2

    # 写入新消息自动 ftruncate 坏尾行
    store.append_message(ModelRequest.user_text("u2"))
    snap_clean = JsonlSessionStore(p).load()
    assert snap_clean.corrupted_lines == 0
    assert len(snap_clean.messages) == 3


def test_dual_view_projection_compaction_levels_context_edit_and_runtime_delta(tmp_path: Path) -> None:
    """验证双视图投影：runtime_delta 不污展示、compaction Level 0/1/2 合并、思考剥离与 context_edit 叠加。"""
    p = tmp_path / "dual.jsonl"
    store = JsonlSessionStore(p, session_id="s_dual")
    store.ensure_session_meta(system_prompt="FROZEN_SYS", workspace_trusted=True)

    e_u1 = store.append_message(
        ModelRequest.user_text("turn 1"),
        runtime_delta="<runtime-context>Time: T1</runtime-context>",
    )
    e_a1 = store.append_message(
        ModelResponse(
            parts=(
                ThinkingPart(content="old plain thought"),
                ToolCallPart(tool_call_id="tc1", tool_name="read_file", args={"path": "a.py"}),
            ),
            finish_reason="tool_call",
        )
    )
    e_r1 = store.append_message(
        ModelRequest(parts=(ToolReturnPart(tool_call_id="tc1", tool_name="read_file", content="HUGE_CONTENT"),))
    )
    e_a2 = store.append_message(ModelResponse(parts=(TextPart(content="done turn 1"),)))

    # Level 0 保留从 u2 起；u2 之前发生压缩
    e_u2 = store.append_message(
        ModelRequest.user_text("turn 2"),
        runtime_delta="<runtime-context>Time: T2</runtime-context>",
    )
    e_a3 = store.append_message(
        ModelResponse(
            parts=(
                ThinkingPart(content="pre-compact plain thought"),
                ThinkingPart(content="signed crypto", signature="Eq0BC_real_sig"),
                TextPart(content="reply 2"),
            )
        )
    )
    store.append_compaction(
        summary="Goal: finish Wave 1.",
        first_kept_entry_id=e_u2,
        tokens_before=10_000,
        tokens_after=2_500,
        details={"modified_files": ["src/agent_core/session.py"]},
    )
    e_u3 = store.append_message(
        ModelRequest.user_text("turn 3"),
        runtime_delta="<runtime-context>Time: T3</runtime-context>",
    )
    e_a4 = store.append_message(
        ModelResponse(
            parts=(
                ThinkingPart(content="post-compact thought"),
                ToolCallPart(tool_call_id="tc2", tool_name="read_file", args={"path": "b.py"}),
            ),
            finish_reason="tool_call",
        )
    )
    e_r2 = store.append_message(
        ModelRequest(parts=(ToolReturnPart(tool_call_id="tc2", tool_name="read_file", content="RAW_B"),))
    )
    store.append_context_edit(
        masked_replacements={"tc2": "[Masked tool output: b.py]"},
        stripped_thinking_before_entry_id=e_a4,
    )
    _ = (e_u1, e_a1, e_r1, e_a2, e_u3, e_r2)

    snap = JsonlSessionStore(p).load()
    # 展示视图保留全部 9 条原始消息，隐藏 runtime_delta 和 context_edit，平行暴露 compaction_markers
    assert len(snap.messages) == 9
    assert len(snap.compaction_markers) == 1
    assert snap.compaction_markers[0].display_index == 6
    assert isinstance(snap.messages[0], ModelRequest)
    assert len(snap.messages[0].parts) == 1  # runtime_delta 绝不污染展示消息

    # 模型视图：Level 0 将交接合并进 u2（无连续 ModelRequest），压缩前 plain thinking 剥离但加密签名保留，
    # context_edit 替换 tc2 文本并剥离 e_a4 的非加密思考，runtime_delta 忠实回放
    model_view = snap.model_messages
    assert_tool_pairing_valid(model_view)
    assert isinstance(model_view[0], ModelRequest)
    assert model_view[0].system_prompt == "FROZEN_SYS"
    assert "[Compacted]" in model_view[0].parts[0].content
    assert "turn 2" in model_view[0].parts[1].content
    assert "Time: T2" in model_view[0].parts[2].content

    # e_a3 的非加密思考已剥离，加密签名思考保留
    assert isinstance(model_view[1], ModelResponse)
    a3_think = [pt for pt in model_view[1].parts if isinstance(pt, ThinkingPart)]
    assert len(a3_think) == 1 and a3_think[0].signature == "Eq0BC_real_sig"

    # e_a4 受 context_edit 影响已剥离非加密思考，e_r2 已被遮蔽
    assert isinstance(model_view[3], ModelResponse)
    assert not any(isinstance(pt, ThinkingPart) for pt in model_view[3].parts)
    assert isinstance(model_view[4], ModelRequest)
    assert isinstance(model_view[4].parts[0], ToolReturnPart)
    assert model_view[4].parts[0].content == "[Masked tool output: b.py]"

    # Level 1 轮内切分验证（first_kept 指向 ModelResponse，交接与保留尾段自然交替）
    p_l1 = tmp_path / "l1.jsonl"
    s1 = JsonlSessionStore(p_l1, session_id="s_l1")
    s1.ensure_session_meta(system_prompt="SYS1")
    s1.append_message(ModelRequest.user_text("big task"))
    kept_resp = s1.append_message(
        ModelResponse(
            parts=(ToolCallPart(tool_call_id="c9", tool_name="read_file", args={}),),
            finish_reason="tool_call",
        )
    )
    s1.append_message(ModelRequest(parts=(ToolReturnPart(tool_call_id="c9", tool_name="read_file", content="ok"),)))
    s1.append_compaction(summary="Intra-turn summary", first_kept_entry_id=kept_resp)
    mv1 = JsonlSessionStore(p_l1).project_model_view()
    assert_tool_pairing_valid(mv1)
    assert isinstance(mv1[0], ModelRequest) and mv1[0].system_prompt == "SYS1"
    assert isinstance(mv1[1], ModelResponse) and isinstance(mv1[2], ModelRequest)

    # Level 2 全量交接（first_kept=None）
    p_l2 = tmp_path / "l2.jsonl"
    s2 = JsonlSessionStore(p_l2, session_id="s_l2")
    s2.ensure_session_meta(system_prompt="SYS2")
    s2.append_message(ModelRequest.user_text("old"))
    s2.append_message(ModelResponse(parts=(TextPart(content="old reply"),)))
    s2.append_compaction(summary="Full handoff", first_kept_entry_id=None)
    mv2 = JsonlSessionStore(p_l2).project_model_view()
    assert len(mv2) == 1
    assert isinstance(mv2[0], ModelRequest)
    assert mv2[0].system_prompt == "SYS2"
    assert "Full handoff" in mv2[0].parts[0].content


def test_fork_rewind_clear_validation_and_lca_and_orphan_crash_healing(tmp_path: Path) -> None:
    """验证 fork/rewind/clear 强校验、分支隔离、pending_checkpoint 清空、LCA 与孤儿工具自愈。"""
    p = tmp_path / "tree.jsonl"
    store = JsonlSessionStore(p, session_id="s_tree")
    u1 = store.append_message(ModelRequest.user_text("u1", system_prompt="SYS_OLD"))
    a1 = store.append_message(ModelResponse(parts=(TextPart(content="a1"),)))
    u2 = store.append_message(ModelRequest.user_text("u2"))
    a2_tool = store.append_message(
        ModelResponse(
            parts=(ToolCallPart(tool_call_id="tc_hang", tool_name="write_file", args={}),),
            finish_reason="tool_call",
        )
    )
    # 模拟崩溃孤儿（无 pending checkpoint 时）：project_model_view 自动合成中断回执保配对
    healed = store.project_model_view(allow_pending_tail_tools=False)
    assert_tool_pairing_valid(healed)
    assert isinstance(healed[-1], ModelRequest)
    assert isinstance(healed[-1].parts[0], ToolReturnPart)
    assert healed[-1].parts[0].is_error is True

    # 附加一个 awaiting_tools 检查点，然后验证非法目标被拒（400）
    store.append_checkpoint(
        AgentCheckpoint(
            run_id="r1",
            phase="awaiting_tools",
            step=1,
            pending_tool_calls=(ToolCallPart(tool_call_id="tc_hang", tool_name="write_file", args={}),),
        )
    )
    store.append_approval_decision("tc_hang", ApprovalDecision.deny("later"))
    assert store.load().pending_checkpoint is not None

    with pytest.raises(SessionTreeError):
        store.fork("nonexistent")
    with pytest.raises(SessionTreeError):
        store.fork(u1)  # ModelRequest 不可作为目标
    with pytest.raises(SessionTreeError):
        store.rewind(a2_tool)  # 带 tool_calls 的 ModelResponse 不可作为目标

    # 合法 fork 到 a1：清空 pending_checkpoint，旧分支完整保留，写新分支 u3/a3
    branch_info = store.fork(a1, label="alt-branch")
    assert branch_info.head_entry_id == a1
    assert store.load().pending_checkpoint is None

    u3 = store.append_message(ModelRequest.user_text("u3 alt"))
    a3 = store.append_message(ModelResponse(parts=(TextPart(content="a3 alt"),)))
    _ = (u2, u3)

    snap_alt = store.load()
    assert [m.text if isinstance(m, ModelResponse) else m.parts[0].content for m in snap_alt.messages] == [
        "u1",
        "a1",
        "u3 alt",
        "a3 alt",
    ]
    # LCA(a2_tool, a3) 精准回到共同祖先 a1
    assert store.lca(a2_tool, a3) == a1

    # get_tree 结构契约检查
    tree = store.get_tree()
    assert tree["session_id"] == "s_tree"
    assert tree["active_leaf_id"] == a3
    assert len(tree["branches"]) == 1
    assert any(n["entry_id"] == a3 and n["is_on_active_branch"] for n in tree["nodes"])
    assert any(n["entry_id"] == a2_tool and not n["is_on_active_branch"] for n in tree["nodes"])

    # clear 重置到空根并刷新冻结 system_prompt，重启后历史仍为空（关闭 B8 持久层根因）
    store.clear(system_prompt="SYS_FRESH")
    snap_cleared = JsonlSessionStore(p).load()
    assert snap_cleared.messages == ()
    assert snap_cleared.model_messages == ()
    assert snap_cleared.system_prompt == "SYS_FRESH"
    assert snap_cleared.active_leaf_id is None
