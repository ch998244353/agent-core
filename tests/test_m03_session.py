"""M03-L04 实证单测：Append-only JSONL 账本、四阶段 Checkpoint 与崩盘容错重放。"""

from __future__ import annotations

from pathlib import Path

from agent_core.messages import (
    ModelRequest,
    ModelResponse,
    RetryPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    Usage,
)
from agent_core.permissions import ApprovalDecision, ApprovalRequest
from agent_core.session import AgentCheckpoint, JsonlSessionStore


def test_jsonl_roundtrip_messages_checkpoint_and_approvals(tmp_path: Path) -> None:
    """全类型消息、四阶段 Checkpoint 与审批决议写入 JSONL 后，跨实例无损重放还原。"""
    jsonl_path = tmp_path / "sessions" / "demo.jsonl"
    writer = JsonlSessionStore(jsonl_path, session_id="sess_001")

    req = ModelRequest.user_text("读 a.py 并写 b.py", system_prompt="You are helpful.")
    resp = ModelResponse(
        parts=(
            ThinkingPart(content="先读再写"),
            ToolCallPart(tool_call_id="tc_read", tool_name="read_file", args={"path": "a.py"}),
            ToolCallPart(
                tool_call_id="tc_write",
                tool_name="write_file",
                args={"path": "b.py", "content": "hi"},
            ),
        ),
        model="mock-gpt",
        finish_reason="tool_call",
        usage=Usage(input_tokens=100, output_tokens=40, reasoning_tokens=15),
    )
    writer.append_messages([req, resp])

    paused_cp = AgentCheckpoint(
        run_id="run_42",
        phase="awaiting_tools",
        step=1,
        assistant_message=resp,
        completed_tool_results=(
            ToolReturnPart(tool_call_id="tc_read", tool_name="read_file", content="1: hello"),
            RetryPart(content="minor hint", tool_call_id="tc_other", tool_name="other"),
        ),
        pending_tool_calls=(
            ToolCallPart(
                tool_call_id="tc_write",
                tool_name="write_file",
                args={"path": "b.py", "content": "hi"},
            ),
        ),
        approval_requests=(
            ApprovalRequest(
                tool_call_id="tc_write",
                tool_name="write_file",
                args={"path": "b.py", "content": "hi"},
                reason="Tool 'write_file' modifies workspace state on 'b.py'",
                risk_level="medium",
            ),
        ),
        retries_by_tool={"edit_file": 1},
        consecutive_errors=0,
        usage=Usage(input_tokens=100, output_tokens=40, reasoning_tokens=15),
    )
    writer.append_checkpoint(paused_cp)
    writer.append_approval_decision("tc_write", ApprovalDecision.approve(decided_by="alice"))

    # 模拟全新进程打开同一个 JSONL 文件重放
    reader = JsonlSessionStore(jsonl_path)
    snap = reader.load()

    assert snap.session_id == "sess_001"
    assert snap.corrupted_lines == 0
    assert snap.messages == (req, resp)
    assert snap.latest_checkpoint == paused_cp
    assert snap.pending_checkpoint == paused_cp
    assert snap.approval_decisions == {
        "tc_write": ApprovalDecision.approve(decided_by="alice")
    }


def test_checkpoint_lifecycle_clears_pending_when_completed(tmp_path: Path) -> None:
    """当后续追加 tools_completed / final_response 后，pending_checkpoint 自动清空。"""
    store = JsonlSessionStore(tmp_path / "life.jsonl", session_id="sess_002")

    cp1 = AgentCheckpoint(
        run_id="r1",
        phase="awaiting_tools",
        step=1,
        pending_tool_calls=(ToolCallPart(tool_call_id="c1", tool_name="write_file", args={}),),
    )
    store.append_checkpoint(cp1)
    assert store.load().pending_checkpoint == cp1

    cp2 = AgentCheckpoint(run_id="r1", phase="tools_completed", step=1)
    store.append_checkpoint(cp2)
    snap2 = store.load()
    assert snap2.latest_checkpoint == cp2
    assert snap2.pending_checkpoint is None

    cp3 = AgentCheckpoint(run_id="r1", phase="final_response", step=2)
    store.append_checkpoint(cp3)
    snap3 = store.load()
    assert snap3.latest_checkpoint == cp3
    assert snap3.pending_checkpoint is None
    assert len(snap3.checkpoints) == 3


def test_jsonl_crash_recovery_skips_truncated_tail_line(tmp_path: Path) -> None:
    """模拟进程写盘中途断电留下半截 JSON 残行，重放时跳过坏行而不丢失前序历史。"""
    jsonl_path = tmp_path / "crash.jsonl"
    store = JsonlSessionStore(jsonl_path, session_id="sess_crash")
    m1 = ModelRequest.user_text("第一句")
    m2 = ModelResponse(parts=(TextPart(content="回复一"),))
    store.append_messages([m1, m2])

    # 人为在文件末尾写入一条未写完的半截 JSON 行
    with jsonl_path.open("a", encoding="utf-8") as fp:
        fp.write('{"schema_version":1,"record_type":"message","payload":{"role":"req\n')

    replayed = JsonlSessionStore(jsonl_path).load()
    assert replayed.session_id == "sess_crash"
    assert replayed.messages == (m1, m2)
    assert replayed.corrupted_lines == 1
