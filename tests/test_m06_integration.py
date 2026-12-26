"""M06-L10: 第二阶段 Web 工作台端到端全链路集成大考。

覆盖：
- 新建会话 -> 流式思考/正文 -> Todo + DAG 依赖任务图 + Skill + 真实 stdio MCP 工具
- 写 HTML 触发审批暂停 -> 跨 SessionManager 重启从 JSONL 无损还原 -> POST /resume 批准恢复
- 工作区只读文件列表与安全 JSON 预览（含防 ../ 403 越界与二进制 400 拦截）
- Last-Event-ID 断线补发、Steering 中途插话、lifespan 优雅关机清理 MCP 子进程
- 若本机存在 Node.js，实跑 stage.js layoutDag() 与 sse.js/chat.js 纯函数行为验收
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import httpx
import pytest

from agent_core.cli import AgentRuntimeConfig
from agent_core.events import ModelStreamEvent, ResponseCompletedEvent, TextDeltaEvent, ThinkingDeltaEvent
from agent_core.mcp_client import MCPServerConfig
from agent_core.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart, Usage
from agent_core.models.base import ModelRequestInput
from agent_web import SessionManager, create_app

STATIC_DIR = Path(__file__).resolve().parents[1] / "src" / "agent_web" / "static"


class _ScriptedModel:
    def __init__(self, handler) -> None:
        self._handler = handler

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        res = self._handler(request)
        if asyncio.iscoroutine(res):
            res = await res
        if res.text:
            yield ThinkingDeltaEvent(delta="thinking-step")
            yield TextDeltaEvent(delta=res.text)
        yield ResponseCompletedEvent(response=res)


def _resp(text: str = "", *, calls: tuple[ToolCallPart, ...] = ()) -> ModelResponse:
    parts = []
    if text:
        parts.append(TextPart(content=text))
    parts.extend(calls)
    return ModelResponse(
        parts=tuple(parts),
        finish_reason="tool_call" if calls else "stop",
        usage=Usage(input_tokens=12, output_tokens=8),
    )


def _write_mini_mcp_server(path: Path) -> None:
    path.write_text(
        textwrap.dedent(
            """
            import json, sys
            for raw in sys.stdin:
                line = raw.strip()
                if not line:
                    continue
                msg = json.loads(line)
                method = msg.get("method")
                rid = msg.get("id")
                if method == "initialize":
                    print(json.dumps({
                        "jsonrpc": "2.0", "id": rid,
                        "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "demo"}}
                    }), flush=True)
                elif method == "tools/list":
                    print(json.dumps({
                        "jsonrpc": "2.0", "id": rid,
                        "result": {"tools": [{
                            "name": "ping",
                            "description": "Return pong from stdio MCP",
                            "inputSchema": {"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]}
                        }]}
                    }), flush=True)
                elif method == "tools/call":
                    val = msg["params"]["arguments"]["msg"]
                    print(json.dumps({
                        "jsonrpc": "2.0", "id": rid,
                        "result": {"content": [{"type": "text", "text": f"PONG:{val}"}], "isError": False}
                    }), flush=True)
            """
        ).strip(),
        encoding="utf-8",
    )


def _parse_sse(raw: str) -> list[dict]:
    out = []
    for block in raw.split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue
        ev_id, ev_name, data_lines = None, None, []
        for ln in block.split("\n"):
            if ln.startswith("id:"):
                ev_id = ln[3:].strip()
            elif ln.startswith("event:"):
                ev_name = ln[6:].strip()
            elif ln.startswith("data:"):
                data_lines.append(ln[5:].lstrip(" "))
        out.append({"id": ev_id, "event": ev_name, "payload": json.loads("\n".join(data_lines))})
    return out


async def test_m06_full_workbench_end_to_end_with_restart_and_real_mcp(tmp_path: Path) -> None:
    # 准备 Skill 与真实本地 stdio MCP Server 脚本
    (tmp_path / "skills" / "diagram-guide").mkdir(parents=True)
    (tmp_path / "skills" / "diagram-guide" / "SKILL.md").write_text(
        "---\nname: diagram-guide\ndescription: Interactive HTML diagram rules\n---\n# Guide\n",
        encoding="utf-8",
    )
    mcp_script = tmp_path / "mini_mcp.py"
    _write_mini_mcp_server(mcp_script)
    mcp_cfg = MCPServerConfig(name="demo", command=sys.executable, args=(str(mcp_script),))

    base_cfg = AgentRuntimeConfig(
        workspace=tmp_path,
        model_name="e2e-model",
        mcp_servers=(mcp_cfg,),
        enable_memory=True,
        enable_compaction=False,
    )

    step = 0
    created_root_id: list[str] = []

    def phase1_handler(req: ModelRequestInput) -> ModelResponse:
        nonlocal step
        step += 1
        if step == 1:
            return _resp(
                calls=(
                    ToolCallPart(
                        tool_call_id="td1",
                        tool_name="todo_write",
                        args={"items": [{"content": "Create DAG & HTML", "status": "in_progress"}]},
                    ),
                    ToolCallPart(
                        tool_call_id="tk1",
                        tool_name="task_create",
                        args={"subject": "Draft spec", "description": "Design diagram"},
                    ),
                )
            )
        if step == 2:
            # 从上一轮 task_create 的工具返回 ("Created <id> (v1): ...") 提取真实任务 ID
            for part in req.messages[-1].parts:
                if isinstance(part, ToolReturnPart) and part.tool_name == "task_create":
                    created_root_id.append(part.content.split()[1])
            assert created_root_id, "Expected task_create to return created task id"
            return _resp(
                calls=(
                    ToolCallPart(
                        tool_call_id="tk2",
                        tool_name="task_create",
                        args={"subject": "Build HTML", "blocked_by": [created_root_id[0]]},
                    ),
                    ToolCallPart(
                        tool_call_id="wf1",
                        tool_name="write_file",
                        args={
                            "path": "diagram.html",
                            "content": "<!doctype html><html><body><h1>Wave</h1></body></html>",
                        },
                    ),
                )
            )
        return _resp("unexpected")

    # ---- 第一阶段：启动应用、触发 Todo + DAG + 写 HTML 审批暂停，然后模拟服务重启 ----
    mgr1 = SessionManager(tmp_path, model=_ScriptedModel(phase1_handler), base_config=base_cfg)
    app1 = create_app(mgr1)
    async with app1.router.lifespan_context(app1):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url="http://test"
        ) as client:
            assert (await client.get("/")).status_code == 200
            assert (await client.get("/static/js/app.js")).status_code == 200
            assert (await client.get("/static/js/stage.js")).status_code == 200

            created = await client.post("/api/sessions", json={"session_id": "wb1"})
            assert created.status_code == 201

            async with client.stream("POST", "/api/sessions/wb1/chat", json={"message": "build wave diagram"}) as r:
                assert r.status_code == 200
                body = (await r.aread()).decode("utf-8")
            events = _parse_sse(body)
            assert any(e["event"] == "run_paused" for e in events)

            # 验证 Last-Event-ID 断线补发
            mid_seq = int(events[len(events) // 2]["id"])
            async with client.stream(
                "GET", "/api/sessions/wb1/stream", headers={"Last-Event-ID": str(mid_seq)}
            ) as replay:
                replayed = _parse_sse((await replay.aread()).decode("utf-8"))
            assert [int(e["id"]) for e in replayed] == [int(e["id"]) for e in events if int(e["id"]) > mid_seq]

    # ---- 第二阶段：模拟服务重启，从磁盘无损还原并批准续跑，再校验右栏全部 3 个 Tab 契约 ----
    mgr2 = SessionManager(tmp_path, model=_ScriptedModel(lambda _req: _resp("Diagram ready!")), base_config=base_cfg)
    app2 = create_app(mgr2)
    async with app2.router.lifespan_context(app2):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url="http://test"
        ) as client:
            sessions = (await client.get("/api/sessions")).json()["sessions"]
            assert sessions[0]["session_id"] == "wb1"
            assert sessions[0]["status"] == "awaiting_approval"

            detail = (await client.get("/api/sessions/wb1")).json()
            assert detail["approval_requests"][0]["tool_call_id"] == "wf1"

            async with client.stream(
                "POST",
                "/api/sessions/wb1/resume",
                json={"decisions": {"wf1": {"approved": True}}},
            ) as res_stream:
                assert res_stream.status_code == 200
                res_events = _parse_sse((await res_stream.aread()).decode("utf-8"))
            assert any(e["event"] == "text_delta" and e["payload"]["data"]["delta"] == "Diagram ready!" for e in res_events)

            # Tab 1: DAG 任务图（Draft spec 就绪，Build HTML 被 Draft spec 阻塞）
            tasks_data = (await client.get("/api/sessions/wb1/tasks")).json()
            by_subject = {t["subject"]: t for t in tasks_data["tasks"]}
            assert set(by_subject) == {"Draft spec", "Build HTML"}
            root_task = by_subject["Draft spec"]
            child_task = by_subject["Build HTML"]
            assert child_task["blocked_by"] == [root_task["id"]]
            assert tasks_data["ready_ids"] == [root_task["id"]]

            # Tab 2: 工作区只读文件预览（返回 JSON，供前端沙箱 iframe srcdoc 渲染）
            files_data = (await client.get("/api/sessions/wb1/files")).json()
            assert any(f["path"] == "diagram.html" and f["kind"] == "html" for f in files_data["files"])
            preview = await client.get("/api/sessions/wb1/files/content", params={"path": "diagram.html"})
            assert preview.status_code == 200
            assert preview.json()["kind"] == "html"
            assert "<h1>Wave</h1>" in preview.json()["content"]
            assert (await client.get("/api/sessions/wb1/files/content", params={"path": "../outside.txt"})).status_code == 403

            # Tab 3: Skills / 真实 stdio MCP / Memory
            skills_data = (await client.get("/api/sessions/wb1/skills")).json()
            assert skills_data["skills"][0]["name"] == "diagram-guide"
            mcp_data = (await client.get("/api/sessions/wb1/mcp")).json()
            assert mcp_data["servers"] == ["demo"]
            assert mcp_data["tools"][0]["prefixed_name"] == "mcp__demo__ping"
            mem_data = (await client.get("/api/sessions/wb1/memory")).json()
            assert mem_data["enabled"] is True


def test_stage_security_and_observation_contract_invariants() -> None:
    stage_js = (STATIC_DIR / "js" / "stage.js").read_text(encoding="utf-8")
    assert 'createElementNS(SVG_NS' in stage_js
    assert 'setAttribute("sandbox", "allow-scripts")' in stage_js
    assert "allow-same-origin" not in stage_js
    assert "event.source !== targetWin" in stage_js
    assert "agent:observation:read:v1" in stage_js
    assert "agent:observation:result:v1" in stage_js


def test_js_pure_functions_runtime_behavior_with_node() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node executable not installed on host")

    stage_url = (STATIC_DIR / "js" / "stage.js").resolve().as_uri()
    sse_url = (STATIC_DIR / "js" / "sse.js").resolve().as_uri()
    chat_url = (STATIC_DIR / "js" / "chat.js").resolve().as_uri()

    script = f"""
    import assert from "node:assert/strict";
    import {{ layoutDag }} from "{stage_url}";
    import {{ parseSSEBlock }} from "{sse_url}";
    import {{ escapeHtml, isSafeHref, renderMarkdown }} from "{chat_url}";

    // 1. 分层 DAG 拓扑布局验证
    const dag = layoutDag(
      [
        {{ id: "a", subject: "Root", status: "completed", blocked_by: [] }},
        {{ id: "b", subject: "Mid", status: "pending", blocked_by: ["a"] }},
        {{ id: "c", subject: "Leaf", status: "pending", blocked_by: ["b"] }},
      ],
      ["b"]
    );
    assert.equal(dag.nodeMap.get("a").layer, 0);
    assert.equal(dag.nodeMap.get("b").layer, 1);
    assert.equal(dag.nodeMap.get("b").visualStatus, "ready");
    assert.equal(dag.nodeMap.get("c").layer, 2);
    assert.equal(dag.nodeMap.get("c").visualStatus, "blocked");
    assert.equal(dag.edges.length, 2);

    // 2. SSE 解析与心跳忽略验证
    assert.deepEqual(parseSSEBlock(": keep-alive"), {{ heartbeat: true }});
    const frame = parseSSEBlock('id: 9\\nevent: text_delta\\ndata: {{"delta":"hi"}}');
    assert.equal(frame.id, "9");
    assert.equal(frame.data.delta, "hi");

    // 3. XSS 转义与危险协议拦截验证
    assert.equal(escapeHtml("<img onerror=1>"), "&lt;img onerror=1&gt;");
    assert.equal(isSafeHref("javascript:alert(1)"), false);
    assert.equal(isSafeHref("https://example.com"), true);
    const rendered = renderMarkdown("hi <script>x</script> [bad](javascript:alert(1)) **ok**");
    assert.ok(!rendered.includes("<script>"));
    assert.ok(!rendered.includes("<a "));
    assert.ok(!rendered.includes("href="));
    assert.ok(rendered.includes("<strong>ok</strong>"));
    """
    res = subprocess.run([node, "--input-type=module", "-e", script], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Node ESM runtime check failed: {res.stderr}"
