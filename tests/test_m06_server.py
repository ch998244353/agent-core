"""M06-L06: FastAPI REST + SSE 服务全套路由与安全边界测试（基于 httpx ASGITransport）。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
import json
from pathlib import Path

import httpx
import pytest

from agent_core.cli import AgentRuntimeConfig
from agent_core.events import ModelStreamEvent, ResponseCompletedEvent, TextDeltaEvent, ThinkingDeltaEvent
from agent_core.messages import ModelResponse, TextPart, ToolCallPart, Usage
from agent_core.models.base import ModelRequestInput, ModelSlot, ModelSlots
from agent_web import SessionManager, create_app


class _ScriptedModel:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[ModelRequestInput] = []

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        self.calls.append(request)
        result = self._handler(request)
        if asyncio.iscoroutine(result):
            result = await result
        if isinstance(result, ModelResponse):
            if result.text:
                yield ThinkingDeltaEvent(delta="plan")
                yield TextDeltaEvent(delta=result.text)
            yield ResponseCompletedEvent(response=result)
            return
        async for ev in result:
            yield ev


def _resp(text: str = "", *, calls: tuple[ToolCallPart, ...] = ()) -> ModelResponse:
    parts = []
    if text:
        parts.append(TextPart(content=text))
    parts.extend(calls)
    return ModelResponse(
        parts=tuple(parts),
        finish_reason="tool_call" if calls else "stop",
        usage=Usage(input_tokens=8, output_tokens=4),
    )


def _base_cfg(workspace: Path) -> AgentRuntimeConfig:
    return AgentRuntimeConfig(
        workspace=workspace,
        model_name="default-model",
        enable_memory=True,
        enable_compaction=False,
    )


def _parse_sse_text(raw: str) -> tuple[list[dict], int]:
    """解析 SSE 原始文本，返回 (事件字典列表, 心跳帧计数)。"""
    events: list[dict] = []
    heartbeats = 0
    for block in raw.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if block.startswith(":"):
            heartbeats += 1
            continue
        ev_id = None
        ev_name = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("id:"):
                ev_id = line[3:].strip()
            elif line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
        payload = json.loads("\n".join(data_lines))
        events.append({"id": ev_id, "event": ev_name, "payload": payload})
    return events, heartbeats


async def test_sessions_crud_model_switch_and_sse_chat_replay(tmp_path: Path) -> None:
    fast_model = _ScriptedModel(lambda _req: _resp("fast-reply"))
    default_model = _ScriptedModel(lambda _req: _resp("default-reply"))
    slots = ModelSlots(
        providers={"d": default_model, "f": fast_model},
        slots={
            "default": ModelSlot(provider_name="d", model="m-default"),
            "fast": ModelSlot(provider_name="f", model="m-fast"),
        },
    )
    mgr = SessionManager(tmp_path, model=slots, base_config=_base_cfg(tmp_path))
    app = create_app(mgr, heartbeat_seconds=10.0)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.get("/api/health")).json() == {"status": "ok"}

            bad = await client.post("/api/sessions", json={"session_id": "../escape"})
            assert bad.status_code == 400

            created = await client.post("/api/sessions", json={"session_id": "s1"})
            assert created.status_code == 201
            assert created.json()["session_id"] == "s1"

            # 切换模型槽位为 fast
            patched = await client.patch("/api/sessions/s1/model", json={"model": "fast"})
            assert patched.status_code == 200
            assert patched.json()["model"] == "fast"

            # 发起 SSE 流式对话并校验防缓冲响应头
            async with client.stream("POST", "/api/sessions/s1/chat", json={"message": "hi"}) as resp:
                assert resp.status_code == 200
                assert "text/event-stream" in resp.headers["content-type"]
                assert resp.headers["cache-control"] == "no-cache"
                assert resp.headers["x-accel-buffering"] == "no"
                body = (await resp.aread()).decode("utf-8")

            events, _ = _parse_sse_text(body)
            assert any(e["event"] == "text_delta" and e["payload"]["data"]["delta"] == "fast-reply" for e in events)
            assert any(e["event"] == "agent_end" for e in events)
            assert len(events) >= 3

            # 使用 Last-Event-ID 断线续传：只补发大于该序号的尾部事件
            cut_id = int(events[1]["id"])
            async with client.stream(
                "GET",
                "/api/sessions/s1/stream",
                headers={"Last-Event-ID": str(cut_id)},
            ) as replay_resp:
                assert replay_resp.status_code == 200
                replay_body = (await replay_resp.aread()).decode("utf-8")

            replayed, _ = _parse_sse_text(replay_body)
            assert [int(e["id"]) for e in replayed] == [int(e["id"]) for e in events if int(e["id"]) > cut_id]

            # 非法 Last-Event-ID 返回 400
            bad_hdr = await client.get("/api/sessions/s1/stream", headers={"Last-Event-ID": "abc"})
            assert bad_hdr.status_code == 400

            detail = await client.get("/api/sessions/s1")
            assert detail.status_code == 200
            assert detail.json()["available_slots"] == ["default", "fast"]
            assert detail.json()["message_count"] == 2

            deleted = await client.delete("/api/sessions/s1")
            assert deleted.status_code == 200
            assert (await client.get("/api/sessions/s1")).status_code == 404


async def test_busy_409_heartbeat_steer_and_cancel(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    step = 0

    def handler(req: ModelRequestInput):
        nonlocal step
        step += 1
        text = " ".join(p.content for m in req.messages for p in m.parts if isinstance(p, TextPart))
        if "slow" in text:
            async def _slow():
                started.set()
                yield TextDeltaEvent(delta="working")
                await release.wait()
                yield ResponseCompletedEvent(response=_resp("finished"))
            return _slow()
        if step == 1:
            return _resp(calls=(ToolCallPart(tool_call_id="r1", tool_name="read_file", args={"path": "a.txt"}),))
        return _resp(f"steered={('TURN_LEFT' in text)}")

    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    mgr = SessionManager(tmp_path, model=_ScriptedModel(handler), base_config=_base_cfg(tmp_path))
    app = create_app(mgr, heartbeat_seconds=0.03)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            await client.post("/api/sessions", json={"session_id": "busy1"})

            async def consume_slow() -> str:
                async with client.stream("POST", "/api/sessions/busy1/chat", json={"message": "slow"}) as r:
                    assert r.status_code == 200
                    return (await r.aread()).decode("utf-8")

            chat_task = asyncio.create_task(consume_slow())
            await asyncio.wait_for(started.wait(), timeout=5.0)
            await asyncio.sleep(0.08)  # 触发至少一次 SSE 心跳

            # 并发双发 -> 409
            dup = await client.post("/api/sessions/busy1/chat", json={"message": "second"})
            assert dup.status_code == 409

            # 一键停止
            cancel_resp = await client.post("/api/sessions/busy1/cancel", json={"reason": "stop now"})
            assert cancel_resp.status_code == 200
            assert cancel_resp.json()["cancelled"] is True
            release.set()

            slow_body = await chat_task
            events, heartbeats = _parse_sse_text(slow_body)
            assert heartbeats >= 1
            assert any(e["event"] == "agent_end" and e["payload"]["data"]["stop_reason"] == "cancelled" for e in events)

            # 测试 Steering 插话接口
            await client.post("/api/sessions", json={"session_id": "steer1"})
            step = 0
            turn = await mgr.start_chat("steer1", "read file")
            steer_resp = await client.post(
                "/api/sessions/steer1/steer",
                json={"content": "TURN_LEFT", "mode": "steering"},
            )
            assert steer_resp.status_code == 200
            async with client.stream("GET", "/api/sessions/steer1/stream") as s:
                steer_body = (await s.aread()).decode("utf-8")
            await turn.task
            steer_events, _ = _parse_sse_text(steer_body)
            assert any(e["event"] == "text_delta" and e["payload"]["data"]["delta"] == "steered=True" for e in steer_events)


async def test_pause_resume_and_observation_file_security(tmp_path: Path) -> None:
    # 准备测试文件、技能、二进制文件与静态目录
    (tmp_path / "demo.html").write_text("<h1>Hello</h1>", encoding="utf-8")
    (tmp_path / "big.txt").write_text("A" * 1000, encoding="utf-8")
    (tmp_path / "bin.dat").write_bytes(b"\x00\x01\x02binary")
    (tmp_path / "skills" / "demo-skill").mkdir(parents=True)
    (tmp_path / "skills" / "demo-skill" / "SKILL.md").write_text(
        "---\nname: demo-skill\ndescription: A sample skill\n---\n# Body\n",
        encoding="utf-8",
    )
    static_dir = tmp_path / "_static"
    static_dir.mkdir()
    (static_dir / "index.html").write_text("<html><body>OK</body></html>", encoding="utf-8")

    def handler(req: ModelRequestInput) -> ModelResponse:
        if len(req.messages) == 1:
            return _resp(
                calls=(
                    ToolCallPart(
                        tool_call_id="w1",
                        tool_name="write_file",
                        args={"path": "created.txt", "content": "approved-text"},
                    ),
                )
            )
        return _resp("resumed-ok")

    mgr = SessionManager(tmp_path, model=_ScriptedModel(handler), base_config=_base_cfg(tmp_path))
    app = create_app(mgr, max_preview_bytes=128, static_dir=static_dir)

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            # 静态入口页
            idx = await client.get("/")
            assert idx.status_code == 200 and "OK" in idx.text

            await client.post("/api/sessions", json={"session_id": "s1"})

            # 1. 触发审批暂停 -> 校验状态与卡片 -> POST /resume 批准续跑
            async with client.stream("POST", "/api/sessions/s1/chat", json={"message": "write"}) as r1:
                body1 = (await r1.aread()).decode("utf-8")
            ev1, _ = _parse_sse_text(body1)
            assert any(e["event"] == "run_paused" for e in ev1)

            detail = (await client.get("/api/sessions/s1")).json()
            assert detail["status"] == "awaiting_approval"
            assert detail["approval_requests"][0]["tool_call_id"] == "w1"

            async with client.stream(
                "POST",
                "/api/sessions/s1/resume",
                json={"decisions": {"w1": {"approved": True}}},
            ) as r2:
                assert r2.status_code == 200
                body2 = (await r2.aread()).decode("utf-8")
            ev2, _ = _parse_sse_text(body2)
            assert any(e["event"] == "text_delta" and e["payload"]["data"]["delta"] == "resumed-ok" for e in ev2)
            assert (tmp_path / "created.txt").read_text(encoding="utf-8") == "approved-text"

            # 2. 观测路由：todos / tasks / skills / mcp / memory
            rt = await mgr.get_runtime("s1")
            rt.todo_manager.update([{"content": "step 1", "status": "in_progress"}])
            rt.task_store.create(subject="Build UI")

            assert (await client.get("/api/sessions/s1/todos")).json()["items"][0]["content"] == "step 1"
            tasks_json = (await client.get("/api/sessions/s1/tasks")).json()
            assert len(tasks_json["tasks"]) == 1 and len(tasks_json["ready_ids"]) == 1
            skills_json = (await client.get("/api/sessions/s1/skills")).json()
            assert skills_json["skills"][0]["name"] == "demo-skill"
            assert (await client.get("/api/sessions/s1/mcp")).json() == {"servers": [], "tools": []}
            mem_json = (await client.get("/api/sessions/s1/memory")).json()
            assert mem_json["enabled"] is True

            # 3. 文件列表与安全只读预览
            files_json = (await client.get("/api/sessions/s1/files")).json()
            paths = {f["path"] for f in files_json["files"]}
            assert "demo.html" in paths and "created.txt" in paths

            html_resp = await client.get("/api/sessions/s1/files/content", params={"path": "demo.html"})
            assert html_resp.status_code == 200
            assert html_resp.headers["content-type"].startswith("application/json")
            assert html_resp.json()["kind"] == "html"
            assert html_resp.json()["content"] == "<h1>Hello</h1>"

            # 大文件按 max_preview_bytes 截断
            big_resp = await client.get("/api/sessions/s1/files/content", params={"path": "big.txt"})
            assert big_resp.status_code == 200
            assert big_resp.json()["truncated"] is True
            assert len(big_resp.json()["content"]) == 128

            # 二进制文件拦截 -> 400
            bin_resp = await client.get("/api/sessions/s1/files/content", params={"path": "bin.dat"})
            assert bin_resp.status_code == 400

            # 越界路径拦截 -> 403
            esc_resp = await client.get("/api/sessions/s1/files/content", params={"path": "../../etc/passwd"})
            assert esc_resp.status_code == 403
