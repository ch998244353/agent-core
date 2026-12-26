"""M06-L04: SessionManager 多会话生命周期与后台回合调度单元测试。"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from pathlib import Path

import pytest

from agent_core.cli import AgentRuntimeConfig
from agent_core.events import ModelStreamEvent, ResponseCompletedEvent, TextDeltaEvent
from agent_core.messages import ModelResponse, TextPart, ToolCallPart, Usage
from agent_core.models.base import ModelRequestInput, ModelSlot, ModelSlots
from agent_core.permissions import ApprovalDecision
from agent_web import (
    InvalidSessionIdError,
    SessionBusyError,
    SessionManager,
    SessionNotFoundError,
    SessionStateError,
)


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
        usage=Usage(input_tokens=5, output_tokens=5),
    )


def _base_cfg(workspace: Path) -> AgentRuntimeConfig:
    return AgentRuntimeConfig(
        workspace=workspace,
        model_name="default-model",
        enable_memory=False,
        enable_compaction=False,
    )


async def _collect(bus) -> list:
    events = []
    async with aclosing(bus.subscribe()) as stream:
        async for ev in stream:
            events.append(ev)
    return events


async def test_multi_session_isolation_and_invalid_id(tmp_path: Path) -> None:
    def handler(req: ModelRequestInput) -> ModelResponse:
        last = req.messages[-1]
        text = "".join(p.content for p in last.parts if isinstance(p, TextPart))
        return _resp(f"echo:{text}")

    model = _ScriptedModel(handler)
    mgr = SessionManager(tmp_path, model=model, base_config=_base_cfg(tmp_path))
    try:
        for bad in ("", "../evil", "a/b", "a.b", "-start", "x" * 65, "has space"):
            with pytest.raises(InvalidSessionIdError):
                await mgr.create_session(bad)

        with pytest.raises(SessionNotFoundError):
            await mgr.get_session_detail("missing")

        s1 = await mgr.create_session("alice")
        s2 = await mgr.create_session("bob")
        assert s1["status"] == "idle"
        assert s2["status"] == "idle"

        with pytest.raises(SessionStateError):
            await mgr.create_session("alice")

        t1, t2 = await asyncio.gather(
            mgr.start_chat("alice", "hello-alice"),
            mgr.start_chat("bob", "hello-bob"),
        )
        ev1, ev2 = await asyncio.gather(_collect(t1.bus), _collect(t2.bus))
        assert any(e.event == "text_delta" and "hello-alice" in e.data["delta"] for e in ev1)
        assert any(e.event == "text_delta" and "hello-bob" in e.data["delta"] for e in ev2)

        d1 = await mgr.get_session_detail("alice")
        d2 = await mgr.get_session_detail("bob")
        assert d1["message_count"] == 2
        assert d2["message_count"] == 2
        assert "hello-alice" in str(d1["messages"])
        assert "hello-bob" not in str(d1["messages"])

        await mgr.delete_session("bob")
        listed = await mgr.list_sessions()
        assert [item["session_id"] for item in listed] == ["alice"]
    finally:
        await mgr.aclose()


async def test_busy_rejection_and_cancel(tmp_path: Path) -> None:
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stream(_req: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        started.set()
        yield TextDeltaEvent(delta="part1")
        try:
            await release.wait()
        except asyncio.CancelledError:
            raise
        yield ResponseCompletedEvent(response=_resp("done"))

    model = _ScriptedModel(lambda req: slow_stream(req))
    mgr = SessionManager(tmp_path, model=model, base_config=_base_cfg(tmp_path))
    try:
        await mgr.create_session("s1")
        turn = await mgr.start_chat("s1", "work")
        await asyncio.wait_for(started.wait(), timeout=5.0)

        with pytest.raises(SessionBusyError):
            await mgr.start_chat("s1", "double-click")

        with pytest.raises(SessionBusyError):
            await mgr.delete_session("s1")

        assert await mgr.cancel("s1", reason="user clicked stop") is True
        release.set()
        events = await _collect(turn.bus)
        end_events = [e for e in events if e.event == "agent_end"]
        assert end_events and end_events[-1].data["stop_reason"] == "cancelled"
        assert await mgr.cancel("s1") is False
    finally:
        await mgr.aclose()


async def test_steering_during_tool_execution(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    step_count = 0

    def handler(req: ModelRequestInput) -> ModelResponse:
        nonlocal step_count
        step_count += 1
        if step_count == 1:
            return _resp(
                calls=(
                    ToolCallPart(tool_call_id="c1", tool_name="read_file", args={"path": "note.txt"}),
                    ToolCallPart(tool_call_id="c2", tool_name="read_file", args={"path": "note.txt"}),
                )
            )
        all_text = " ".join(
            p.content for m in req.messages for p in m.parts if isinstance(p, TextPart)
        )
        return _resp(f"saw_steer={('SWITCH_TOPIC' in all_text)}")

    model = _ScriptedModel(handler)
    mgr = SessionManager(tmp_path, model=model, base_config=_base_cfg(tmp_path))
    try:
        await mgr.create_session("s1")
        turn = await mgr.start_chat("s1", "read files")
        # 立刻投递中途插话：在第一轮工具批次结束后生效
        await mgr.steer("s1", "SWITCH_TOPIC")
        events = await _collect(turn.bus)
        assert any(e.event == "steering_applied" for e in events)
        assert any(e.event == "text_delta" and e.data["delta"] == "saw_steer=True" for e in events)
    finally:
        await mgr.aclose()


async def test_pause_restart_restore_and_resume(tmp_path: Path) -> None:
    def handler(req: ModelRequestInput) -> ModelResponse:
        # 第一次请求要求写文件触发审批；恢复后拿到工具结果再收尾
        if len(req.messages) == 1:
            return _resp(
                calls=(
                    ToolCallPart(
                        tool_call_id="w1",
                        tool_name="write_file",
                        args={"path": "out.txt", "content": "saved!"},
                    ),
                )
            )
        return _resp("all written")

    mgr1 = SessionManager(tmp_path, model=_ScriptedModel(handler), base_config=_base_cfg(tmp_path))
    await mgr1.create_session("job1")
    turn1 = await mgr1.start_chat("job1", "create out.txt")
    events1 = await _collect(turn1.bus)
    assert any(e.event == "run_paused" for e in events1)

    with pytest.raises(SessionStateError):
        await mgr1.start_chat("job1", "cannot skip approval")

    await mgr1.aclose()

    # 模拟进程重启：新建全新 SessionManager，不加载即能在列表看到待审批状态
    mgr2 = SessionManager(tmp_path, model=_ScriptedModel(handler), base_config=_base_cfg(tmp_path))
    try:
        listed = await mgr2.list_sessions()
        assert len(listed) == 1
        assert listed[0]["session_id"] == "job1"
        assert listed[0]["status"] == "awaiting_approval"
        assert listed[0]["loaded"] is False

        detail = await mgr2.get_session_detail("job1")
        assert detail["status"] == "awaiting_approval"
        assert detail["approval_requests"][0]["tool_name"] == "write_file"

        turn2 = await mgr2.start_resume("job1", {"w1": ApprovalDecision.approve()})
        events2 = await _collect(turn2.bus)
        assert any(e.event == "text_delta" and e.data["delta"] == "all written" for e in events2)
        assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "saved!"

        final_detail = await mgr2.get_session_detail("job1")
        assert final_detail["status"] == "idle"
        assert final_detail["approval_requests"] == []
    finally:
        await mgr2.aclose()


async def test_model_slot_override_and_worker_error_frame(tmp_path: Path) -> None:
    fast_model = _ScriptedModel(lambda _req: _resp("from-fast"))
    default_model = _ScriptedModel(lambda _req: _resp("from-default"))
    slots = ModelSlots(
        providers={"p": default_model, "pf": fast_model},
        slots={
            "default": ModelSlot(provider_name="p", model="m-default"),
            "fast": ModelSlot(provider_name="pf", model="m-fast"),
        },
    )
    mgr = SessionManager(tmp_path, model=slots, base_config=_base_cfg(tmp_path))
    try:
        await mgr.create_session("s1")
        await mgr.set_model_slot("s1", "fast")
        turn = await mgr.start_chat("s1", "hi")
        events = await _collect(turn.bus)
        assert any(e.event == "text_delta" and e.data["delta"] == "from-fast" for e in events)
        assert fast_model.calls[0].model == "m-fast"

        detail = await mgr.get_session_detail("s1")
        assert detail["available_slots"] == ["default", "fast"]
        assert await mgr.get_active_bus("s1") is turn.bus
    finally:
        await mgr.aclose()

    # 异常兜底：模型抛错时仍发 error 帧并关闭总线，不让前端死等
    def boom(_req: ModelRequestInput):
        raise RuntimeError("upstream exploded")

    err_mgr = SessionManager(tmp_path, model=_ScriptedModel(boom), base_config=_base_cfg(tmp_path))
    try:
        await err_mgr.create_session("err1")
        turn_err = await err_mgr.start_chat("err1", "boom")
        events_err = await _collect(turn_err.bus)
        assert turn_err.bus.closed is True
        assert any(
            (e.event == "error" and "upstream exploded" in e.data["message"])
            or (e.event == "agent_end" and e.data["stop_reason"] == "model_error")
            for e in events_err
        )
    finally:
        await err_mgr.aclose()


async def test_idle_ttl_reaper_skips_running_and_paused(tmp_path: Path) -> None:
    now = 100.0
    release = asyncio.Event()
    running_started = asyncio.Event()

    def handler(req: ModelRequestInput):
        text = "".join(p.content for p in req.messages[-1].parts if isinstance(p, TextPart))
        if "hold" in text:
            async def _gen():
                running_started.set()
                await release.wait()
                yield ResponseCompletedEvent(response=_resp("done"))
            return _gen()
        if "pause" in text:
            return _resp(calls=(ToolCallPart(tool_call_id="w1", tool_name="write_file", args={"path": "x", "content": "1"}),))
        return _resp("ok")

    mgr = SessionManager(
        tmp_path,
        model=_ScriptedModel(handler),
        base_config=_base_cfg(tmp_path),
        idle_ttl_seconds=30.0,
        reap_interval_seconds=0.05,
        clock=lambda: now,
    )
    try:
        await mgr.create_session("idle_s")
        await mgr.create_session("paused_s")
        await mgr.create_session("running_s")

        t_pause = await mgr.start_chat("paused_s", "pause")
        await _collect(t_pause.bus)

        t_run = await mgr.start_chat("running_s", "hold")
        await asyncio.wait_for(running_started.wait(), timeout=5.0)

        # 时间快进 60 秒（超过 30 秒 TTL）
        now += 60.0
        evicted = await mgr.reap_idle_once()
        assert evicted == ["idle_s"]

        listed = {item["session_id"]: item for item in await mgr.list_sessions()}
        assert listed["idle_s"]["loaded"] is False
        assert listed["paused_s"]["loaded"] is True
        assert listed["running_s"]["loaded"] is True

        release.set()
        await _collect(t_run.bus)
    finally:
        await mgr.aclose()
