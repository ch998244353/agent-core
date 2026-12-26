"""M04-L06 端到端综合集成验收测试：PromptBuilder + Skill + 四级压缩 + 截断自愈 + 跨会话记忆。"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
import json
from pathlib import Path

from agent_core import (
    AgentSpec,
    CompactionConfig,
    CompactionEvent,
    ContextCompactor,
    ContextLengthExceededError,
    DynamicPromptContext,
    LengthRecoveryConfig,
    LengthRecoveryEvent,
    MemoryBackgroundRunner,
    MemoryStore,
    ModelRequest,
    ModelRequestInput,
    ModelResponse,
    ModelSettings,
    ModelStreamEvent,
    PromptBuilder,
    ResponseCompletedEvent,
    SkillLoader,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolRegistry,
    ToolReturnPart,
    agent_loop,
    assert_tool_pairing_valid,
    estimate_messages_chars,
    register_skill_tools,
    run_agent,
)


class ScriptedProvider:
    """记录每次真实发送给模型的 ModelRequestInput，并按剧本返回响应或抛出指定异常。"""

    def __init__(self, handlers: list[ModelResponse | Exception | Callable[[ModelRequestInput], ModelResponse]]) -> None:
        self._handlers = list(handlers)
        self.captured_requests: list[ModelRequestInput] = []

    async def stream(self, request: ModelRequestInput) -> AsyncIterator[ModelStreamEvent]:
        self.captured_requests.append(request)
        handler = self._handlers.pop(0)
        if isinstance(handler, Exception):
            raise handler
        response = handler(request) if callable(handler) else handler
        yield ResponseCompletedEvent(response=response)


def _make_tool_pair(idx: int, body: str) -> tuple[ModelResponse, ModelRequest]:
    cid = f"hist_{idx}"
    return (
        ModelResponse(
            parts=(ToolCallPart(tool_call_id=cid, tool_name="read_file", args={"i": idx}),),
            finish_reason="tool_call",
        ),
        ModelRequest(
            parts=(ToolReturnPart(tool_call_id=cid, tool_name="read_file", content=body),)
        ),
    )


class TestM04EndToEndIntegration:
    async def test_kv_cache_prefix_byte_identical_and_load_skill_works_end_to_end(
        self, tmp_path: Path
    ) -> None:
        skills_dir = tmp_path / "skills"
        (skills_dir / "review").mkdir(parents=True)
        (skills_dir / "review" / "SKILL.md").write_text(
            "---\nname: review-policy\ndescription: Strict code review checklist\n---\n\n"
            "Always end reviews with token: [CHECKLIST_VERIFIED].",
            encoding="utf-8",
        )
        loader = SkillLoader(skills_dir)
        registry = ToolRegistry()
        register_skill_tools(registry, loader)

        builder = PromptBuilder(
            "You are a precise software engineering agent.",
            workspace_path=tmp_path,
            skill_loader=loader,
        )
        spec = AgentSpec(name="m04-skill-agent")

        # 第 1 轮：模型调用 load_skill("review-policy")，看到规则后按规矩输出 [CHECKLIST_VERIFIED]
        def _after_skill(req: ModelRequestInput) -> ModelResponse:
            last = req.messages[-1]
            assert isinstance(last, ModelRequest)
            ret = last.parts[0]
            assert isinstance(ret, ToolReturnPart)
            assert "[CHECKLIST_VERIFIED]" in ret.content
            return ModelResponse(
                parts=(TextPart(content="Review done. [CHECKLIST_VERIFIED]"),),
                finish_reason="stop",
            )

        model = ScriptedProvider(
            [
                ModelResponse(
                    parts=(
                        ToolCallPart(
                            tool_call_id="tc_skill",
                            tool_name="load_skill",
                            args={"name": "review-policy"},
                        ),
                    ),
                    finish_reason="tool_call",
                ),
                _after_skill,
                ModelResponse(parts=(TextPart(content="Turn 2 answer"),), finish_reason="stop"),
            ]
        )

        res1 = await run_agent(
            spec,
            model,
            "请按评审规范检查代码",
            registry=registry,
            prompt_builder=builder,
            dynamic_context=DynamicPromptContext(current_time="2026-12-16T18:00:00"),
        )
        assert res1.stop_reason == "completed"
        assert "[CHECKLIST_VERIFIED]" in res1.text

        # 第 2 轮：动态时间改变，但静态前缀 system_prompt 字节 100% 一致
        res2 = await run_agent(
            spec,
            model,
            "再补充一条建议",
            registry=registry,
            history=res1.new_messages,
            prompt_builder=builder,
            dynamic_context=DynamicPromptContext(current_time="2026-12-16T18:09:45"),
        )
        assert res2.stop_reason == "completed"

        req_t1_first = model.captured_requests[0].messages[0]
        req_t2_first = model.captured_requests[2].messages[0]
        assert isinstance(req_t1_first, ModelRequest) and isinstance(req_t2_first, ModelRequest)
        assert req_t1_first.system_prompt is not None
        assert req_t1_first.system_prompt.encode("utf-8") == req_t2_first.system_prompt.encode("utf-8")
        assert "2026-12-16" not in req_t1_first.system_prompt

    async def test_60_turn_history_compacts_under_budget_with_valid_pairing_and_events(
        self, tmp_path: Path
    ) -> None:
        summary_model = ScriptedProvider(
            [ModelResponse(parts=(TextPart(content="Goal: inspect 60 files."),), finish_reason="stop")]
        )
        compactor = ContextCompactor(
            tmp_path / "transcripts",
            tmp_path / "tool_results",
            model=summary_model,
            config=CompactionConfig(
                large_result_char_limit=2_000,
                preview_chars=250,
                snip_trigger_messages=50,
                snip_target_messages=30,
                context_char_limit=4_500,
                target_ratio=0.75,
                keep_recent_results=2,
                fit_preview_chars=200,
            ),
        )
        history: list[ModelRequest | ModelResponse] = [
            ModelRequest.user_text("Start 60-file audit", system_prompt="STATIC_SYS")
        ]
        for i in range(60):
            resp, req = _make_tool_pair(i, f"LOG_{i}_" + ("Q" * 1_000))
            history.extend((resp, req))

        main_model = ScriptedProvider(
            [ModelResponse(parts=(TextPart(content="Audit complete."),), finish_reason="stop")]
        )
        events = []
        async for ev in agent_loop(
            AgentSpec(name="long-runner"),
            main_model,
            "Give me the final summary",
            history=history,
            compactor=compactor,
        ):
            events.append(ev)

        compaction_events = [e for e in events if isinstance(e, CompactionEvent)]
        assert len(compaction_events) == 1
        assert compaction_events[0].reactive is False
        assert compaction_events[0].after_chars <= compactor.config.context_char_limit

        sent_messages = main_model.captured_requests[0].messages
        assert_tool_pairing_valid(sent_messages)
        assert estimate_messages_chars(sent_messages) <= compactor.config.context_char_limit

    async def test_reactive_compact_recovers_from_context_length_exceeded(
        self, tmp_path: Path
    ) -> None:
        summary_model = ScriptedProvider(
            [ModelResponse(parts=(TextPart(content="Recovered state summary."),), finish_reason="stop")]
        )
        compactor = ContextCompactor(
            tmp_path / "transcripts",
            tmp_path / "tool_results",
            model=summary_model,
            config=CompactionConfig(
                snip_trigger_messages=100,
                snip_target_messages=50,
                context_char_limit=500_000,  # 故意不触发主动压缩，迫使 API 抛出 context_length
                reactive_keep_recent_messages=3,
            ),
        )
        r0, q0 = _make_tool_pair(0, "early payload")
        r1, q1 = _make_tool_pair(1, "recent payload")
        history = [ModelRequest.user_text("Investigate crash", system_prompt="SYS"), r0, q0, r1, q1]

        main_model = ScriptedProvider(
            [
                ContextLengthExceededError("Prompt exceeds 128k context window"),
                ModelResponse(parts=(TextPart(content="Recovered and answered!"),), finish_reason="stop"),
            ]
        )
        events = []
        async for ev in agent_loop(
            AgentSpec(name="reactive-agent"),
            main_model,
            "Continue now",
            history=history,
            compactor=compactor,
        ):
            events.append(ev)

        reactive_events = [e for e in events if isinstance(e, CompactionEvent) and e.reactive]
        assert len(reactive_events) == 1
        assert len(main_model.captured_requests) == 2
        assert_tool_pairing_valid(main_model.captured_requests[1].messages)
        assert events[-1].stop_reason == "completed"  # type: ignore[union-attr]

    async def test_length_recovery_lowers_effort_and_stitches_truncated_prose(self) -> None:
        spec = AgentSpec(
            name="reasoning-agent",
            model_settings=ModelSettings(reasoning_effort="high", max_tokens=2048),
        )
        model = ScriptedProvider(
            [
                # 第 1 次：高思考吃光配额，正文全空 -> 触发降档 high -> medium
                ModelResponse(
                    parts=(ThinkingPart(content="very long internal reasoning..."),),
                    finish_reason="length",
                ),
                # 第 2 次：降档后写出前半段正文又截断 -> 触发锚点续写
                ModelResponse(
                    parts=(TextPart(content="Section 1: Overview\n"),),
                    finish_reason="length",
                ),
                # 第 3 次：正常收官写出后半段 -> 自动与 Section 1 无缝拼合
                ModelResponse(
                    parts=(TextPart(content="Section 2: Conclusion."),),
                    finish_reason="stop",
                ),
            ]
        )

        events = []
        async for ev in agent_loop(
            spec,
            model,
            "Explain KV cache",
            length_recovery=LengthRecoveryConfig(enabled=True, max_recoveries=3),
        ):
            events.append(ev)

        recovery_events = [e for e in events if isinstance(e, LengthRecoveryEvent)]
        assert len(recovery_events) == 2
        assert recovery_events[0].recovery_kind == "empty"
        assert recovery_events[0].next_effort_override == "medium"
        assert recovery_events[1].recovery_kind == "text"

        # 第 2 次请求确实降档到了 medium，但不可变 spec 原配置仍为 high 未被篡改
        assert model.captured_requests[0].settings.reasoning_effort == "high"
        assert model.captured_requests[1].settings.reasoning_effort == "medium"
        assert spec.model_settings.reasoning_effort == "high"

        completed_events = [e for e in events if isinstance(e, ResponseCompletedEvent)]
        assert completed_events[-1].response.text == "Section 1: Overview\nSection 2: Conclusion."

    async def test_cross_session_memory_extracts_in_background_and_recalls_next_session(
        self, tmp_path: Path
    ) -> None:
        store = MemoryStore(tmp_path / ".memory", workspace_root=tmp_path)
        runner = MemoryBackgroundRunner(store)
        builder = PromptBuilder("You are a helpful coding assistant.")
        spec = AgentSpec(name="mem-agent")

        # 会话 1：用户交代长期偏好，回合结束后后台自动提取落盘
        extract_json = json.dumps(
            [
                {
                    "name": "test-runner",
                    "type": "project",
                    "scope": "persistent",
                    "description": "Always run tests via uv run pytest",
                    "body": "Use uv run pytest -v for every verification step.",
                }
            ]
        )
        mem_model_s1 = ScriptedProvider(
            [ModelResponse(parts=(TextPart(content=extract_json),), finish_reason="stop")]
        )
        main_model_s1 = ScriptedProvider(
            [ModelResponse(parts=(TextPart(content="好的，我会记住用 uv run pytest。"),), finish_reason="stop")]
        )

        res1 = await run_agent(
            spec,
            main_model_s1,
            "记住，我们项目以后运行测试统一用 uv run pytest",
            prompt_builder=builder,
            memory_runner=runner,
            memory_model=mem_model_s1,
        )
        assert res1.stop_reason == "completed"
        await runner.flush()
        assert len(store.list_records()) == 1

        # 会话 2：全新空历史，自动召回刚才落盘的偏好挂在动态尾部，且静态前缀字节 100% 稳定！
        mem_model_s2 = ScriptedProvider(
            [ModelResponse(parts=(TextPart(content="[0]"),), finish_reason="stop")]
        )
        main_model_s2 = ScriptedProvider(
            [ModelResponse(parts=(TextPart(content="运行 uv run pytest -v"),), finish_reason="stop")]
        )

        res2 = await run_agent(
            spec,
            main_model_s2,
            "帮我跑一下单元测试",
            history=(),
            prompt_builder=builder,
            memory_store=store,
            memory_model=mem_model_s2,
        )
        assert res2.stop_reason == "completed"

        s1_req0 = main_model_s1.captured_requests[0].messages[0]
        s2_req0 = main_model_s2.captured_requests[0].messages[0]
        assert isinstance(s1_req0, ModelRequest) and isinstance(s2_req0, ModelRequest)
        # 静态前缀字节跨会话 100% 一致（回忆绝不污染静态系统前缀！）
        assert s1_req0.system_prompt == s2_req0.system_prompt
        # 召回的长期记忆出现在会话 2 请求的尾部动态块中
        tail_texts = [p.content for p in s2_req0.parts if isinstance(p, TextPart)]
        assert any("<runtime-context>" in t and "uv run pytest" in t for t in tail_texts)
