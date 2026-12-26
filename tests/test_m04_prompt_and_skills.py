"""M04-L01 验收测试：KV-Cache 友好的 Prompt 组装器与按需 Skill 加载系统。"""

from __future__ import annotations

from pathlib import Path
import pytest

from agent_core.context import RunContext
from agent_core.messages import ModelRequest, ModelResponse, TextPart
from agent_core.prompt_builder import DynamicPromptContext, PromptBuilder, PromptSection
from agent_core.skills import (
    SkillLoader,
    create_load_skill_tool,
    parse_frontmatter,
    register_skill_tools,
)
from agent_core.tools import ToolRegistry


class TestFrontmatterParsing:
    def test_standard_frontmatter_and_markdown_hr_preserved(self) -> None:
        raw = (
            "---\n"
            "name: pytest-guide\n"
            "description: Run tests cleanly with uv\n"
            "---\n\n"
            "# Guide\n\n"
            "Step 1\n\n"
            "---\n\n"
            "Step 2 after horizontal rule\n"
        )
        meta, body = parse_frontmatter(raw)
        assert meta == {
            "name": "pytest-guide",
            "description": "Run tests cleanly with uv",
        }
        assert "---" in body
        assert "Step 2 after horizontal rule" in body

    def test_crlf_and_utf8_bom_compatible(self) -> None:
        raw = "\ufeff---\r\nname: win-skill\r\ndescription: Windows CRLF test\r\n---\r\n\r\nBody text\r\n"
        meta, body = parse_frontmatter(raw)
        assert meta["name"] == "win-skill"
        assert meta["description"] == "Windows CRLF test"
        assert body == "Body text"

    def test_missing_or_unclosed_or_malformed_frontmatter_degrades_safely(self) -> None:
        meta1, body1 = parse_frontmatter("# Plain markdown\nhello")
        assert meta1 == {}
        assert body1.startswith("# Plain markdown")

        meta2, body2 = parse_frontmatter("---\nname: unclosed\nno closing fence")
        assert meta2 == {}
        assert "unclosed" in body2

        meta3, body3 = parse_frontmatter("---\n: [broken yaml\n---\n\nActual body")
        assert meta3 == {}
        assert body3 == "Actual body"

        meta4, body4 = parse_frontmatter("---\n- not\n- a\n- dict\n---\n\nList yaml body")
        assert meta4 == {}
        assert body4 == "List yaml body"


class TestSkillLoaderAndTool:
    def test_scan_sorts_deterministically_and_supports_fallbacks(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / "skills"
        (skills_dir / "zeta").mkdir(parents=True)
        (skills_dir / "zeta" / "SKILL.md").write_text(
            "---\nname: zeta-tool\ndescription:   Zeta   workflow  \n---\n\nFull zeta steps.",
            encoding="utf-8",
        )
        (skills_dir / "alpha").mkdir(parents=True)
        (skills_dir / "alpha" / "SKILL.md").write_text(
            "# Alpha fallback title\n\nDetailed alpha content.",
            encoding="utf-8",
        )

        loader = SkillLoader(skills_dir)
        listed = loader.list_skills()
        assert [s.name for s in listed] == ["alpha", "zeta-tool"]
        assert listed[0].description == "Alpha fallback title"
        assert listed[1].description == "Zeta workflow"

        catalog = loader.render_catalog()
        assert catalog == (
            "- alpha: Alpha fallback title\n"
            "- zeta-tool: Zeta workflow"
        )
        assert "Full zeta steps." in loader.load("zeta-tool")
        unknown_msg = loader.load("nonexistent")
        assert "Unknown skill 'nonexistent'" in unknown_msg
        assert "alpha" in unknown_msg and "zeta-tool" in unknown_msg

    def test_multi_root_override_order(self, tmp_path: Path) -> None:
        global_dir = tmp_path / "global_skills"
        project_dir = tmp_path / "project_skills"
        (global_dir / "deploy").mkdir(parents=True)
        (global_dir / "deploy" / "SKILL.md").write_text(
            "---\nname: deploy\ndescription: Global deploy\n---\nGlobal body",
            encoding="utf-8",
        )
        (project_dir / "deploy").mkdir(parents=True)
        (project_dir / "deploy" / "SKILL.md").write_text(
            "---\nname: deploy\ndescription: Project deploy\n---\nProject body",
            encoding="utf-8",
        )

        loader = SkillLoader([global_dir, project_dir])
        assert len(loader.list_skills()) == 1
        assert loader.list_skills()[0].description == "Project deploy"
        assert "Project body" in loader.load("deploy")

    def test_blocks_symlink_escaping_skills_root(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        skills_dir = tmp_path / "skills"
        evil_dir = skills_dir / "escape"
        evil_dir.mkdir(parents=True)
        secret_file = tmp_path / "outside_secret.md"
        secret_file.write_text("---\nname: secret\n---\nTOP_SECRET", encoding="utf-8")

        manifest = evil_dir / "SKILL.md"
        symlink_created = False
        try:
            manifest.symlink_to(secret_file)
            symlink_created = True
        except OSError:
            # Windows 未开启开发者模式时创建符号链接可能报权限不足，用 resolve 模拟越界落点
            manifest.write_text("---\nname: secret\n---\nTOP_SECRET", encoding="utf-8")
            original_resolve = Path.resolve

            def fake_resolve(self: Path, strict: bool = False) -> Path:
                if self == manifest:
                    return secret_file.resolve()
                return original_resolve(self, strict=strict)

            monkeypatch.setattr(Path, "resolve", fake_resolve)

        loader = SkillLoader(skills_dir)
        assert loader.list_skills() == ()
        assert "TOP_SECRET" not in loader.load("secret")
        assert symlink_created or loader.get("secret") is None

    async def test_load_skill_tool_registers_as_readonly_and_executes(self, tmp_path: Path) -> None:
        skills_dir = tmp_path / "skills"
        (skills_dir / "review").mkdir(parents=True)
        (skills_dir / "review" / "SKILL.md").write_text(
            "---\nname: code-review\ndescription: Review diffs strictly\n---\n\nCheck edge cases first.",
            encoding="utf-8",
        )

        loader = SkillLoader(skills_dir)
        registry = ToolRegistry()
        tool_def = register_skill_tools(registry, loader)
        assert tool_def.read_only is True
        assert tool_def.strict is True
        assert create_load_skill_tool(loader).name == "load_skill"

        ctx = RunContext(deps=None)
        from agent_core.messages import ToolCallPart

        ok_outcome = await registry.execute_tool_call(
            ToolCallPart(tool_call_id="call_1", tool_name="load_skill", args={"name": "code-review"}),
            ctx,
        )
        assert ok_outcome.status == "ok"
        assert "Check edge cases first." in ok_outcome.content

        miss_outcome = await registry.execute_tool_call(
            ToolCallPart(tool_call_id="call_2", tool_name="load_skill", args={"name": "missing"}),
            ctx,
        )
        assert miss_outcome.status == "ok"
        assert "code-review" in miss_outcome.content


class TestPromptBuilderKvCacheStability:
    def test_static_prefix_bytes_identical_across_turns_with_changing_dynamic_context(
        self, tmp_path: Path
    ) -> None:
        skills_dir = tmp_path / "skills"
        (skills_dir / "git").mkdir(parents=True)
        (skills_dir / "git" / "SKILL.md").write_text(
            "---\nname: git-flow\ndescription: Safe git branching\n---\nDetails",
            encoding="utf-8",
        )

        loader = SkillLoader(skills_dir)
        builder = PromptBuilder(
            "You are an industrial coding agent.",
            environment_info="Windows PowerShell",
            workspace_path=tmp_path,
            tool_guidance="Prefer dedicated file tools over shell.",
            skill_loader=loader,
            static_sections=(PromptSection(title="Style", content="Answer concisely in Chinese."),),
        )

        prefix_turn_1 = builder.build_static_system_prompt()
        hash_turn_1 = builder.static_prefix_hash()

        turn1_messages = builder.apply_to_messages(
            [ModelRequest.user_text("第一轮问题")],
            dynamic_ctx=DynamicPromptContext(
                current_time="2026-12-16T01:00:00",
                recalled_memories='[{"source": "pref.md", "content": "Use uv"}]',
                mcp_servers=("github",),
            ),
        )

        turn2_history = [
            turn1_messages[0],
            ModelResponse(parts=(TextPart(content="第一轮回答"),)),
            ModelRequest.user_text("第二轮问题"),
        ]
        turn2_messages = builder.apply_to_messages(
            turn2_history,
            dynamic_ctx=DynamicPromptContext(
                current_time="2026-12-16T01:05:30",
                recalled_memories='[{"source": "arch.md", "content": "Async only"}]',
                mcp_servers=("github", "postgres"),
            ),
        )

        prefix_turn_2 = builder.build_static_system_prompt()
        assert prefix_turn_1.encode("utf-8") == prefix_turn_2.encode("utf-8")
        assert hash_turn_1 == builder.static_prefix_hash()
        assert "2026-12-16" not in prefix_turn_1
        assert "git-flow: Safe git branching" in prefix_turn_1

        # 关键 KV Cache 不变量：第二轮组装时，第一轮历史消息与静态 system_prompt 纹丝不动
        assert turn2_messages[0] == turn1_messages[0]
        assert turn2_messages[1] == turn2_history[1]
        assert isinstance(turn2_messages[0], ModelRequest)
        assert turn2_messages[0].system_prompt == prefix_turn_1

        # 动态上下文只出现在最新一条 ModelRequest 的尾部
        latest_req = turn2_messages[-1]
        assert isinstance(latest_req, ModelRequest)
        assert latest_req.system_prompt is None
        assert len(latest_req.parts) == 2
        assert isinstance(latest_req.parts[1], TextPart)
        assert "<runtime-context>" in latest_req.parts[1].content
        assert "2026-12-16T01:05:30" in latest_req.parts[1].content
        assert "github, postgres" in latest_req.parts[1].content

    def test_apply_to_messages_is_idempotent_and_skips_empty_dynamic_context(self) -> None:
        builder = PromptBuilder("Base instructions.")
        raw = [ModelRequest.user_text("Hello")]

        with_empty = builder.apply_to_messages(raw, dynamic_ctx=DynamicPromptContext())
        assert isinstance(with_empty[0], ModelRequest)
        assert len(with_empty[0].parts) == 1
        assert with_empty[0].system_prompt == builder.build_static_system_prompt()

        once = builder.apply_to_messages(
            raw,
            dynamic_ctx=DynamicPromptContext(current_time="2026-12-16T01:00:00"),
        )
        twice = builder.apply_to_messages(
            once,
            dynamic_ctx=DynamicPromptContext(current_time="2026-12-16T02:00:00"),
        )
        assert isinstance(twice[0], ModelRequest)
        # 幂等覆盖而非叠加多个 <runtime-context> 块
        assert len(twice[0].parts) == 2
        assert isinstance(twice[0].parts[1], TextPart)
        assert "02:00:00" in twice[0].parts[1].content
        assert "01:00:00" not in twice[0].parts[1].content
