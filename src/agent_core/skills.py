"""M04-L01: SKILL.md YAML Frontmatter 解析、防越界扫描与 load_skill 按需加载工具。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .redaction import escape_envelope_tags, strip_invisible_and_bidi
from .tools import ToolDefinition, ToolRegistry, tool


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """安全解析 Markdown 顶部的 YAML Frontmatter，返回 (metadata, body)。

    边界防呆：
    - 兼容 Windows UTF-8 BOM 与 CRLF/LF 换行；
    - 严格按整行 '---' 界定闭合点，不会误切正文中的 Markdown 分隔线；
    - 强制使用 yaml.safe_load，且在 YAML 畸形或顶层非映射时安全降级为空字典。
    """
    cleaned = text.lstrip("\ufeff")
    lines = cleaned.splitlines(keepends=True)
    if not lines or lines[0].rstrip("\r\n") != "---":
        return {}, cleaned

    closing_index = next(
        (
            idx
            for idx, line in enumerate(lines[1:], start=1)
            if line.rstrip("\r\n") == "---"
        ),
        None,
    )
    if closing_index is None:
        return {}, cleaned

    frontmatter_raw = "".join(lines[1:closing_index])
    body = "".join(lines[closing_index + 1 :]).strip()
    try:
        parsed = yaml.safe_load(frontmatter_raw)
    except yaml.YAMLError:
        return {}, body
    if not isinstance(parsed, dict):
        return {}, body
    return parsed, body


def _fallback_description(body: str) -> str:
    """当 Frontmatter 未提供 description 时，提取正文首个非空行并清理标题符号。"""
    for line in body.splitlines():
        stripped = line.strip()
        if stripped:
            return " ".join(stripped.lstrip("# ").split())
    return "(no description)"


@dataclass(frozen=True, slots=True)
class SkillMetadata:
    """写入静态 Prompt 目录的极薄技能摘要。"""

    name: str
    description: str


@dataclass(frozen=True, slots=True)
class SkillDocument:
    """完整解析后的单个 Skill 文档快照。"""

    name: str
    description: str
    body: str
    raw_content: str
    path: Path
    root_dir: Path
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> SkillMetadata:
        return SkillMetadata(name=self.name, description=self.description)


class SkillLoader:
    """安全扫描并按需加载 `skills/*/SKILL.md` 的技能目录管理器。

    支持多根目录按顺序扫描（后扫描目录中的同名 Skill 覆盖前者，如项目级覆盖全局级），
    且内部始终按名称稳定排序，保障生成的 Skill 目录字节序 100% 稳定以保护 KV Cache。
    """

    def __init__(self, skills_dirs: str | Path | Sequence[str | Path]) -> None:
        if isinstance(skills_dirs, (str, Path)):
            self._skills_dirs: tuple[Path, ...] = (Path(skills_dirs),)
        else:
            self._skills_dirs = tuple(Path(p) for p in skills_dirs)
        self._skills: dict[str, SkillDocument] = {}
        self.scan()

    @property
    def skills_dirs(self) -> tuple[Path, ...]:
        return self._skills_dirs

    def scan(self) -> dict[str, SkillDocument]:
        """重新扫描所有技能根目录，过滤越界符号链接并按名称稳定排序。"""
        discovered: dict[str, SkillDocument] = {}

        for raw_dir in self._skills_dirs:
            if not raw_dir.exists() or not raw_dir.is_dir():
                continue
            root_resolved = raw_dir.resolve()
            for entry in sorted(raw_dir.iterdir(), key=lambda p: p.name):
                if not entry.is_dir():
                    continue
                manifest = entry / "SKILL.md"
                if not manifest.is_file():
                    continue
                try:
                    resolved_manifest = manifest.resolve(strict=True)
                except OSError:
                    continue
                # 防符号链接逃逸：SKILL.md 真实落点必须严格位于当前 skills 根目录内
                if not resolved_manifest.is_relative_to(root_resolved):
                    continue

                raw_content = strip_invisible_and_bidi(resolved_manifest.read_text(encoding="utf-8"))
                metadata, body = parse_frontmatter(raw_content)

                raw_name = metadata.get("name")
                name = strip_invisible_and_bidi(raw_name.strip()) if isinstance(raw_name, str) else ""
                name = name or entry.name

                raw_desc = metadata.get("description")
                description = strip_invisible_and_bidi(raw_desc.strip()) if isinstance(raw_desc, str) else ""
                description = " ".join(description.split()) if description else _fallback_description(body)
                description = escape_envelope_tags(description)

                discovered[name] = SkillDocument(
                    name=escape_envelope_tags(name),
                    description=description,
                    body=body,
                    raw_content=raw_content,
                    path=resolved_manifest,
                    root_dir=root_resolved,
                    metadata=dict(metadata),
                )

        # 按技能名称确定性排序，杜绝不同操作系统文件遍历顺序抖动击穿 Prefix KV Cache
        self._skills = dict(sorted(discovered.items(), key=lambda item: item[0]))
        return dict(self._skills)

    def list_skills(self) -> tuple[SkillMetadata, ...]:
        """返回按名称排序后的全部技能摘要列表。"""
        return tuple(doc.summary for doc in self._skills.values())

    def get(self, name: str) -> SkillDocument | None:
        return self._skills.get(name)

    def render_catalog(self) -> str:
        """渲染可安全锁入静态 System Prompt 的极薄一句话技能目录。"""
        if not self._skills:
            return "(no skills available)"
        return "\n".join(
            f"- {doc.name}: {doc.description}" for doc in self._skills.values()
        )

    def load(self, name: str) -> str:
        """按名称按需读取完整技能正文；未知技能名时返回可用清单引导模型自愈。"""
        normalized = name.strip()
        doc = self._skills.get(normalized)
        if doc is None:
            available = ", ".join(self._skills.keys()) or "(none)"
            return f"Error: Unknown skill '{name}'. Available skills: {available}"
        return doc.raw_content


def create_load_skill_tool(
    loader: SkillLoader,
    *,
    tool_name: str = "load_skill",
) -> ToolDefinition:
    """将 SkillLoader.load 包装为只读、strict Schema 的标准 Agent 工具。"""

    @tool(
        name=tool_name,
        description=(
            "Load the full instructions of an available skill by its exact catalog name. "
            "Call this tool only when a skill in the catalog applies to the current task."
        ),
        read_only=True,
        strict=True,
    )
    def load_skill(name: str) -> str:
        """按名称按需加载完整技能指南。

        Args:
            name: Exact skill name listed in the Skills catalog.
        """
        return loader.load(name)

    return load_skill


def register_skill_tools(
    registry: ToolRegistry,
    loader: SkillLoader,
    *,
    tool_name: str = "load_skill",
) -> ToolDefinition:
    """向 ToolRegistry 注册 load_skill 工具并返回其 ToolDefinition。"""
    definition = create_load_skill_tool(loader, tool_name=tool_name)
    registry.register(definition)
    return definition
