"""M02-L02 实证测试：@tool 签名反射、Docstring 提取、动态校验与 strict JSON Schema 规范化。"""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError
import pytest

from agent_core.context import RunContext
from agent_core.tools import ToolDefinition, ToolSchemaError, parse_docstring, tool


class SortOrder(str, Enum):
    ASC = "asc"
    DESC = "desc"


class FilterSpec(BaseModel):
    keyword: str = Field(description="搜索关键词", min_length=1)
    include_hidden: bool = False


def test_parse_docstring_supports_google_and_sphinx_styles() -> None:
    google_doc = """
    查询项目文件列表。

    Args:
        directory (str): 目标子目录路径。
            支持相对路径。
        limit: 返回的最大条数。

    Returns:
        文件列表文本。
    """
    summary, params = parse_docstring(google_doc)
    assert summary == "查询项目文件列表。"
    assert params == {
        "directory": "目标子目录路径。 支持相对路径。",
        "limit": "返回的最大条数。",
    }

    sphinx_doc = """
    计算指标。

    :param metric: 指标名称
    :param int window: 滑动窗口天数
    :returns: 汇总结果
    """
    s_summary, s_params = parse_docstring(sphinx_doc)
    assert s_summary == "计算指标。"
    assert s_params == {"metric": "指标名称", "window": "滑动窗口天数"}


def test_tool_strips_run_context_and_reflects_rich_types() -> None:
    @tool(read_only=True)
    async def search_files(
        ctx: RunContext[dict[str, str]],
        query: Annotated[str, Field(description="显式注解优先于 Docstring")],
        order: SortOrder = SortOrder.ASC,
        mode: Literal["fast", "deep"] = "fast",
        limit: int | None = None,
    ) -> str:
        """按关键字检索文件。

        Args:
            query: 这段描述应被 Field 覆盖。
            order: 排序方式。
            limit: 最大返回数。
        """
        return f"{ctx.deps['root']}:{query}:{order.value}:{mode}:{limit}"

    assert isinstance(search_files, ToolDefinition)
    assert search_files.takes_ctx is True
    assert search_files.is_async is True
    assert search_files.read_only is True

    schema = search_files.to_tool_schema()
    assert schema.name == "search_files"
    assert schema.description == "按关键字检索文件。"
    props = schema.parameters["properties"]
    assert "ctx" not in props
    assert props["query"]["description"] == "显式注解优先于 Docstring"
    assert props["order"]["description"] == "排序方式。"
    assert props["limit"]["description"] == "最大返回数。"
    assert schema.parameters["required"] == ["query"]
    assert "title" not in schema.parameters

    validated = search_files.validate_args({"query": "loop", "order": "desc"})
    assert validated["query"] == "loop"
    assert validated["order"] is SortOrder.DESC
    assert validated["mode"] == "fast"
    assert validated["limit"] is None

    # extra="forbid" 应拦截模型幻觉编造的未知参数名
    with pytest.raises(ValidationError):
        search_files.validate_args({"query": "loop", "hallucinated": 123})


def test_bare_tool_decorator_and_direct_callable() -> None:
    @tool
    def add(a: int, b: int = 1) -> int:
        """两数相加。"""
        return a + b

    assert add.takes_ctx is False
    assert add.is_async is False
    assert add(2, 3) == 5
    assert add.to_tool_schema().parameters["required"] == ["a"]


def test_strict_schema_enforces_additional_properties_required_and_folds_constraints() -> None:
    @tool(strict=True)
    def run_query(
        query: Annotated[str, Field(min_length=2, description="查询串")],
        tags: list[str],
        filter_spec: FilterSpec,
        limit: int | None = 10,
    ) -> str:
        """执行严格模式查询。"""
        return f"{query}:{tags}:{filter_spec.keyword}:{limit}"

    schema = run_query.to_tool_schema()
    assert schema.strict is True
    params = schema.parameters

    # 根对象必须禁用额外字段、全量 required、且不含 default
    assert params["additionalProperties"] is False
    assert set(params["required"]) == {"query", "tags", "filter_spec", "limit"}
    assert "default" not in params["properties"]["limit"]

    # minLength 不被 OpenAI strict 支持，应剥离并折入 description
    assert "minLength" not in params["properties"]["query"]
    assert "minLength=2" in params["properties"]["query"]["description"]

    # 嵌套 $defs 中的 FilterSpec 也必须递归严格化
    defs = params["$defs"]["FilterSpec"]
    assert defs["additionalProperties"] is False
    assert set(defs["required"]) == {"keyword", "include_hidden"}
    assert "default" not in defs["properties"]["include_hidden"]
    assert "minLength" not in defs["properties"]["keyword"]
    assert "minLength=1" in defs["properties"]["keyword"]["description"]

    # validate_args 仍保留强类型 FilterSpec 实例而不是裸 dict
    validated = run_query.validate_args(
        {
            "query": "abc",
            "tags": ["py"],
            "filter_spec": {"keyword": "k"},
            "limit": None,
        }
    )
    assert isinstance(validated["filter_spec"], FilterSpec)
    assert validated["filter_spec"].keyword == "k"


def test_strict_mode_rejects_untyped_list_and_invalid_signatures() -> None:
    with pytest.raises(ToolSchemaError, match="typed array items"):

        @tool(strict=True)
        def bad_strict_list(items: list) -> str:
            return str(items)

    with pytest.raises(ToolSchemaError, match="explicit named parameters"):

        @tool
        def bad_varargs(*args: str) -> str:
            return ",".join(args)

    with pytest.raises(ToolSchemaError, match="timeout"):

        @tool(timeout=0)
        def bad_timeout(x: int) -> int:
            return x

    with pytest.raises(ToolSchemaError, match="takes_ctx=True"):

        @tool(takes_ctx=True)
        def bad_ctx() -> str:
            return "oops"
