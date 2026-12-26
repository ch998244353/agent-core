"""M02: @tool 函数签名反射、Docstring 提取、Pydantic 动态校验与 strict JSON Schema 规范化。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import inspect
import json
import re
import time
from typing import Annotated, Any, Literal, get_args, get_origin, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model, model_validator
from pydantic.fields import FieldInfo

from .context import AgentError, ModelRetry, RunCancelledError, RunContext, ToolFailed
from .messages import RetryPart, ToolCallPart, ToolReturnPart
from .models.base import ToolSchema

ToolPrepareFunc = Callable[[RunContext[Any], ToolSchema], ToolSchema | None | Awaitable[ToolSchema | None]]
ArgsValidatorFunc = Callable[[RunContext[Any], dict[str, Any]], None | Awaitable[None]]

# OpenAI strict mode 不支持的 JSON Schema 约束关键字（转写入 description 供模型参考，避免 API 400）
_STRICT_INCOMPATIBLE_KEYS: tuple[str, ...] = (
    "minLength",
    "maxLength",
    "pattern",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "minItems",
    "maxItems",
    "uniqueItems",
)

# 判断数组 items 是否携带有效元素类型声明的关键字集合
_TYPE_BEARING_KEYS: frozenset[str] = frozenset(
    {"type", "$ref", "anyOf", "oneOf", "allOf", "enum", "const", "prefixItems"}
)

_GOOGLE_SECTION_HEADERS = frozenset(
    {
        "args:",
        "arguments:",
        "params:",
        "parameters:",
        "returns:",
        "return:",
        "raises:",
        "yields:",
        "examples:",
        "example:",
        "notes:",
        "note:",
    }
)
_GOOGLE_ARG_HEADERS = frozenset({"args:", "arguments:", "params:", "parameters:"})
_GOOGLE_PARAM_RE = re.compile(r"^\s*([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*\([^)]*\))?\s*:\s*(.*)$")
_SPHINX_PARAM_RE = re.compile(r"^\s*:param(?:\s+[^:]+)?\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(.*)$")


class ToolSchemaError(AgentError):
    """工具函数签名不合法或无法转换为目标 JSON Schema（如 strict 模式下的裸 list）。"""


def parse_docstring(docstring: str | None) -> tuple[str, dict[str, str]]:
    """从函数 Docstring 中提取主描述与各参数说明（兼容 Google 与 Sphinx 风格）。"""
    cleaned = inspect.cleandoc(docstring or "").strip()
    if not cleaned:
        return "", {}

    lines = cleaned.splitlines()
    summary_lines: list[str] = []
    param_docs: dict[str, str] = {}

    in_args_section = False
    in_other_section = False
    current_param: str | None = None
    param_indent: int | None = None

    for raw_line in lines:
        stripped = raw_line.strip()
        lower = stripped.lower()

        sphinx_match = _SPHINX_PARAM_RE.match(raw_line)
        if sphinx_match:
            in_args_section = False
            in_other_section = True
            current_param = sphinx_match.group(1)
            param_indent = len(raw_line) - len(raw_line.lstrip())
            param_docs[current_param] = sphinx_match.group(2).strip()
            continue

        if stripped.startswith((":return", ":rtype", ":raises", ":type")):
            in_args_section = False
            in_other_section = True
            current_param = None
            continue

        if lower in _GOOGLE_SECTION_HEADERS:
            in_args_section = lower in _GOOGLE_ARG_HEADERS
            in_other_section = not in_args_section
            current_param = None
            param_indent = None
            continue

        if in_args_section:
            if not stripped:
                continue
            indent = len(raw_line) - len(raw_line.lstrip())
            if current_param is not None and param_indent is not None and indent > param_indent:
                existing = param_docs[current_param]
                param_docs[current_param] = f"{existing} {stripped}".strip()
                continue
            google_match = _GOOGLE_PARAM_RE.match(raw_line)
            if google_match:
                current_param = google_match.group(1)
                param_indent = indent
                param_docs[current_param] = google_match.group(2).strip()
            continue

        if not in_other_section:
            summary_lines.append(stripped)

    summary = "\n".join(summary_lines).strip()
    return summary, param_docs


def _is_run_context_annotation(annotation: Any) -> bool:
    """判断类型注解是否为 RunContext 或 RunContext[T]。"""
    if annotation is inspect.Parameter.empty or annotation is None:
        return False
    if annotation is RunContext:
        return True
    origin = get_origin(annotation)
    if origin is RunContext:
        return True
    if origin is Annotated:
        args = get_args(annotation)
        return bool(args) and _is_run_context_annotation(args[0])
    return False


def _detect_takes_ctx(
    params: list[inspect.Parameter],
    type_hints: dict[str, Any],
    takes_ctx: bool | None,
) -> bool:
    """确定工具函数是否需要注入 RunContext 首参。"""
    if takes_ctx is True:
        if not params:
            raise ToolSchemaError("takes_ctx=True requires at least one parameter for RunContext")
        return True
    if takes_ctx is False:
        return False
    if not params:
        return False
    first_param = params[0]
    first_hint = type_hints.get(first_param.name, first_param.annotation)
    return _is_run_context_annotation(first_hint)


def _extract_field_info(annotation: Any) -> tuple[Any, FieldInfo | None]:
    """拆分 Annotated[T, Field(...)] 中的真实类型与 Pydantic FieldInfo。"""
    if get_origin(annotation) is not Annotated:
        return annotation, None
    args = get_args(annotation)
    base_type = args[0]
    field_info: FieldInfo | None = None
    remaining_meta: list[Any] = []
    for meta in args[1:]:
        if isinstance(meta, FieldInfo) and field_info is None:
            field_info = meta
        else:
            remaining_meta.append(meta)
    if remaining_meta:
        rebuilt = Annotated[(base_type, *remaining_meta)]  # type: ignore[valid-type]
        return rebuilt, field_info
    return base_type, field_info


def _build_args_model(
    func: Callable[..., Any],
    tool_name: str,
    *,
    takes_ctx: bool | None,
    param_docs: dict[str, str],
) -> tuple[type[BaseModel], bool]:
    """通过函数签名与类型注解动态构造 Pydantic 参数校验模型。"""
    sig = inspect.signature(func)
    try:
        type_hints = get_type_hints(func, include_extras=True)
    except Exception:
        # 局部闭包引用未导入类型时退回到原始注解，避免反射阶段直接崩溃
        type_hints = {}

    params = list(sig.parameters.values())
    resolved_takes_ctx = _detect_takes_ctx(params, type_hints, takes_ctx)
    model_params = params[1:] if resolved_takes_ctx else params

    field_definitions: dict[str, Any] = {}
    for param in model_params:
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            raise ToolSchemaError(
                f"Tool '{tool_name}' cannot use *{param.name} or **{param.name}; declare explicit named parameters"
            )

        raw_ann = type_hints.get(param.name, param.annotation)
        if raw_ann is inspect.Parameter.empty:
            raw_ann = Any

        field_type, existing_field_info = _extract_field_info(raw_ann)
        doc_desc = param_docs.get(param.name)

        if existing_field_info is not None:
            field_info = deepcopy(existing_field_info)
            if field_info.description is None and doc_desc:
                field_info.description = doc_desc
            if param.default is not inspect.Parameter.empty and field_info.is_required():
                field_info.default = param.default
            field_definitions[param.name] = (field_type, field_info)
        else:
            default_val = ... if param.default is inspect.Parameter.empty else param.default
            field_definitions[param.name] = (
                field_type,
                Field(default=default_val, description=doc_desc),
            )

    model_cls = create_model(
        f"{tool_name}_Args",
        __config__=ConfigDict(extra="forbid"),
        **field_definitions,
    )
    return model_cls, resolved_takes_ctx


def normalize_tool_json_schema(
    schema: dict[str, Any],
    *,
    strict: bool | None = None,
) -> dict[str, Any]:
    """清理并按三态 strict 策略递归规范化工具参数 JSON Schema。

    - strict=True：对标 OpenAI 受限解码规范，所有 object 补齐 additionalProperties=False
      与全量 required，剥离 default 与不支持的约束关键字（折入 description），并拦截无类型数组。
    - strict=False / None：保留默认值与约束，仅去除冗余 title/$schema 保持提示词精简。
    """
    cloned = deepcopy(schema)
    return _transform_schema_node(cloned, strict=strict, path="<root>")


def _transform_schema_node(
    node: Any,
    *,
    strict: bool | None,
    path: str,
) -> Any:
    if not isinstance(node, dict):
        return node

    node.pop("title", None)
    node.pop("$schema", None)

    for defs_key in ("$defs", "definitions"):
        defs = node.get(defs_key)
        if isinstance(defs, dict):
            node[defs_key] = {
                k: _transform_schema_node(v, strict=strict, path=f"{path}.{defs_key}.{k}")
                for k, v in defs.items()
            }

    if strict is True:
        node.pop("default", None)
        if "oneOf" in node:
            node["anyOf"] = node.pop("oneOf")
        _fold_strict_incompatible_keywords(node)

        if "$ref" in node and len(node) > 1:
            # OpenAI strict 模式不允许 $ref 与 description 等兄弟字段并列，需包进 anyOf
            ref_val = node.pop("$ref")
            node["anyOf"] = [{"$ref": ref_val}]

    for union_key in ("anyOf", "oneOf", "allOf"):
        members = node.get(union_key)
        if isinstance(members, list):
            node[union_key] = [
                _transform_schema_node(m, strict=strict, path=f"{path}.{union_key}[{idx}]")
                for idx, m in enumerate(members)
            ]

    node_type = node.get("type")
    if node_type == "object":
        props = node.get("properties")
        if not isinstance(props, dict):
            props = {}
            node["properties"] = props
        else:
            node["properties"] = {
                prop_name: _transform_schema_node(
                    prop_schema, strict=strict, path=f"{path}.{prop_name}"
                )
                for prop_name, prop_schema in props.items()
            }

        if strict is True:
            node["additionalProperties"] = False
            node["required"] = list(node["properties"].keys())
        else:
            add_props = node.get("additionalProperties")
            if isinstance(add_props, dict):
                node["additionalProperties"] = _transform_schema_node(
                    add_props, strict=strict, path=f"{path}.additionalProperties"
                )

    elif node_type == "array":
        items = node.get("items")
        if isinstance(items, dict):
            node["items"] = _transform_schema_node(items, strict=strict, path=f"{path}.items")
        elif isinstance(items, list):
            node["items"] = [
                _transform_schema_node(it, strict=strict, path=f"{path}.items[{idx}]")
                for idx, it in enumerate(items)
            ]

        prefix_items = node.get("prefixItems")
        if isinstance(prefix_items, list):
            node["prefixItems"] = [
                _transform_schema_node(it, strict=strict, path=f"{path}.prefixItems[{idx}]")
                for idx, it in enumerate(prefix_items)
            ]

        if strict is True:
            final_items = node.get("items")
            has_typed_items = isinstance(final_items, dict) and any(
                key in final_items for key in _TYPE_BEARING_KEYS
            )
            if not has_typed_items and not node.get("prefixItems"):
                raise ToolSchemaError(
                    f"strict=True requires typed array items at '{path}' "
                    "(replace bare `list` / `list[Any]` with e.g. `list[str]`, or set strict=False)"
                )

    return node


def _fold_strict_incompatible_keywords(node: dict[str, Any]) -> None:
    """移除 strict 模式不支持的校验关键字，并将其语义追加到 description 保留提示。"""
    notes: list[str] = []
    for key in _STRICT_INCOMPATIBLE_KEYS:
        if key in node:
            val = node.pop(key)
            notes.append(f"{key}={val}")
    if notes:
        suffix = ", ".join(notes)
        existing = node.get("description")
        node["description"] = f"{existing} ({suffix})" if existing else suffix


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """经 @tool 反射生成的不可变工具定义（含动态校验模型、Schema 与执行策略元数据）。"""

    name: str
    description: str
    function: Callable[..., Any]
    args_model: type[BaseModel]
    parameters_json_schema: dict[str, Any] = field(default_factory=dict)
    takes_ctx: bool = False
    is_async: bool = False
    read_only: bool = False
    sequential: bool = False
    strict: bool | None = None
    timeout: float | None = None
    max_retries: int | None = None
    prepare: ToolPrepareFunc | None = None
    args_validator: ArgsValidatorFunc | None = None

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ToolSchemaError("Tool name must be a non-empty string")
        if self.timeout is not None and self.timeout <= 0:
            raise ToolSchemaError(f"Tool '{self.name}' timeout must be > 0, got {self.timeout}")
        if self.max_retries is not None and self.max_retries < 0:
            raise ToolSchemaError(
                f"Tool '{self.name}' max_retries must be >= 0, got {self.max_retries}"
            )

    def to_tool_schema(self) -> ToolSchema:
        """投影为 M01 标准 ToolSchema，供模型底座直接下发。"""
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=deepcopy(self.parameters_json_schema),
            strict=self.strict,
        )

    def validate_args(self, raw_args: dict[str, Any]) -> dict[str, Any]:
        """用反射生成的 Pydantic 模型校验并转换原始 JSON 参数为强类型 kwargs。"""
        validated = self.args_model.model_validate(raw_args)
        # 仅保留顶层字段名与已转换好的 Python 对象（避免把嵌套 BaseModel 退回裸 dict）
        result = {field_name: getattr(validated, field_name) for field_name in self.args_model.model_fields}
        # 若模型声明 extra="allow"（例如外部 MCP JSON Schema 桥接工具），完整保留透传参数
        if validated.model_extra:
            result.update(validated.model_extra)
        return result

    @classmethod
    def from_json_schema(
        cls,
        *,
        name: str,
        description: str,
        function: Callable[..., Any],
        parameters_json_schema: dict[str, Any] | None = None,
        takes_ctx: bool = False,
        is_async: bool | None = None,
        read_only: bool = False,
        sequential: bool = False,
        strict: bool | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        prepare: ToolPrepareFunc | None = None,
        args_validator: ArgsValidatorFunc | None = None,
    ) -> ToolDefinition:
        """直接基于外部原始 JSON Schema 构造标准 ToolDefinition（用于 MCP 等动态外部工具）。"""
        schema = deepcopy(parameters_json_schema) if parameters_json_schema is not None else {}
        if not isinstance(schema, dict):
            raise ToolSchemaError(f"Tool '{name}' parameters_json_schema must be a dict")
        schema.setdefault("type", "object")
        if schema.get("type") != "object":
            raise ToolSchemaError(
                f"Tool '{name}' parameters_json_schema.type must be 'object', got {schema.get('type')!r}"
            )
        schema.setdefault("properties", {})

        raw_required = schema.get("required", [])
        if not isinstance(raw_required, list) or not all(isinstance(k, str) for k in raw_required):
            raise ToolSchemaError(f"Tool '{name}' parameters_json_schema.required must be a list of strings")
        required_keys = tuple(dict.fromkeys(raw_required))

        # 使用 model_validator 校验外部 required 字段，既兼容关键字/连字符/下划线参数名，又不注入未传可选字段
        class _DynamicExternalArgsBase(BaseModel):
            model_config = ConfigDict(extra="allow", arbitrary_types_allowed=True)

            @model_validator(mode="before")
            @classmethod
            def _check_required_keys(cls, data: Any) -> Any:
                if not isinstance(data, dict):
                    raise ValueError("Tool arguments must be a JSON object")
                missing = [k for k in required_keys if k not in data]
                if missing:
                    raise ValueError(f"Missing required field(s): {', '.join(missing)}")
                return data

        safe_model_name = re.sub(r"[^a-zA-Z0-9_]", "_", name) + "Args"
        args_model = create_model(safe_model_name, __base__=_DynamicExternalArgsBase)
        resolved_async = inspect.iscoroutinefunction(function) if is_async is None else is_async
        if strict is True:
            schema = _transform_schema_node(schema, strict=True, path=name)

        return cls(
            name=name,
            description=description,
            function=function,
            args_model=args_model,
            parameters_json_schema=schema,
            takes_ctx=takes_ctx,
            is_async=resolved_async,
            read_only=read_only,
            sequential=sequential,
            strict=strict,
            timeout=timeout,
            max_retries=max_retries,
            prepare=prepare,
            args_validator=args_validator,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """允许普通 Python 代码直接调用被 @tool 装饰后的函数。"""
        return self.function(*args, **kwargs)


@overload
def tool(func: Callable[..., Any]) -> ToolDefinition: ...


@overload
def tool(
    func: None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    read_only: bool = False,
    sequential: bool = False,
    strict: bool | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    takes_ctx: bool | None = None,
    prepare: ToolPrepareFunc | None = None,
    args_validator: ArgsValidatorFunc | None = None,
) -> Callable[[Callable[..., Any]], ToolDefinition]: ...


def tool(
    func: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    read_only: bool = False,
    sequential: bool = False,
    strict: bool | None = None,
    timeout: float | None = None,
    max_retries: int | None = None,
    takes_ctx: bool | None = None,
    prepare: ToolPrepareFunc | None = None,
    args_validator: ArgsValidatorFunc | None = None,
) -> ToolDefinition | Callable[[Callable[..., Any]], ToolDefinition]:
    """将普通同步/异步 Python 函数反射包装为工业级 ToolDefinition。"""

    def decorator(target: Callable[..., Any]) -> ToolDefinition:
        resolved_name = name or getattr(target, "__name__", "")
        doc_summary, param_docs = parse_docstring(inspect.getdoc(target))
        resolved_desc = description if description is not None else doc_summary

        args_model, resolved_takes_ctx = _build_args_model(
            target,
            resolved_name,
            takes_ctx=takes_ctx,
            param_docs=param_docs,
        )
        raw_schema = args_model.model_json_schema()
        normalized_schema = normalize_tool_json_schema(raw_schema, strict=strict)

        return ToolDefinition(
            name=resolved_name,
            description=resolved_desc,
            function=target,
            args_model=args_model,
            parameters_json_schema=normalized_schema,
            takes_ctx=resolved_takes_ctx,
            is_async=inspect.iscoroutinefunction(target),
            read_only=read_only,
            sequential=sequential,
            strict=strict,
            timeout=timeout,
            max_retries=max_retries,
            prepare=prepare,
            args_validator=args_validator,
        )

    if func is not None:
        return decorator(func)
    return decorator


@dataclass(frozen=True, slots=True)
class ToolResult:
    """工具可选返回的结构化结果对象（支持显式标记 is_error 与附带 UI 详情 details）。"""

    content: str
    is_error: bool = False
    details: Any = None


@dataclass(frozen=True, slots=True)
class ToolCallOutcome:
    """单次工具调度的统一收口结果（永不因业务异常向上崩穿主循环）。"""

    tool_call_id: str
    tool_name: str
    status: Literal["ok", "retry", "error"]
    content: str
    is_error: bool
    duration_ms: float | None = None
    details: Any = None

    def to_message_part(self) -> ToolReturnPart | RetryPart:
        """转换为 M01 强类型消息块：retry 走 RetryPart，其余走 ToolReturnPart。"""
        if self.status == "retry":
            return RetryPart(
                content=self.content,
                tool_call_id=self.tool_call_id,
                tool_name=self.tool_name,
            )
        return ToolReturnPart(
            tool_call_id=self.tool_call_id,
            tool_name=self.tool_name,
            content=self.content,
            is_error=self.is_error,
        )


def _format_validation_error(tool_name: str, exc: ValidationError) -> str:
    """把 Pydantic ValidationError 精简为大模型一眼看懂的逐字段修正提示。"""
    lines = [f"Invalid arguments for tool '{tool_name}':"]
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "<root>"
        msg = err.get("msg", "validation error")
        lines.append(f"- {loc}: {msg}")
    lines.append("Please fix the arguments and call the tool again.")
    return "\n".join(lines)


def _serialize_tool_output(value: Any) -> tuple[str, bool, Any]:
    """将工具任意 Python 返回值规范化为 (文本内容, is_error, details)。"""
    if isinstance(value, ToolResult):
        return value.content, value.is_error, value.details
    if value is None:
        return "", False, None
    if isinstance(value, str):
        return value, False, None
    if isinstance(value, BaseModel):
        return value.model_dump_json(), False, value.model_dump()
    if isinstance(value, (dict, list, tuple)):
        try:
            return json.dumps(value, ensure_ascii=False, default=str), False, value
        except TypeError:
            return str(value), False, value
    return str(value), False, None


def _resolve_effective_timeout(
    tool_timeout: float | None,
    remaining_time: float | None,
) -> float | None:
    """取单工具超时与全局剩余墙钟预算的较小值，防止单工具拖垮整轮截止时间。"""
    if tool_timeout is None:
        return remaining_time
    if remaining_time is None:
        return tool_timeout
    return min(tool_timeout, remaining_time)


class ToolRegistry:
    """工具注册池：负责注册防重、动态 prepare 裁剪、两级参数校验与安全异步执行。"""

    def __init__(self, tools: Sequence[ToolDefinition | Callable[..., Any]] = ()) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        for item in tools:
            self.register(item)

    def register(
        self,
        item: ToolDefinition | Callable[..., Any],
        *,
        replace: bool = False,
        **tool_kwargs: Any,
    ) -> ToolDefinition:
        """注册一个 ToolDefinition 或原始函数（默认禁止同名静默覆盖）。"""
        if isinstance(item, ToolDefinition):
            if tool_kwargs:
                raise ToolSchemaError("Cannot pass @tool keyword overrides when registering an existing ToolDefinition")
            tool_def = item
        else:
            tool_def = tool(item, **tool_kwargs)

        if not replace and tool_def.name in self._tools:
            raise ToolSchemaError(f"Tool '{tool_def.name}' is already registered")
        self._tools[tool_def.name] = tool_def
        return tool_def

    def unregister(self, name: str) -> ToolDefinition | None:
        return self._tools.pop(name, None)

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def names(self) -> tuple[str, ...]:
        return tuple(self._tools.keys())

    def list_tools(self, allowed_tools: Sequence[str] | None = None) -> tuple[ToolDefinition, ...]:
        """返回全部工具或按白名单过滤后的有序工具元组。"""
        if allowed_tools is None:
            return tuple(self._tools.values())
        allowed_set = set(allowed_tools)
        return tuple(t for name, t in self._tools.items() if name in allowed_set)

    async def prepare_schemas(
        self,
        ctx: RunContext[Any],
        *,
        allowed_tools: Sequence[str] | None = None,
        sort_by_name: bool = False,
    ) -> list[ToolSchema]:
        """为当前推理回合动态生成模型可见的 ToolSchema 列表（支持按名排序防 KV Cache 抖动）。"""
        schemas: list[ToolSchema] = []
        for tool_def in self.list_tools(allowed_tools):
            base_schema = tool_def.to_tool_schema()
            if tool_def.prepare is None:
                schemas.append(base_schema)
                continue
            prepared = tool_def.prepare(ctx, base_schema)
            if inspect.isawaitable(prepared):
                prepared = await prepared
            if prepared is not None:
                schemas.append(prepared)
        if sort_by_name:
            schemas.sort(key=lambda s: s.name)
        return schemas

    async def execute_tool_call(
        self,
        tool_call: ToolCallPart,
        ctx: RunContext[Any],
        *,
        allowed_tools: Sequence[str] | None = None,
        default_max_retries: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> ToolCallOutcome:
        """执行单个工具调用：依次完成取消检查、白名单校验、两级参数校验、超时执行与异常分层转化。"""
        call_id = tool_call.tool_call_id
        tool_name = tool_call.tool_name

        if ctx.is_cancelled:
            return ToolCallOutcome(
                tool_call_id=call_id,
                tool_name=tool_name,
                status="error",
                content=f"Tool '{tool_name}' skipped: run was cancelled.",
                is_error=True,
                duration_ms=None,
            )

        tool_def = self._tools.get(tool_name)
        if tool_def is None or (allowed_tools is not None and tool_name not in allowed_tools):
            return ToolCallOutcome(
                tool_call_id=call_id,
                tool_name=tool_name,
                status="error",
                content=f"Unknown or disallowed tool: '{tool_name}'.",
                is_error=True,
                duration_ms=None,
            )

        effective_max_retries = (
            tool_def.max_retries if tool_def.max_retries is not None else default_max_retries
        )
        can_retry = ctx.retry < effective_max_retries

        # 1. M01 流式累加阶段已发现 JSON 语法畸形时，直接走自愈或超限降级
        if not tool_call.is_valid:
            err_msg = (
                f"Malformed JSON arguments for tool '{tool_name}': {tool_call.args_error}. "
                "Please provide a valid JSON object matching the schema."
            )
            return self._retry_or_error(call_id, tool_name, err_msg, can_retry=can_retry, duration_ms=None)

        # 2. 第一级校验：Pydantic 动态 Schema 类型与必填/防幻觉校验
        try:
            validated_args = tool_def.validate_args(tool_call.args)
        except ValidationError as exc:
            err_msg = _format_validation_error(tool_name, exc)
            return self._retry_or_error(call_id, tool_name, err_msg, can_retry=can_retry, duration_ms=None)

        # 3. 第二级校验：业务级 args_validator（可抛 ModelRetry 或 ToolFailed）
        if tool_def.args_validator is not None:
            try:
                val_res = tool_def.args_validator(ctx, validated_args)
                if inspect.isawaitable(val_res):
                    await val_res
            except asyncio.CancelledError:
                raise
            except ModelRetry as exc:
                return self._retry_or_error(call_id, tool_name, exc.message, can_retry=can_retry, duration_ms=None)
            except ToolFailed as exc:
                return ToolCallOutcome(
                    tool_call_id=call_id,
                    tool_name=tool_name,
                    status="error",
                    content=exc.message,
                    is_error=True,
                    duration_ms=None,
                )
            except RunCancelledError as exc:
                return ToolCallOutcome(
                    tool_call_id=call_id,
                    tool_name=tool_name,
                    status="error",
                    content=f"Tool '{tool_name}' cancelled: {exc.reason}",
                    is_error=True,
                    duration_ms=None,
                )
            except Exception as exc:
                return ToolCallOutcome(
                    tool_call_id=call_id,
                    tool_name=tool_name,
                    status="error",
                    content=f"Validator error in tool '{tool_name}': {type(exc).__name__}: {exc}",
                    is_error=True,
                    duration_ms=None,
                )

        # 4. 真实执行（同步阻塞函数自动转线程池 + 融合全局 deadline 的超时防护）
        effective_timeout = _resolve_effective_timeout(tool_def.timeout, ctx.remaining_time())
        if effective_timeout is not None and effective_timeout <= 0:
            return ToolCallOutcome(
                tool_call_id=call_id,
                tool_name=tool_name,
                status="error",
                content=f"Tool '{tool_name}' skipped: run time budget exhausted.",
                is_error=True,
                duration_ms=0.0,
            )

        started_at = clock()
        try:
            coro = self._invoke_function(tool_def, ctx, validated_args)
            raw_output = (
                await asyncio.wait_for(coro, timeout=effective_timeout)
                if effective_timeout is not None
                else await coro
            )
            duration_ms = round((clock() - started_at) * 1000.0, 2)
            content, is_error, details = _serialize_tool_output(raw_output)
            return ToolCallOutcome(
                tool_call_id=call_id,
                tool_name=tool_name,
                status="error" if is_error else "ok",
                content=content,
                is_error=is_error,
                duration_ms=duration_ms,
                details=details,
            )
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            duration_ms = round((clock() - started_at) * 1000.0, 2)
            timeout_msg = (
                f"Tool '{tool_name}' timed out after {effective_timeout:.2f}s. "
                "Please narrow the scope or retry."
            )
            return self._retry_or_error(
                call_id, tool_name, timeout_msg, can_retry=can_retry, duration_ms=duration_ms
            )
        except ModelRetry as exc:
            duration_ms = round((clock() - started_at) * 1000.0, 2)
            return self._retry_or_error(
                call_id, tool_name, exc.message, can_retry=can_retry, duration_ms=duration_ms
            )
        except ToolFailed as exc:
            duration_ms = round((clock() - started_at) * 1000.0, 2)
            return ToolCallOutcome(
                tool_call_id=call_id,
                tool_name=tool_name,
                status="error",
                content=exc.message,
                is_error=True,
                duration_ms=duration_ms,
            )
        except RunCancelledError as exc:
            duration_ms = round((clock() - started_at) * 1000.0, 2)
            return ToolCallOutcome(
                tool_call_id=call_id,
                tool_name=tool_name,
                status="error",
                content=f"Tool '{tool_name}' cancelled: {exc.reason}",
                is_error=True,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = round((clock() - started_at) * 1000.0, 2)
            return ToolCallOutcome(
                tool_call_id=call_id,
                tool_name=tool_name,
                status="error",
                content=f"Unexpected error in tool '{tool_name}': {type(exc).__name__}: {exc}",
                is_error=True,
                duration_ms=duration_ms,
            )

    @staticmethod
    async def _invoke_function(
        tool_def: ToolDefinition,
        ctx: RunContext[Any],
        validated_args: dict[str, Any],
    ) -> Any:
        if tool_def.is_async:
            if tool_def.takes_ctx:
                return await tool_def.function(ctx, **validated_args)
            return await tool_def.function(**validated_args)

        # 同步工具函数丢进工作线程池，避免阻塞整个异步事件循环
        if tool_def.takes_ctx:
            return await asyncio.to_thread(tool_def.function, ctx, **validated_args)
        return await asyncio.to_thread(tool_def.function, **validated_args)

    @staticmethod
    def _retry_or_error(
        tool_call_id: str,
        tool_name: str,
        message: str,
        *,
        can_retry: bool,
        duration_ms: float | None,
    ) -> ToolCallOutcome:
        if can_retry:
            return ToolCallOutcome(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                status="retry",
                content=message,
                is_error=True,
                duration_ms=duration_ms,
            )
        return ToolCallOutcome(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status="error",
            content=f"{message} (retry budget exhausted)",
            is_error=True,
            duration_ms=duration_ms,
        )
