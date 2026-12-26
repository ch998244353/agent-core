"""M02-L03 实证测试：ToolRegistry、动态 prepare、同步/异步执行、超时与异常分层转化。"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import time

from pydantic import BaseModel
import pytest

from agent_core.context import CancelToken, ModelRetry, RunContext, ToolFailed
from agent_core.messages import INVALID_JSON_KEY, RetryPart, ToolCallPart, ToolReturnPart
from agent_core.models.base import ToolSchema
from agent_core.tools import ToolRegistry, ToolResult, ToolSchemaError, tool


@dataclass
class DemoDeps:
    is_admin: bool = False
    prefix: str = "prod"


class SummaryPayload(BaseModel):
    count: int
    ok: bool


@pytest.mark.asyncio
async def test_registry_duplicate_guard_whitelist_and_dynamic_prepare() -> None:
    def only_for_admin(ctx: RunContext[DemoDeps], schema: ToolSchema) -> ToolSchema | None:
        if not ctx.deps.is_admin:
            return None
        return ToolSchema(
            name=schema.name,
            description=f"[ADMIN:{ctx.deps.prefix}] {schema.description}",
            parameters=schema.parameters,
            strict=schema.strict,
        )

    @tool(read_only=True)
    def ping() -> str:
        """健康检查。"""
        return "pong"

    @tool(prepare=only_for_admin)
    async def delete_all(ctx: RunContext[DemoDeps]) -> str:
        """危险清理。"""
        return f"deleted:{ctx.deps.prefix}"

    registry = ToolRegistry([ping, delete_all])
    assert len(registry) == 2
    assert "ping" in registry

    with pytest.raises(ToolSchemaError, match="already registered"):
        registry.register(ping)

    normal_ctx = RunContext(deps=DemoDeps(is_admin=False))
    admin_ctx = RunContext(deps=DemoDeps(is_admin=True, prefix="staging"))

    normal_schemas = await registry.prepare_schemas(normal_ctx)
    assert [s.name for s in normal_schemas] == ["ping"]

    admin_schemas = await registry.prepare_schemas(admin_ctx)
    assert [s.name for s in admin_schemas] == ["ping", "delete_all"]
    assert admin_schemas[1].description.startswith("[ADMIN:staging]")

    filtered = await registry.prepare_schemas(admin_ctx, allowed_tools=("ping",))
    assert [s.name for s in filtered] == ["ping"]


@pytest.mark.asyncio
async def test_sync_tool_runs_in_thread_without_blocking_event_loop() -> None:
    ticks = 0

    @tool
    def blocking_sync(ctx: RunContext[DemoDeps], x: int) -> SummaryPayload:
        time.sleep(0.12)
        return SummaryPayload(count=x, ok=ctx.deps.is_admin)

    registry = ToolRegistry([blocking_sync])
    ctx = RunContext(deps=DemoDeps(is_admin=True))
    call = ToolCallPart(tool_call_id="c1", tool_name="blocking_sync", args={"x": 7})

    async def ticker() -> None:
        nonlocal ticks
        for _ in range(4):
            await asyncio.sleep(0.02)
            ticks += 1

    outcome, _ = await asyncio.gather(
        registry.execute_tool_call(call, ctx),
        ticker(),
    )
    assert outcome.status == "ok"
    assert outcome.is_error is False
    assert outcome.duration_ms is not None and outcome.duration_ms >= 100.0
    assert '"count":7' in outcome.content
    assert outcome.details == {"count": 7, "ok": True}
    # 如果同步工具卡死了事件循环，ticker 无法在 sleep 期间并发推进
    assert ticks >= 2


@pytest.mark.asyncio
async def test_validation_invalid_json_args_validator_and_retry_budget() -> None:
    executed = False

    def validate_page(ctx: RunContext[DemoDeps], args: dict[str, int]) -> None:
        if args["page"] <= 0:
            raise ModelRetry("page 必须是大于 0 的正整数")

    @tool(args_validator=validate_page, max_retries=1)
    async def fetch_page(page: int) -> str:
        nonlocal executed
        executed = True
        return f"page={page}"

    registry = ToolRegistry([fetch_page])
    ctx_fresh = RunContext(deps=DemoDeps(), retry=0)
    ctx_exhausted = RunContext(deps=DemoDeps(), retry=1)

    # 1) M01 传来的畸形 JSON：预算内走 RetryPart，预算耗尽降级为 ToolReturnPart(is_error=True)
    bad_json_call = ToolCallPart(
        tool_call_id="c_bad",
        tool_name="fetch_page",
        args={INVALID_JSON_KEY: "{page:"},
        args_error="Invalid JSON arguments",
    )
    o_bad = await registry.execute_tool_call(bad_json_call, ctx_fresh)
    assert o_bad.status == "retry"
    assert isinstance(o_bad.to_message_part(), RetryPart)

    o_bad_exhausted = await registry.execute_tool_call(bad_json_call, ctx_exhausted)
    assert o_bad_exhausted.status == "error"
    part = o_bad_exhausted.to_message_part()
    assert isinstance(part, ToolReturnPart) and part.is_error is True

    # 2) Pydantic Schema 类型校验失败
    bad_type_call = ToolCallPart(tool_call_id="c_type", tool_name="fetch_page", args={"page": "abc"})
    o_type = await registry.execute_tool_call(bad_type_call, ctx_fresh)
    assert o_type.status == "retry"
    assert "page" in o_type.content

    # 3) args_validator 抛 ModelRetry：业务函数体绝不被执行
    bad_biz_call = ToolCallPart(tool_call_id="c_biz", tool_name="fetch_page", args={"page": 0})
    o_biz = await registry.execute_tool_call(bad_biz_call, ctx_fresh)
    assert o_biz.status == "retry"
    assert "正整数" in o_biz.content
    assert executed is False


@pytest.mark.asyncio
async def test_timeout_tool_failed_unexpected_error_and_cancellation() -> None:
    @tool(timeout=0.05)
    async def slow_tool() -> str:
        await asyncio.sleep(0.3)
        return "too late"

    @tool
    async def failing_tool(kind: str) -> ToolResult:
        if kind == "failed":
            raise ToolFailed("目标记录永久不存在")
        if kind == "boom":
            raise RuntimeError("db socket dropped")
        return ToolResult(content="soft error", is_error=True, details={"code": 409})

    registry = ToolRegistry([slow_tool, failing_tool])
    ctx = RunContext(deps=DemoDeps(), retry=0)

    o_timeout = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="t1", tool_name="slow_tool", args={}),
        ctx,
    )
    assert o_timeout.status == "retry"
    assert "timed out" in o_timeout.content

    o_failed = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="t2", tool_name="failing_tool", args={"kind": "failed"}),
        ctx,
    )
    assert o_failed.status == "error"
    assert "永久不存在" in o_failed.content

    o_boom = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="t3", tool_name="failing_tool", args={"kind": "boom"}),
        ctx,
    )
    assert o_boom.status == "error"
    assert "RuntimeError" in o_boom.content

    o_soft = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="t4", tool_name="failing_tool", args={"kind": "soft"}),
        ctx,
    )
    assert o_soft.status == "error"
    assert o_soft.content == "soft error"
    assert o_soft.details == {"code": 409}

    # 已取消的上下文应零执行直接跳过
    token = CancelToken()
    token.cancel("stop now")
    ctx_cancelled = RunContext(deps=DemoDeps(), cancel_token=token)
    o_skip = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="t5", tool_name="slow_tool", args={}),
        ctx_cancelled,
    )
    assert o_skip.status == "error"
    assert o_skip.duration_ms is None
    assert "cancelled" in o_skip.content
