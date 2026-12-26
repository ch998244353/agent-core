"""M05-L02 验收测试：单轮 TodoManager 与持久化 DAG TaskStore（原子写盘、CAS 乐观锁、判环与解锁）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_core.context import RunContext
from agent_core.messages import ToolCallPart
from agent_core.tasks import (
    TaskConflictError,
    TaskCycleError,
    TaskNotFoundError,
    TaskStore,
    TaskStoreError,
    TodoManager,
    create_task_tools,
    create_todo_tool,
)
from agent_core.tools import ToolRegistry
from agent_core.workspace_tools import WorkspaceSandbox


def test_todo_manager_constraints_and_json_string_tolerance() -> None:
    """TodoManager 兼容 JSON 字符串、限制唯一 in_progress 且校验失败时不污染旧清单。"""
    changes: list[int] = []
    mgr = TodoManager(max_items=3, on_change=lambda items: changes.append(len(items)))

    # 兼容 JSON 字符串入参
    rendered = mgr.update('[{"content": "Read spec", "status": "completed"}, {"content": "Write code", "status": "in_progress"}]')
    assert "[x] Read spec" in rendered
    assert "[>] Write code" in rendered
    assert "(1/2 completed)" in rendered
    assert changes == [2]

    # 两个 in_progress 被拒绝，且旧清单保持原样
    with pytest.raises(ValueError, match="Only one todo"):
        mgr.update([
            {"content": "A", "status": "in_progress"},
            {"content": "B", "status": "in_progress"},
        ])
    assert len(mgr.items) == 2

    # 超过上限拒绝
    with pytest.raises(ValueError, match="At most 3"):
        mgr.update([{"content": f"t{i}"} for i in range(4)])

    # 非法状态拒绝
    with pytest.raises(ValueError, match="invalid status"):
        mgr.update([{"content": "A", "status": "unknown"}])


def test_task_store_sandbox_guard_and_id_traversal_rejection(tmp_path: Path) -> None:
    """TaskStore 拦截工作区越界目录与非法任务 ID 路径穿越。"""
    workspace = tmp_path / "ws"
    workspace.mkdir()
    outside = tmp_path / "outside_tasks"
    sandbox = WorkspaceSandbox(workspace)

    bad_store = TaskStore(outside, sandbox=sandbox)
    with pytest.raises(TaskStoreError, match="escapes workspace"):
        bad_store.create("escape attempt")

    store = TaskStore(workspace / ".tasks", sandbox=sandbox)
    for bad_id in ("../evil", "task_xyz", "task_1234", "task_12345678/../../a"):
        with pytest.raises(ValueError, match="Invalid task ID"):
            store.get(bad_id)


def test_task_store_dag_cycle_and_parent_cycle_detection(tmp_path: Path) -> None:
    """TaskStore 准确拒绝自环、3 节点依赖环与父子层级环。"""
    store = TaskStore(tmp_path / ".tasks", workspace_root=tmp_path)
    a = store.create("Task A")
    b = store.create("Task B")
    c = store.create("Task C")

    # 自环拦截
    with pytest.raises(TaskCycleError, match="cannot depend on itself"):
        store.update_dependencies(a.id, add_blocked_by=[a.id])

    # 缺失依赖拦截
    with pytest.raises(TaskNotFoundError):
        store.update_dependencies(a.id, add_blocked_by=["task_deadbeef"])

    # A <- B <- C (B blocked by A, C blocked by B)
    store.update_dependencies(b.id, add_blocked_by=[a.id])
    store.update_dependencies(c.id, add_blocked_by=[b.id])

    # 试图让 A blocked by C 构成 3 节点环 A -> C -> B -> A -> 拒绝！
    with pytest.raises(TaskCycleError, match="Dependency cycle"):
        store.update_dependencies(a.id, add_blocked_by=[c.id])

    # 父子层级环检测：B.parent = A, C.parent = B -> 试图设 A.parent = C -> 拒绝！
    store.update_dependencies(b.id, parent_id=a.id)
    store.update_dependencies(c.id, parent_id=b.id)
    with pytest.raises(TaskCycleError, match="Parent cycle"):
        store.update_dependencies(a.id, parent_id=c.id)


def test_task_store_claim_complete_and_precise_unblock_broadcast(tmp_path: Path) -> None:
    """前置未完成时禁止认领；前置完成后仅播报本次新解锁的下游任务。"""
    store = TaskStore(tmp_path / ".tasks", workspace_root=tmp_path)
    t_init = store.create("Init schema")
    t_api = store.create("Build API", blocked_by=[t_init.id])
    t_docs = store.create("Write docs", blocked_by=[t_init.id])
    t_deploy = store.create("Deploy", blocked_by=[t_api.id, t_docs.id])
    t_free = store.create("Already ready task")

    # t_api 仍被阻塞，不能认领
    with pytest.raises(TaskStoreError, match="blocked by"):
        store.claim(t_api.id, owner="worker-1")

    ready_ids = {t.id for t in store.list_ready_tasks()}
    assert ready_ids == {t_init.id, t_free.id}

    # 认领并完成 t_init -> 应解锁 t_api 和 t_docs（不重复播报原本就就绪的 t_free，也不解锁还缺 t_docs 的 t_deploy）
    claimed_init = store.claim(t_init.id, owner="worker-1", expected_version=1)
    assert claimed_init.version == 2
    # 错误 owner 不能完成
    with pytest.raises(TaskStoreError, match="owned by"):
        store.complete(t_init.id, owner="worker-2")

    done_init, unblocked_1 = store.complete(t_init.id, owner="worker-1", result_summary="schema ok", expected_version=2)
    assert done_init.status == "completed"
    assert done_init.version == 3
    assert {t.id for t in unblocked_1} == {t_api.id, t_docs.id}

    # 完成 t_api 后 t_deploy 仍等 t_docs -> 暂不解锁
    store.claim(t_api.id, owner="worker-1")
    _, unblocked_2 = store.complete(t_api.id, owner="worker-1")
    assert unblocked_2 == []

    # 完成 t_docs 后 t_deploy 正式解锁！
    store.claim(t_docs.id, owner="worker-2")
    _, unblocked_3 = store.complete(t_docs.id, owner="worker-2")
    assert [t.id for t in unblocked_3] == [t_deploy.id]

    # 确认磁盘上无残留 .tmp 临时文件
    assert list((tmp_path / ".tasks").glob("*.tmp")) == []


def test_task_store_cas_optimistic_lock_prevents_stale_overwrite(tmp_path: Path) -> None:
    """并发持有旧版本号的 claim / complete / update 必须被 CAS 拒绝，绝不静默覆盖。"""
    store = TaskStore(tmp_path / ".tasks", workspace_root=tmp_path)
    task = store.create("Shared ticket")
    assert task.version == 1

    # worker-A 拿着 v1 成功认领 -> 磁盘升至 v2
    claimed = store.claim(task.id, owner="worker-A", expected_version=1)
    assert claimed.version == 2

    # worker-B 仍拿着过期 v1 试图认领 -> 抛出 TaskConflictError
    with pytest.raises(TaskConflictError) as exc_info:
        store.claim(task.id, owner="worker-B", expected_version=1)
    assert exc_info.value.expected_version == 1
    assert exc_info.value.actual_version == 2

    # 磁盘状态完好归属 worker-A
    fresh = store.get(task.id)
    assert fresh.owner == "worker-A"
    assert fresh.version == 2


@pytest.mark.asyncio
async def test_todo_and_task_tools_integrate_with_tool_registry(tmp_path: Path) -> None:
    """验证 todo_write 与 6 个 DAG 任务工具无缝通过 ToolRegistry 调度与自愈提示。"""
    mgr = TodoManager()
    store = TaskStore(tmp_path / ".tasks", workspace_root=tmp_path)
    registry = ToolRegistry()
    registry.register(create_todo_tool(mgr))
    for t in create_task_tools(store, default_owner="lead"):
        registry.register(t)

    ctx = RunContext(deps=None)

    # 1. todo_write 违规触发 retry 状态
    bad_todo = await registry.execute_tool_call(
        ToolCallPart(
            tool_call_id="td1",
            tool_name="todo_write",
            args={"todos": [{"content": "a", "status": "in_progress"}, {"content": "b", "status": "in_progress"}]},
        ),
        ctx,
    )
    assert bad_todo.status == "retry"
    assert "Only one todo" in bad_todo.content

    # 2. task_create -> task_claim -> task_claim (过期版本冲突提示) -> task_complete
    c1 = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="tc1", tool_name="task_create", args={"subject": "Step 1"}),
        ctx,
    )
    assert c1.status == "ok"
    tid = c1.details["id"]

    cl1 = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="tc2", tool_name="task_claim", args={"task_id": tid, "expected_version": 1}),
        ctx,
    )
    assert cl1.status == "ok"

    stale = await registry.execute_tool_call(
        ToolCallPart(tool_call_id="tc3", tool_name="task_claim", args={"task_id": tid, "expected_version": 1}),
        ctx,
    )
    assert stale.is_error is True
    assert "Conflict:" in stale.content
