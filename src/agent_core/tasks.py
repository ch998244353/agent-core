"""M05-L02: 双层任务系统（单轮防漂移 TodoManager + 持久化 DAG TaskStore，含原子写盘与 CAS 乐观锁）。"""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import secrets
import threading
from typing import Any, Literal

from .context import AgentError, ModelRetry
from .tools import ToolDefinition, ToolResult, tool
from .workspace_tools import WorkspaceSandbox

TodoStatus = Literal["pending", "in_progress", "completed"]
TaskStatus = Literal["pending", "in_progress", "completed", "cancelled"]

TASK_ID_PATTERN = re.compile(r"^task_[0-9a-f]{8}$")
_VALID_TODO_STATUSES: frozenset[str] = frozenset({"pending", "in_progress", "completed"})
_VALID_TASK_STATUSES: frozenset[str] = frozenset({"pending", "in_progress", "completed", "cancelled"})
_UNSET: Any = object()


def _utc_now_iso() -> str:
    """生成带 UTC 时区的 ISO 8601 时间戳。"""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# 第一层：单会话内存轻量清单（TodoManager + todo_write）
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TodoItem:
    """单轮执行防漂移清单中的一条不可变待办项。"""

    content: str
    status: TodoStatus = "pending"


class TodoManager:
    """单会话内存任务清单：最多 20 条，且同一时刻最多 1 条处于 in_progress。"""

    def __init__(
        self,
        *,
        max_items: int = 20,
        on_change: Callable[[tuple[TodoItem, ...]], None] | None = None,
    ) -> None:
        if max_items <= 0:
            raise ValueError(f"max_items must be > 0, got {max_items}")
        self._max_items = max_items
        self._on_change = on_change
        self._items: tuple[TodoItem, ...] = ()

    @property
    def items(self) -> tuple[TodoItem, ...]:
        return self._items

    def clear(self) -> None:
        self._items = ()
        if self._on_change is not None:
            self._on_change(self._items)

    def update(self, todos: list[dict[str, Any]] | str) -> str:
        """整体校验并替换当前清单（任意一条不合法时整批拒绝，不污染旧状态）。"""
        raw: Any = todos
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError:
                try:
                    raw = ast.literal_eval(raw)
                except (SyntaxError, ValueError) as exc:
                    raise ValueError("todos must be a list or JSON array string") from exc

        if not isinstance(raw, list):
            raise ValueError("todos must be a list of objects")
        if len(raw) > self._max_items:
            raise ValueError(f"At most {self._max_items} todos are allowed, got {len(raw)}")

        validated: list[TodoItem] = []
        in_progress_count = 0
        for idx, entry in enumerate(raw):
            if not isinstance(entry, dict):
                raise ValueError(f"todos[{idx}] must be an object")
            content = str(entry.get("content", "")).strip()
            status = str(entry.get("status", "pending")).strip().lower()
            if not content:
                raise ValueError(f"todos[{idx}] requires non-empty content")
            if status not in _VALID_TODO_STATUSES:
                raise ValueError(f"todos[{idx}] has invalid status {status!r}")
            if status == "in_progress":
                in_progress_count += 1
            validated.append(TodoItem(content=content, status=status))  # type: ignore[arg-type]

        if in_progress_count > 1:
            raise ValueError("Only one todo can be 'in_progress' at a time")

        self._items = tuple(validated)
        if self._on_change is not None:
            self._on_change(self._items)
        return self.render()

    def render(self) -> str:
        """渲染简洁的文本进度清单。"""
        if not self._items:
            return "No todos."
        markers = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}
        lines = [f"{markers[item.status]} {item.content}" for item in self._items]
        done = sum(1 for item in self._items if item.status == "completed")
        lines.append(f"\n({done}/{len(self._items)} completed)")
        return "\n".join(lines)


def create_todo_tool(manager: TodoManager, *, name: str = "todo_write") -> ToolDefinition:
    """创建可注册进 ToolRegistry 的单轮防漂移 todo_write 工具。"""

    @tool(
        name=name,
        description=(
            "Replace the current in-session lightweight todo checklist. "
            "Use this to stay focused during a multi-step response. "
            "Max 20 items; at most 1 item may have status 'in_progress'."
        ),
        sequential=True,
    )
    def todo_write(todos: list[dict[str, Any]] | str) -> str:
        """Update the in-session todo checklist.

        Args:
            todos: List of objects with 'content' (str) and 'status' ('pending'|'in_progress'|'completed').
        """
        try:
            return manager.update(todos)
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc

    return todo_write


# ---------------------------------------------------------------------------
# 第二层：跨会话持久化 DAG 依赖任务图（TaskStore + CAS 乐观锁）
# ---------------------------------------------------------------------------


class TaskStoreError(AgentError):
    """持久化任务图存储异常基类。"""


class TaskNotFoundError(TaskStoreError):
    """目标任务 ID 在磁盘中不存在。"""


class TaskConflictError(TaskStoreError):
    """CAS 乐观锁版本号不匹配（任务已被其他代理/协程抢先修改）。"""

    def __init__(self, task_id: str, expected_version: int, actual_version: int) -> None:
        self.task_id = task_id
        self.expected_version = expected_version
        self.actual_version = actual_version
        super().__init__(
            f"Version conflict on {task_id}: expected version {expected_version}, "
            f"but current version is {actual_version}."
        )


class TaskCycleError(TaskStoreError):
    """添加前置依赖或父子关系会导致 DAG 成环。"""


@dataclass(frozen=True, slots=True)
class TaskRecord:
    """持久化任务图中的不可变任务节点快照（含乐观锁版本号与依赖边）。"""

    id: str
    subject: str
    description: str = ""
    status: TaskStatus = "pending"
    owner: str | None = None
    parent_id: str | None = None
    blocked_by: tuple[str, ...] = ()
    version: int = 1
    created_at: str = ""
    updated_at: str = ""
    result_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "subject": self.subject,
            "description": self.description,
            "status": self.status,
            "owner": self.owner,
            "parent_id": self.parent_id,
            "blocked_by": list(self.blocked_by),
            "version": self.version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "result_summary": self.result_summary,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, expected_id: str | None = None) -> TaskRecord:
        if not isinstance(data, dict):
            raise TaskStoreError("Task JSON payload must be an object")
        task_id = str(data.get("id", ""))
        if not TASK_ID_PATTERN.fullmatch(task_id):
            raise TaskStoreError(f"Invalid task ID in file: {task_id!r}")
        if expected_id is not None and task_id != expected_id:
            raise TaskStoreError(f"Task file ID {task_id!r} does not match filename {expected_id!r}")

        status = str(data.get("status", "pending"))
        if status not in _VALID_TASK_STATUSES:
            raise TaskStoreError(f"Invalid task status for {task_id}: {status!r}")

        raw_version = data.get("version", 1)
        if not isinstance(raw_version, int) or raw_version < 1:
            raise TaskStoreError(f"Invalid task version for {task_id}: {raw_version!r}")

        raw_blocked = data.get("blocked_by", [])
        if not isinstance(raw_blocked, list) or not all(isinstance(x, str) for x in raw_blocked):
            raise TaskStoreError(f"Invalid blocked_by list for {task_id}")

        owner_raw = data.get("owner")
        owner = str(owner_raw) if owner_raw is not None else None
        parent_raw = data.get("parent_id")
        parent_id = str(parent_raw) if parent_raw is not None else None

        return cls(
            id=task_id,
            subject=str(data.get("subject", "")),
            description=str(data.get("description", "")),
            status=status,  # type: ignore[arg-type]
            owner=owner,
            parent_id=parent_id,
            blocked_by=tuple(dict.fromkeys(raw_blocked)),
            version=raw_version,
            created_at=str(data.get("created_at", "")),
            updated_at=str(data.get("updated_at", "")),
            result_summary=str(data.get("result_summary", "")),
        )


class TaskStore:
    """持久化 DAG 任务图存储：沙箱隔离、原子写盘、CAS 乐观锁与自动解锁下游计算。"""

    def __init__(
        self,
        directory: str | Path,
        *,
        workspace_root: str | Path | None = None,
        sandbox: WorkspaceSandbox | None = None,
    ) -> None:
        self._directory = Path(directory)
        if sandbox is not None:
            self._workspace_root: Path | None = sandbox.root
        elif workspace_root is not None:
            self._workspace_root = Path(workspace_root).resolve(strict=False)
        else:
            self._workspace_root = None
        self._lock = threading.RLock()

    @property
    def directory(self) -> Path:
        return self._directory

    def _root(self, *, create: bool = False) -> Path:
        if create:
            self._directory.mkdir(parents=True, exist_ok=True)
        resolved = self._directory.resolve(strict=False)
        if self._workspace_root is not None and not resolved.is_relative_to(self._workspace_root):
            raise TaskStoreError(
                f"Task store directory '{resolved}' escapes workspace '{self._workspace_root}'"
            )
        return resolved

    def _path(self, task_id: str, *, create_root: bool = False) -> Path:
        if not isinstance(task_id, str) or not TASK_ID_PATTERN.fullmatch(task_id):
            raise ValueError(f"Invalid task ID: {task_id!r}")
        root = self._root(create=create_root)
        path = (root / f"{task_id}.json").resolve(strict=False)
        if not path.is_relative_to(root):
            raise ValueError(f"Invalid task ID path: {task_id!r}")
        return path

    def _atomic_write(self, task: TaskRecord) -> None:
        """先写入同目录唯一临时文件，再用 os.replace 原子替换目标文件防崩盘损坏。"""
        path = self._path(task.id, create_root=True)
        tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        payload = json.dumps(task.to_dict(), ensure_ascii=False, indent=2)
        try:
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)

    @staticmethod
    def _check_version(task: TaskRecord, expected_version: int | None) -> None:
        if expected_version is not None and task.version != expected_version:
            raise TaskConflictError(task.id, expected_version, task.version)

    def _load_unlocked(self, task_id: str) -> TaskRecord:
        path = self._path(task_id)
        if not path.is_file():
            raise TaskNotFoundError(f"Task not found: {task_id}")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise TaskStoreError(f"Corrupted task JSON in {task_id}: {exc}") from exc
        return TaskRecord.from_dict(data, expected_id=task_id)

    def _list_unlocked(self) -> list[TaskRecord]:
        if not self._directory.exists():
            return []
        root = self._root()
        records = [self._load_unlocked(p.stem) for p in sorted(root.glob("task_*.json"))]
        records.sort(key=lambda r: (r.created_at, r.id))
        return records

    def _depends_on_unlocked(self, start_id: str, target_id: str) -> bool:
        """迭代 DFS 判断 start_id 是否沿 blocked_by 边传递依赖 target_id。"""
        stack = [start_id]
        visited: set[str] = set()
        while stack:
            current = stack.pop()
            if current == target_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            stack.extend(self._load_unlocked(current).blocked_by)
        return False

    def _is_ancestor_unlocked(self, candidate_ancestor: str, node_id: str) -> bool:
        """沿 parent_id 链向上检查 candidate_ancestor 是否是 node_id 的祖先（防父子成环）。"""
        current: str | None = node_id
        visited: set[str] = set()
        while current is not None:
            if current == candidate_ancestor:
                return True
            if current in visited:
                break
            visited.add(current)
            current = self._load_unlocked(current).parent_id
        return False

    def exists(self, task_id: str) -> bool:
        with self._lock:
            return self._path(task_id).is_file()

    def get(self, task_id: str) -> TaskRecord:
        with self._lock:
            return self._load_unlocked(task_id)

    def list(
        self,
        *,
        status: TaskStatus | None = None,
        owner: str | None = None,
    ) -> list[TaskRecord]:
        with self._lock:
            records = self._list_unlocked()
            if status is not None:
                records = [r for r in records if r.status == status]
            if owner is not None:
                records = [r for r in records if r.owner == owner]
            return records

    def create(
        self,
        subject: str,
        description: str = "",
        *,
        parent_id: str | None = None,
        blocked_by: Sequence[str] = (),
    ) -> TaskRecord:
        """创建新任务：校验父节点与前置依赖存在性，并用独占 'x' 模式防止随机 ID 碰撞。"""
        clean_subject = subject.strip()
        if not clean_subject:
            raise ValueError("Task subject cannot be empty")
        if isinstance(blocked_by, str):
            raise ValueError("blocked_by must be a list of task IDs")

        with self._lock:
            if parent_id is not None and not self._path(parent_id).is_file():
                raise TaskNotFoundError(f"Parent task not found: {parent_id}")
            deduped_deps = tuple(dict.fromkeys(blocked_by))
            for dep_id in deduped_deps:
                if not self._path(dep_id).is_file():
                    raise TaskNotFoundError(f"Dependency not found: {dep_id}")

            now = _utc_now_iso()
            self._root(create=True)
            for _ in range(100):
                task = TaskRecord(
                    id=f"task_{secrets.token_hex(4)}",
                    subject=clean_subject,
                    description=description,
                    status="pending",
                    owner=None,
                    parent_id=parent_id,
                    blocked_by=deduped_deps,
                    version=1,
                    created_at=now,
                    updated_at=now,
                )
                try:
                    with self._path(task.id, create_root=True).open("x", encoding="utf-8") as fh:
                        json.dump(task.to_dict(), fh, ensure_ascii=False, indent=2)
                    return task
                except FileExistsError:
                    continue
        raise TaskStoreError("Could not allocate a unique task ID after 100 attempts")

    def incomplete_dependencies(self, task: TaskRecord) -> list[str]:
        """返回尚未处于 completed 状态的前置依赖 ID 列表（缺失或损坏节点保守视为未完成）。"""
        with self._lock:
            return self._incomplete_dependencies_unlocked(task)

    def _incomplete_dependencies_unlocked(self, task: TaskRecord) -> list[str]:
        pending_deps: list[str] = []
        for dep_id in task.blocked_by:
            try:
                if self._load_unlocked(dep_id).status != "completed":
                    pending_deps.append(dep_id)
            except (TaskStoreError, ValueError):
                pending_deps.append(dep_id)
        return pending_deps

    def can_start(self, task_id: str) -> bool:
        with self._lock:
            task = self._load_unlocked(task_id)
            return task.status == "pending" and not self._incomplete_dependencies_unlocked(task)

    def list_ready_tasks(self) -> list[TaskRecord]:
        """列出所有处于 pending 且全部前置依赖已完成的就绪任务。"""
        with self._lock:
            return self._list_ready_unlocked()

    def _list_ready_unlocked(self) -> list[TaskRecord]:
        return [
            t
            for t in self._list_unlocked()
            if t.status == "pending" and not self._incomplete_dependencies_unlocked(t)
        ]

    def update_dependencies(
        self,
        task_id: str,
        *,
        add_blocked_by: Sequence[str] = (),
        remove_blocked_by: Sequence[str] = (),
        parent_id: str | None = _UNSET,
        expected_version: int | None = None,
    ) -> TaskRecord:
        """在任务 pending 且无主时更新依赖边与父节点，严防自环、长环与并发版本覆盖。"""
        if isinstance(add_blocked_by, str) or isinstance(remove_blocked_by, str):
            raise ValueError("add_blocked_by and remove_blocked_by must be lists of task IDs")

        with self._lock:
            task = self._load_unlocked(task_id)
            self._check_version(task, expected_version)
            if task.status != "pending" or task.owner is not None:
                raise TaskStoreError(
                    f"Task {task_id} can only update dependencies while pending and unowned"
                )

            remove_set = set(remove_blocked_by)
            new_blocked = [d for d in task.blocked_by if d not in remove_set]
            for dep_id in dict.fromkeys(add_blocked_by):
                if dep_id == task_id:
                    raise TaskCycleError(f"Task {task_id} cannot depend on itself")
                if not self._path(dep_id).is_file():
                    raise TaskNotFoundError(f"Dependency not found: {dep_id}")
                if dep_id not in new_blocked:
                    if self._depends_on_unlocked(dep_id, task_id):
                        raise TaskCycleError(f"Dependency cycle detected: {task_id} -> {dep_id}")
                    new_blocked.append(dep_id)

            new_parent = task.parent_id
            if parent_id is not _UNSET:
                if parent_id is not None:
                    if parent_id == task_id:
                        raise TaskCycleError(f"Task {task_id} cannot be its own parent")
                    if not self._path(parent_id).is_file():
                        raise TaskNotFoundError(f"Parent task not found: {parent_id}")
                    if self._is_ancestor_unlocked(task_id, parent_id):
                        raise TaskCycleError(f"Parent cycle detected: {task_id} -> {parent_id}")
                new_parent = parent_id

            updated = replace(
                task,
                blocked_by=tuple(new_blocked),
                parent_id=new_parent,
                version=task.version + 1,
                updated_at=_utc_now_iso(),
            )
            self._atomic_write(updated)
            return updated

    def claim(
        self,
        task_id: str,
        owner: str,
        *,
        expected_version: int | None = None,
    ) -> TaskRecord:
        """认领就绪任务（pending -> in_progress），校验前置依赖与 CAS 乐观锁版本号。"""
        clean_owner = owner.strip()
        if not clean_owner:
            raise ValueError("owner cannot be empty")

        with self._lock:
            task = self._load_unlocked(task_id)
            self._check_version(task, expected_version)
            if task.status != "pending":
                raise TaskStoreError(f"Task {task_id} is {task.status}, cannot claim")
            blockers = self._incomplete_dependencies_unlocked(task)
            if blockers:
                raise TaskStoreError(f"Task {task_id} is blocked by incomplete dependencies: {blockers}")

            updated = replace(
                task,
                status="in_progress",
                owner=clean_owner,
                version=task.version + 1,
                updated_at=_utc_now_iso(),
            )
            self._atomic_write(updated)
            return updated

    def complete(
        self,
        task_id: str,
        owner: str,
        *,
        result_summary: str = "",
        expected_version: int | None = None,
    ) -> tuple[TaskRecord, list[TaskRecord]]:
        """完成任务并返回 (更新后任务, 本次新解锁的下游就绪任务列表)。"""
        with self._lock:
            task = self._load_unlocked(task_id)
            self._check_version(task, expected_version)
            if task.status != "in_progress":
                raise TaskStoreError(f"Task {task_id} is {task.status}, cannot complete")
            if task.owner != owner:
                raise TaskStoreError(f"Task {task_id} is owned by {task.owner!r}, not {owner!r}")

            ready_before = {
                candidate.id
                for candidate in self._list_ready_unlocked()
                if candidate.blocked_by
            }
            updated = replace(
                task,
                status="completed",
                result_summary=result_summary.strip(),
                version=task.version + 1,
                updated_at=_utc_now_iso(),
            )
            self._atomic_write(updated)

            newly_unblocked = [
                candidate
                for candidate in self._list_ready_unlocked()
                if candidate.blocked_by and candidate.id not in ready_before
            ]
            return updated, newly_unblocked

    def cancel(
        self,
        task_id: str,
        *,
        reason: str = "",
        expected_version: int | None = None,
    ) -> TaskRecord:
        """取消尚未完成的任务（带 CAS 乐观锁）。"""
        with self._lock:
            task = self._load_unlocked(task_id)
            self._check_version(task, expected_version)
            if task.status == "completed":
                raise TaskStoreError(f"Task {task_id} is already completed and cannot be cancelled")
            updated = replace(
                task,
                status="cancelled",
                result_summary=reason.strip(),
                version=task.version + 1,
                updated_at=_utc_now_iso(),
            )
            self._atomic_write(updated)
            return updated

    def render_summary(self) -> str:
        """渲染完整 DAG 任务图概览（含版本号、阻塞边、归属与就绪计数）。"""
        with self._lock:
            records = self._list_unlocked()
            if not records:
                return "No persisted tasks."
            ready_ids = {t.id for t in self._list_ready_unlocked()}
            lines: list[str] = []
            for t in records:
                ready_tag = " READY" if t.id in ready_ids else ""
                owner_tag = f" owner={t.owner}" if t.owner else ""
                deps_tag = f" blocked_by={list(t.blocked_by)}" if t.blocked_by else ""
                lines.append(f"- {t.id} (v{t.version}) [{t.status}{ready_tag}]{owner_tag}: {t.subject}{deps_tag}")
            done = sum(1 for t in records if t.status == "completed")
            lines.append(f"\n({done}/{len(records)} completed, {len(ready_ids)} ready)")
            return "\n".join(lines)


def create_task_tools(
    store: TaskStore,
    *,
    default_owner: str = "agent",
) -> tuple[ToolDefinition, ...]:
    """生成 6 个持久化 DAG 任务图标准工具，可直接注册进 ToolRegistry。"""

    @tool(name="task_create", description="Create a new persisted DAG task.", sequential=True)
    def task_create(
        subject: str,
        description: str = "",
        parent_id: str | None = None,
        blocked_by: list[str] | None = None,
    ) -> ToolResult:
        """Create a persisted task in the DAG task store.

        Args:
            subject: Short task title.
            description: Detailed task instructions.
            parent_id: Optional parent task ID.
            blocked_by: Optional list of prerequisite task IDs.
        """
        try:
            task = store.create(subject, description, parent_id=parent_id, blocked_by=blocked_by or ())
        except (ValueError, TaskStoreError) as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)
        return ToolResult(
            content=f"Created {task.id} (v{task.version}): {task.subject}",
            details=task.to_dict(),
        )

    @tool(
        name="task_update",
        description="Update prerequisite dependencies or parent of a pending unowned DAG task.",
        sequential=True,
    )
    def task_update(
        task_id: str,
        add_blocked_by: list[str] | None = None,
        remove_blocked_by: list[str] | None = None,
        expected_version: int | None = None,
    ) -> ToolResult:
        """Update dependencies on a pending unowned task.

        Args:
            task_id: Target task ID.
            add_blocked_by: Prerequisite task IDs to add.
            remove_blocked_by: Prerequisite task IDs to remove.
            expected_version: Optional CAS expected version for optimistic locking.
        """
        try:
            task = store.update_dependencies(
                task_id,
                add_blocked_by=add_blocked_by or (),
                remove_blocked_by=remove_blocked_by or (),
                expected_version=expected_version,
            )
        except TaskConflictError as exc:
            return ToolResult(content=f"Conflict: {exc} Call task_get to read the latest version.", is_error=True)
        except (ValueError, TaskStoreError) as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)
        deps_str = ", ".join(task.blocked_by) or "(none)"
        return ToolResult(
            content=f"Updated {task.id} (v{task.version}) blocked_by: {deps_str}",
            details=task.to_dict(),
        )

    @tool(name="task_get", description="Read full JSON details and current version of a DAG task.", read_only=True)
    def task_get(task_id: str) -> ToolResult:
        """Get a task by ID.

        Args:
            task_id: Target task ID.
        """
        try:
            task = store.get(task_id)
        except (ValueError, TaskStoreError) as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)
        return ToolResult(content=json.dumps(task.to_dict(), ensure_ascii=False, indent=2), details=task.to_dict())

    @tool(name="task_list", description="List persisted DAG tasks and highlight ready tasks.", read_only=True)
    def task_list(ready_only: bool = False) -> str:
        """List all persisted tasks or only ready-to-start tasks.

        Args:
            ready_only: When true, return only pending tasks with all dependencies completed.
        """
        if not ready_only:
            return store.render_summary()
        ready = store.list_ready_tasks()
        if not ready:
            return "No ready tasks."
        return "\n".join(f"- {t.id} (v{t.version}): {t.subject}" for t in ready)

    @tool(name="task_claim", description="Claim a ready DAG task for execution (supports CAS version).", sequential=True)
    def task_claim(
        task_id: str,
        owner: str = default_owner,
        expected_version: int | None = None,
    ) -> ToolResult:
        """Claim a pending task whose prerequisites are all completed.

        Args:
            task_id: Target task ID.
            owner: Worker/agent identifier claiming the task.
            expected_version: Optional CAS version to guard against concurrent claims.
        """
        try:
            task = store.claim(task_id, owner, expected_version=expected_version)
        except TaskConflictError as exc:
            return ToolResult(content=f"Conflict: {exc} Call task_get to read the latest version.", is_error=True)
        except (ValueError, TaskStoreError) as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)
        return ToolResult(
            content=f"Claimed {task.id} (v{task.version}) -> in_progress (owner={task.owner})",
            details=task.to_dict(),
        )

    @tool(
        name="task_complete",
        description="Complete an in-progress DAG task owned by you and report newly unblocked downstream tasks.",
        sequential=True,
    )
    def task_complete(
        task_id: str,
        result_summary: str = "",
        owner: str = default_owner,
        expected_version: int | None = None,
    ) -> ToolResult:
        """Complete a task and reveal newly unblocked downstream tasks.

        Args:
            task_id: Target task ID.
            result_summary: Concise summary of what was accomplished.
            owner: Owner identifier matching the task claim.
            expected_version: Optional CAS version to guard against stale updates.
        """
        try:
            task, unblocked = store.complete(
                task_id, owner, result_summary=result_summary, expected_version=expected_version
            )
        except TaskConflictError as exc:
            return ToolResult(content=f"Conflict: {exc} Call task_get to read the latest version.", is_error=True)
        except (ValueError, TaskStoreError) as exc:
            return ToolResult(content=f"Error: {exc}", is_error=True)
        msg = f"Completed {task.id} (v{task.version}): {task.subject}"
        if unblocked:
            msg += "\nUnblocked: " + ", ".join(f"{u.id} ({u.subject})" for u in unblocked)
        return ToolResult(
            content=msg,
            details={"task": task.to_dict(), "unblocked_ids": [u.id for u in unblocked]},
        )

    return (task_create, task_update, task_get, task_list, task_claim, task_complete)
