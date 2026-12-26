"""L0 跨平台并发文件锁与 Windows 重试原子写盘原语（仅依赖标准库）。

设计要点：
- 持久化锁文件 `<dir>/.lock` 永不删除，杜绝“删锁后新进程创建不同 inode/句柄”竞态；
- Windows 使用 msvcrt.locking(LK_NBLCK, 1)，POSIX 使用 fcntl.flock(LOCK_EX | LOCK_NB)；
- 加锁与解锁前严格 `os.lseek(fd, 0, SEEK_SET)`，维护 `acquired` 标志防异常路径误解锁；
- 原子写采用“同目录临时文件 -> flush + fsync -> close -> os.replace（Windows 6 次指数退避）”。
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
import os
from pathlib import Path
import random
import time
from uuid import uuid4

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def _try_acquire_byte_lock(fd: int) -> bool:
    """在文件偏移 0 处尝试非阻塞独占锁定 1 个字节。"""
    os.lseek(fd, 0, os.SEEK_SET)
    if os.name == "nt":
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def _release_byte_lock(fd: int) -> None:
    """在文件偏移 0 处释放字节锁（调用前必须保证已成功持锁）。"""
    os.lseek(fd, 0, os.SEEK_SET)
    if os.name == "nt":
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


def _open_lock_file(lock_path: Path) -> int:
    """打开或创建持久化锁文件，并确保至少存在 1 字节供 Windows 字节锁锚定。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(lock_path), flags, 0o600)
    try:
        if os.fstat(fd).st_size == 0:
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, b"\0")
            os.fsync(fd)
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def sync_file_lock(lock_path: str | Path, *, timeout: float = 10.0) -> Iterator[None]:
    """同步跨进程非阻塞轮询文件锁（超时抛 TimeoutError）。"""
    if timeout < 0:
        raise ValueError("timeout must be >= 0")
    path = Path(lock_path)
    fd = _open_lock_file(path)
    acquired = False
    deadline = time.monotonic() + timeout
    try:
        while True:
            if _try_acquire_byte_lock(fd):
                acquired = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for file lock: {path}")
            time.sleep(min(remaining, random.uniform(0.01, 0.05)))
        yield
    finally:
        try:
            if acquired:
                _release_byte_lock(fd)
        finally:
            os.close(fd)


@asynccontextmanager
async def async_file_lock(lock_path: str | Path, *, timeout: float = 10.0) -> AsyncIterator[None]:
    """异步跨进程非阻塞文件锁（争用期间让出事件循环，不阻塞并发协程）。"""
    if timeout < 0:
        raise ValueError("timeout must be >= 0")
    path = Path(lock_path)
    fd = _open_lock_file(path)
    acquired = False
    deadline = time.monotonic() + timeout
    try:
        while True:
            if _try_acquire_byte_lock(fd):
                acquired = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Timed out waiting for file lock: {path}")
            await asyncio.sleep(min(remaining, random.uniform(0.01, 0.05)))
        yield
    finally:
        try:
            if acquired:
                _release_byte_lock(fd)
        finally:
            os.close(fd)


def _is_retryable_windows_replace_error(exc: OSError) -> bool:
    if isinstance(exc, PermissionError):
        return True
    winerror = getattr(exc, "winerror", None)
    return winerror in (5, 32)


def atomic_write_text(
    dst: str | Path,
    content: str,
    *,
    encoding: str = "utf-8",
    max_retries: int = 6,
) -> Path:
    """跨平台原子写盘：同目录临时文件 -> fsync -> os.replace（含 Windows 6 次指数退避重试）。"""
    target = Path(dst)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f"{target.name}.{uuid4().hex[:8]}.tmp"

    try:
        with tmp_path.open("w", encoding=encoding, newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())

        delay = 0.015
        for attempt in range(max_retries + 1):
            try:
                os.replace(tmp_path, target)
                return target
            except OSError as exc:
                if not _is_retryable_windows_replace_error(exc) or attempt >= max_retries:
                    raise
                time.sleep(delay)
                delay *= 2.0
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return target


def sweep_stale_tmps(dir_path: str | Path, *, max_age_s: float = 60.0) -> int:
    """清理目录中因历史崩溃残留的过期 `.tmp` 文件，返回清理数量。"""
    root = Path(dir_path)
    if not root.is_dir():
        return 0
    now = time.time()
    removed = 0
    for entry in root.iterdir():
        if not entry.name.endswith(".tmp") or not entry.is_file():
            continue
        try:
            if now - entry.stat().st_mtime >= max_age_s:
                entry.unlink()
                removed += 1
        except OSError:
            continue
    return removed
