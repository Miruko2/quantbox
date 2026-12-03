"""Cross-process-safe persistence for dashboard task history.

The dashboard and independent systemd jobs may finish at the same time.  A
plain read/append/write sequence can then lose one of the records, so every
writer uses the same OS-backed lock and an atomic same-directory replace.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from typing import Iterator
from uuid import uuid4

from quantbox.live.process_lock import AlreadyRunningError, ProcessLock


class TaskHistoryError(RuntimeError):
    """Task-history persistence is unsafe or invalid."""


def _refuse_symlink(path: Path) -> None:
    if path.is_symlink():
        raise TaskHistoryError(f"refusing symlink target: {path}")


def atomic_write_json(path: str | Path, payload: object) -> None:
    """Write JSON by replacing a unique same-directory temporary file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    _refuse_symlink(target)
    temp = target.with_name(f".{target.name}.{os.getpid()}.{uuid4().hex}.tmp")
    try:
        with temp.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, target)
    finally:
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


def load_task_history(path: str | Path, *, strict: bool = False) -> list[dict]:
    """Load task history; the dashboard may degrade to an empty view.

    Writers always use ``strict=True`` so a corrupt file is preserved instead
    of being silently overwritten.  Read-only dashboard callers retain the
    historical fail-soft behavior.
    """
    target = Path(path)
    if not target.exists():
        return []
    try:
        _refuse_symlink(target)
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
            raise TaskHistoryError("task history must be a list of objects")
        return payload
    except (OSError, json.JSONDecodeError, TaskHistoryError) as exc:
        if strict:
            if isinstance(exc, TaskHistoryError):
                raise
            raise TaskHistoryError(f"cannot read task history: {exc}") from exc
        return []


@contextmanager
def _history_lock(path: Path, *, timeout_s: float) -> Iterator[None]:
    lock_path = path.with_name(f"{path.name}.lock")
    _refuse_symlink(lock_path)
    lock = ProcessLock(lock_path)
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        try:
            lock.acquire()
            break
        except AlreadyRunningError as exc:
            if time.monotonic() >= deadline:
                raise TaskHistoryError("timed out waiting for task-history lock") from exc
            time.sleep(0.05)
    try:
        yield
    finally:
        lock.release()


def append_task_history(
    path: str | Path,
    record: dict,
    *,
    limit: int = 200,
    lock_timeout_s: float = 5.0,
) -> None:
    """Append one record without losing concurrent dashboard/systemd writes."""
    if not isinstance(record, dict):
        raise TaskHistoryError("task history record must be an object")
    if limit < 1:
        raise TaskHistoryError("task history limit must be positive")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _history_lock(target, timeout_s=lock_timeout_s):
        history = load_task_history(target, strict=True)
        history.append(dict(record))
        atomic_write_json(target, history[-limit:])
