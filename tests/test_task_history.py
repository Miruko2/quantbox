from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json

import pytest

from quantbox.production.task_history import (
    TaskHistoryError,
    append_task_history,
    load_task_history,
)


def test_append_is_atomic_and_keeps_concurrent_records(tmp_path):
    path = tmp_path / "task_history.json"

    def write(index: int) -> None:
        append_task_history(path, {"kind": "probe", "index": index}, lock_timeout_s=10)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(40)))

    rows = load_task_history(path, strict=True)
    assert sorted(row["index"] for row in rows) == list(range(40))
    assert not list(tmp_path.glob(".task_history.json.*.tmp"))


def test_append_preserves_corrupt_history_instead_of_overwriting(tmp_path):
    path = tmp_path / "task_history.json"
    original = "{not-json"
    path.write_text(original, encoding="utf-8")

    with pytest.raises(TaskHistoryError, match="cannot read task history"):
        append_task_history(path, {"kind": "probe"})

    assert path.read_text(encoding="utf-8") == original
    assert load_task_history(path) == []


def test_history_limit_is_bounded(tmp_path):
    path = tmp_path / "task_history.json"
    path.write_text(json.dumps([{"index": i} for i in range(5)]), encoding="utf-8")
    append_task_history(path, {"index": 5}, limit=3)
    assert [row["index"] for row in load_task_history(path, strict=True)] == [3, 4, 5]
