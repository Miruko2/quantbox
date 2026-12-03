"""Offline tests for the resumable local A-share daily-bar refresh."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
import pytest

from quantbox.data.ashare_bulk_refresh import (
    BulkRefreshError,
    build_worklist,
    load_manifest,
    refresh_corpus,
    summarise,
    write_manifest_atomic,
)


def _pool(tmp_path: Path, symbols: list[str]) -> Path:
    data_root = tmp_path / "data"
    folder = data_root / "ashare"
    folder.mkdir(parents=True)
    for symbol in symbols:
        (folder / f"{symbol}_1d.parquet").write_bytes(b"placeholder")
    return data_root


def _frame(end: str) -> pd.DataFrame:
    return pd.DataFrame(
        {"close": [1.0, 2.0]},
        index=pd.to_datetime(["2026-07-27", end]),
    )


class FakeStore:
    def __init__(self, outcomes: dict[str, object]):
        self.outcomes = outcomes
        self.calls: list[str] = []

    def update(self, market, symbol, timeframe, start):  # noqa: ANN001
        self.calls.append(symbol)
        outcome = self.outcomes[symbol]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def test_worklist_never_attempted_symbols_come_before_old_failures():
    symbols = ["000001", "000002", "000003", "000004"]
    manifest = {
        "000001": {"status": "ok", "end": "2026-07-28"},
        "000002": {"status": "failed", "error": "timeout"},
        "000004": {"status": "ok", "end": "2026-07-20"},
    }
    assert build_worklist(symbols, manifest, pd.Timestamp("2026-07-28")) == [
        "000003", "000002", "000004",
    ]


def test_same_target_short_is_not_hammered_again():
    symbols = ["000001", "000002"]
    manifest = {
        "000001": {
            "status": "short", "end": "2024-03-05", "target": "2026-07-28",
        },
        "000002": {"status": "ok", "end": "2026-07-28"},
    }
    summary = summarise(symbols, manifest, pd.Timestamp("2026-07-28"))
    assert build_worklist(symbols, manifest, pd.Timestamp("2026-07-28")) == []
    assert summary["short"] == 1
    assert summary["ready_for_strict_replay"] is True


def test_short_is_retried_for_a_later_target():
    symbols = ["000001"]
    manifest = {
        "000001": {
            "status": "short", "end": "2026-07-28", "target": "2026-07-28",
        },
    }
    assert build_worklist(
        symbols, manifest, pd.Timestamp("2026-08-03"),
    ) == ["000001"]


def test_refresh_saves_each_symbol_and_classifies_short(tmp_path):
    root = _pool(tmp_path, ["000001", "000002"])
    manifest_path = root / "_refresh_manifest_ashare_1d.json"
    store = FakeStore({
        "000001": _frame("2026-07-28"),
        "000002": _frame("2026-07-24"),
    })
    result = refresh_corpus(
        data_root=root,
        target="2026-07-28",
        manifest_path=manifest_path,
        store=store,
        batch_factory=nullcontext,
        emit=lambda _: None,
    )
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert store.calls == ["000001", "000002"]
    assert saved["000001"]["status"] == "ok"
    assert saved["000002"]["status"] == "short"
    assert result["fresh"] == 1
    assert result["short"] == 1
    assert result["ready_for_strict_replay"] is True


def test_failure_is_persisted_and_prevents_completion(tmp_path):
    root = _pool(tmp_path, ["000001"])
    manifest_path = root / "_refresh_manifest_ashare_1d.json"
    result = refresh_corpus(
        data_root=root,
        target="2026-07-28",
        manifest_path=manifest_path,
        store=FakeStore({"000001": TimeoutError("source timeout")}),
        batch_factory=nullcontext,
        emit=lambda _: None,
    )
    saved = load_manifest(manifest_path)
    assert saved["000001"]["status"] == "failed"
    assert "TimeoutError" in saved["000001"]["error"]
    assert result["failed"] == 1
    assert result["ready_for_strict_replay"] is False


def test_interruption_keeps_prior_completed_symbol_in_atomic_manifest(tmp_path):
    root = _pool(tmp_path, ["000001", "000002"])
    manifest_path = root / "_refresh_manifest_ashare_1d.json"
    store = FakeStore({
        "000001": _frame("2026-07-28"),
        "000002": KeyboardInterrupt(),
    })
    with pytest.raises(KeyboardInterrupt):
        refresh_corpus(
            data_root=root,
            target="2026-07-28",
            manifest_path=manifest_path,
            store=store,
            batch_factory=nullcontext,
            emit=lambda _: None,
        )
    saved = load_manifest(manifest_path)
    assert saved["000001"]["status"] == "ok"
    assert "000002" not in saved
    assert not list(manifest_path.parent.glob(".*.tmp"))


def test_corrupt_manifest_fails_closed_without_overwrite(tmp_path):
    path = tmp_path / "manifest.json"
    original = "{broken"
    path.write_text(original, encoding="utf-8")
    with pytest.raises(BulkRefreshError, match="cannot read refresh manifest"):
        load_manifest(path)
    assert path.read_text(encoding="utf-8") == original


def test_atomic_writer_leaves_no_temp_file(tmp_path):
    path = tmp_path / "manifest.json"
    write_manifest_atomic(path, {"000001": {"status": "ok"}})
    assert load_manifest(path)["000001"]["status"] == "ok"
    assert not list(tmp_path.glob(".*.tmp"))
