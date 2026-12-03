"""Offline tests for the lossless resident execution collector."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from quantbox.data.execution_resident import (
    RequestBudgetExceeded,
    WalCorruptionError,
    append_forward_snapshots,
    collect_forward_cycle,
    compact_closed_forward_wals,
    consume_public_call_budget,
    forward_partition_path,
    forward_wal_path,
    load_forward_frames,
    load_resident_state,
    read_forward_wal,
    refresh_execution_manifest,
    task_due,
)
from quantbox.data.execution_track import audit_execution_track_readonly, exec_dir, update_exec_track


def _frame(track: str, ts: str, value: float = 100.0) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(ts)])
    if track == "bid_ask_spread":
        data = {"bid": [value], "ask": [value + 0.1], "spread": [0.1], "spread_bps": [9.995]}
    elif track == "bbo":
        data = {"bid": [value], "bid_size": [2.0], "ask": [value + 0.1], "ask_size": [3.0]}
    else:
        raise ValueError(track)
    return pd.DataFrame(data, index=idx)


def test_wal_append_and_read_are_lossless(tmp_path):
    folder = tmp_path / "exec"
    source = _frame("bid_ask_spread", "2024-01-01 00:00:00")
    result = append_forward_snapshots(folder, {"bid_ask_spread": source}, fsync=False)
    assert result["appended"] == 1
    path = forward_wal_path(folder, "bid_ask_spread", "2024-01-01")
    loaded, report = read_forward_wal(path, "bid_ask_spread")
    pd.testing.assert_frame_equal(loaded, source, check_dtype=False)
    assert report["rows"] == 1 and report["torn_tail"] is False


def test_duplicate_retry_is_idempotent_but_conflict_fails(tmp_path):
    folder = tmp_path / "exec"
    original = _frame("bid_ask_spread", "2024-01-01 00:00:00")
    append_forward_snapshots(folder, {"bid_ask_spread": original}, fsync=False)
    retry = append_forward_snapshots(folder, {"bid_ask_spread": original.copy()}, fsync=False)
    assert retry["duplicates_skipped"] == 1
    with pytest.raises(WalCorruptionError, match="conflicting duplicate"):
        append_forward_snapshots(
            folder, {"bid_ask_spread": _frame("bid_ask_spread", "2024-01-01 00:00:00", 101.0)},
            fsync=False,
        )


def test_torn_tail_is_quarantined_before_next_append(tmp_path):
    folder = tmp_path / "exec"
    append_forward_snapshots(
        folder, {"bid_ask_spread": _frame("bid_ask_spread", "2024-01-01 00:00:00")}, fsync=False,
    )
    path = forward_wal_path(folder, "bid_ask_spread", "2024-01-01")
    with path.open("ab") as fh:
        fh.write(b'{"torn":')
    result = append_forward_snapshots(
        folder, {"bid_ask_spread": _frame("bid_ask_spread", "2024-01-01 00:01:00")}, fsync=False,
    )
    loaded, _ = read_forward_wal(path, "bid_ask_spread")
    assert len(loaded) == 2
    assert result["tracks"]["bid_ask_spread"]["recoveries"]
    assert list(path.parent.glob(f"{path.name}.corrupt-*"))
    _, reports = load_forward_frames(folder)
    assert any(item["kind"] == "quarantine" for item in reports["bid_ask_spread"])


def test_interior_wal_corruption_is_fail_closed(tmp_path):
    folder = tmp_path / "exec"
    append_forward_snapshots(
        folder, {"bid_ask_spread": _frame("bid_ask_spread", "2024-01-01 00:00:00")}, fsync=False,
    )
    path = forward_wal_path(folder, "bid_ask_spread", "2024-01-01")
    with path.open("ab") as fh:
        fh.write(b"not-json\n")
        fh.write(b'{}\n')
    with pytest.raises(WalCorruptionError):
        read_forward_wal(path, "bid_ask_spread", allow_torn_tail=True)


def test_closed_day_compacts_after_verified_publish(tmp_path):
    folder = tmp_path / "exec"
    source = pd.concat([
        _frame("bid_ask_spread", "2024-01-01 00:00:00"),
        _frame("bid_ask_spread", "2024-01-01 00:01:00", 100.2),
    ])
    append_forward_snapshots(folder, {"bid_ask_spread": source}, fsync=False)
    reports = compact_closed_forward_wals(folder, now=pd.Timestamp("2024-01-02", tz="UTC"))
    wal = forward_wal_path(folder, "bid_ask_spread", "2024-01-01")
    partition = forward_partition_path(folder, "bid_ask_spread", "2024-01-01")
    assert len(reports) == 1 and not wal.exists() and partition.exists()
    pd.testing.assert_frame_equal(pd.read_parquet(partition), source, check_dtype=False)


def test_current_utc_day_is_not_compacted(tmp_path):
    folder = tmp_path / "exec"
    append_forward_snapshots(
        folder, {"bid_ask_spread": _frame("bid_ask_spread", "2024-01-01 12:00:00")}, fsync=False,
    )
    assert compact_closed_forward_wals(folder, now=pd.Timestamp("2024-01-01 23:59", tz="UTC")) == []
    assert forward_wal_path(folder, "bid_ask_spread", "2024-01-01").exists()


def test_loader_combines_partitions_and_active_wal(tmp_path):
    folder = tmp_path / "exec"
    append_forward_snapshots(
        folder, {"bid_ask_spread": _frame("bid_ask_spread", "2024-01-01 00:00:00")}, fsync=False,
    )
    compact_closed_forward_wals(folder, now=pd.Timestamp("2024-01-02", tz="UTC"))
    append_forward_snapshots(
        folder, {"bid_ask_spread": _frame("bid_ask_spread", "2024-01-02 00:00:00")}, fsync=False,
    )
    frames, reports = load_forward_frames(folder)
    assert len(frames["bid_ask_spread"]) == 2
    assert {entry["kind"] for entry in reports["bid_ask_spread"]} == {"partition", "wal"}


def test_request_budget_is_persistent_and_resets_on_utc_day(tmp_path):
    folder = tmp_path / "exec"
    state = consume_public_call_budget(folder, 3, limit=4, now=pd.Timestamp("2024-01-01", tz="UTC"))
    assert state["public_calls"] == 3
    with pytest.raises(RequestBudgetExceeded):
        consume_public_call_budget(folder, 2, limit=4, now=pd.Timestamp("2024-01-01 01:00", tz="UTC"))
    reset = consume_public_call_budget(folder, 2, limit=4, now=pd.Timestamp("2024-01-02", tz="UTC"))
    assert reset["public_calls"] == 2 and reset["utc_day"] == "2024-01-02"


def test_task_due_uses_timezone_aware_persistent_timestamp():
    state = {"last_manifest_refresh_ts": "2024-01-01T00:00:00+00:00"}
    assert task_due(state, "last_manifest_refresh_ts", 3600,
                    now=pd.Timestamp("2024-01-01 00:59:59", tz="UTC")) is False
    assert task_due(state, "last_manifest_refresh_ts", 3600,
                    now=pd.Timestamp("2024-01-01 01:00:00", tz="UTC")) is True


class _PublicOnlyExchange:
    rateLimit = 0

    def __init__(self, rows=None):
        self.rows = list(rows or [])
        self.public_calls = []

    def fetch_order_book(self, symbol, limit=None):
        self.public_calls.append("book")
        return {"bids": [[100.0, 2.0]], "asks": [[100.1, 3.0]]}

    def fetch_open_interest(self, symbol):
        self.public_calls.append("oi")
        return {"openInterestAmount": 10.0, "openInterestValue": 1000.0}

    def fetch_funding_rate(self, symbol):
        self.public_calls.append("funding")
        return {"fundingRate": 0.0001, "nextFundingTimestamp": 1_700_000_000_000}

    def fetch_ohlcv(self, symbol, timeframe=None, since=None, limit=None, params=None):
        selected = [row for row in self.rows if since is None or row[0] >= since]
        return selected[:limit]


def test_collect_cycle_is_public_bounded_and_persistent(tmp_path):
    ex = _PublicOnlyExchange()
    result = collect_forward_cycle(
        "BTC/USDT",
        folder=tmp_path / "exec",
        exchange=ex,
        now=pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
        max_public_calls_per_day=10,
    )
    assert ex.public_calls == ["book", "oi", "funding"]
    assert result["append"]["appended"] == 6
    assert result["public_calls_today"] == 3
    assert load_resident_state(tmp_path / "exec", now=pd.Timestamp("2024-01-01", tz="UTC"))["public_calls"] == 3


def _ohlcv_rows(start_ms: int, n: int) -> list[list]:
    return [[start_ms + i * 60_000, 100.0, 101.0, 99.0, 100.5, 10.0] for i in range(n)]


def test_required_incremental_refresh_does_not_rewrite_unchanged_files(tmp_path):
    start = 1_700_000_000_000
    first = _PublicOnlyExchange(_ohlcv_rows(start, 5))
    result = update_exec_track(
        "BTC/USDT", timeframes=("1m",), root=tmp_path, exchange=first,
        capture_forward=False, write_manifest=False,
    )
    assert len(result["required_updated_files"]) == 3
    folder = exec_dir("BTC/USDT", root=tmp_path)
    path = folder / "trade_ohlcv_1m.parquet"
    before = path.stat().st_mtime_ns

    empty = _PublicOnlyExchange([])
    second = update_exec_track(
        "BTC/USDT", timeframes=("1m",), root=tmp_path, exchange=empty,
        capture_forward=False, write_manifest=False,
    )
    assert second["required_updated_files"] == []
    assert path.stat().st_mtime_ns == before


def test_manifest_refresh_reads_wal_without_rewriting_it(tmp_path):
    folder = tmp_path / "exec"
    append_forward_snapshots(
        folder, {"bid_ask_spread": _frame("bid_ask_spread", "2024-01-01 00:00:00")}, fsync=False,
    )
    wal = forward_wal_path(folder, "bid_ask_spread", "2024-01-01")
    before = wal.read_bytes()
    manifest = refresh_execution_manifest("BTC/USDT", folder)
    assert manifest["storage"]["mode"] == "daily_jsonl_wal_plus_parquet_v1"
    assert manifest["forward_only_tracks"]["bid_ask_spread"]["rows"] == 1
    assert wal.read_bytes() == before


def test_readonly_audit_fails_closed_on_wal_corruption(tmp_path):
    folder = exec_dir("BTC/USDT", root=tmp_path)
    append_forward_snapshots(
        folder, {"bid_ask_spread": _frame("bid_ask_spread", "2024-01-01 00:00:00")}, fsync=False,
    )
    refresh_execution_manifest("BTC/USDT", folder)
    wal = forward_wal_path(folder, "bid_ask_spread", "2024-01-01")
    with wal.open("ab") as fh:
        fh.write(b"broken-interior-line\n")
        fh.write(b"{}\n")
    report = audit_execution_track_readonly("BTC/USDT", root=tmp_path)
    assert report["sufficient"] is False and report["storage_corrupt"] is True


def test_resident_state_rejects_non_json_corruption(tmp_path):
    folder = tmp_path / "exec"
    folder.mkdir(parents=True)
    (folder / "resident_state.json").write_text("not-json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_resident_state(folder, now=pd.Timestamp("2024-01-01", tz="UTC"))
