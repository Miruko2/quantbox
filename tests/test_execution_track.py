"""执行数据轨采集器纯函数测试（R2-5，5.14.6）。fetch 用 mock exchange，不联网。"""
from __future__ import annotations

import pandas as pd
import pytest

from quantbox.data.execution_track import (
    EXEC_SCHEMA_VERSION,
    EXEC_TIMEFRAMES,
    EXECUTION_DATA_PROTOCOL_VERSION,
    FORWARD_ONLY_TRACKS,
    MIN_COMPLETE_DAYS,
    REQUIRED_EXEC_TRACKS,
    TRACK_MISSING,
    TRACK_OK,
    TRACK_STRUCTURAL_ONLY,
    audit_exec_frame,
    audit_execution_track_readonly,
    build_exec_manifest,
    build_execution_manifest,
    capture_forward_snapshots,
    count_complete_forward_days,
    count_complete_utc_days,
    derive_data_sufficiency,
    exec_dir,
    execution_data_hash,
    fetch_exec_ohlcv,
    frame_content_hash,
    merge_exec_frames,
    update_exec_track,
)


def _frame(start="2024-01-01", n=10, freq="1min"):
    idx = pd.date_range(start, periods=n, freq=freq)
    return pd.DataFrame(
        {"open": [100.0] * n, "high": [101.0] * n, "low": [99.0] * n,
         "close": [100.5] * n, "volume": [10.0] * n},
        index=idx,
    )


def test_audit_clean_frame_passes():
    a = audit_exec_frame(_frame(), "1m")
    assert a["passed"] is True
    assert a["rows"] == 10 and a["gaps"] == 0 and a["duplicates"] == 0


def test_audit_detects_gap():
    df = _frame(n=5)
    df = pd.concat([df, _frame(start="2024-01-01 00:10:00", n=3)])  # 中间缺口
    a = audit_exec_frame(df, "1m")
    assert a["gaps"] >= 1


def test_audit_detects_invalid_ohlc():
    df = _frame(n=3)
    df.iloc[1, df.columns.get_loc("low")] = 200.0  # low > high
    a = audit_exec_frame(df, "1m")
    assert a["invalid_ohlc"] >= 1
    assert a["passed"] is False


def test_merge_dedup_and_sort():
    a = _frame(n=5)
    b = _frame(start="2024-01-01 00:03:00", n=5)  # 与 a 重叠 2 根
    merged = merge_exec_frames(a, b)
    assert merged.index.is_monotonic_increasing
    assert merged.index.duplicated().sum() == 0
    assert len(merged) == 8  # 5 + 5 - 2 重叠


def test_content_hash_stable_and_sensitive():
    a = _frame()
    assert frame_content_hash(a) == frame_content_hash(a.copy())
    b = a.copy()
    b.iloc[0, b.columns.get_loc("close")] = 999.0
    assert frame_content_hash(a) != frame_content_hash(b)


def test_manifest_structure():
    m = build_exec_manifest("BTC/USDT", {"1m": _frame(), "5m": _frame(freq="5min")})
    assert m["schema_version"] == EXEC_SCHEMA_VERSION
    assert set(m["timeframes"]) == {"1m", "5m"}
    assert m["timeframes"]["1m"]["audit"]["passed"] is True
    assert "content_sha256" in m["timeframes"]["1m"]


# ---------------------------------------------------------------------------
# fetch + update：mock exchange（不联网）
# ---------------------------------------------------------------------------


class _MockEx:
    rateLimit = 0

    def __init__(self, rows):
        self._rows = rows
        self.calls = []

    def fetch_ohlcv(self, symbol, timeframe=None, since=None, limit=None, params=None):
        self.calls.append((symbol, timeframe, since, params))
        rows = [r for r in self._rows if since is None or r[0] >= since]
        return rows[:limit] if limit else rows

    def fetch_order_book(self, symbol, limit=None):
        return {"bids": [[100.0, 3.0], [99.9, 2.0]],
                "asks": [[100.1, 4.0], [100.2, 1.0]]}

    def fetch_open_interest(self, symbol):
        return {"openInterestAmount": 123.0, "openInterestValue": 12_300.0}

    def fetch_funding_rate(self, symbol):
        return {"fundingRate": 0.0001, "nextFundingTimestamp": 1_700_010_000_000}


def _ohlcv_rows(start_ms, n, step_ms):
    return [[start_ms + i * step_ms, 100.0, 101.0, 99.0, 100.5, 10.0] for i in range(n)]


def test_fetch_exec_ohlcv_appends_usdt_and_parses():
    start = 1_700_000_000_000
    ex = _MockEx(_ohlcv_rows(start, 5, 60_000))
    df = fetch_exec_ohlcv("BTC/USDT", "1m", exchange=ex)
    # 永续符号自动补 :USDT
    assert ex.calls[0][0] == "BTC/USDT:USDT"
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.index.tz is None


def test_fetch_rejects_bad_timeframe():
    with pytest.raises(ValueError):
        fetch_exec_ohlcv("BTC/USDT", "1h", exchange=_MockEx([]))


def test_update_exec_track_writes_and_manifest(tmp_path):
    start = 1_700_000_000_000
    ex = _MockEx(_ohlcv_rows(start, 20, 60_000))
    manifest = update_exec_track("BTC/USDT", timeframes=("1m",), root=tmp_path, exchange=ex)
    folder = exec_dir("BTC/USDT", root=tmp_path)
    for track in REQUIRED_EXEC_TRACKS:
        assert (folder / f"{track}_1m.parquet").exists()
    assert (folder / "exec_manifest.json").exists()
    assert manifest["required_tracks"]["trade_ohlcv"]["1m"]["rows"] >= 1
    selectors = {((call[3] or {}).get("price")) for call in ex.calls}
    assert selectors == {None, "mark", "index"}
    assert manifest["forward_only_tracks"]["bid_ask_spread"]["rows"] == 1
    # 再次更新（断点续连）：不重复、行数不减
    df1 = pd.read_parquet(folder / "trade_ohlcv_1m.parquet")
    ex2 = _MockEx(_ohlcv_rows(start, 25, 60_000))  # 多 5 根
    update_exec_track("BTC/USDT", timeframes=("1m",), root=tmp_path, exchange=ex2)
    df2 = pd.read_parquet(folder / "trade_ohlcv_1m.parquet")
    assert len(df2) >= len(df1)
    assert df2.index.duplicated().sum() == 0
    audit = audit_execution_track_readonly("BTC/USDT", root=tmp_path)
    assert audit["manifest_disk_hash_matches"] is True

    # Editing parquet without rebuilding the manifest must be detected.
    df2.iloc[0, df2.columns.get_loc("close")] += 0.25
    df2.to_parquet(folder / "trade_ohlcv_1m.parquet")
    tampered = audit_execution_track_readonly("BTC/USDT", root=tmp_path)
    assert tampered["manifest_disk_hash_matches"] is False
    assert tampered["sufficient"] is False


# ---------------------------------------------------------------------------
# R2.1-E：多轨 manifest + execution_data_hash + 数据充分性
# ---------------------------------------------------------------------------


def _tf_entry(status=TRACK_OK, rows=200_000, sha="h", complete_days=MIN_COMPLETE_DAYS):
    return {"status": status, "rows": rows, "content_sha256": sha,
            "start": "s", "end": "e", "last_update": "t",
            "complete_days": complete_days,
            "audit": {"passed": status == TRACK_OK, "rows": rows}}


def _forward_entry(status=TRACK_OK, *, sha="spread-h", complete_days=MIN_COMPLETE_DAYS):
    return {"status": status, "forward_only": True, "rows": 200_000,
            "content_sha256": sha, "start": "s", "end": "e", "last_update": "t",
            "cadence_seconds": 60, "complete_days": complete_days,
            "audit": {"passed": status == TRACK_OK, "rows": 200_000}}


def _manifest(*, required_days=MIN_COMPLETE_DAYS, required_ok=True,
              spread=TRACK_OK, spread_days=MIN_COMPLETE_DAYS, spread_sha="spread-h"):
    required = {}
    for t in REQUIRED_EXEC_TRACKS:
        st = TRACK_OK if required_ok else "STRUCTURAL_ONLY"
        required[t] = {
            "1m": _tf_entry(status=st, rows=required_days * 1440,
                            sha=f"{t}-1m", complete_days=required_days),
            "5m": _tf_entry(status=st, rows=required_days * 288,
                            sha=f"{t}-5m", complete_days=required_days),
        }
    forward = {tk: _forward_entry(TRACK_MISSING, sha="empty", complete_days=0)
               for tk in FORWARD_ONLY_TRACKS}
    forward["bid_ask_spread"] = _forward_entry(
        spread, sha=spread_sha, complete_days=spread_days,
    )
    m = {"schema_version": EXEC_SCHEMA_VERSION,
         "protocol_version": EXECUTION_DATA_PROTOCOL_VERSION,
         "source": "test", "symbol": "BTC/USDT",
         "required_tracks": required, "forward_only_tracks": forward}
    m["execution_data_hash"] = execution_data_hash(m)
    return m


def test_build_execution_manifest_multi_track():
    m = build_execution_manifest(
        "BTC/USDT",
        trade_frames={"1m": _frame(), "5m": _frame(freq="5min")},
        mark_frames={"1m": _frame(), "5m": _frame(freq="5min")},
        index_frames={"1m": _frame(), "5m": _frame(freq="5min")},
    )
    assert set(m["required_tracks"]) == set(REQUIRED_EXEC_TRACKS)
    assert m["required_tracks"]["trade_ohlcv"]["1m"]["status"] == TRACK_OK
    # forward-only 轨默认 MISSING（不伪造为 0）
    assert m["forward_only_tracks"]["bid_ask_spread"]["status"] == TRACK_MISSING
    assert "execution_data_hash" in m

    legacy_claim = build_execution_manifest(
        "BTC/USDT",
        trade_frames={"1m": _frame(), "5m": _frame(freq="5min")},
        mark_frames={"1m": _frame(), "5m": _frame(freq="5min")},
        index_frames={"1m": _frame(), "5m": _frame(freq="5min")},
        forward_only_status={"bid_ask_spread": TRACK_OK},
    )
    assert legacy_claim["forward_only_tracks"]["bid_ask_spread"]["status"] == TRACK_STRUCTURAL_ONLY


def test_execution_data_hash_sensitive_to_track_change():
    a = _manifest()
    b = _manifest(spread=TRACK_MISSING)
    assert a["execution_data_hash"] != b["execution_data_hash"]
    c = _manifest(spread_sha="different-content")
    assert a["execution_data_hash"] != c["execution_data_hash"]


def test_sufficiency_requires_90_days_and_spread():
    ok = derive_data_sufficiency(_manifest())
    assert ok["sufficient"] is True and ok["deployability_cap"] is None

    few = derive_data_sufficiency(_manifest(required_days=1))
    assert few["sufficient"] is False and few["days_ok"] is False

    no_spread = derive_data_sufficiency(_manifest(spread=TRACK_MISSING))
    assert no_spread["sufficient"] is False and no_spread["spread_ok"] is False

    structural_spread = derive_data_sufficiency(_manifest(spread=TRACK_STRUCTURAL_ONLY))
    assert structural_spread["sufficient"] is False and structural_spread["spread_ok"] is False

    short_spread = derive_data_sufficiency(_manifest(spread_days=1))
    assert short_spread["sufficient"] is False and short_spread["spread_ok"] is False

    cannot_lower_frozen_gate = derive_data_sufficiency(
        _manifest(required_days=1, spread_days=1), min_complete_days=1,
    )
    assert cannot_lower_frozen_gate["sufficient"] is False

    bad_track = derive_data_sufficiency(_manifest(required_ok=False))
    assert bad_track["sufficient"] is False and bad_track["required_tracks_ok"] is False


def test_sufficiency_rejects_tampered_manifest_hash():
    manifest = _manifest()
    manifest["required_tracks"]["mark"]["1m"]["rows"] += 1
    result = derive_data_sufficiency(manifest)
    assert result["sufficient"] is False and result["hash_matches"] is False


def test_complete_day_count_is_calendar_based_not_row_based():
    complete = _frame(start="2024-01-01", n=1440)
    shifted = _frame(start="2024-01-01 00:01:00", n=1440)
    assert count_complete_utc_days(complete, "1m") == 1
    assert count_complete_utc_days(shifted, "1m") == 0

    forward = pd.DataFrame(
        {"spread": [1.0] * 1440},
        index=pd.date_range("2024-01-01", periods=1440, freq="1min"),
    )
    assert count_complete_forward_days(forward) == 1
    assert count_complete_forward_days(forward.iloc[100:]) == 0


def test_capture_forward_snapshot_uses_public_market_data_only():
    ex = _MockEx([])
    frames = capture_forward_snapshots(
        "BTC/USDT", exchange=ex, captured_at=pd.Timestamp("2024-01-01", tz="UTC"),
    )
    assert frames["bid_ask_spread"].iloc[0]["spread"] == pytest.approx(0.1)
    assert frames["open_interest"].iloc[0]["open_interest"] == 123.0
    assert frames["funding"].iloc[0]["funding_rate"] == pytest.approx(0.0001)
    assert "aggressor_volume" not in frames


def test_readonly_audit_no_manifest_fail_closed(tmp_path):
    r = audit_execution_track_readonly("BTC/USDT", root=tmp_path)
    assert r["manifest_found"] is False and r["sufficient"] is False


def test_readonly_audit_legacy_single_track(tmp_path):
    # 旧单轨 manifest 落盘 -> 视为不充分（缺 mark/index/forward）
    folder = exec_dir("BTC/USDT", root=tmp_path)
    folder.mkdir(parents=True, exist_ok=True)
    import json
    (folder / "exec_manifest.json").write_text(
        json.dumps(build_exec_manifest("BTC/USDT", {"1m": _frame()})), encoding="utf-8")
    r = audit_execution_track_readonly("BTC/USDT", root=tmp_path)
    assert r["manifest_found"] is True and r["sufficient"] is False
    assert r.get("legacy_single_track") is True
