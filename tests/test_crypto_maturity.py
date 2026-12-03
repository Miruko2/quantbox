from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from quantbox.data.execution_track import (
    EXEC_TIMEFRAMES,
    FORWARD_ONLY_TRACKS,
    REQUIRED_EXEC_TRACKS,
    build_execution_manifest,
    execution_data_hash,
    exec_dir,
)
from quantbox.web.crypto_maturity import (
    COLLECTOR_STALE_SECONDS,
    crypto_maturity_summary,
    crypto_symbol_maturity,
)


NOW = datetime(2026, 7, 13, 12, 0, tzinfo=timezone.utc)


def _ohlcv_frame(freq: str) -> pd.DataFrame:
    index = pd.date_range("2026-07-12", periods=3, freq=freq)
    return pd.DataFrame(
        {
            "open": [100.0, 101.0, 102.0],
            "high": [101.0, 102.0, 103.0],
            "low": [99.0, 100.0, 101.0],
            "close": [100.5, 101.5, 102.5],
            "volume": [10.0, 11.0, 12.0],
        },
        index=index,
    )


def _forward_frames() -> dict[str, pd.DataFrame]:
    index = pd.DatetimeIndex([pd.Timestamp("2026-07-13 11:59:00")])
    return {
        "bid_ask_spread": pd.DataFrame(
            {"bid": [100.0], "ask": [100.1], "spread": [0.1], "spread_bps": [9.995]},
            index=index,
        ),
        "bbo": pd.DataFrame(
            {"bid": [100.0], "bid_size": [2.0], "ask": [100.1], "ask_size": [3.0]},
            index=index,
        ),
        "depth_snapshot": pd.DataFrame(
            {"bid_depth_top5": [10.0], "ask_depth_top5": [11.0], "imbalance_top5": [-1 / 21]},
            index=index,
        ),
        "capture_latency": pd.DataFrame(
            {"order_book_ms": [10.0], "open_interest_ms": [11.0], "funding_ms": [12.0],
             "trades_ms": [float("nan")], "error_count": [0]},
            index=index,
        ),
        "open_interest": pd.DataFrame(
            {"open_interest": [1000.0], "open_interest_value": [100_000.0]}, index=index,
        ),
        "funding": pd.DataFrame(
            {"funding_rate": [0.0001], "next_funding_ts": [1_752_000_000_000.0]}, index=index,
        ),
    }


def _write_manifest_and_state(root: Path, symbol: str, *, last_snapshot: datetime) -> Path:
    folder = exec_dir(symbol, root=root)
    folder.mkdir(parents=True)
    required = {tf: _ohlcv_frame("1min" if tf == "1m" else "5min") for tf in EXEC_TIMEFRAMES}
    manifest = build_execution_manifest(
        symbol,
        trade_frames=required,
        mark_frames=required,
        index_frames=required,
        forward_frames=_forward_frames(),
        captured_at=NOW.isoformat(),
    )
    (folder / "exec_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    state = {
        "schema_version": 1,
        "utc_day": NOW.date().isoformat(),
        "public_calls": 123,
        "last_snapshot_ts": last_snapshot.isoformat(),
        "last_required_refresh_ts": (NOW - timedelta(minutes=2)).isoformat(),
        "last_manifest_refresh_ts": (NOW - timedelta(minutes=3)).isoformat(),
        "consecutive_endpoint_failures": 0,
    }
    (folder / "resident_state.json").write_text(json.dumps(state), encoding="utf-8")
    return folder


def test_missing_data_is_honestly_not_started_and_read_only(tmp_path):
    before = list(tmp_path.rglob("*"))
    report = crypto_maturity_summary(root=tmp_path, now=NOW)
    after = list(tmp_path.rglob("*"))
    assert before == after == []
    assert report["status"] == "NOT_STARTED"
    assert report["symbols_online"] == 0
    assert report["effective_complete_days"] == 0
    assert report["trade_permission"] == "NONE"
    assert all(row["status"] == "NOT_STARTED" for row in report["symbols"])


def test_manifest_and_recent_heartbeat_render_all_tracks(tmp_path):
    _write_manifest_and_state(tmp_path, "BTC/USDT", last_snapshot=NOW - timedelta(seconds=60))
    report = crypto_symbol_maturity("BTC/USDT", root=tmp_path, now=NOW)
    assert report["status"] == "COLLECTING"
    assert report["collector"]["status"] == "ONLINE"
    assert report["collector"]["public_calls_today"] == 123
    assert len(report["required_tracks"]) == len(REQUIRED_EXEC_TRACKS) * len(EXEC_TIMEFRAMES)
    assert len(report["forward_tracks"]) == len(FORWARD_ONLY_TRACKS)
    assert report["effective_complete_days"] == 0
    assert report["days_remaining"] == 90
    assert report["leverage_gates"]["5x"] == "LOCKED_DATA"
    assert report["leverage_gates"]["20x"] == "LOCKED_HIGH_RESOLUTION_VALIDATION"
    aggressor = next(row for row in report["forward_tracks"] if row["track"] == "aggressor_volume")
    assert aggressor["status"] == "MISSING"


def test_stale_heartbeat_is_visible_not_misreported_online(tmp_path):
    _write_manifest_and_state(
        tmp_path,
        "BTC/USDT",
        last_snapshot=NOW - timedelta(seconds=COLLECTOR_STALE_SECONDS + 1),
    )
    report = crypto_symbol_maturity("BTC/USDT", root=tmp_path, now=NOW)
    assert report["status"] == "STALE"
    assert report["collector"]["status"] == "STALE"
    assert report["reasons"][0].startswith("采集心跳超过")


def test_corrupt_state_and_manifest_fail_closed(tmp_path):
    folder = exec_dir("BTC/USDT", root=tmp_path)
    folder.mkdir(parents=True)
    (folder / "exec_manifest.json").write_text("not-json", encoding="utf-8")
    (folder / "resident_state.json").write_text("[]", encoding="utf-8")
    report = crypto_symbol_maturity("BTC/USDT", root=tmp_path, now=NOW)
    assert report["status"] == "ERROR"
    assert report["manifest_found"] is False
    assert report["manifest_error"]
    assert report["collector"]["state_error"]
    assert report["manifest_sufficient_for_evaluation"] is False
    assert report["leverage_gates"]["5x"] == "LOCKED_DATA"


def test_future_heartbeat_flags_clock_skew(tmp_path):
    _write_manifest_and_state(tmp_path, "ETH/USDT", last_snapshot=NOW + timedelta(minutes=1))
    report = crypto_symbol_maturity("ETH/USDT", root=tmp_path, now=NOW)
    assert report["status"] == "CLOCK_SKEW"
    assert report["collector"]["status"] == "CLOCK_SKEW"


def test_state_schema_endpoint_failure_and_budget_fail_closed(tmp_path):
    folder = _write_manifest_and_state(
        tmp_path, "BTC/USDT", last_snapshot=NOW - timedelta(seconds=60),
    )
    state_path = folder / "resident_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))

    state["schema_version"] = 999
    state_path.write_text(json.dumps(state), encoding="utf-8")
    schema_report = crypto_symbol_maturity("BTC/USDT", root=tmp_path, now=NOW)
    assert schema_report["status"] == "ERROR"
    assert "schema mismatch" in schema_report["collector"]["state_error"]

    state["schema_version"] = 1
    state["consecutive_endpoint_failures"] = 2
    state_path.write_text(json.dumps(state), encoding="utf-8")
    degraded = crypto_symbol_maturity("BTC/USDT", root=tmp_path, now=NOW)
    assert degraded["status"] == "DEGRADED"

    state["consecutive_endpoint_failures"] = 0
    state["public_calls"] = 8_499
    state_path.write_text(json.dumps(state), encoding="utf-8")
    exhausted = crypto_symbol_maturity("BTC/USDT", root=tmp_path, now=NOW)
    assert exhausted["status"] == "BUDGET_EXHAUSTED"
    assert exhausted["collector"]["public_calls_remaining"] == 1


def test_malformed_nested_manifest_fails_closed_instead_of_raising(tmp_path):
    folder = exec_dir("BTC/USDT", root=tmp_path)
    folder.mkdir(parents=True)
    malformed = {
        "required_tracks": [],
        "forward_only_tracks": "invalid",
        "execution_data_hash": "not-a-real-hash",
    }
    (folder / "exec_manifest.json").write_text(
        json.dumps(malformed), encoding="utf-8",
    )
    report = crypto_symbol_maturity("BTC/USDT", root=tmp_path, now=NOW)
    assert report["status"] == "ERROR"
    assert report["manifest_structure_error"]
    assert report["deployability_cap"] == "STRUCTURAL_ONLY"


def test_manifest_only_maturity_never_grants_full_data_or_trade_gate(tmp_path):
    folder = _write_manifest_and_state(
        tmp_path, "BTC/USDT", last_snapshot=NOW - timedelta(seconds=60),
    )
    manifest = json.loads((folder / "exec_manifest.json").read_text(encoding="utf-8"))
    for track in REQUIRED_EXEC_TRACKS:
        for timeframe in EXEC_TIMEFRAMES:
            item = manifest["required_tracks"][track][timeframe]
            item["status"] = "OK"
            item["rows"] = 100
            item["complete_days"] = 90
            item["audit"]["passed"] = True
    spread = manifest["forward_only_tracks"]["bid_ask_spread"]
    spread["status"] = "OK"
    spread["rows"] = 100
    spread["complete_days"] = 90
    spread["audit"]["passed"] = True
    manifest["execution_data_hash"] = execution_data_hash(manifest)
    (folder / "exec_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    report = crypto_symbol_maturity("BTC/USDT", root=tmp_path, now=NOW)
    assert report["status"] == "MANIFEST_READY_PENDING_DEEP_AUDIT"
    assert report["manifest_sufficient_for_evaluation"] is True
    assert report["deep_disk_audit"] == "NOT_PERSISTED_DAILY_EXEC_AUDIT"
    assert report["deployability_cap"] == "STRUCTURAL_ONLY"
    assert report["leverage_gates"]["5x"] == "PENDING_DEEP_AUDIT"


def test_summary_does_not_hardcode_strategy_state(tmp_path):
    report = crypto_maturity_summary(root=tmp_path, now=NOW)
    assert report["alpha_evaluation"] == "OUT_OF_SCOPE"
    assert "strategy_champion" not in report


def test_static_page_wires_crypto_data_loader():
    static = Path(__file__).resolve().parents[1] / "quantbox" / "web" / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    api_js = (static / "js" / "api.js").read_text(encoding="utf-8")
    page_js = (static / "js" / "crypto_data.js").read_text(encoding="utf-8")
    assert 'id="page-crypto-data"' in html
    assert '/static/js/crypto_data.js' in html
    assert '{page: "crypto-data", label: "Crypto数据"}' in api_js
    assert 'api("/api/crypto-data-maturity")' in page_js
    assert 'loaders["crypto-data"] = loadCryptoData' in page_js
    assert "自动尝试策略" not in page_js
