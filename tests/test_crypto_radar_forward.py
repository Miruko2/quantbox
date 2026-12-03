from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from quantbox.market.crypto_radar import _cache_path, load_radar_config, report_sha256
from quantbox.market.crypto_radar_forward import (
    MARKET_UNAVAILABLE_REPROBE_HOURS,
    CryptoRadarForwardError,
    _self_hash,
    build_forward_summary,
    compute_outcomes,
    ingest_radar_events,
    load_forward_config,
    read_forward_summary,
    refresh_pending_caches,
    scan_events,
    scan_outcomes,
    scan_radar_reports,
    update_crypto_radar_forward,
)
from quantbox.market.crypto_radar_forward_analysis import read_forward_analysis


UTC = timezone.utc
SIGNAL = datetime(2026, 7, 20, 10, tzinfo=UTC)


def _row(symbol: str, state: str = "watch", score: float = 55.0) -> dict:
    return {
        "rank": 1,
        "symbol": symbol,
        "exchange_symbol": symbol + ":USDT",
        "state": state,
        "score": score,
        "score_components": {"trend": 18.0, "volume": 12.0},
        "close": 100.0,
        "return_1h": 0.01,
        "return_4h": 0.02,
        "return_24h": 0.03 if symbol == "ETH/USDT" else 0.01,
        "relative_btc_24h": 0.02 if symbol == "ETH/USDT" else 0.0,
        "volume_ratio": 1.8,
        "volatility_release": 1.2,
        "breakout_pct": 0.01,
        "realized_range_24h": 0.05,
        "quote_volume_usdt_24h": 50_000_000.0,
        "spread_bps": 2.0,
        "funding_rate": 0.0001,
        "open_interest_value": 1_000_000.0,
        "open_interest_change": 0.02,
        "data_sha256": ("e" if symbol == "ETH/USDT" else "b") * 64,
    }


def _write_report(
    reports_root: Path,
    *,
    close: datetime = SIGNAL,
    rows: list[dict] | None = None,
    universe_sha: str = "u" * 64,
    radar_version: str = "crypto_radar_v1",
) -> dict:
    _, radar_config_sha = load_radar_config()
    report = {
        "schema_version": 1,
        "radar_version": radar_version,
        "status": "ok",
        "generated_at": (close + timedelta(minutes=2)).isoformat().replace("+00:00", "Z"),
        "signal_bar_close": close.isoformat().replace("+00:00", "Z"),
        "config_sha256": radar_config_sha,
        "scoring_code_sha256": "s" * 64,
        "universe_sha256": universe_sha,
        "rows": rows or [_row("BTC/USDT"), _row("ETH/USDT")],
        "public_market_data_only": True,
        "account_access": False,
        "order_entry": False,
    }
    report["report_sha256"] = report_sha256(report)
    path = (
        reports_root / "automation" / "crypto_radar"
        / close.strftime("%Y%m%dT%H00Z") / report["config_sha256"][:16] / "report.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")
    return report


def _forward_dir(reports_root: Path) -> Path:
    return reports_root / "automation" / "crypto_radar_forward"


def _event_artifact(reports_root: Path, event_id: str) -> dict:
    """读盘上的完整 event 制品。

    链内内存视图是精简投影（只留下游真正读的字段），所以任何针对"制品内容"的
    断言都必须读盘——那才是证据本身，投影只是视图。
    """
    path = next(_forward_dir(reports_root).glob(f"events/*/{event_id}/event.json"))
    return json.loads(path.read_text(encoding="utf-8"))


def _outcome_artifact(reports_root: Path, event_id: str, horizon: int) -> dict:
    """读盘上的完整 outcome 制品（同上）。"""
    path = _forward_dir(reports_root) / "outcomes" / event_id / f"{horizon}h.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _write_bars(data_root: Path, symbol: str, closes: list[float], start: datetime = SIGNAL) -> Path:
    index = pd.date_range(start=start.replace(tzinfo=None), periods=len(closes), freq="h")
    frame = pd.DataFrame({
        "open": [value - 1 for value in closes],
        "high": [value + 2 for value in closes],
        "low": [value - 3 for value in closes],
        "close": closes,
        "volume": [1000.0] * len(closes),
    }, index=index)
    path = _cache_path(data_root, "okx", symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return path


def test_forward_config_freezes_horizons_cost_and_observation_only():
    config, digest = load_forward_config()
    assert config["horizons_hours"] == [1, 4, 24, 72]
    assert config["entry_rule"] == "next_bar_open_after_signal_close"
    assert config["cost_model"]["round_trip_bps"] == 20.0
    assert config["semantics"] == {
        "observation_only": True,
        "automatic_parameter_search": False,
        "champion_promotion": False,
        "account_access": False,
        "order_entry": False,
    }
    assert len(digest) == 64


def test_event_ledger_is_idempotent_binds_hashes_and_delays_entry(tmp_path):
    reports = tmp_path / "reports"
    source = _write_report(reports)
    config, config_sha = load_forward_config()
    scanned = scan_radar_reports(reports)
    first = ingest_radar_events(
        scanned, reports_root=reports, config=config, forward_config_sha=config_sha
    )
    second = ingest_radar_events(
        scanned, reports_root=reports, config=config, forward_config_sha=config_sha
    )
    assert first == second
    assert len(first) == 2
    eth = next(item for item in first if item["symbol"] == "ETH/USDT")
    assert eth["signal_close"] == "2026-07-20T10:00:00Z"
    assert eth["next_bar_open_time"] == "2026-07-20T10:00:00Z"
    assert eth["source_report_sha256"] == source["report_sha256"]
    assert eth["source_universe_sha256"] == "u" * 64
    assert eth["source_data_sha256"] == "e" * 64
    # 自哈希必须对完整制品成立（投影少了字段，拿投影算必然不等）。
    assert eth["event_sha256"] == _self_hash(
        _event_artifact(reports, eth["event_id"]), "event_sha256"
    )
    assert len(list((reports / "automation" / "crypto_radar_forward" / "events").rglob("event.json"))) == 2


def test_starting_episode_cooldown_deduplicates_continuous_signals(tmp_path):
    reports = tmp_path / "reports"
    _write_report(reports, rows=[_row("BTC/USDT"), _row("ETH/USDT", "starting", 80)])
    _write_report(
        reports,
        close=SIGNAL + timedelta(hours=1),
        rows=[_row("BTC/USDT"), _row("ETH/USDT", "starting", 82)],
        universe_sha="v" * 64,
    )
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports),
        reports_root=reports,
        config=config,
        forward_config_sha=config_sha,
    )
    starts = [item for item in events if item["state"] == "starting"]
    assert len(starts) == 2
    assert sum(item["episode"]["is_starting_episode_start"] for item in starts) == 1
    assert len({item["episode"]["episode_id"] for item in starts}) == 1


def test_outcome_waits_for_full_bar_then_uses_next_open_cost_btc_and_mfe_mae(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    _write_bars(data, "BTC/USDT", [101.0, 102.0, 103.0, 104.0])
    _write_bars(data, "ETH/USDT", [110.0, 112.0, 114.0, 120.0])
    before_close = compute_outcomes(
        events, reports_root=reports, data_root=data, config=config,
        forward_config_sha=config_sha, now=SIGNAL + timedelta(minutes=59),
    )
    assert before_close == []
    after_close = compute_outcomes(
        events, reports_root=reports, data_root=data, config=config,
        forward_config_sha=config_sha, now=SIGNAL + timedelta(hours=1),
    )
    eth = next(item for item in after_close if item["symbol"] == "ETH/USDT")
    assert eth["horizon_hours"] == 1
    # 结算语义断言在制品上（entry_time/due_time/entry_price_raw 不在链内投影里）。
    artifact = _outcome_artifact(reports, eth["event_id"], 1)
    assert artifact["entry_time"] == "2026-07-20T10:00:00Z"
    assert artifact["due_time"] == "2026-07-20T11:00:00Z"
    # Entry is the next bar open (109), never the signal-row close (100).
    assert artifact["metrics"]["entry_price_raw"] == 109.0
    assert artifact["metrics"]["gross_return"] == pytest.approx(110 / 109 - 1)
    expected_net = (110 * 0.999) / (109 * 1.001) - 1
    assert artifact["metrics"]["net_return"] == pytest.approx(expected_net)
    assert artifact["metrics"]["mfe"] == pytest.approx(112 / 109 - 1)
    assert artifact["metrics"]["mae"] == pytest.approx(107 / 109 - 1)
    btc_gross = 101 / 100 - 1
    assert artifact["benchmark"]["relative_btc_return"] == pytest.approx(
        (110 / 109 - 1) - btc_gross
    )
    # 投影与制品在保留字段上必须同值，否则链内算的与证据脱钩。
    assert eth["metrics"]["net_return"] == artifact["metrics"]["net_return"]
    assert eth["metrics"]["mfe"] == artifact["metrics"]["mfe"]
    assert eth["metrics"]["mae"] == artifact["metrics"]["mae"]
    assert eth["benchmark"]["relative_btc_return"] == artifact["benchmark"]["relative_btc_return"]


def test_four_hour_outcome_requires_exact_hourly_path(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    _write_bars(data, "BTC/USDT", [101, 102, 103, 104])
    eth_path = _write_bars(data, "ETH/USDT", [110, 112, 114, 120])
    frame = pd.read_parquet(eth_path).drop(frame_index := pd.Timestamp("2026-07-20 12:00:00"))
    assert frame_index not in frame.index
    frame.to_parquet(eth_path)
    outcomes = compute_outcomes(
        events, reports_root=reports, data_root=data, config=config,
        forward_config_sha=config_sha, now=SIGNAL + timedelta(hours=4),
    )
    assert not any(
        item["symbol"] == "ETH/USDT" and item["horizon_hours"] == 4 for item in outcomes
    )  # still inside the two-hour data grace period
    outcomes = compute_outcomes(
        events, reports_root=reports, data_root=data, config=config,
        forward_config_sha=config_sha, now=SIGNAL + timedelta(hours=7),
    )
    missing = next(
        item for item in outcomes
        if item["symbol"] == "ETH/USDT" and item["horizon_hours"] == 4
    )
    assert missing["status"] == "missing_data"
    artifact = _outcome_artifact(reports, missing["event_id"], 4)
    assert "symbol_path_incomplete" in artifact["coverage"]["missing_reasons"]


def test_mature_outcome_is_never_rewritten_when_cache_changes(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    _write_bars(data, "BTC/USDT", [101])
    eth_path = _write_bars(data, "ETH/USDT", [110])
    first = compute_outcomes(
        events, reports_root=reports, data_root=data, config=config,
        forward_config_sha=config_sha, now=SIGNAL + timedelta(hours=1),
    )
    eth_first = next(item for item in first if item["symbol"] == "ETH/USDT")
    frame = pd.read_parquet(eth_path)
    frame.loc[:, "close"] = 9999.0
    frame.to_parquet(eth_path)
    second = compute_outcomes(
        events, reports_root=reports, data_root=data, config=config,
        forward_config_sha=config_sha, now=SIGNAL + timedelta(hours=2),
    )
    eth_second = next(item for item in second if item["symbol"] == "ETH/USDT")
    assert eth_second == eth_first


def test_tampered_event_and_outcome_fail_closed(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    event_path = next((reports / "automation" / "crypto_radar_forward" / "events").rglob("event.json"))
    payload = json.loads(event_path.read_text(encoding="utf-8"))
    payload["score"] = 999
    event_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CryptoRadarForwardError, match="event hash mismatch"):
        scan_events(reports)

    # Restore events in a clean root, then tamper an outcome.
    reports2 = tmp_path / "reports2"
    _write_report(reports2)
    events2 = ingest_radar_events(
        scan_radar_reports(reports2), reports_root=reports2, config=config,
        forward_config_sha=config_sha,
    )
    _write_bars(data, "BTC/USDT", [101])
    _write_bars(data, "ETH/USDT", [110])
    compute_outcomes(
        events2, reports_root=reports2, data_root=data, config=config,
        forward_config_sha=config_sha, now=SIGNAL + timedelta(hours=1),
    )
    outcome_path = next((reports2 / "automation" / "crypto_radar_forward" / "outcomes").rglob("1h.json"))
    outcome = json.loads(outcome_path.read_text(encoding="utf-8"))
    outcome["status"] = "forged"
    outcome_path.write_text(json.dumps(outcome), encoding="utf-8")
    with pytest.raises(CryptoRadarForwardError, match="outcome hash mismatch"):
        scan_outcomes(reports2)


def test_summary_clusters_same_timestamp_and_never_claims_alpha(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(
        reports,
        rows=[_row("BTC/USDT"), _row("ETH/USDT", "starting", 80)],
    )
    config, _ = load_forward_config()
    legacy_events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha="f" * 64,
    )
    assert len(legacy_events) == 2
    _write_bars(data, "BTC/USDT", [101])
    _write_bars(data, "ETH/USDT", [110])
    summary = update_crypto_radar_forward(
        reports_root=reports,
        data_root=data,
        now=SIGNAL + timedelta(hours=1),
        refresh_caches=False,
    )
    assert summary["ledger"]["events"] == 2
    assert summary["ledger"]["signal_time_clusters"] == 1
    assert summary["ledger"]["starting_episode_starts"] == 1
    assert summary["outcomes"]["mature"] == 2
    assert summary["maturity"]["alpha_validated"] is False
    assert summary["maturity"]["conclusion"] is None
    assert summary["per_horizon"]["1"]["starting"]["n"] == 1
    assert summary["per_horizon"]["1"]["all"]["signal_time_clusters"] == 1
    assert summary["reliability"]["status"] == "healthy"
    assert summary["reliability"]["artifact_count_consistent"] is True
    assert summary["reliability"]["overdue_pending"] == 0
    loaded = read_forward_summary(reports)
    assert loaded == summary
    analysis = read_forward_analysis(reports)
    assert analysis is not None
    assert analysis["decision"] == "inconclusive_not_ready"
    assert analysis["primary_result"] is None
    assert analysis["source_forward_summary_sha256"] == summary["summary_sha256"]
    assert len(scan_events(reports)) == 4


def test_reliability_fails_closed_for_overdue_pending_and_stale_source(tmp_path):
    reports = tmp_path / "reports"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    summary = build_forward_summary(
        events,
        [],
        config=config,
        forward_config_sha=config_sha,
        refresh={
            "failed": [], "deferred_budget": [], "stale_symbols": 0,
            "request_budget": {"failed_calls": 0},
        },
        source_reports={
            "verified_total": 1,
            "matched_frozen_config": 1,
            "ignored_other_config": 0,
            "source_radar_config_sha256": config["source_radar_config_sha256"],
        },
        now=SIGNAL + timedelta(hours=80),
    )
    reliability = summary["reliability"]
    assert reliability["status"] == "failed"
    assert reliability["expected_outcomes"] == 8
    assert reliability["accounted_outcomes"] == 0
    assert reliability["overdue_pending"] == 8
    assert reliability["source_signal_age_hours"] == 80.0
    assert {alert["code"] for alert in reliability["alerts"]} == {
        "forward_outcomes_overdue",
        "source_radar_stale",
    }


def test_reliability_degrades_on_bounded_refresh_failure(tmp_path):
    reports = tmp_path / "reports"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    summary = build_forward_summary(
        events,
        [],
        config=config,
        forward_config_sha=config_sha,
        refresh={
            "failed": [{"symbol": "ETH/USDT", "error": "secret path omitted"}],
            "deferred_budget": ["BTC/USDT"],
            "stale_symbols": 2,
            "request_budget": {"failed_calls": 1},
        },
        source_reports={
            "verified_total": 1,
            "matched_frozen_config": 1,
            "ignored_other_config": 0,
            "source_radar_config_sha256": config["source_radar_config_sha256"],
        },
        now=SIGNAL + timedelta(hours=1),
    )
    reliability = summary["reliability"]
    assert reliability["status"] == "degraded"
    assert reliability["overdue_pending"] == 0
    assert reliability["refresh_failed_symbols"] == 1
    assert reliability["refresh_deferred_symbols"] == 1
    assert {alert["code"] for alert in reliability["alerts"]} == {
        "forward_refresh_failed",
        "forward_refresh_budget_deferred",
    }
    assert "secret path omitted" not in json.dumps(reliability)


def test_recent_events_keep_mature_examples_when_latest_cluster_is_pending(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    _write_report(reports, close=SIGNAL + timedelta(hours=1), universe_sha="v" * 64)
    _write_bars(data, "BTC/USDT", [101])
    _write_bars(data, "ETH/USDT", [110])
    summary = update_crypto_radar_forward(
        reports_root=reports,
        data_root=data,
        now=SIGNAL + timedelta(hours=1),
        refresh_caches=False,
    )
    assert any(
        event["horizons"]["1"]["status"] == "mature"
        for event in summary["recent_events"]
    )
    assert any(
        event["horizons"]["1"]["status"] == "pending"
        for event in summary["recent_events"]
    )


class _RefreshExchange:
    def __init__(self):
        self.calls = []

    def fetch_ohlcv(self, symbol, timeframe="1h", limit=200):
        self.calls.append(symbol)
        rows = []
        for i in range(4):
            dt = SIGNAL + timedelta(hours=i)
            rows.append([int(dt.timestamp() * 1000), 100, 102, 99, 101 + i, 1000])
        return rows


def test_pending_symbol_refresh_is_bounded_and_explicit(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha = load_forward_config()
    config["refresh"]["max_public_calls"] = 1
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    exchange = _RefreshExchange()
    result = refresh_pending_caches(
        events,
        data_root=data,
        config=config,
        now=SIGNAL + timedelta(hours=4),
        exchange=exchange,
    )
    assert result["request_budget"]["used"] == 1
    assert len(result["refreshed_symbols"]) == 1
    assert len(result["deferred_budget"]) == 1
    assert len(exchange.calls) == 1


def test_source_version_and_config_mismatch_fail_closed(tmp_path):
    reports = tmp_path / "reports"
    _write_report(reports, radar_version="crypto_radar_v2")
    config, config_sha = load_forward_config()
    with pytest.raises(CryptoRadarForwardError, match="source radar version mismatch"):
        ingest_radar_events(
            scan_radar_reports(reports), reports_root=reports, config=config,
            forward_config_sha=config_sha,
        )


def test_reports_from_non_frozen_trial_config_are_ignored(tmp_path):
    reports = tmp_path / "reports"
    source = _write_report(reports)
    source["config_sha256"] = "f" * 64
    source["report_sha256"] = report_sha256(source)
    path = next((reports / "automation" / "crypto_radar").rglob("report.json"))
    path.write_text(json.dumps(source), encoding="utf-8")
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    assert events == []
    with pytest.raises(CryptoRadarForwardError, match="latest radar close"):
        update_crypto_radar_forward(
            reports_root=reports,
            data_root=tmp_path / "data",
            now=SIGNAL,
            refresh_caches=False,
        )


def test_analysis_step_reuses_verified_population_without_rescanning(
    tmp_path, monkeypatch
):
    import quantbox.market.crypto_radar_forward_analysis as analysis_module
    from quantbox.market.crypto_radar_forward_analysis import update_forward_analysis

    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101])
    _write_bars(data, "ETH/USDT", [110])
    scans = {"events": 0, "outcomes": 0}
    real_scan_events = analysis_module.scan_events
    real_scan_outcomes = analysis_module.scan_outcomes

    def counting_events(root):
        scans["events"] += 1
        return real_scan_events(root)

    def counting_outcomes(root):
        scans["outcomes"] += 1
        return real_scan_outcomes(root)

    monkeypatch.setattr(analysis_module, "scan_events", counting_events)
    monkeypatch.setattr(analysis_module, "scan_outcomes", counting_outcomes)
    summary = update_crypto_radar_forward(
        reports_root=reports,
        data_root=data,
        now=SIGNAL + timedelta(hours=1),
        refresh_caches=False,
    )
    assert scans == {"events": 0, "outcomes": 0}
    assert summary["refresh"]["market_unavailable_symbols"] == []
    reused = read_forward_analysis(reports)
    assert reused is not None
    # 独立调用（无传入总体）仍走全量扫描，且两种路径产出同一份绑定校验过的分析。
    update_forward_analysis(reports_root=reports, now=SIGNAL + timedelta(hours=1))
    assert scans == {"events": 1, "outcomes": 1}
    assert read_forward_analysis(reports)["analysis_sha256"] == reused["analysis_sha256"]


class BadSymbol(Exception):
    """Mirrors ccxt.BadSymbol by name for the delisted-contract path."""


class _DelistingExchange:
    def __init__(self, failing=()):
        self.calls = []
        self.failing = set(failing)

    def fetch_ohlcv(self, symbol, timeframe="1h", limit=200):
        self.calls.append(symbol)
        if symbol in self.failing:
            raise BadSymbol(f"okx does not have market symbol {symbol}")
        rows = []
        for i in range(4):
            dt = SIGNAL + timedelta(hours=i)
            rows.append([int(dt.timestamp() * 1000), 100, 102, 99, 101 + i, 1000])
        return rows


def _state_path(reports: Path) -> Path:
    return reports / "automation" / "crypto_radar_forward" / "market_unavailable.json"


def test_bad_symbol_becomes_terminal_and_stops_hourly_retry(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    exchange = _DelistingExchange(failing={"ETH/USDT:USDT"})
    now = SIGNAL + timedelta(hours=4)
    for _ in range(3):
        result = refresh_pending_caches(
            events, data_root=data, reports_root=reports, config=config,
            now=now, exchange=exchange,
        )
    assert result["failed"] and result["failed"][0]["symbol"] == "ETH/USDT"
    state = json.loads(_state_path(reports).read_text(encoding="utf-8"))
    assert state["symbols"]["ETH/USDT"]["terminal"] is True
    assert state["symbols"]["ETH/USDT"]["consecutive_failures"] == 3
    calls_before = list(exchange.calls)
    result = refresh_pending_caches(
        events, data_root=data, reports_root=reports, config=config,
        now=now, exchange=exchange,
    )
    # ETH 已终态跳过；BTC 缓存已追平，本轮零请求、零失败。
    assert len(exchange.calls) == len(calls_before)
    assert result["failed"] == []
    assert result["market_unavailable_symbols"] == ["ETH/USDT"]
    assert result["stale_symbols"] == 0


def test_refresh_success_resets_bad_symbol_counter(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    exchange = _DelistingExchange(failing={"ETH/USDT:USDT"})
    now = SIGNAL + timedelta(hours=4)
    for _ in range(2):
        refresh_pending_caches(
            events, data_root=data, reports_root=reports, config=config,
            now=now, exchange=exchange,
        )
    exchange.failing.clear()
    refresh_pending_caches(
        events, data_root=data, reports_root=reports, config=config,
        now=now, exchange=exchange,
    )
    state = json.loads(_state_path(reports).read_text(encoding="utf-8"))
    assert state["symbols"] == {}
    exchange.failing.add("ETH/USDT:USDT")
    refresh_pending_caches(
        events, data_root=data, reports_root=reports, config=config,
        now=now + timedelta(hours=2), exchange=exchange,
    )
    state = json.loads(_state_path(reports).read_text(encoding="utf-8"))
    assert state["symbols"]["ETH/USDT"]["consecutive_failures"] == 1
    assert not state["symbols"]["ETH/USDT"].get("terminal")


def test_non_bad_symbol_failures_never_mark_terminal(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    exchange = _DelistingExchange()
    original = exchange.fetch_ohlcv

    def network_error(symbol, timeframe="1h", limit=200):
        original(symbol, timeframe=timeframe, limit=limit)
        raise RuntimeError("transient network failure")

    exchange.fetch_ohlcv = network_error
    now = SIGNAL + timedelta(hours=4)
    for _ in range(5):
        result = refresh_pending_caches(
            events, data_root=data, reports_root=reports, config=config,
            now=now, exchange=exchange,
        )
        assert len(result["failed"]) == 2
    assert not _state_path(reports).exists()


def test_corrupt_market_unavailable_state_resets(tmp_path):
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    _state_path(reports).parent.mkdir(parents=True, exist_ok=True)
    _state_path(reports).write_text("not json at all", encoding="utf-8")
    exchange = _DelistingExchange()
    refresh_pending_caches(
        events, data_root=data, reports_root=reports, config=config,
        now=SIGNAL + timedelta(hours=4), exchange=exchange,
    )
    state = json.loads(_state_path(reports).read_text(encoding="utf-8"))
    assert state["schema_version"] == 1
    assert state["symbols"] == {}


def test_permanent_missing_attribution_splits_ops_warning_from_disclosure(tmp_path):
    reports = tmp_path / "reports"
    _write_report(reports)
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    outcomes = [
        {
            "event_id": event["event_id"],
            "horizon_hours": 1,
            "status": "missing_data",
            "state": event["state"],
            "symbol": event["symbol"],
            "signal_close": event["signal_close"],
            "outcome_sha256": f"{index:064x}",
        }
        for index, event in enumerate(events)
    ]

    def build(market_unavailable):
        return build_forward_summary(
            events,
            outcomes,
            config=config,
            forward_config_sha=config_sha,
            refresh={
                "failed": [], "deferred_budget": [], "stale_symbols": 0,
                "market_unavailable_symbols": market_unavailable,
                "request_budget": {"failed_calls": 0},
            },
            source_reports={
                "verified_total": 1,
                "matched_frozen_config": 1,
                "ignored_other_config": 0,
                "source_radar_config_sha256": config["source_radar_config_sha256"],
            },
            now=SIGNAL + timedelta(hours=1),
        )

    partial = build(["ETH/USDT"])
    reliability = partial["reliability"]
    assert reliability["permanent_missing"] == 2
    assert reliability["permanent_missing_actionable"] == 1
    assert reliability["permanent_missing_market_unavailable"] == 1
    warning = next(
        alert for alert in reliability["alerts"]
        if alert["code"] == "forward_permanent_missing"
    )
    assert warning["count"] == 1
    assert reliability["status"] == "degraded"

    fully_unavailable = build(["ETH/USDT", "BTC/USDT"])
    reliability = fully_unavailable["reliability"]
    assert reliability["permanent_missing"] == 2
    assert reliability["permanent_missing_market_unavailable"] == 2
    assert reliability["permanent_missing_actionable"] == 0
    assert not any(
        alert["code"] == "forward_permanent_missing"
        for alert in reliability["alerts"]
    )
    # 披露仍在（总数照报），但不再构成运维降级。
    assert reliability["status"] == "healthy"

def _seed_terminal(reports: Path, symbols, *, last_failure_at: str = "2026-07-20T10:00:00Z") -> None:
    """直接落盘一份终态状态，用于检验信任闸与再探测周期。"""
    path = _state_path(reports)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema_version": 1,
        "symbols": {
            symbol: {
                "terminal": True,
                "consecutive_failures": 3,
                "first_failure_at": last_failure_at,
                "last_failure_at": last_failure_at,
            }
            for symbol in symbols
        },
    }), encoding="utf-8")


def _prepared_events(reports: Path):
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    return config, config_sha, events


def test_terminal_symbol_is_reprobed_once_per_period_and_can_recover(tmp_path):
    """终态不能是永久判决：跳过 -> 不请求 -> 永不成功 -> 永不清零 会让误判无法自愈。"""
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, _, events = _prepared_events(reports)
    _seed_terminal(reports, ["ETH/USDT"], last_failure_at="2026-07-20T10:00:00Z")
    exchange = _DelistingExchange(failing={"ETH/USDT:USDT"})

    # 周期内：仍然零请求（保住"不再逐小时空耗"这个收益）。
    early = refresh_pending_caches(
        events, data_root=data, reports_root=reports, config=config,
        now=SIGNAL + timedelta(hours=4), exchange=exchange,
    )
    assert "ETH/USDT:USDT" not in exchange.calls
    assert early["market_unavailable_skipped"] == ["ETH/USDT"]
    assert early["market_unavailable_reprobed"] == []

    # 到期后：放行一次单发再探测；仍失败则留在终态，并把周期时钟推后。
    due = SIGNAL + timedelta(hours=MARKET_UNAVAILABLE_REPROBE_HOURS + 1)
    failed_probe = refresh_pending_caches(
        events, data_root=data, reports_root=reports, config=config,
        now=due, exchange=exchange,
    )
    assert failed_probe["market_unavailable_reprobed"] == ["ETH/USDT"]
    assert "ETH/USDT:USDT" in exchange.calls
    # 再探测确认仍下架属预期结果：不进 failed，否则每个周期都会闪一次假黄。
    assert failed_probe["failed"] == []
    assert [item["symbol"] for item in failed_probe["market_unavailable_reprobe_failed"]] == ["ETH/USDT"]
    state = json.loads(_state_path(reports).read_text(encoding="utf-8"))
    assert state["symbols"]["ETH/USDT"]["terminal"] is True
    assert state["symbols"]["ETH/USDT"]["last_failure_at"] == "2026-07-27T11:00:00Z"

    # 交易所恢复（重新上市或 BadSymbol 误判解除）后，下一次再探测彻底清除终态。
    exchange.failing.clear()
    recovered = refresh_pending_caches(
        events, data_root=data, reports_root=reports, config=config,
        now=due + timedelta(hours=MARKET_UNAVAILABLE_REPROBE_HOURS + 1), exchange=exchange,
    )
    assert "ETH/USDT" in recovered["refreshed_symbols"]
    assert json.loads(_state_path(reports).read_text(encoding="utf-8"))["symbols"] == {}


def test_too_many_terminal_symbols_restores_retry_and_alerts(tmp_path):
    """整个宇宙都被判成 BadSymbol 时（如 ccxt 改符号命名），静默跳过的前提不成立。"""
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    config, config_sha, events = _prepared_events(reports)
    _seed_terminal(reports, [
        "ETH/USDT", "BTC/USDT", "SOL/USDT", "DOGE/USDT", "XRP/USDT", "ADA/USDT",
    ])
    exchange = _DelistingExchange(failing={"ETH/USDT:USDT", "BTC/USDT:USDT"})
    result = refresh_pending_caches(
        events, data_root=data, reports_root=reports, config=config,
        now=SIGNAL + timedelta(hours=4), exchange=exchange,
    )
    # 不信任终态：照常重试、照常记失败、不做任何归属。
    assert result["market_unavailable_trusted"] is False
    assert result["market_unavailable_distrust_reason"] == "too_many_terminal_symbols"
    assert result["market_unavailable_symbols"] == []
    assert result["market_unavailable_skipped"] == []
    assert {item["symbol"] for item in result["failed"]} == {"BTC/USDT", "ETH/USDT"}

    outcomes = [
        {
            "event_id": event["event_id"], "horizon_hours": 1, "status": "missing_data",
            "state": event["state"], "symbol": event["symbol"],
            "signal_close": event["signal_close"], "outcome_sha256": f"{index:064x}",
        }
        for index, event in enumerate(events)
    ]
    reliability = build_forward_summary(
        events, outcomes, config=config, forward_config_sha=config_sha, refresh=result,
        source_reports={
            "verified_total": 1, "matched_frozen_config": 1, "ignored_other_config": 0,
            "source_radar_config_sha256": config["source_radar_config_sha256"],
        },
        now=SIGNAL + timedelta(hours=1),
    )["reliability"]
    assert reliability["permanent_missing_actionable"] == reliability["permanent_missing"]
    assert reliability["market_unavailable_trusted"] is False
    codes = {alert["code"]: alert["severity"] for alert in reliability["alerts"]}
    assert codes["forward_market_unavailable_implausible"] == "warning"
    assert "forward_market_unavailable" not in codes
    assert reliability["status"] == "degraded"


def test_market_unavailable_disclosure_is_visible_without_degrading(tmp_path):
    """退市不降级，但必须留一条 info：否则"缺数据不告警"等于完全看不见。"""
    reports = tmp_path / "reports"
    _write_report(reports)
    config, config_sha, events = _prepared_events(reports)
    outcomes = [
        {
            "event_id": event["event_id"], "horizon_hours": 1, "status": "missing_data",
            "state": event["state"], "symbol": event["symbol"],
            "signal_close": event["signal_close"], "outcome_sha256": f"{index:064x}",
        }
        for index, event in enumerate(events)
    ]
    reliability = build_forward_summary(
        events, outcomes, config=config, forward_config_sha=config_sha,
        refresh={
            "failed": [], "deferred_budget": [], "stale_symbols": 0,
            "market_unavailable_symbols": ["BTC/USDT", "ETH/USDT"],
            "market_unavailable_trusted": True,
            "market_unavailable_terminal_count": 2,
            "request_budget": {"failed_calls": 0},
        },
        source_reports={
            "verified_total": 1, "matched_frozen_config": 1, "ignored_other_config": 0,
            "source_radar_config_sha256": config["source_radar_config_sha256"],
        },
        now=SIGNAL + timedelta(hours=1),
    )["reliability"]
    disclosure = next(
        alert for alert in reliability["alerts"]
        if alert["code"] == "forward_market_unavailable"
    )
    assert disclosure["severity"] == "info"
    assert disclosure["count"] == 2
    # info 不参与 status 判定，总数披露也一行不少。
    assert reliability["status"] == "healthy"
    assert reliability["permanent_missing"] == 2
    assert reliability["market_unavailable_symbols"] == ["BTC/USDT", "ETH/USDT"]


def test_attribution_does_not_depend_on_refresh_mode(tmp_path):
    """同一份终态状态，小时链与 --no-refresh 必须给出同一个归属读数。"""
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101])
    _write_bars(data, "ETH/USDT", [110])
    _seed_terminal(reports, ["ETH/USDT"])
    before = _state_path(reports).read_bytes()
    summary = update_crypto_radar_forward(
        reports_root=reports, data_root=data, now=SIGNAL + timedelta(hours=1),
        refresh_caches=False,
    )
    refresh = summary["refresh"]
    assert refresh["market_unavailable_symbols"] == ["ETH/USDT"]
    assert refresh["market_unavailable_trusted"] is True
    assert summary["reliability"]["market_unavailable_symbols"] == ["ETH/USDT"]
    # 只读诊断不得改运维状态，也不得触发任何公开请求。
    assert _state_path(reports).read_bytes() == before
    assert refresh["request_budget"]["used"] == 0


def test_analysis_is_insensitive_to_caller_population_order(tmp_path):
    """守卫而非修复：当前布局下两条路径顺序本就一致，这条钉的是"以后也必须一致"。

    改动前它也通过——刻意保留，因为等价性一旦只靠调用方顺序，任何顺序变更都会
    静默改掉 analysis_sha256，而这份制品是 strategy_retirement 的输入。
    """
    from quantbox.market.crypto_radar_forward_analysis import update_forward_analysis

    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101])
    _write_bars(data, "ETH/USDT", [110])
    now = SIGNAL + timedelta(hours=1)
    update_crypto_radar_forward(
        reports_root=reports, data_root=data, now=now, refresh_caches=False,
    )
    scanned = read_forward_analysis(reports)["analysis_sha256"]
    shuffled = update_forward_analysis(
        reports_root=reports, now=now,
        events=list(reversed(scan_events(reports))),
        outcomes=list(reversed(scan_outcomes(reports))),
    )
    assert shuffled["analysis_sha256"] == scanned


def _run_chain(tmp_root: Path, *, project: bool, monkeypatch) -> tuple[dict, dict]:
    """在独立目录里跑一次完整小时链，返回 (summary, analysis)。"""
    import quantbox.market.crypto_radar_forward as fwd

    reports = tmp_root / "reports"
    data = tmp_root / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101, 102, 103, 104])
    _write_bars(data, "ETH/USDT", [110, 112, 114, 120])
    if not project:
        # 关掉投影 = 回到"整份装载"的旧行为，用来证明投影不改变任何输出。
        monkeypatch.setattr(fwd, "_project_outcome", lambda outcome: outcome)
        monkeypatch.setattr(fwd, "_project_event", lambda event: event)
    summary = update_crypto_radar_forward(
        reports_root=reports, data_root=data,
        now=SIGNAL + timedelta(hours=4), refresh_caches=False,
    )
    return summary, read_forward_analysis(reports)


def test_projection_leaves_summary_and_analysis_bit_identical(tmp_path, monkeypatch):
    """承重断言：精简投影只改内存占用，不改任何一个输出字节。

    投影丢掉的是"链内没有读者"的字段。这条测试是那句话的判据：同一份输入，
    开/关投影两条路径产出的 summary 与 analysis 自哈希必须逐位相同。
    """
    with monkeypatch.context() as full_ctx:
        full_summary, full_analysis = _run_chain(
            tmp_path / "full", project=False, monkeypatch=full_ctx
        )
    slim_summary, slim_analysis = _run_chain(
        tmp_path / "slim", project=True, monkeypatch=monkeypatch
    )
    assert slim_summary["summary_sha256"] == full_summary["summary_sha256"]
    assert slim_analysis["analysis_sha256"] == full_analysis["analysis_sha256"]
    # 逐字典比对，免得两边同时缺同一块时自哈希也"一致"。
    assert slim_summary == full_summary
    assert slim_analysis == full_analysis
    assert slim_summary["outcomes"]["artifacts"] > 0


def test_projection_rejects_dropped_fields_instead_of_returning_none(tmp_path):
    """读被丢弃的字段必须硬失败：静默 None 会被下游读成"这条没有收益"。"""
    from quantbox.market.crypto_radar_forward import _project_event, _project_outcome

    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101, 102])
    _write_bars(data, "ETH/USDT", [110, 112])
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    outcomes = compute_outcomes(
        events, reports_root=reports, data_root=data, config=config,
        forward_config_sha=config_sha, now=SIGNAL + timedelta(hours=1),
    )
    outcome, event = outcomes[0], events[0]
    for dropped in ("coverage", "entry_time", "cost_model"):
        with pytest.raises(CryptoRadarForwardError, match="字段闭集"):
            outcome[dropped]
        with pytest.raises(CryptoRadarForwardError, match="字段闭集"):
            outcome.get(dropped)
    for dropped in ("signal_snapshot", "score_components", "entry_rule"):
        with pytest.raises(CryptoRadarForwardError, match="字段闭集"):
            event[dropped]
        with pytest.raises(CryptoRadarForwardError, match="字段闭集"):
            event.get(dropped)
    with pytest.raises(CryptoRadarForwardError, match="字段闭集"):
        outcome["metrics"].get("entry_price_raw")
    # 闭集内的字段照常：存在就给值，缺失就是普通 KeyError / 默认值。
    assert outcome["status"] in {"mature", "missing_data"}
    assert event.get("score") is not None
    bare = _project_outcome({"event_id": "x", "status": "mature"})
    assert bare.get("symbol") is None
    with pytest.raises(KeyError):
        bare["symbol"]
    assert _project_event({"event_id": "x"}).get("regime") is None


def test_projection_cuts_resident_memory_several_fold(tmp_path):
    """内存下限守卫：真实制品形状下，投影后常驻内存至少降到一半以下。

    这里钉的是"投影确实在省内存"这件事本身——若有人往闭集里加回大字段
    （signal_snapshot / coverage / cost_model 之类），这条会先红。
    实测口径见 CRYPTO_BRIEF_HANDOFF.md §9：生产上 68k 件 x 7.8KB = 508MiB。
    """
    import tracemalloc

    from quantbox.market.crypto_radar_forward import _project_outcome

    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101, 102])
    _write_bars(data, "ETH/USDT", [110, 112])
    config, config_sha = load_forward_config()
    events = ingest_radar_events(
        scan_radar_reports(reports), reports_root=reports, config=config,
        forward_config_sha=config_sha,
    )
    compute_outcomes(
        events, reports_root=reports, data_root=data, config=config,
        forward_config_sha=config_sha, now=SIGNAL + timedelta(hours=1),
    )
    template = _outcome_artifact(reports, events[0]["event_id"], 1)

    def clones(n: int) -> list[dict]:
        # 每份都换掉两个 64 位 sha，避免字符串共享把差异抹平。
        out = []
        for i in range(n):
            item = json.loads(json.dumps(template))
            item["event_id"] = f"{i:064x}"
            item["outcome_sha256"] = f"{i + 1:064x}"
            out.append(item)
        return out

    def resident(build) -> int:
        source = clones(300)
        tracemalloc.start()
        kept = build(source)
        current, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert len(kept) == 300
        return current

    full = resident(lambda source: [json.loads(json.dumps(item)) for item in source])
    slim = resident(lambda source: [_project_outcome(item) for item in source])
    assert slim < full / 2, f"投影没有省下内存：full={full} slim={slim}"


def _run_index_chain(root: Path, *, use_artifact_index: bool = True) -> tuple[dict, dict]:
    reports = root / "reports"
    data = root / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101, 102, 103, 104])
    _write_bars(data, "ETH/USDT", [110, 112, 114, 120])
    summary = update_crypto_radar_forward(
        reports_root=reports,
        data_root=data,
        now=SIGNAL + timedelta(hours=4),
        refresh_caches=False,
        use_artifact_index=use_artifact_index,
    )
    return summary, read_forward_analysis(reports)


def test_artifact_index_leaves_summary_and_analysis_bit_identical(tmp_path):
    """索引是可重建缓存，不能进入或改变任何证据/分析语义。"""
    indexed_summary, indexed_analysis = _run_index_chain(tmp_path / "indexed")
    scanned_summary, scanned_analysis = _run_index_chain(
        tmp_path / "scanned", use_artifact_index=False
    )
    assert indexed_summary == scanned_summary
    assert indexed_analysis == scanned_analysis


def test_artifact_index_reuses_unchanged_sources_without_json_reads(tmp_path, monkeypatch):
    """第二轮只核元数据并读连续索引，不再打开每件旧 event/outcome JSON。"""
    import quantbox.market.crypto_radar_forward as fwd

    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101, 102, 103, 104])
    _write_bars(data, "ETH/USDT", [110, 112, 114, 120])
    kwargs = {
        "reports_root": reports,
        "data_root": data,
        "now": SIGNAL + timedelta(hours=4),
        "refresh_caches": False,
    }
    first = update_crypto_radar_forward(**kwargs)
    reads: list[Path] = []
    original = fwd._read_immutable

    def counting_read(path, validator):
        reads.append(path)
        return original(path, validator)

    monkeypatch.setattr(fwd, "_read_immutable", counting_read)
    second = update_crypto_radar_forward(**kwargs)
    assert reads == []
    assert second == first


def test_artifact_index_rereads_changed_source_and_fails_closed(tmp_path):
    """源制品一旦变化，索引不能遮住自哈希损坏。"""
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101, 102])
    _write_bars(data, "ETH/USDT", [110, 112])
    update_crypto_radar_forward(
        reports_root=reports, data_root=data,
        now=SIGNAL + timedelta(hours=1), refresh_caches=False,
    )
    path = next((_forward_dir(reports) / "outcomes").rglob("1h.json"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["metrics"]["net_return"] += 0.123
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with pytest.raises(CryptoRadarForwardError, match="outcome hash mismatch"):
        update_crypto_radar_forward(
            reports_root=reports, data_root=data,
            now=SIGNAL + timedelta(hours=1), refresh_caches=False,
        )


def test_artifact_index_fails_closed_when_immutable_source_disappears(tmp_path):
    """索引见过的源文件被删除时不得把该样本静默从总体里移除。"""
    reports = tmp_path / "reports"
    data = tmp_path / "data"
    _write_report(reports)
    _write_bars(data, "BTC/USDT", [101, 102])
    _write_bars(data, "ETH/USDT", [110, 112])
    update_crypto_radar_forward(
        reports_root=reports, data_root=data,
        now=SIGNAL + timedelta(hours=1), refresh_caches=False,
    )
    next((_forward_dir(reports) / "outcomes").rglob("1h.json")).unlink()
    with pytest.raises(CryptoRadarForwardError, match="source disappeared"):
        update_crypto_radar_forward(
            reports_root=reports, data_root=data,
            now=SIGNAL + timedelta(hours=1), refresh_caches=False,
        )
