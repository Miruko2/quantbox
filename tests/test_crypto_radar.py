from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from quantbox.market.crypto_radar import (
    CryptoRadarError,
    PublicRequestBudget,
    _quote_volume,
    _metric_from_frame,
    build_universe_snapshot,
    load_radar_config,
    read_latest_report,
    report_sha256,
    run_crypto_radar,
    score_radar_rows,
    signal_bar_close,
)


NOW = datetime(2026, 7, 16, 12, 34, tzinfo=timezone.utc)
CLOSE = signal_bar_close(NOW)


def _market(base: str, *, age_days: int = 365, active: bool = True) -> dict:
    symbol = f"{base}/USDT:USDT"
    listed = NOW - timedelta(days=age_days)
    return {
        "symbol": symbol,
        "base": base,
        "quote": "USDT",
        "swap": True,
        "linear": True,
        "active": active,
        "info": {"listTime": str(int(listed.timestamp() * 1000))},
    }


def _spot_market(base: str) -> dict:
    return {
        "symbol": f"{base}/USDT",
        "base": base,
        "quote": "USDT",
        "spot": True,
        "active": True,
    }


def _bars(*, future_spike: bool = True, stale_hours: int = 0) -> list[list[float]]:
    last_closed_open = CLOSE - timedelta(hours=1 + stale_hours)
    start = last_closed_open - timedelta(hours=119)
    rows: list[list[float]] = []
    for i in range(120):
        dt = start + timedelta(hours=i)
        close = 100 + i * 0.08
        volume = 1000.0
        if i == 119:
            close += 2.0
            volume = 3000.0
        rows.append([
            int(dt.timestamp() * 1000), close - 0.2, close + 0.3,
            close - 0.4, close, volume,
        ])
    if future_spike and stale_hours == 0:
        rows.append([
            int(CLOSE.timestamp() * 1000), 9999.0, 10000.0, 9998.0, 9999.0, 999999.0,
        ])
    return rows


class FakeExchange:
    has = {"fetchFundingRates": True, "fetchOpenInterests": True}

    def __init__(self, *, fail_symbol: str | None = None) -> None:
        self.fail_symbol = fail_symbol
        self.calls: list[str] = []
        self.markets = {
            "BTC/USDT:USDT": _market("BTC"),
            "BTC/USDT": _spot_market("BTC"),
            "ETH/USDT:USDT": _market("ETH"),
            "ETH/USDT": _spot_market("ETH"),
            "SOL/USDT:USDT": _market("SOL"),
            "SOL/USDT": _spot_market("SOL"),
            "USDC/USDT:USDT": _market("USDC"),
            "USDC/USDT": _spot_market("USDC"),
            "XAU/USDT:USDT": _market("XAU"),
            "MU/USDT:USDT": _market("MU"),
            "INTC/USDT:USDT": _market("INTC"),
            "NEW/USDT:USDT": _market("NEW", age_days=2),
            "NEW/USDT": _spot_market("NEW"),
            "XRP/USDT:USDT": _market("XRP"),
            "XRP/USDT": _spot_market("XRP"),
            "ETH/USDC": {
                "symbol": "ETH/USDC", "base": "ETH", "quote": "USDC",
                "spot": True, "active": True,
            },
        }

    def load_markets(self):
        self.calls.append("load_markets")
        return self.markets

    def fetch_tickers(self, symbols):
        self.calls.append("fetch_tickers")
        volumes = {
            "BTC/USDT:USDT": 100_000_000,
            "ETH/USDT:USDT": 80_000_000,
            "SOL/USDT:USDT": 60_000_000,
            "USDC/USDT:USDT": 90_000_000,
            "XAU/USDT:USDT": 90_000_000,
            "MU/USDT:USDT": 90_000_000,
            "INTC/USDT:USDT": 90_000_000,
            "NEW/USDT:USDT": 50_000_000,
            "XRP/USDT:USDT": 1_000_000,
        }
        return {
            symbol: {
                "quoteVolume": volumes[symbol],
                "last": 100.0,
                "bid": 99.95,
                "ask": 100.05,
            }
            for symbol in symbols
        }

    def fetch_funding_rates(self, symbols):
        self.calls.append("fetch_funding_rates")
        # ETH intentionally absent: optional dimension must degrade honestly.
        return {
            symbol: {"fundingRate": 0.0001}
            for symbol in symbols
            if not symbol.startswith("ETH/")
        }

    def fetch_open_interests(self, symbols):
        self.calls.append("fetch_open_interests")
        return {symbol: {"openInterestValue": 10_000_000.0} for symbol in symbols}

    def fetch_ohlcv(self, symbol, timeframe="1h", limit=200):
        self.calls.append(f"fetch_ohlcv:{symbol}")
        assert timeframe == "1h"
        assert limit == 200
        if symbol == self.fail_symbol:
            raise RuntimeError("synthetic OHLCV failure")
        return _bars()


def _config_copy(tmp_path: Path, mutate=None) -> Path:
    config, _ = load_radar_config()
    if mutate:
        mutate(config)
    path = tmp_path / "radar.json"
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    return path


def test_config_is_frozen_hashed_and_fail_closed(tmp_path):
    config, digest = load_radar_config()
    assert config["radar_version"] == "crypto_radar_v1"
    assert len(digest) == 64
    broken = dict(config)
    broken.pop("signal")
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(CryptoRadarError, match="missing fields"):
        load_radar_config(path)


def test_signal_bar_close_uses_utc_and_never_current_partial_hour():
    local_offset = datetime(2026, 7, 16, 20, 34, tzinfo=timezone(timedelta(hours=8)))
    assert signal_bar_close(local_offset) == CLOSE


def test_universe_snapshot_excludes_stable_new_and_low_liquidity():
    exchange = FakeExchange()
    config, _ = load_radar_config()
    budget = PublicRequestBudget(limit=10)
    snapshot = build_universe_snapshot(exchange, budget, config, now=NOW)
    assert [row["symbol"] for row in snapshot["selected"]] == [
        "BTC/USDT", "ETH/USDT", "SOL/USDT",
    ]
    reasons = {row["symbol"]: row["reasons"] for row in snapshot["excluded"]}
    assert "stable_or_excluded_base" in reasons["USDC/USDT"]
    assert "stable_or_excluded_base" in reasons["XAU/USDT"]
    assert "stable_or_excluded_base" in reasons["MU/USDT"]
    assert "no_active_spot_pair" in reasons["INTC/USDT"]
    assert "new_listing" in reasons["NEW/USDT"]
    assert reasons["XRP/USDT"] == ["low_liquidity"]
    assert snapshot["universe_sha256"]
    assert budget.used == 2


def test_okx_linear_swap_volume_is_normalized_to_usdt_not_token_units():
    ticker = {
        "last": 0.005,
        "baseVolume": 20_000_000,
        "quoteVolume": None,
        "info": {"vol24h": "20000000", "volCcy24h": "2000000000"},
    }
    market = {"swap": True, "linear": True, "contractSize": 100.0}
    assert _quote_volume(ticker, market) == pytest.approx(10_000_000.0)


def test_run_uses_closed_bars_publishes_immutable_report_and_is_idempotent(tmp_path):
    exchange = FakeExchange(fail_symbol="SOL/USDT:USDT")
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    report = run_crypto_radar(
        exchange=exchange, now=NOW, data_root=data_root, reports_root=reports_root,
    )
    assert report["status"] == "degraded"
    assert report["signal_bar_close"] == "2026-07-16T12:00:00Z"
    assert report["public_market_data_only"] is True
    assert report["account_access"] is False
    assert report["order_entry"] is False
    assert report["coverage"] == {
        "selected_symbols": 3,
        "ohlcv_usable": 2,
        "ohlcv_failed_or_insufficient": 1,
        "funding_available": 2,
        "open_interest_available": 3,
        "complete_ratio": 0.6667,
    }
    by_symbol = {row["symbol"]: row for row in report["rows"]}
    assert by_symbol["BTC/USDT"]["close"] < 1000  # current partial bar had close=9999
    assert by_symbol["BTC/USDT"]["latest_bar_close"] == "2026-07-16T12:00:00Z"
    assert by_symbol["SOL/USDT"]["state"] == "insufficient_data"
    assert by_symbol["ETH/USDT"]["funding_rate"] is None
    assert report["request_budget"]["used"] <= report["request_budget"]["limit"]
    assert report["report_sha256"] == report_sha256(report)
    latest = read_latest_report(reports_root=reports_root)
    assert latest is not None and latest["report_sha256"] == report["report_sha256"]
    assert list((data_root / "crypto_radar" / "okx").rglob("ohlcv_1h.parquet"))

    calls_before = list(exchange.calls)
    reused = run_crypto_radar(
        exchange=exchange, now=NOW, data_root=data_root, reports_root=reports_root,
    )
    assert reused["idempotent_reuse"] is True
    assert exchange.calls == calls_before


def test_partial_failure_is_kept_as_coverage_row_not_silently_dropped(tmp_path):
    exchange = FakeExchange(fail_symbol="ETH/USDT:USDT")
    report = run_crypto_radar(
        exchange=exchange,
        now=NOW,
        data_root=tmp_path / "data",
        reports_root=tmp_path / "reports",
    )
    assert len(report["rows"]) == report["coverage"]["selected_symbols"] == 3
    failed = next(row for row in report["rows"] if row["symbol"] == "ETH/USDT")
    assert failed["state"] == "insufficient_data"
    assert failed["reasons"][0].startswith("ohlcv_fetch_failed")


def test_stale_data_becomes_insufficient_instead_of_a_signal():
    config, _ = load_radar_config()
    frame = pd.DataFrame(
        [row[1:] for row in _bars(future_spike=False, stale_hours=6)],
        columns=["open", "high", "low", "close", "volume"],
        index=pd.to_datetime([row[0] for row in _bars(future_spike=False, stale_hours=6)], unit="ms"),
    )
    metric, reasons = _metric_from_frame(frame, signal_close=CLOSE, config=config)
    assert metric is not None
    assert any(reason.startswith("stale_bars") for reason in reasons)
    rows = score_radar_rows([{
        "symbol": "BTC/USDT",
        "spread_bps": 2.0,
        "funding_rate": 0.0,
        "open_interest_value": None,
        "open_interest_change": None,
        "metrics": metric,
        "critical_reasons": reasons,
        "warnings": [],
    }], config)
    assert rows[0]["state"] == "insufficient_data"


def test_score_sort_is_deterministic_for_ties():
    config, _ = load_radar_config()
    metric = {
        "latest_bar_open": "2026-07-16T11:00:00Z",
        "latest_bar_close": "2026-07-16T12:00:00Z",
        "bar_age_hours": 0.0,
        "n_bars": 120,
        "gap_count_72h": 0,
        "close": 110.0,
        "return_1h": 0.01,
        "return_4h": 0.03,
        "return_24h": 0.08,
        "breakout_pct": 0.01,
        "ma_fast": 105.0,
        "ma_slow": 100.0,
        "volume_ratio": 2.0,
        "volatility_release": 1.5,
        "realized_range_24h": 0.1,
        "data_sha256": "a" * 64,
    }
    sources = [{
        "symbol": symbol,
        "spread_bps": 2.0,
        "funding_rate": 0.0,
        "open_interest_value": 1.0,
        "open_interest_change": 0.0,
        "metrics": dict(metric),
        "critical_reasons": [],
        "warnings": [],
    } for symbol in ("ETH/USDT", "BTC/USDT")]
    first = score_radar_rows(sources, config)
    second = score_radar_rows(list(reversed(sources)), config)
    assert [row["symbol"] for row in first] == [row["symbol"] for row in second]
    assert all(row["state"] == "starting" for row in first)


def test_public_request_budget_is_a_hard_ceiling():
    budget = PublicRequestBudget(limit=1, retries=3)

    def fail():
        raise RuntimeError("down")

    with pytest.raises(CryptoRadarError, match="budget exhausted"):
        budget.call("test", fail)
    assert budget.used == 1


def test_latest_pointer_rejects_escape_and_tampering(tmp_path):
    reports = tmp_path / "reports"
    radar = reports / "automation" / "crypto_radar"
    radar.mkdir(parents=True)
    (radar / "latest.json").write_text(
        json.dumps({"report_path": "../outside.json"}), encoding="utf-8"
    )
    with pytest.raises(CryptoRadarError, match="escapes"):
        read_latest_report(reports_root=reports)

    exchange = FakeExchange()
    report = run_crypto_radar(
        exchange=exchange,
        now=NOW,
        data_root=tmp_path / "data",
        reports_root=reports,
    )
    latest_pointer = json.loads((radar / "latest.json").read_text(encoding="utf-8"))
    report_path = reports / latest_pointer["report_path"]
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["status"] = "ok" if report["status"] != "ok" else "failed"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(CryptoRadarError, match="hash mismatch"):
        read_latest_report(reports_root=reports)
