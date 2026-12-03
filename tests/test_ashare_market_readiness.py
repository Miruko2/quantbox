"""A-share session identity and close-data readiness must be separate."""
from __future__ import annotations

import pandas as pd

from quantbox.data import ashare

TARGET = pd.Timestamp("2026-07-14")


def _frame(day: str) -> pd.DataFrame:
    idx = pd.DatetimeIndex([pd.Timestamp(day)])
    return pd.DataFrame({
        "open": [100.0], "high": [102.0], "low": [99.0],
        "close": [101.0], "volume": [1000.0],
    }, index=idx)


def _calendar(*days: str) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(list(days)))


def test_sina_stale_eastmoney_current_is_ready(monkeypatch):
    monkeypatch.setattr(
        ashare, "fetch_ashare_trade_dates",
        lambda: _calendar("2026-07-13", "2026-07-14", "2026-07-15"),
    )
    monkeypatch.setattr(ashare, "fetch_index_daily", lambda *a, **k: _frame("2026-07-13"))
    monkeypatch.setattr(ashare, "_fetch_index_daily_em", lambda *a, **k: _frame("2026-07-14"))

    result = ashare.ashare_market_readiness(TARGET)
    assert result["status"] == "ready"
    assert result["source"] == "eastmoney"
    assert result["market_date"] == "2026-07-14"
    assert result["providers"][0]["latest_date"] == "2026-07-13"
    assert result["providers"][1]["ready"] is True


def test_all_index_sources_stale_on_trading_day_fails(monkeypatch):
    monkeypatch.setattr(
        ashare, "fetch_ashare_trade_dates",
        lambda: _calendar("2026-07-14", "2026-07-15"),
    )
    monkeypatch.setattr(ashare, "fetch_index_daily", lambda *a, **k: _frame("2026-07-13"))
    monkeypatch.setattr(ashare, "_fetch_index_daily_em", lambda *a, **k: _frame("2026-07-13"))

    result = ashare.ashare_market_readiness(TARGET)
    assert result["status"] == "market_data_stale"
    assert result["is_trading_day"] is True
    assert "latest_market_date=2026-07-13" in result["reason"]


def test_calendar_confirmed_holiday_skips_without_index_calls(monkeypatch):
    monkeypatch.setattr(
        ashare, "fetch_ashare_trade_dates",
        lambda: _calendar("2026-07-13", "2026-07-15"),
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("index source must not be called on calendar holiday")

    monkeypatch.setattr(ashare, "fetch_index_daily", forbidden)
    monkeypatch.setattr(ashare, "_fetch_index_daily_em", forbidden)
    result = ashare.ashare_market_readiness(TARGET)
    assert result["status"] == "non_trading_day"
    assert result["reason"] == "calendar_confirmed_non_trading_day"


def test_stale_calendar_fails_closed(monkeypatch):
    monkeypatch.setattr(
        ashare, "fetch_ashare_trade_dates",
        lambda: _calendar("2026-07-13"),
    )
    result = ashare.ashare_market_readiness(TARGET)
    assert result["status"] == "calendar_unavailable"
    assert result["is_trading_day"] is None


def test_future_index_bar_does_not_unlock_target(monkeypatch):
    monkeypatch.setattr(
        ashare, "fetch_ashare_trade_dates",
        lambda: _calendar("2026-07-14", "2026-07-15"),
    )
    monkeypatch.setattr(ashare, "fetch_index_daily", lambda *a, **k: _frame("2026-07-15"))
    monkeypatch.setattr(ashare, "_fetch_index_daily_em", lambda *a, **k: _frame("2026-07-15"))
    result = ashare.ashare_market_readiness(TARGET)
    assert result["status"] == "market_data_stale"
    assert all(p["error"] == "future_bar" for p in result["providers"])


def test_normalise_index_rejects_duplicate_dates():
    raw = pd.DataFrame({
        "date": ["2026-07-14", "2026-07-14"],
        "open": [1, 1], "high": [2, 2], "low": [0.5, 0.5],
        "close": [1.5, 1.5], "volume": [10, 10],
    })
    assert ashare._normalise_index_daily(raw, 5).empty
