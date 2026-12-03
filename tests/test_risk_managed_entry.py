"""Backtest/live shared natural-stop entry sizing contract."""

from __future__ import annotations

import pandas as pd
import pytest

from quantbox.core.models import Market, OrderSide
from quantbox.core.strategy import Strategy
from quantbox.engine.backtest import BacktestEngine
from quantbox.risk.risk_budget import RiskBudgetConfig, UnsafeLeverageError


class _Noop(Strategy):
    def on_bar(self, ctx, bars):
        pass


def _engine() -> BacktestEngine:
    index = pd.date_range("2026-01-01", periods=3, freq="h")
    data = {
        "BTC/USDT": pd.DataFrame(
            {
                "open": [100.0] * 3,
                "high": [101.0] * 3,
                "low": [99.0] * 3,
                "close": [100.0] * 3,
                "volume": [1.0] * 3,
            },
            index=index,
        )
    }
    engine = BacktestEngine(
        data,
        _Noop(),
        Market.CRYPTO,
        initial_cash=100_000.0,
        leverage=10,
        use_real_funding=False,
    )
    engine._cursor = 1
    return engine


def test_backtest_natural_stop_entry_uses_frozen_leg_risk_budget():
    engine = _engine()

    order = engine.open_with_natural_stop(
        "BTC/USDT",
        1,
        97.0,
        "donchian_atr:14x3",
        note="risk-entry",
    )

    assert order is not None
    assert order.side == OrderSide.BUY
    assert engine._stops["BTC/USDT"] == pytest.approx(97.0)
    stressed_distance = 0.03 + 0.001 + 0.001
    planned_loss = order.qty * 100.0 * stressed_distance
    assert planned_loss == pytest.approx(
        100_000.0 * RiskBudgetConfig().risk_per_leg_pct,
        abs=0.01,
    )


def test_backtest_natural_stop_entry_rejects_unsafe_leverage():
    engine = _engine()

    with pytest.raises(UnsafeLeverageError):
        engine.open_with_natural_stop(
            "BTC/USDT",
            1,
            95.0,
            "too-wide-for-10x",
        )

