"""5-20x 波段回测的 fail-closed 与反虚高回归测试。"""

from __future__ import annotations

import pandas as pd
import pytest

from quantbox.research.swing_backtest import (
    LeverageModel,
    SwingConfig,
    UnsafeStopError,
    backtest_signals,
    closed_trade_equity_curve,
    stop_safety_report,
    summarize_trades,
    verdict_leverage_gate,
)


def _ohlcv(index: pd.DatetimeIndex, opens: list[float], closes: list[float] | None = None) -> pd.DataFrame:
    closes = closes or opens
    return pd.DataFrame(
        {
            "open": opens,
            "high": [max(o, c) * 1.01 for o, c in zip(opens, closes)],
            "low": [min(o, c) * 0.99 for o, c in zip(opens, closes)],
            "close": closes,
            "volume": [100.0] * len(opens),
        },
        index=index,
    )


def test_stop_and_target_anchor_to_next_open_not_signal_close():
    idx = pd.date_range("2024-01-01", periods=4, freq="1h")
    bars = _ohlcv(idx, [100.0, 80.0, 80.0, 80.0], [100.0, 80.0, 80.0, 80.0])
    signals = pd.DataFrame({"entry_bar": [0], "side": [1]})
    lev = LeverageModel(leverage=5.0, liq_distance=0.20)
    trades = backtest_signals(
        bars,
        signals,
        lev=lev,
        cfg=SwingConfig(max_hold_bars=2, stop_distance=0.10, take_profit_distance=0.10),
    )
    assert trades.iloc[0]["entry_price"] == pytest.approx(80.0)
    assert trades.iloc[0]["price_pnl"] <= 0.01


def test_gap_through_stop_fills_at_open_instead_of_optimistic_stop_price():
    idx = pd.date_range("2024-01-01", periods=4, freq="1h")
    bars = _ohlcv(idx, [100.0, 100.0, 80.0, 80.0])
    trades = backtest_signals(
        bars,
        pd.DataFrame({"entry_bar": [0], "side": [1]}),
        lev=LeverageModel(leverage=5.0, liq_distance=0.20),
        cfg=SwingConfig(max_hold_bars=3, stop_distance=0.05, take_profit_distance=0.20),
    )
    assert trades.iloc[0]["exit_reason"] == "stop_gap"
    assert trades.iloc[0]["exit_price"] == pytest.approx(80.0)


def test_no_funding_is_charged_without_real_settlement_crossing():
    idx = pd.date_range("2024-01-01 01:00", periods=3, freq="1h")
    bars = _ohlcv(idx, [100.0, 100.0, 100.0])
    funding = pd.DataFrame(
        {"rate": [0.001]},
        index=pd.to_datetime(["2024-01-01 00:00"]),
    )
    trades = backtest_signals(
        bars,
        pd.DataFrame({"entry_bar": [0], "side": [1]}),
        lev=LeverageModel(leverage=5.0, liq_distance=0.20),
        cfg=SwingConfig(max_hold_bars=1, stop_distance=0.05, take_profit_distance=0.10),
        funding=funding,
    )
    assert trades.iloc[0]["funding_periods"] == 0
    assert trades.iloc[0]["funding_pnl"] == 0.0


def test_trade_touching_known_funding_gap_is_skipped_but_prices_remain_continuous():
    idx = pd.date_range("2025-09-08", periods=4, freq="1h")
    bars = _ohlcv(idx, [100.0, 101.0, 102.0, 103.0])
    gaps = [{"after": "2025-09-07 16:00:00", "before": "2026-04-07 08:00:00"}]
    trades = backtest_signals(
        bars,
        pd.DataFrame({"entry_bar": [0], "side": [1]}),
        lev=LeverageModel(leverage=5.0, liq_distance=0.20),
        cfg=SwingConfig(max_hold_bars=2, stop_distance=0.05, take_profit_distance=0.10),
        known_funding_gaps=gaps,
    )
    assert trades.empty
    assert trades.attrs["skipped_funding_gap_signals"] == 1


def test_unsafe_dynamic_stop_fails_closed_at_20x():
    idx = pd.date_range("2024-01-01", periods=3, freq="1h")
    bars = _ohlcv(idx, [100.0, 100.0, 100.0])
    signals = pd.DataFrame(
        {"entry_bar": [0], "side": [1], "stop_distance": [0.02], "take_profit_distance": [0.04]}
    )
    lev = LeverageModel(leverage=20.0, liq_distance=0.03)
    safety = stop_safety_report(signals, SwingConfig(), lev)
    assert safety["passed"] is False
    with pytest.raises(UnsafeStopError):
        backtest_signals(bars, signals, lev=lev, cfg=SwingConfig())


def test_overlapping_btc_signals_do_not_double_use_equity():
    idx = pd.date_range("2024-01-01", periods=8, freq="1h")
    bars = _ohlcv(idx, [100.0] * 8)
    signals = pd.DataFrame({"entry_bar": [0, 1], "side": [1, -1]})
    trades = backtest_signals(
        bars,
        signals,
        lev=LeverageModel(leverage=5.0, liq_distance=0.20),
        cfg=SwingConfig(max_hold_bars=4, stop_distance=0.05, take_profit_distance=0.10),
    )
    assert len(trades) == 1
    assert trades.attrs["skipped_overlapping_signals"] == 1


def test_compounded_equity_and_minimum_sample_gate():
    trades = pd.DataFrame(
        {
            "net_pnl": [0.10, -0.10],
            "scaled_net_pnl": [0.10, -0.10],
            "exit_bar": [1, 2],
            "hold_bars": [1, 1],
            "exit_reason": ["max_hold", "max_hold"],
            "funding_pnl": [0.0, 0.0],
            "cost": [0.0, 0.0],
            "price_pnl": [0.10, -0.10],
        }
    )
    curve = closed_trade_equity_curve(trades)
    metrics = summarize_trades(trades)
    assert curve[-1]["equity"] == pytest.approx(0.99)
    assert metrics["scaled_total_return_compounded"] == pytest.approx(-0.01)
    assert metrics["scaled_max_drawdown"] == pytest.approx(-0.10)
    verdict, reason = verdict_leverage_gate(
        {"n_trades": 6, "scaled_total_return_compounded": 0.20, "scaled_sharpe": 1.0},
        min_trades=30,
    )
    assert verdict == "reject"
    assert "样本不足" in reason
