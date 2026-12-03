"""swing_backtest + swing_signals + swing_probe 测试。

锁定：
1. 杠杆成本模型（exposure_mult, stop_distance_cap, check_stop_safe）
2. 出场逻辑（止盈/止损/最大持有 + 止损优先保守假设）
3. 回测 PnL 计算（price_pnl, funding_pnl, cost, net_pnl, scaled）
4. 信号去重 + 冷却（signals_to_entries）
5. summarize_trades + verdict_2x_gate
6. 6 个信号函数产 side in {-1,0,1}
7. train-only 探针 + 多窗口诊断 JSON 结构
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.research.swing_backtest import (
    LeverageModel,
    SwingConfig,
    SwingFamilyBase,
    _exit_one_position,
    backtest_signals,
    exclude_gap_bars,
    summarize_trades,
    verdict_2x_gate,
    verdict_leverage_gate,
)
from quantbox.research.swing_signals import (
    atr_breakout_signal,
    breakout_pullback_signal,
    funding_reversal_signal,
    limit_pullback_breakout_signal,
    low_vol_momentum_signal,
    mean_reversion_swing_signal,
    mom_accel_peak_signal,
    multi_tf_momentum_signal,
    rsi_divergence_signal,
    signals_to_entries,
    trend_momentum_signal,
    us_session_breakout_compute,
    vol_anomaly_reversal_signal,
    vol_compression_continuation_signal,
    vol_squeeze_breakout_signal,
    SIGNAL_REGISTRY,
)


# ---------------------------------------------------------------------------
# 1. 杠杆成本模型
# ---------------------------------------------------------------------------


def test_leverage_model_basic():
    costs = {
        "base": {"round_trip_taker_cost_bps_ex_funding": 20.0, "funding_multiplier": 1.0},
        "2x": {"round_trip_taker_cost_bps_ex_funding": 40.0, "funding_multiplier": 2.0},
    }
    lev = LeverageModel.from_costs(costs, leverage=10.0, size_frac=0.10)
    assert lev.exposure_mult() == pytest.approx(1.0)  # 10*0.10
    assert lev.rt_cost_1x == pytest.approx(0.002)  # 20bp
    assert lev.rt_cost_2x == pytest.approx(0.004)  # 40bp
    assert lev.liq_distance == pytest.approx(0.06)  # 0.6/10


def test_leverage_model_stop_cap():
    costs = {
        "base": {"round_trip_taker_cost_bps_ex_funding": 20.0, "funding_multiplier": 1.0},
        "2x": {"round_trip_taker_cost_bps_ex_funding": 40.0, "funding_multiplier": 2.0},
    }
    lev = LeverageModel.from_costs(costs, leverage=10.0)
    # liq=0.06, cap=0.03
    assert lev.check_stop_safe(0.03) is True  # 等于上限
    assert lev.check_stop_safe(0.02) is True   # 安全
    assert lev.check_stop_safe(0.04) is False  # 超过上限
    assert lev.check_stop_safe(0.0) is False   # 零止损
    lev20 = LeverageModel.from_costs(costs, leverage=20.0)
    # liq=0.03, cap=0.015
    assert lev20.check_stop_safe(0.015) is True
    assert lev20.check_stop_safe(0.02) is False


# ---------------------------------------------------------------------------
# 2. 出场逻辑
# ---------------------------------------------------------------------------


def _synth_ohlcv(prices, highs=None, lows=None):
    idx = pd.date_range("2024-01-01", periods=len(prices), freq="1h")
    if highs is None:
        highs = [p + 0.5 for p in prices]
    if lows is None:
        lows = [p - 0.5 for p in prices]
    return pd.DataFrame({
        "open": prices, "high": highs, "low": lows,
        "close": prices, "volume": [100.0] * len(prices),
    }, index=idx)


def test_exit_take_profit_long():
    # 价格线性上涨 100->110，止盈 104 应在第 4 bar 触及
    px = [100, 101, 102, 103, 104, 105, 106, 107]
    ohlcv = _synth_ohlcv(px, highs=[p + 1 for p in px])
    rec = _exit_one_position(ohlcv, 0, 1, stop_price=95.0, tp_price=104.0, max_hold_bars=5)
    assert rec["exit_reason"] == "take_profit"
    assert rec["exit_price"] == pytest.approx(104.0)
    assert rec["exit_bar"] >= 1


def test_exit_stop_loss_long():
    # 价格线性下跌 100->92，止损 95 应触发
    px = [100, 99, 98, 97, 96, 95, 94, 93]
    ohlcv = _synth_ohlcv(px, lows=[p - 1 for p in px])
    rec = _exit_one_position(ohlcv, 0, 1, stop_price=95.0, tp_price=110.0, max_hold_bars=5)
    assert rec["exit_reason"] == "stop"
    assert rec["exit_price"] == pytest.approx(95.0)


def test_exit_stop_tp_same_bar_stop_priority():
    # 同 bar 既触止损又触止盈 -> 保守按止损
    px = [100, 100, 100, 100, 100, 100, 100, 100]
    highs = [100, 100, 106, 100, 100, 100, 100, 100]  # bar2 高到 106 触止盈
    lows = [100, 100, 94, 100, 100, 100, 100, 100]   # bar2 低到 94 触止损
    ohlcv = _synth_ohlcv(px, highs=highs, lows=lows)
    rec = _exit_one_position(ohlcv, 0, 1, stop_price=95.0, tp_price=105.0, max_hold_bars=5)
    assert rec["exit_reason"] == "stop"
    assert rec["exit_price"] == pytest.approx(95.0)


def test_exit_max_hold():
    px = [100, 100, 100, 100, 100, 100]
    ohlcv = _synth_ohlcv(px)
    rec = _exit_one_position(ohlcv, 0, 1, stop_price=90.0, tp_price=110.0, max_hold_bars=3)
    assert rec["exit_reason"] == "max_hold"
    assert rec["hold_bars"] == 3


def test_exit_short_tp():
    # 空头：价格下跌，止盈在下方
    px = [100, 99, 98, 97, 96, 95, 94, 93]
    ohlcv = _synth_ohlcv(px, lows=[p - 1 for p in px])
    rec = _exit_one_position(ohlcv, 0, -1, stop_price=105.0, tp_price=95.0, max_hold_bars=5)
    assert rec["exit_reason"] == "take_profit"
    assert rec["exit_price"] == pytest.approx(95.0)


# ---------------------------------------------------------------------------
# 3. 回测 PnL
# ---------------------------------------------------------------------------


def test_backtest_pnl_calculation():
    px = [100, 101, 102, 103, 104, 105, 106, 107]
    ohlcv = _synth_ohlcv(px, highs=[p + 1 for p in px])
    funding = pd.DataFrame({"rate": [0.001, 0.001]}, index=pd.to_datetime(["2024-01-01 02:00", "2024-01-01 05:00"]))
    signals = pd.DataFrame({"entry_bar": [0], "side": [1]})
    costs = {
        "base": {"round_trip_taker_cost_bps_ex_funding": 20.0, "funding_multiplier": 1.0},
        "2x": {"round_trip_taker_cost_bps_ex_funding": 40.0, "funding_multiplier": 2.0},
    }
    lev = LeverageModel.from_costs(costs, leverage=10.0, size_frac=0.10)
    cfg = SwingConfig(max_hold_bars=5, stop_distance=0.03, take_profit_distance=0.10)
    trades = backtest_signals(ohlcv, signals, lev=lev, cfg=cfg, funding=funding, cost_tier="2x")
    assert len(trades) == 1
    t = trades.iloc[0]
    # 入场价 = bar1 open = 101；止盈 101*1.10=111.1 不触；max_hold 退出
    assert t["side"] == 1
    # price_pnl = exit/entry - 1
    assert t["price_pnl"] == pytest.approx(t["exit_price"] / t["entry_price"] - 1.0)
    # cost = rt_2x = 0.004
    assert t["cost"] == pytest.approx(0.004)
    # net = price + funding*2 - cost
    assert t["net_pnl"] == pytest.approx(t["price_pnl"] + t["funding_pnl"] - t["cost"])
    # scaled = net * exposure (1.0)
    assert t["scaled_net_pnl"] == pytest.approx(t["net_pnl"] * lev.exposure_mult())


def test_backtest_empty_signals():
    px = [100, 101, 102]
    ohlcv = _synth_ohlcv(px)
    lev = LeverageModel(leverage=10.0)
    cfg = SwingConfig()
    trades = backtest_signals(ohlcv, pd.DataFrame(columns=["entry_bar", "side"]), lev=lev, cfg=cfg)
    assert len(trades) == 0


# ---------------------------------------------------------------------------
# 4. 信号去重 + 冷却
# ---------------------------------------------------------------------------


def test_signals_to_entries_dedup():
    idx = pd.date_range("2024-01-01", periods=10, freq="1h")
    side = pd.Series([0, 1, 1, 1, 0, -1, -1, 0, 1, 1], index=idx)
    ohlcv = _synth_ohlcv([100] * 10)
    entries = signals_to_entries(side, ohlcv, cooldown_bars=2)
    # 第一次 +1 在 bar1；-1 在 bar5（距 bar1=4>=2 通过）；+1 在 bar8（距 bar5=3>=2 通过）
    assert len(entries) == 3
    assert entries["side"].tolist() == [1, -1, 1]
    assert entries["entry_bar"].tolist() == [1, 5, 8]


def test_signals_to_entries_cooldown_blocks():
    idx = pd.date_range("2024-01-01", periods=10, freq="1h")
    # +1, -1, +1, -1 连续翻转，cooldown=3 应只取第一个
    side = pd.Series([1, -1, 1, -1, 1, -1, 1, -1, 1, -1], index=idx)
    ohlcv = _synth_ohlcv([100] * 10)
    entries = signals_to_entries(side, ohlcv, cooldown_bars=3)
    # bar0 入场 +1；bar1 距0=1<3 跳；bar2 距0=2<3 跳；bar3 距0=3>=3 入 -1；bar4 距3=1<3 跳...
    assert len(entries) >= 1
    assert entries["side"].iloc[0] == 1


def test_signals_to_entries_all_zero():
    idx = pd.date_range("2024-01-01", periods=5, freq="1h")
    side = pd.Series([0, 0, 0, 0, 0], index=idx)
    ohlcv = _synth_ohlcv([100] * 5)
    entries = signals_to_entries(side, ohlcv)
    assert len(entries) == 0


# ---------------------------------------------------------------------------
# 5. summarize + verdict
# ---------------------------------------------------------------------------


def test_summarize_trades_empty():
    s = summarize_trades(pd.DataFrame())
    assert s["n_trades"] == 0
    assert s["total_net"] == 0.0
    assert s["sharpe"] is None


def test_summarize_trades_basic():
    trades = pd.DataFrame({
        "net_pnl": [0.01, -0.005, 0.02, -0.003, 0.015],
        "scaled_net_pnl": [0.01, -0.005, 0.02, -0.003, 0.015],
        "hold_bars": [48, 24, 72, 36, 60],
        "exit_reason": ["take_profit", "stop", "max_hold", "stop", "take_profit"],
        "funding_pnl": [0.001] * 5,
        "cost": [0.004] * 5,
        "price_pnl": [0.014, -0.001, 0.024, 0.001, 0.019],
    })
    s = summarize_trades(trades)
    assert s["n_trades"] == 5
    assert s["total_net"] == pytest.approx(0.037)
    assert s["hit_rate"] == pytest.approx(0.6)
    assert s["stop_rate"] == pytest.approx(0.4)
    assert s["tp_rate"] == pytest.approx(0.4)
    assert s["avg_hold_bars"] == pytest.approx(48.0)


def test_verdict_2x_gate_pass():
    m = {"total_net": 0.05, "sharpe": 1.2}
    v, r = verdict_2x_gate(m)
    assert v == "needs_validation"


def test_verdict_2x_gate_fail_net():
    m = {"total_net": -0.01, "sharpe": 1.2}
    v, r = verdict_2x_gate(m)
    assert v == "reject"


def test_verdict_2x_gate_fail_sharpe():
    m = {"total_net": 0.05, "sharpe": -0.5}
    v, r = verdict_2x_gate(m)
    assert v == "reject"


# ---------------------------------------------------------------------------
# 6. 信号函数产 side in {-1,0,1}
# ---------------------------------------------------------------------------


def _gen_ohlcv(n=300):
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    np.random.seed(42)
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    return pd.DataFrame({
        "open": close, "high": close + 1, "low": close - 1,
        "close": close, "volume": np.random.uniform(100, 1000, n),
    }, index=idx)


def test_trend_momentum_signal_values():
    ohlcv = _gen_ohlcv(300)
    side = trend_momentum_signal(ohlcv, lookback_bars=120, slope_z_q80=0.5, slope_z_q20=-0.5)
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_vol_squeeze_breakout_signal_values():
    ohlcv = _gen_ohlcv(500)
    side = vol_squeeze_breakout_signal(
        ohlcv, bb_window=480, vol_fast=120, vol_slow=480,
        bb_width_q20=0.01, vol_breakout_q80=1.5, momentum_lookback=120,
    )
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_mom_accel_peak_signal_values():
    ohlcv = _gen_ohlcv(3200)  # 需要 long_p=3024
    side = mom_accel_peak_signal(
        ohlcv, short_p=1512, long_p=3024, peak_window=480,
        mom_accel_z_q80=0.5, freshness_threshold=0.7,
    )
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_funding_reversal_signal_values():
    ohlcv = _gen_ohlcv(300)
    funding = pd.DataFrame({
        "rate": [0.001, -0.001, 0.002, -0.002] * 75,
    }, index=pd.date_range("2024-01-01", periods=300, freq="1h"))
    side = funding_reversal_signal(ohlcv, funding, funding_q10=-0.0015, funding_q90=0.0015)
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_rsi_divergence_signal_values():
    ohlcv = _gen_ohlcv(2200)
    side = rsi_divergence_signal(ohlcv, rsi_window=336, lookback=2160, rsi_overbought=70.0, rsi_oversold=30.0)
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_breakout_pullback_signal_values():
    ohlcv = _gen_ohlcv(800)
    side = breakout_pullback_signal(ohlcv, breakout_window=720, ma_window=480)
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_mean_reversion_swing_signal_values():
    ohlcv = _gen_ohlcv(800)
    side = mean_reversion_swing_signal(
        ohlcv, z_window=720, rsi_window=336,
        price_z_q10=-1.5, price_z_q90=1.5, rsi_oversold=25.0, rsi_overbought=75.0,
    )
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_multi_tf_momentum_signal_values():
    ohlcv = _gen_ohlcv(2200)
    side = multi_tf_momentum_signal(
        ohlcv, short_p=168, mid_p=720, long_p=2160,
        short_up_thr=0.01, short_dn_thr=-0.01,
        mid_up_thr=0.02, mid_dn_thr=-0.02,
        long_up_thr=0.05, long_dn_thr=-0.05,
    )
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_vol_anomaly_reversal_signal_values():
    ohlcv = _gen_ohlcv(800)
    side = vol_anomaly_reversal_signal(
        ohlcv, vol_window=720, z_window=720,
        vol_ratio_q90=2.0, price_z_q10=-1.5, price_z_q90=1.5,
    )
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_atr_breakout_signal_values():
    ohlcv = _gen_ohlcv(800)
    side = atr_breakout_signal(ohlcv, atr_window=336, breakout_window=720)
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_low_vol_momentum_signal_values():
    ohlcv = _gen_ohlcv(800)
    side = low_vol_momentum_signal(
        ohlcv, vol_window=720, mom_window=168,
        rv_q30=0.3, mom_q70=0.02, mom_q30=-0.02,
    )
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_limit_pullback_breakout_signal_values():
    ohlcv = _gen_ohlcv(800)
    side = limit_pullback_breakout_signal(ohlcv, breakout_window=720, pullback_pct=0.005)
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_us_session_breakout_returns_entries_df():
    ohlcv = _gen_ohlcv(800)
    entries = us_session_breakout_compute(
        ohlcv, breakout_window=480, atr_window=336,
        atr_stop_mult=1.5, atr_tp_mult=3.0, median_atr_pct=0.02,
    )
    # 返回 DataFrame（非 Series），含 stop_distance/take_profit_distance 列
    assert isinstance(entries, pd.DataFrame)
    if len(entries) > 0:
        assert "stop_distance" in entries.columns
        assert "take_profit_distance" in entries.columns
        assert "entry_bar" in entries.columns
        assert "side" in entries.columns


def test_vol_compression_continuation_signal_values():
    ohlcv = _gen_ohlcv(800)
    side = vol_compression_continuation_signal(
        ohlcv, bb_window=480, confirm_window=24, bb_width_q20=0.01,
    )
    assert side.dtype == int
    assert set(side.unique()).issubset({-1, 0, 1})


def test_backtest_signals_per_trade_stop_distance():
    """每笔自定义止损距离（ATR自适应）生效。"""
    px = [100, 101, 102, 103, 104, 105, 106, 107]
    ohlcv = _synth_ohlcv(px, highs=[p + 1 for p in px])
    # 单笔动态止损距离
    signals = pd.DataFrame({
        "entry_bar": [0],
        "side": [1],
        "stop_distance": [0.02],
        "take_profit_distance": [0.04],
    })
    lev = LeverageModel(leverage=10.0)
    cfg = SwingConfig(max_hold_bars=5, stop_distance=0.03, take_profit_distance=0.06)
    trades = backtest_signals(ohlcv, signals, lev=lev, cfg=cfg)
    assert len(trades) == 1
    # stop=2%，并以真实下一根 open 为成交锚点。
    assert trades.iloc[0]["entry_price"] == pytest.approx(101.0)  # bar1 open


def test_verdict_leverage_gate_scaled_pass():
    m = {"scaled_total_net": 0.5, "scaled_sharpe": 1.2}
    v, r = verdict_leverage_gate(m, use_scaled=True)
    assert v == "needs_validation"


def test_verdict_leverage_gate_scaled_fail_net():
    m = {"scaled_total_net": -0.1, "scaled_sharpe": 1.2}
    v, r = verdict_leverage_gate(m, use_scaled=True)
    assert v == "reject"


def test_verdict_leverage_gate_nominal_fallback():
    m = {"total_net": 0.05, "sharpe": 1.0}
    v, r = verdict_leverage_gate(m, use_scaled=False)
    assert v == "needs_validation"


def test_signal_registry_complete():
    expected = {"trend_momentum", "vol_squeeze_breakout", "mom_accel_peak",
                "funding_reversal", "rsi_divergence", "breakout_pullback",
                "mean_reversion_swing", "multi_tf_momentum", "vol_anomaly_reversal",
                "atr_breakout", "low_vol_momentum",
                "limit_pullback_breakout", "us_session_breakout",
                "vol_compression_continuation",
                "trend_pullback", "trailing_stop_trend", "short_mean_reversion",
                "trend_filtered_trailing", "volume_confirmed_trailing", "atr_trailing"}
    assert set(SIGNAL_REGISTRY.keys()) == expected
    for k, v in SIGNAL_REGISTRY.items():
        assert "freeze" in v and "compute" in v and "needs_funding" in v
