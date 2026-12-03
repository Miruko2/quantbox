"""sectional_momentum 引擎 opt-in 保护止损集成测试（模式 B）。

验证 backtest_sectional_momentum(stop_fraction=...) 的执行语义：
- 无止损默认仍闸在 5x；带止损解锁到 20x、超 20x 仍拒绝。
- 保护止损把强平转成有界止损；整篮原子同步退出（无孤儿腿）。
- 跳空穿过强平价（gap_through_liq）仍算真强平并 REJECT。
- 参数校验、确定性。
不触碰 look_004 真实数据，全部用合成 OHLCV。
"""
from __future__ import annotations

import pandas as pd
import pytest

from quantbox.research.sectional_momentum import (
    _MAX_LEVERAGE_NO_STOP,
    _MAX_LEVERAGE_WITH_STOP,
    backtest_sectional_momentum,
)


# ---------------------------------------------------------------------------
# 合成数据
# ---------------------------------------------------------------------------

_COSTS = {
    "base": {"round_trip_taker_cost_bps_ex_funding": 20.0, "funding_multiplier": 1.0,
             "taker_fee_rate": 0.0005, "slippage_bps_per_side": 5.0},
    "2x": {"round_trip_taker_cost_bps_ex_funding": 40.0, "funding_multiplier": 2.0,
           "taker_fee_rate": 0.0010, "slippage_bps_per_side": 10.0},
}


def _daily_from_paths(paths: dict[str, dict[str, list[float]]], start="2024-01-01") -> pd.DataFrame:
    """paths[sym] = {'open':[...], 'high':[...], 'low':[...], 'close':[...]}."""
    n = len(next(iter(paths.values()))["open"])
    dates = pd.date_range(start, periods=n, freq="1D")
    cols = {}
    for field in ("open", "high", "low", "close"):
        cols[field] = pd.DataFrame({sym: paths[sym][field] for sym in paths}, index=dates)
    return pd.concat(cols, axis=1)


def _zero_funding(daily: pd.DataFrame, symbols) -> dict:
    idx = pd.date_range(daily.index[0], daily.index[-1], freq="8h")
    return {sym: pd.DataFrame({"rate": [0.0] * len(idx)}, index=idx) for sym in symbols}


def _signal(daily, long_sym, short_sym, *, signal_idx=0, entry_idx=1, exit_idx=5):
    d = daily.index
    return {
        "signal_idx": signal_idx, "entry_idx": entry_idx, "exit_idx": exit_idx,
        "signal_date": d[signal_idx], "entry_date": d[entry_idx], "exit_date": d[exit_idx],
        "long_symbol": long_sym, "short_symbol": short_sym,
    }


def _setup(long_path, short_path):
    daily = _daily_from_paths({"A/USDT": long_path, "B/USDT": short_path})
    syms = ("A/USDT", "B/USDT")
    funding = _zero_funding(daily, syms)
    gaps = {s: [] for s in syms}
    costs = {s: _COSTS for s in syms}
    sig = _signal(daily, "A/USDT", "B/USDT")
    return daily, funding, gaps, costs, [sig]


# 平稳短腿（B），从不触发
_FLAT = {"open": [50, 50, 50, 50, 50, 50, 50],
         "high": [50.2, 50.2, 50.2, 50.2, 50.2, 50.2, 50.2],
         "low": [49.8, 49.8, 49.8, 49.8, 49.8, 49.8, 49.8],
         "close": [50, 50, 50, 50, 50, 50, 50]}


# ---------------------------------------------------------------------------
# 杠杆闸门
# ---------------------------------------------------------------------------


def test_no_stop_still_gated_at_5x():
    daily, funding, gaps, costs, sigs = _setup(
        {"open": [100] * 7, "high": [101] * 7, "low": [99] * 7, "close": [100] * 7}, _FLAT)
    res = backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                      leverage=20, cost_tier="2x")  # 无 stop_fraction
    assert res["verdict"] == "REJECT_UNSAFE_LEVERAGE_20x"
    assert res["reason"] == f"unsafe_leverage_no_stop_20x"
    assert res["n_accepted"] == 0
    assert _MAX_LEVERAGE_NO_STOP == 5


def test_stop_unlocks_up_to_20x():
    daily, funding, gaps, costs, sigs = _setup(
        {"open": [100] * 7, "high": [101] * 7, "low": [99] * 7, "close": [100] * 7}, _FLAT)
    res = backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                      leverage=20, cost_tier="2x", stop_fraction=1.0)
    assert res["verdict"] == "ok_with_stop"
    assert res["stop_fraction"] == 1.0
    assert res["n_accepted"] == 2  # long + short 都接受


def test_stop_still_rejects_above_20x():
    daily, funding, gaps, costs, sigs = _setup(
        {"open": [100] * 7, "high": [101] * 7, "low": [99] * 7, "close": [100] * 7}, _FLAT)
    res = backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                      leverage=25, cost_tier="2x", stop_fraction=1.0)
    assert res["verdict"] == "REJECT_UNSAFE_LEVERAGE_25x"
    assert res["reason"] == "unsafe_leverage_with_stop_25x"
    assert _MAX_LEVERAGE_WITH_STOP == 20


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, 2.0])
def test_invalid_stop_fraction_raises(bad):
    daily, funding, gaps, costs, sigs = _setup(
        {"open": [100] * 7, "high": [101] * 7, "low": [99] * 7, "close": [100] * 7}, _FLAT)
    with pytest.raises(ValueError):
        backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                    leverage=20, cost_tier="2x", stop_fraction=bad)


# ---------------------------------------------------------------------------
# 有界止损 + 整篮原子同步退出
# ---------------------------------------------------------------------------


def test_long_leg_stop_triggers_atomic_basket_exit():
    # 20x: liq=0.03, cap=0.015, stop_fraction=1.0 -> stop_distance=0.015
    # 多腿 A: entry open[1]=100 -> stop_price=98.5, liq_price=97
    # idx2 盘中 low=98.0 <= 98.5 触发止损（open=99.5 未跳空）
    long_path = {
        "open": [100, 100, 99.5, 99, 99, 99, 99],
        "high": [101, 100.5, 99.8, 99.5, 99.5, 99.5, 99.5],
        "low": [99, 99.2, 98.0, 98.8, 98.8, 98.8, 98.8],
        "close": [100, 99.8, 98.7, 99, 99, 99, 99],
    }
    daily, funding, gaps, costs, sigs = _setup(long_path, _FLAT)
    res = backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                      leverage=20, cost_tier="2x", stop_fraction=1.0)
    assert res["verdict"] == "ok_with_stop"
    assert res["has_liquidation"] is False
    assert res["n_stop_exits"] == 1
    assert res["n_sync_exits"] == 1
    assert res["n_gap_through_liq"] == 0

    trades = {t["symbol"]: t for t in res["trades_sample"]}
    a, b = trades["A/USDT"], trades["B/USDT"]
    # 原子：两腿在同一 bar (idx2) 退出
    assert a["exit_ts"] == b["exit_ts"] == daily.index[2]
    # 触发腿 A：按 stop_price 成交、无额外成本、price_pnl 恰为 -stop_distance
    assert a["exit_reason"] == "stop"
    assert a["stop_exit"] is True
    assert a["extra_exit_cost"] == 0.0
    assert a["exit_price"] == pytest.approx(98.5)
    assert a["price_pnl"] == pytest.approx(-0.015)
    # 同步腿 B：按 idx2 close 成交 + 单边成本 0.002
    assert b["exit_reason"] == "protective_sync_exit"
    assert b["liquidation_sync_exit"] is True
    assert b["extra_exit_cost"] == pytest.approx(0.002)
    assert b["exit_price"] == pytest.approx(_FLAT["close"][2])


def test_stop_loss_far_smaller_than_liquidation_loss():
    """同一大跌路径：20x 带止损的亏损远小于 5x 无止损的强平亏损。"""
    # A 在 idx2 大跌：20x 止损在 -1.5% 就离场；5x 无止损则 12% 强平价距被击穿 -> 强平 + 1% 罚金
    long_path = {
        "open": [100, 100, 99.5, 88, 88, 88, 88],
        "high": [101, 100.5, 99.8, 88.5, 88.5, 88.5, 88.5],
        "low": [99, 99.2, 85.0, 87, 87, 87, 87],  # idx2 low=85 (击穿 20x 的 98.5 与 5x 的 88)
        "close": [100, 99.8, 86.0, 88, 88, 88, 88],
    }
    daily, funding, gaps, costs, sigs = _setup(long_path, _FLAT)
    # 5x 无止损：会强平
    r5 = backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                     leverage=5, cost_tier="2x")
    assert r5["has_liquidation"] is True
    a5 = next(t for t in r5["trades_sample"] if t["symbol"] == "A/USDT")
    # 20x 带止损：有界止损（-1.5%）
    r20 = backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                      leverage=20, cost_tier="2x", stop_fraction=1.0)
    a20 = next(t for t in r20["trades_sample"] if t["symbol"] == "A/USDT")
    assert a20["price_pnl"] == pytest.approx(-0.015)  # 止损兜住
    # 名义（未 scaled）价格亏损：止损 1.5% << 强平价距 12%
    assert -a20["price_pnl"] < -a5["price_pnl"]


# ---------------------------------------------------------------------------
# 跳空穿强平价：止损也救不了的真强平
# ---------------------------------------------------------------------------


def test_gap_through_liquidation_still_rejects():
    # 20x: liq_price=97。idx2 open 跳空到 95（< 97），止损单在 open 成交但已穿过强平价。
    long_path = {
        "open": [100, 100, 95.0, 94, 94, 94, 94],  # idx2 open=95 跳空穿 liq_price 97
        "high": [101, 100.5, 95.5, 94.5, 94.5, 94.5, 94.5],
        "low": [99, 99.2, 93.0, 93, 93, 93, 93],
        "close": [100, 99.8, 94.0, 94, 94, 94, 94],
    }
    daily, funding, gaps, costs, sigs = _setup(long_path, _FLAT)
    res = backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                      leverage=20, cost_tier="2x", stop_fraction=1.0)
    assert res["has_liquidation"] is True
    assert res["verdict"] == "REJECT_LIQUIDATION"
    assert res["n_gap_through_liq"] == 1
    a = next(t for t in res["trades_sample"] if t["symbol"] == "A/USDT")
    assert a["exit_reason"] == "stop_gap"
    assert a["gap_through_liq"] is True
    assert a["exit_price"] == pytest.approx(95.0)  # 按跳空 open 成交
    assert len(res["liquidation_events"]) == 1
    assert res["liquidation_events"][0]["reason"] == "gap_through_liq_despite_stop"


def test_stop_gap_within_liq_not_liquidation():
    # idx2 open 跳空到 98（< stop 98.5 但 > liq 97）：stop_gap 但未穿强平价 -> 不算强平
    long_path = {
        "open": [100, 100, 98.0, 98, 98, 98, 98],
        "high": [101, 100.5, 98.3, 98.3, 98.3, 98.3, 98.3],
        "low": [99, 99.2, 97.5, 97.6, 97.6, 97.6, 97.6],
        "close": [100, 99.8, 98.0, 98, 98, 98, 98],
    }
    daily, funding, gaps, costs, sigs = _setup(long_path, _FLAT)
    res = backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                      leverage=20, cost_tier="2x", stop_fraction=1.0)
    assert res["has_liquidation"] is False
    assert res["verdict"] == "ok_with_stop"
    assert res["n_gap_through_liq"] == 0
    a = next(t for t in res["trades_sample"] if t["symbol"] == "A/USDT")
    assert a["exit_reason"] == "stop_gap"
    assert a["gap_through_liq"] is False
    assert a["exit_price"] == pytest.approx(98.0)


# ---------------------------------------------------------------------------
# 时间到期（无腿触发）+ 确定性
# ---------------------------------------------------------------------------


def test_time_exit_when_no_stop_triggered():
    daily, funding, gaps, costs, sigs = _setup(
        {"open": [100] * 7, "high": [101] * 7, "low": [99.5] * 7, "close": [100.5] * 7}, _FLAT)
    res = backtest_sectional_momentum(daily, funding, gaps, costs, sigs,
                                      leverage=20, cost_tier="2x", stop_fraction=1.0)
    assert res["verdict"] == "ok_with_stop"
    assert res["n_stop_exits"] == 0
    assert res["n_sync_exits"] == 0
    a = next(t for t in res["trades_sample"] if t["symbol"] == "A/USDT")
    assert a["exit_reason"] == "time_exit"
    assert a["exit_ts"] == daily.index[5]  # exit_idx


def test_stop_mode_deterministic():
    long_path = {
        "open": [100, 100, 99.5, 99, 99, 99, 99],
        "high": [101, 100.5, 99.8, 99.5, 99.5, 99.5, 99.5],
        "low": [99, 99.2, 98.0, 98.8, 98.8, 98.8, 98.8],
        "close": [100, 99.8, 98.7, 99, 99, 99, 99],
    }
    daily, funding, gaps, costs, sigs = _setup(long_path, _FLAT)
    kw = dict(leverage=20, cost_tier="2x", stop_fraction=0.5)
    r1 = backtest_sectional_momentum(daily, funding, gaps, costs, sigs, **kw)
    r2 = backtest_sectional_momentum(daily, funding, gaps, costs, sigs, **kw)
    assert r1["trades_sample"] == r2["trades_sample"]
    assert r1["verdict"] == r2["verdict"]
