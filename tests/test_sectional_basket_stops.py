"""N 腿篮子 opt-in 保护止损集成 + 双腿/N腿共享执行器 differential 测试（R2-3，5.14.4）。

- 无止损篮子仍闸 5x；带止损解锁 20x。
- N 腿篮子任一腿触发 -> 全篮同一 bar 原子退出（无孤儿腿）。
- 跳空穿强平价仍 REJECT_LIQUIDATION。
- differential：同一 2 腿数据下，pair 引擎与 basket 引擎（每侧 1 腿等权）退出一致。
- 会计意图原子标记 basket_exit_intent_ts / fill_ts / exit_atomicity。
"""
from __future__ import annotations

import pandas as pd
import pytest

from quantbox.research.sectional_basket import backtest_sectional_basket
from quantbox.research.sectional_momentum import backtest_sectional_momentum


_COSTS = {
    "base": {"round_trip_taker_cost_bps_ex_funding": 20.0, "funding_multiplier": 1.0,
             "taker_fee_rate": 0.0005, "slippage_bps_per_side": 5.0},
    "2x": {"round_trip_taker_cost_bps_ex_funding": 40.0, "funding_multiplier": 2.0,
           "taker_fee_rate": 0.0010, "slippage_bps_per_side": 10.0},
}


def _daily(paths, start="2024-01-01"):
    n = len(next(iter(paths.values()))["open"])
    dates = pd.date_range(start, periods=n, freq="1D")
    cols = {}
    for field in ("open", "high", "low", "close"):
        cols[field] = pd.DataFrame({s: paths[s][field] for s in paths}, index=dates)
    return pd.concat(cols, axis=1)


def _zero_funding(daily, syms):
    idx = pd.date_range(daily.index[0], daily.index[-1], freq="8h")
    return {s: pd.DataFrame({"rate": [0.0] * len(idx)}, index=idx) for s in syms}


def _flat(level, n=7):
    return {"open": [level] * n, "high": [level * 1.002] * n,
            "low": [level * 0.998] * n, "close": [level] * n}


def _basket_sig(daily, longs, shorts, *, entry_idx=1, exit_idx=5):
    d = daily.index
    lw = [1.0 / len(longs)] * len(longs)
    sw = [1.0 / len(shorts)] * len(shorts)
    return {
        "signal_idx": 0, "entry_idx": entry_idx, "exit_idx": exit_idx,
        "signal_date": d[0], "entry_date": d[entry_idx], "exit_date": d[exit_idx],
        "long_symbols": longs, "short_symbols": shorts,
        "long_weights": lw, "short_weights": sw, "n_eligible": len(longs) + len(shorts),
    }


def _setup(paths, longs, shorts):
    daily = _daily(paths)
    syms = tuple(paths.keys())
    funding = _zero_funding(daily, syms)
    gaps = {s: [] for s in syms}
    costs = {s: _COSTS for s in syms}
    return daily, funding, gaps, costs, [_basket_sig(daily, longs, shorts)]


# ---------------------------------------------------------------------------
# 闸门
# ---------------------------------------------------------------------------


def test_basket_no_stop_gated_at_5x():
    paths = {"A": _flat(100), "B": _flat(50)}
    daily, f, g, c, sigs = _setup(paths, ["A"], ["B"])
    res = backtest_sectional_basket(daily, f, g, c, sigs, leverage=20, cost_tier="2x")
    assert res["verdict"].startswith("REJECT_UNSAFE_LEVERAGE")
    assert res["n_accepted"] == 0


def test_basket_stop_unlocks_20x():
    paths = {"A": _flat(100), "B": _flat(50)}
    daily, f, g, c, sigs = _setup(paths, ["A"], ["B"])
    res = backtest_sectional_basket(daily, f, g, c, sigs, leverage=20, cost_tier="2x", stop_fraction=1.0)
    assert res["verdict"] == "ok_with_stop"
    assert res["stop_fraction"] == 1.0
    assert res["n_accepted"] == 2


def test_basket_stop_rejects_above_20x():
    paths = {"A": _flat(100), "B": _flat(50)}
    daily, f, g, c, sigs = _setup(paths, ["A"], ["B"])
    res = backtest_sectional_basket(daily, f, g, c, sigs, leverage=25, cost_tier="2x", stop_fraction=1.0)
    assert res["verdict"].startswith("REJECT_UNSAFE_LEVERAGE")


# ---------------------------------------------------------------------------
# N 腿原子同步退出
# ---------------------------------------------------------------------------


def test_six_leg_basket_atomic_sync_exit():
    # 20x stop_distance=0.015. 多腿 A 在 bar2 触发止损；其余 5 腿平稳 -> 全篮同 bar 退出
    a_drop = {"open": [100, 100, 99.5, 99, 99, 99, 99],
              "high": [101, 100.5, 99.8, 99.5, 99.5, 99.5, 99.5],
              "low": [99, 99.2, 98.0, 98.8, 98.8, 98.8, 98.8],  # bar2 low 98<=98.5
              "close": [100, 99.8, 98.7, 99, 99, 99, 99]}
    paths = {"A": a_drop, "B": _flat(80), "C": _flat(60),
             "D": _flat(50), "E": _flat(40), "F": _flat(30)}
    daily, f, g, c, sigs = _setup(paths, ["A", "B", "C"], ["D", "E", "F"])
    res = backtest_sectional_basket(daily, f, g, c, sigs, leverage=20, cost_tier="2x", stop_fraction=1.0)
    assert res["verdict"] == "ok_with_stop"
    assert res["has_liquidation"] is False
    assert res["n_accepted"] == 6  # 无孤儿腿
    trades = res["trades_sample"]
    # 所有腿在同一 bar (idx2) 退出
    exit_ts = {t["exit_ts"] for t in trades}
    assert len(exit_ts) == 1 and list(exit_ts)[0] == daily.index[2]
    # 会计意图原子标记
    for t in trades:
        assert t["exit_atomicity"] == "accounting_intent_only"
        assert t["basket_exit_intent_ts"] == daily.index[2]
        assert t["fill_ts"] == daily.index[2]
    # A 是触发腿，其余是同步退出腿
    a = next(t for t in trades if t["symbol"] == "A")
    assert a["exit_reason"] == "stop" and a["stop_exit"] is True
    assert res["n_stop_exits"] == 1
    assert res["n_sync_exits"] == 5


def test_basket_gap_through_liq_rejects():
    # A 在 bar2 open 跳空到 95 < liq_price 97（20x）-> 真强平
    a_gap = {"open": [100, 100, 95.0, 94, 94, 94, 94],
             "high": [101, 100.5, 95.5, 94.5, 94.5, 94.5, 94.5],
             "low": [99, 99.2, 93.0, 93, 93, 93, 93],
             "close": [100, 99.8, 94.0, 94, 94, 94, 94]}
    paths = {"A": a_gap, "B": _flat(50), "C": _flat(40)}
    daily, f, g, c, sigs = _setup(paths, ["A", "B"], ["C"])
    res = backtest_sectional_basket(daily, f, g, c, sigs, leverage=20, cost_tier="2x", stop_fraction=1.0)
    assert res["has_liquidation"] is True
    assert res["verdict"] == "REJECT_LIQUIDATION"
    assert res["n_gap_through_liq"] == 1
    assert res["liquidation_events"][0]["reason"] == "gap_through_liq_despite_stop"


def test_basket_time_exit_no_trigger():
    paths = {"A": _flat(100), "B": _flat(50)}
    daily, f, g, c, sigs = _setup(paths, ["A"], ["B"])
    res = backtest_sectional_basket(daily, f, g, c, sigs, leverage=20, cost_tier="2x", stop_fraction=1.0)
    assert res["n_stop_exits"] == 0 and res["n_sync_exits"] == 0
    for t in res["trades_sample"]:
        assert t["exit_reason"] == "time_exit"


def test_basket_stop_deterministic():
    a_drop = {"open": [100, 100, 99.5, 99, 99, 99, 99],
              "high": [101, 100.5, 99.8, 99.5, 99.5, 99.5, 99.5],
              "low": [99, 99.2, 98.0, 98.8, 98.8, 98.8, 98.8],
              "close": [100, 99.8, 98.7, 99, 99, 99, 99]}
    paths = {"A": a_drop, "B": _flat(50)}
    daily, f, g, c, sigs = _setup(paths, ["A"], ["B"])
    kw = dict(leverage=20, cost_tier="2x", stop_fraction=0.6)
    r1 = backtest_sectional_basket(daily, f, g, c, sigs, **kw)
    r2 = backtest_sectional_basket(daily, f, g, c, sigs, **kw)
    assert r1["trades_sample"] == r2["trades_sample"]


# ---------------------------------------------------------------------------
# differential：pair 引擎 vs basket 引擎（共享执行器）
# ---------------------------------------------------------------------------


def test_pair_vs_basket_shared_executor_consistency():
    """同一 2 腿数据 + 同一信号，pair 引擎与 basket(每侧1腿等权) 退出应一致。"""
    a_drop = {"open": [100, 100, 99.5, 99, 99, 99, 99],
              "high": [101, 100.5, 99.8, 99.5, 99.5, 99.5, 99.5],
              "low": [99, 99.2, 98.0, 98.8, 98.8, 98.8, 98.8],
              "close": [100, 99.8, 98.7, 99, 99, 99, 99]}
    paths = {"A": a_drop, "B": _flat(50)}
    daily = _daily(paths)
    syms = ("A", "B")
    funding = _zero_funding(daily, syms)
    gaps = {s: [] for s in syms}
    costs = {s: _COSTS for s in syms}
    d = daily.index

    # pair 信号
    pair_sig = {
        "signal_idx": 0, "entry_idx": 1, "exit_idx": 5,
        "signal_date": d[0], "entry_date": d[1], "exit_date": d[5],
        "long_symbol": "A", "short_symbol": "B",
    }
    # basket 信号（每侧 1 腿，等权 -> weight=1.0）
    basket_sig = _basket_sig(daily, ["A"], ["B"])

    kw = dict(leverage=20, cost_tier="2x", stop_fraction=1.0)
    rp = backtest_sectional_momentum(daily, funding, gaps, costs, [pair_sig], **kw)
    rb = backtest_sectional_basket(daily, funding, gaps, costs, [basket_sig], **kw)

    pp = {t["symbol"]: t for t in rp["trades_sample"]}
    bb = {t["symbol"]: t for t in rb["trades_sample"]}
    for sym in ("A", "B"):
        assert pp[sym]["exit_reason"] == bb[sym]["exit_reason"]
        assert pp[sym]["exit_price"] == pytest.approx(bb[sym]["exit_price"])
        assert pp[sym]["exit_ts"] == bb[sym]["exit_ts"]
        assert pp[sym]["price_pnl"] == pytest.approx(bb[sym]["price_pnl"])
        assert pp[sym]["scaled_net_pnl"] == pytest.approx(bb[sym]["scaled_net_pnl"])
    assert rp["verdict"] == rb["verdict"] == "ok_with_stop"
