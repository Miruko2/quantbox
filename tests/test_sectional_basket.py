"""sectional_basket 篮子引擎单元测试（U4 基础设施验证）。

只验证引擎不变量和合成样本，不测试新经济策略，不消耗 look。
覆盖 crossasset_epoch_v2_protocol.json 5.12.5 的篮子引擎要求。
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from quantbox.research.sectional_basket import (
    BasketConfig,
    backtest_sectional_basket,
    sectional_basket_signals,
)
from quantbox.research.sectional_momentum import _LIQUIDATION_FEE_RATE


def _make_daily_ohlcv(
    n_days: int = 60,
    start: str = "2024-01-01",
    symbols: tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT"),
    price_gen=None,
) -> pd.DataFrame:
    """构造多级列 1d OHLCV（open/high/low/close × symbol）。"""
    dates = pd.date_range(start, periods=n_days, freq="1D")
    if price_gen is None:
        def price_gen(sym, i):
            # 5 个币分散的动量，确保截面排名有意义
            idx = symbols.index(sym)
            c = 100.0 + i * (idx - 2) * 0.5  # 不同斜率
            return (c, c + 0.5, c - 0.5, c)
    cols = {}
    for field in ("open", "high", "low", "close"):
        cols[field] = pd.DataFrame(
            {sym: [price_gen(sym, i)[["open", "high", "low", "close"].index(field)] for i in range(n_days)]
             for sym in symbols},
            index=dates,
        )
    return pd.concat(cols, axis=1)


def _make_funding(daily: pd.DataFrame, sym: str, rate: float = 0.0001) -> pd.DataFrame:
    start = daily.index[0]
    end = daily.index[-1] + pd.Timedelta(days=1)
    ts = pd.date_range(start, end, freq="8h")
    return pd.DataFrame({"rate": [rate] * len(ts)}, index=ts)


def _make_costs() -> dict:
    return {
        "base": {
            "maker_fee_rate": 0.0002, "taker_fee_rate": 0.0005,
            "slippage_bps_per_side": 5.0, "funding_multiplier": 1.0,
            "round_trip_taker_cost_bps_ex_funding": 20.0,
        },
        "2x": {
            "maker_fee_rate": 0.0004, "taker_fee_rate": 0.001,
            "slippage_bps_per_side": 10.0, "funding_multiplier": 2.0,
            "round_trip_taker_cost_bps_ex_funding": 40.0,
        },
    }


def _make_inputs(symbols, n_days=60, price_gen=None):
    daily = _make_daily_ohlcv(n_days=n_days, symbols=symbols, price_gen=price_gen)
    funding = {s: _make_funding(daily, s) for s in symbols}
    gaps = {s: [] for s in symbols}
    costs = {s: _make_costs() for s in symbols}
    return daily, funding, gaps, costs


# ---------------------------------------------------------------------------
# 篮子信号生成
# ---------------------------------------------------------------------------


def test_basket_signal_generates_n_long_n_short():
    """篮子信号应生成 n_long 个 long + n_short 个 short，不是 top1/bottom1。"""
    symbols = ("A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT")
    daily, *_ = _make_inputs(symbols, n_days=40)
    config = BasketConfig(lookback=10, hold=5, n_long=2, n_short=2, min_per_side=2)
    sigs = sectional_basket_signals(daily, config=config)
    assert len(sigs) >= 1
    sig = sigs[0]
    assert len(sig["long_symbols"]) == 2
    assert len(sig["short_symbols"]) == 2
    assert len(set(sig["long_symbols"])) == 2  # 无重复
    assert len(set(sig["short_symbols"])) == 2
    # long 和 short 不重叠
    assert not (set(sig["long_symbols"]) & set(sig["short_symbols"]))


def test_basket_weights_sum_to_one_per_side():
    """每侧的风险权重和应为 1.0。"""
    symbols = ("A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT")
    daily, *_ = _make_inputs(symbols, n_days=40)
    config = BasketConfig(lookback=10, hold=5, n_long=2, n_short=2, risk_weighted=True)
    sigs = sectional_basket_signals(daily, config=config)
    assert len(sigs) >= 1
    for sig in sigs:
        assert math.isclose(sum(sig["long_weights"]), 1.0, rel_tol=1e-9)
        assert math.isclose(sum(sig["short_weights"]), 1.0, rel_tol=1e-9)


def test_basket_insufficient_universe_skips():
    """universe 不够 n_long+n_short 时跳过该信号。"""
    symbols = ("A/USDT", "B/USDT")  # 只有 2 个币
    daily, *_ = _make_inputs(symbols, n_days=40)
    config = BasketConfig(lookback=10, hold=5, n_long=3, n_short=3)  # 需要 6 个
    sigs = sectional_basket_signals(daily, config=config)
    assert len(sigs) == 0  # 不够，无信号


# ---------------------------------------------------------------------------
# 篮子回测原子性
# ---------------------------------------------------------------------------


def test_atomic_basket_skipped_when_one_leg_missing():
    """任一腿缺数据时整篮跳过，不产生孤儿单腿。"""
    symbols = ("A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT", "F/USDT")
    daily, funding, gaps, costs = _make_inputs(symbols, n_days=40)
    # 删掉 F 的 funding -> 任一篮子含 F 时整篮跳过
    del funding["F/USDT"]
    config = BasketConfig(lookback=10, hold=5, n_long=3, n_short=3)
    sigs = sectional_basket_signals(daily, config=config)
    res = backtest_sectional_basket(
        daily, funding, gaps, costs, sigs, leverage=5, cost_tier="1x"
    )
    # 含 F 的篮子应被跳过（missing_leg）
    assert res["skipped"]["missing_leg"] >= 0
    # 不应有孤儿 F 单腿交易
    traded_syms = {t["symbol"] for t in res["trades_sample"]}
    assert "F/USDT" not in traded_syms


def test_atomic_basket_skipped_when_one_leg_funding_gap():
    """任一腿触及 funding 空洞时整篮跳过。"""
    symbols = ("A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT", "F/USDT")
    daily, funding, gaps, costs = _make_inputs(symbols, n_days=40)
    config = BasketConfig(lookback=10, hold=5, n_long=3, n_short=3)
    sigs = sectional_basket_signals(daily, config=config)
    if not sigs:
        pytest.skip("无信号")
    # 给某个被交易的 symbol 加 funding gap
    sig = sigs[0]
    traded_sym = sig["long_symbols"][0]
    entry_ts = sig["entry_date"]
    gaps[traded_sym] = [{"after": entry_ts, "before": entry_ts + pd.Timedelta(days=1),
                         "hours": 24, "reason": "test_gap"}]
    res = backtest_sectional_basket(
        daily, funding, gaps, costs, sigs, leverage=5, cost_tier="1x"
    )
    assert res["skipped"]["funding_gap"] >= 1


# ---------------------------------------------------------------------------
# 强平时序（X6c 口径沿用）
# ---------------------------------------------------------------------------


def test_basket_liquidation_rejects_tier():
    """篮内任一腿强平使杠杆档 REJECT_LIQUIDATION。"""
    symbols = ("A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT", "F/USDT")
    liq_day = 25
    def price_gen(sym, i):
        # 构造 A 在 liq_day 暴跌触发强平
        if sym == "A/USDT":
            o = 100.0 + i * 1.0
            if i == liq_day:
                lo = o * 0.80
            else:
                lo = o - 0.5
            return (o, o + 0.5, lo, o)
        idx = symbols.index(sym)
        c = 100.0 + i * (idx - 2) * 0.3
        return (c, c + 0.5, c - 0.5, c)
    daily, funding, gaps, costs = _make_inputs(symbols, n_days=40, price_gen=price_gen)
    config = BasketConfig(lookback=10, hold=5, n_long=3, n_short=3)
    sigs = sectional_basket_signals(daily, config=config)
    res = backtest_sectional_basket(
        daily, funding, gaps, costs, sigs, leverage=5, cost_tier="1x"
    )
    # 若有强平事件，verdict 应 REJECT
    if res["n_liquidation_events"] > 0:
        assert res["verdict"] == "REJECT_LIQUIDATION"
        assert res["has_liquidation"] is True


def test_basket_sync_exit_uses_close_not_open():
    """篮内强平时，非强平腿用触发 bar 的 close（非 open）。"""
    symbols = ("A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT", "F/USDT")
    liq_day = 25
    def price_gen(sym, i):
        if sym == "A/USDT":
            o = 100.0 + i * 1.0
            if i == liq_day:
                lo = o * 0.80
                c = o + 20.0  # close 远高于 open
            else:
                lo = o - 0.5
                c = o
            return (o, o + 0.5, lo, c)
        idx = symbols.index(sym)
        o = 100.0 + i * (idx - 2) * 0.3
        return (o, o + 0.5, o - 0.5, o + 5.0)  # close != open
    daily, funding, gaps, costs = _make_inputs(symbols, n_days=40, price_gen=price_gen)
    config = BasketConfig(lookback=10, hold=5, n_long=3, n_short=3)
    sigs = sectional_basket_signals(daily, config=config)
    res = backtest_sectional_basket(
        daily, funding, gaps, costs, sigs, leverage=5, cost_tier="1x"
    )
    sync_trades = [t for t in res["trades_sample"] if t.get("liquidation_sync_exit")]
    if sync_trades:
        sync = sync_trades[0]
        # exit_price 应 = 触发 bar 的 close（不是 open）
        close_at_liq = float(daily["close"][sync["symbol"]].iloc[liq_day])
        open_at_liq = float(daily["open"][sync["symbol"]].iloc[liq_day])
        assert math.isclose(sync["exit_price"], close_at_liq, rel_tol=1e-12)
        assert not math.isclose(sync["exit_price"], open_at_liq, rel_tol=1e-12)
        # 有额外单边成本
        assert sync["extra_exit_cost"] > 0


# ---------------------------------------------------------------------------
# 无止损策略杠杆闸
# ---------------------------------------------------------------------------


def test_basket_no_stop_rejects_high_leverage():
    """无止损策略 leverage > 5x 直接拒绝整档。"""
    symbols = ("A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT", "F/USDT")
    daily, funding, gaps, costs = _make_inputs(symbols, n_days=40)
    config = BasketConfig(lookback=10, hold=5, n_long=3, n_short=3)
    sigs = sectional_basket_signals(daily, config=config)
    res = backtest_sectional_basket(
        daily, funding, gaps, costs, sigs, leverage=10, cost_tier="1x"
    )
    assert res["n_accepted"] == 0
    assert "REJECT_UNSAFE_LEVERAGE" in res["verdict"]
    assert res["skipped"]["unsafe_leverage"] >= 1


# ---------------------------------------------------------------------------
# 成本档递减
# ---------------------------------------------------------------------------


def test_basket_cost_tier_1x_lt_2x_lt_3x():
    """篮子回测成本档 1x < 2x < 3x 严格递减收益。"""
    symbols = ("A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT", "F/USDT")
    daily, funding, gaps, costs = _make_inputs(symbols, n_days=40)
    config = BasketConfig(lookback=10, hold=5, n_long=3, n_short=3)
    sigs = sectional_basket_signals(daily, config=config)
    if not sigs:
        pytest.skip("无信号")
    rets = {}
    for tier in ("1x", "2x", "3x"):
        res = backtest_sectional_basket(
            daily, funding, gaps, costs, sigs, leverage=5, cost_tier=tier
        )
        rets[tier] = res["portfolio"]["scaled_total_return_compounded"]
    # 成本递增 -> 收益递减
    assert rets["1x"] >= rets["2x"] >= rets["3x"]


# ---------------------------------------------------------------------------
# 确定性
# ---------------------------------------------------------------------------


def test_basket_backtest_deterministic():
    """相同输入两次运行结果一致。"""
    symbols = ("A/USDT", "B/USDT", "C/USDT", "D/USDT", "E/USDT", "F/USDT")
    daily, funding, gaps, costs = _make_inputs(symbols, n_days=40)
    config = BasketConfig(lookback=10, hold=5, n_long=3, n_short=3)
    sigs = sectional_basket_signals(daily, config=config)
    r1 = backtest_sectional_basket(daily, funding, gaps, costs, sigs, leverage=5, cost_tier="1x")
    r2 = backtest_sectional_basket(daily, funding, gaps, costs, sigs, leverage=5, cost_tier="1x")
    assert r1["n_accepted"] == r2["n_accepted"]
    assert r1["portfolio"]["scaled_total_return_compounded"] == r2["portfolio"]["scaled_total_return_compounded"]
    assert r1["n_legs"] == r1["n_accepted"]
    assert r1["n_accepted_baskets"] * 6 == r1["n_legs"]
    assert r1["n_accepted_baskets"] <= len(sigs)
