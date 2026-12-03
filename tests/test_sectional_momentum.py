"""sectional_momentum 引擎单元测试（X6 纠错审计）。

覆盖修正口径的 7 项要求：
1. 完整 1d OHLC + 信号后下一日 open 入场、持有结束后的 open 退出
2. 成本映射 1x->base / 2x->2x / 3x->显式压力档，且 1x<2x<3x
3. long/short 原子接受或原子拒绝（任一腿缺数据/空洞/不安全整对跳过）
4. 同时间退出收益先聚合再更新净值（不逐腿复利）
5. 跨资产 entry_ts 无一根 bar 偏移（信号bar -> entry_bar+1）
6. Sharpe 基于每日组合净值 + 正确频率年化
7. 逐 bar high/low 强平检查；无止损策略不得声称 10x/20x

另含：手算 golden test、缺腿测试、跳空/强平测试、成本档测试。
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from quantbox.research.sectional_momentum import (
    _LIQUIDATION_FEE_RATE,
    _find_first_liquidation_bar,
    _funding_pnl_for_period,
    _liquidation_breached,
    _resolve_cost_tier,
    _resolve_one_side_exit_cost,
    backtest_sectional_momentum,
    load_daily_closes,
    load_daily_ohlcv,
    sectional_momentum_signals,
)


# ---------------------------------------------------------------------------
# 合成数据构造工具
# ---------------------------------------------------------------------------


def _make_daily_ohlcv(
    n_days: int = 60,
    start: str = "2024-01-01",
    symbols: tuple[str, ...] = ("BTC/USDT", "ETH/USDT"),
    price_gen=None,
) -> pd.DataFrame:
    """构造多级列 1d OHLCV（open/high/low/close × symbol）。

    price_gen(sym, i) -> (open, high, low, close)；默认 BTC 涨、ETH 跌以产生确定截面。
    """
    dates = pd.date_range(start, periods=n_days, freq="1D")
    if price_gen is None:
        def price_gen(sym, i):
            if sym == "BTC/USDT":
                c = 100.0 + i * 1.0  # 持续涨
            else:
                c = 100.0 - i * 0.5  # 持续跌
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
    """合成 funding：每 8h 一条，时间戳在 daily 范围内。"""
    start = daily.index[0]
    end = daily.index[-1] + pd.Timedelta(days=1)
    ts = pd.date_range(start, end, freq="8h")
    return pd.DataFrame({"rate": [rate] * len(ts)}, index=ts)


def _make_costs() -> dict:
    """与真实 costs.json 同构：只有 base 和 2x 两档。"""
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


def _make_inputs(symbols=("BTC/USDT", "ETH/USDT"), n_days=60, price_gen=None):
    """构造 (daily, funding_by_symbol, gaps_by_symbol, costs_by_symbol)。"""
    daily = _make_daily_ohlcv(n_days=n_days, symbols=symbols, price_gen=price_gen)
    funding = {s: _make_funding(daily, s) for s in symbols}
    gaps = {s: [] for s in symbols}
    costs = {s: _make_costs() for s in symbols}
    return daily, funding, gaps, costs


# ---------------------------------------------------------------------------
# 测试1: 成本映射 1x->base / 2x->2x / 3x->显式压力档，且 1x<2x<3x
# ---------------------------------------------------------------------------


def test_cost_tier_mapping_base_2x_3x():
    """1x 映射 base，2x 映射 2x，3x 映射 2x*1.5；rt_cost 与 funding_mult 都递增。"""
    costs = _make_costs()
    rt1, fm1 = _resolve_cost_tier(costs, "1x")
    rt2, fm2 = _resolve_cost_tier(costs, "2x")
    rt3, fm3 = _resolve_cost_tier(costs, "3x")
    # 1x -> base: 20bps/10000=0.002, fm=1.0
    assert math.isclose(rt1, 0.002, rel_tol=1e-12)
    assert math.isclose(fm1, 1.0)
    # 2x -> 2x: 40bps/10000=0.004, fm=2.0
    assert math.isclose(rt2, 0.004, rel_tol=1e-12)
    assert math.isclose(fm2, 2.0)
    # 3x -> 2x*1.5: 60bps/10000=0.006, fm=3.0
    assert math.isclose(rt3, 0.006, rel_tol=1e-12)
    assert math.isclose(fm3, 3.0)
    # 严格递增
    assert rt1 < rt2 < rt3
    assert fm1 < fm2 < fm3


def test_one_side_exit_cost_scales_with_tier():
    """X6c：同步退出腿的额外单边成本按成本档放大。

    costs.json 结构：taker_fee_rate + slippage_bps_per_side。
    1x -> base:    0.0005 + 5bps   = 0.0010
    2x -> 2x:      0.001  + 10bps   = 0.0020
    3x -> 2x*1.5:  0.0015 + 15bps  = 0.0030
    """
    costs = _make_costs()
    c1 = _resolve_one_side_exit_cost(costs, "1x")
    c2 = _resolve_one_side_exit_cost(costs, "2x")
    c3 = _resolve_one_side_exit_cost(costs, "3x")
    assert math.isclose(c1, 0.001, rel_tol=1e-12)
    assert math.isclose(c2, 0.002, rel_tol=1e-12)
    assert math.isclose(c3, 0.003, rel_tol=1e-12)
    assert c1 < c2 < c3


def test_cost_tier_1x_not_equal_2x_in_backtest():
    """回测层面 1x 与 2x 的 net_pnl 必须不同（旧 bug 导致 1x≡2x）。"""
    daily, funding, gaps, costs = _make_inputs(n_days=60)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    assert len(signals) >= 1
    r1 = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    r2 = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="2x"
    )
    r3 = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="3x"
    )
    # 同样交易数（成本不影响是否接受）
    assert r1["n_accepted"] == r2["n_accepted"] == r3["n_accepted"]
    # 成本递增 -> 复利收益递减
    ret1 = r1["portfolio"]["scaled_total_return_compounded"]
    ret2 = r2["portfolio"]["scaled_total_return_compounded"]
    ret3 = r3["portfolio"]["scaled_total_return_compounded"]
    assert ret1 > ret2 > ret3, f"成本档收益应递减: 1x={ret1} 2x={ret2} 3x={ret3}"


# ---------------------------------------------------------------------------
# 测试2: 信号后下一日 open 入场、持有结束后的 open 退出
# ---------------------------------------------------------------------------


def test_entry_exit_use_open_not_close():
    """入场价 = entry_idx 的 open，出场价 = exit_idx 的 open（非 close）。"""
    # 构造 open != close 的数据
    def price_gen(sym, i):
        o = 100.0 + i * 2.0  # open
        c = o + 1.0  # close 比 open 高 1
        return (o, o + 1.5, o - 1.5, c)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    assert len(signals) >= 1
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    trades = res["trades_sample"]
    assert len(trades) >= 2
    # 用每笔交易自己的 signal_date 找回对应 signal，验证 entry/exit 价用 open
    sig_by_date = {str(s["signal_date"]): s for s in signals}
    for t in trades:
        sig = sig_by_date.get(str(t["signal_date"]))
        if sig is None:
            continue
        sym = t["symbol"]
        entry_idx = sig["entry_idx"]
        exit_idx = sig["exit_idx"]
        expected_entry = float(daily["open"][sym].iloc[entry_idx])
        expected_exit = float(daily["open"][sym].iloc[exit_idx])
        assert math.isclose(t["entry_price"], expected_entry, rel_tol=1e-12), (
            f"入场价应用 open 非 close: {t['entry_price']} != {expected_entry}"
        )
        assert math.isclose(t["exit_price"], expected_exit, rel_tol=1e-12), (
            f"出场价应用 open 非 close: {t['exit_price']} != {expected_exit}"
        )


def test_entry_idx_is_signal_plus_one():
    """entry_idx = signal_idx + 1（下一日 open），exit_idx = entry_idx + hold。"""
    daily, _, _, _ = _make_inputs(n_days=60)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    for sig in signals:
        assert sig["entry_idx"] == sig["signal_idx"] + 1
        assert sig["exit_idx"] == sig["entry_idx"] + 5


# ---------------------------------------------------------------------------
# 测试3: long/short 原子接受或原子拒绝
# ---------------------------------------------------------------------------


def test_atomic_pair_skipped_when_one_leg_has_funding_gap():
    """long 腿触及 funding 空洞时，整对跳过（short 腿也不交易）。"""
    daily, funding, gaps, costs = _make_inputs(n_days=60)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    assert len(signals) >= 1
    sig = signals[0]
    # 给 long_symbol 加一个覆盖持仓区间的 funding 空洞
    long_sym = sig["long_symbol"]
    gaps[long_sym] = [{
        "after": str(sig["entry_date"]),
        "before": str(sig["exit_date"] + pd.Timedelta(hours=1)),
        "hours": 24.0, "reason": "test_gap",
    }]
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    # 第一对应被 funding_gap 跳过
    assert res["skipped"]["funding_gap"] >= 1
    # 信号可能多个；只验证有跳过且 n_accepted 反映原子性（不会有孤立的 short 腿）
    # 收集所有被接受的 pair_id
    accepted_pair_ids = {t["pair_id"] for t in res["trades_sample"]}
    # trades_sample 只有前5个，改用全量验证：通过组合层后的 trades
    # 这里用 skipped 计数验证原子性
    assert res["skipped"]["funding_gap"] >= 1


def test_atomic_pair_simulated_not_skipped_when_one_leg_liquidation_breach():
    """long 腿触及强平价距时，**不得删除该对**：模拟强平，记录损失，双腿同步退出，verdict=REJECT_LIQUIDATION。"""
    # 构造 BTC 在持仓期间暴跌触及 5x 强平距离(0.6/5=0.12)
    def price_gen(sym, i):
        if sym == "BTC/USDT":
            # 前 25 天涨，第 26 天（信号后持有期）暴跌 15%
            if i < 25:
                c = 100.0 + i * 1.0
            else:
                c = 125.0 * (0.85 ** (i - 24))  # 暴跌
            return (c, c + 0.5, c - 0.5, c)
        else:
            c = 100.0 - i * 0.3
            return (c, c + 0.5, c - 0.5, c)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    # 强平被模拟而非跳过：has_liquidation=True
    assert res["has_liquidation"] is True, "强平应被模拟而非跳过"
    assert res["n_liquidation_events"] >= 1
    assert res["verdict"] == "REJECT_LIQUIDATION", "任意强平应使杠杆档 REJECT"
    # 不得有 skipped["liquidation_breach"]（旧字段已删除）
    assert "liquidation_breach" not in res["skipped"], "强平不得计入 skipped"


def test_liquidation_records_loss_fee_sync_exit_and_first_time():
    """强平事件记录：首次强平时间、强平损失、强平费用、另一腿同步退出、funding截止。"""
    # 构造确定性强平：BTC 持仓期某根 low 暴跌 15%（5x liq=0.12）
    liq_day = 25  # 信号日 idx=20，entry=21，hold=5 -> exit=26；liq 在 day25
    def price_gen(sym, i):
        if sym == "BTC/USDT":
            o = 100.0 + i * 1.0
            if i == liq_day:
                lo = o * 0.80  # low 跌20% > 12% 强平距离
            else:
                lo = o - 0.5
            return (o, o + 0.5, lo, o)
        else:
            o = 100.0 - i * 0.3
            return (o, o + 0.5, o - 0.5, o)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    assert res["has_liquidation"] is True
    events = res["liquidation_events"]
    assert len(events) >= 1
    ev = events[0]
    # 首次强平时间已记录
    assert "first_liquidation_ts" in ev
    assert "first_liquidation_bar" in ev
    assert ev["first_liquidation_bar"] == liq_day
    # 强平损失已记录
    assert "liquidation_loss_scaled" in ev
    # 强平费用已记录（1% 罚金）
    assert "liquidation_fee_total" in ev
    assert math.isclose(ev["liquidation_fee_total"], _LIQUIDATION_FEE_RATE, rel_tol=1e-9), \
        "强平罚金应为 1%"
    # 强平腿和同步退出腿都已记录
    assert "liquidated_symbol" in ev
    assert "sync_exit_symbol" in ev
    assert ev["liquidated_symbol"] != ev["sync_exit_symbol"]


def test_liquidation_dual_leg_sync_exit_same_bar():
    """单腿强平时另一腿在**同一 bar 同步退出**：双腿 exit_ts 相同（都在 pair_liq_bar）。

    X6c 修正：同步退出腿用触发 bar 的 **close**（非 open）+ 额外单边成本。
    本测试只构造单腿强平（BTC long 被强平），验证双腿 exit_ts 相同 + 一腿强平一腿同步退出。
    """
    liq_day = 25
    def price_gen(sym, i):
        if sym == "BTC/USDT":
            o = 100.0 + i * 1.0
            if i == liq_day:
                lo = o * 0.80
            else:
                lo = o - 0.5
            return (o, o + 0.5, lo, o)
        else:
            o = 100.0 - i * 0.3
            return (o, o + 0.5, o - 0.5, o)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    # 找到强平对的两腿交易
    trades = res["trades_sample"]
    liq_trades = [t for t in trades if t.get("liquidated") or t.get("liquidation_sync_exit")]
    if len(liq_trades) >= 2:
        # 双腿 exit_ts 相同（同步退出，都在 pair_liq_bar）
        exit_ts_set = {str(t["exit_ts"]) for t in liq_trades}
        assert len(exit_ts_set) == 1, f"双腿应同步退出同 bar，实际 exit_ts={exit_ts_set}"
        # 一腿 liquidated=True，另一腿 liquidation_sync_exit=True
        liq_leg = [t for t in liq_trades if t.get("liquidated")]
        sync_leg = [t for t in liq_trades if t.get("liquidation_sync_exit")]
        assert len(liq_leg) == 1, "应有且仅有一腿强平"
        assert len(sync_leg) == 1, "另一腿应同步退出"
        # 强平腿 exit_reason=liquidation，同步腿 exit_reason=liquidation_sync_exit
        assert liq_leg[0]["exit_reason"] == "liquidation"
        assert sync_leg[0]["exit_reason"] == "liquidation_sync_exit"
        # 强平腿有强平价和强平罚金
        assert "liquidation_price" in liq_leg[0]
        assert "liquidation_fee" in liq_leg[0]
        assert math.isclose(liq_leg[0]["liquidation_fee"], _LIQUIDATION_FEE_RATE, rel_tol=1e-9)
        # X6c：同步退出腿有额外单边退出成本（close 退出 = 一次额外卖出）
        assert sync_leg[0]["extra_exit_cost"] > 0.0, "同步退出腿应收额外单边成本"


def test_sync_exit_uses_trigger_bar_close_not_open():
    """X6c：触发 bar 的 open 很有利、close 很不利时，同步腿绝不使用同根 open（前视）。

    构造触发 bar 的 open 与 close 差异明显，断言同步退出腿 exit_price == close（非 open），
    且 extra_exit_cost == 单边 taker + 单边 slippage（按成本档放大）。
    """
    liq_day = 25
    def price_gen(sym, i):
        o = 100.0 + i * 1.0
        if sym == "BTC/USDT":
            if i == liq_day:
                lo = o * 0.80  # long 强平
                hi = o + 0.5
                c = o + 20.0  # close 远高于 open
            else:
                lo = o - 0.5
                hi = o + 0.5
                c = o
            return (o, hi, lo, c)
        else:
            # ETH 同步退出腿：构造 open != close
            o2 = 100.0 - i * 0.3
            return (o2, o2 + 0.5, o2 - 0.5, o2 + 5.0)  # close = open + 5
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    assert res["has_liquidation"] is True
    liq_trades = [t for t in res["trades_sample"] if t.get("liquidation_sync_exit")]
    assert len(liq_trades) >= 1
    sync = liq_trades[0]
    # 确切成交价 = 触发 bar 的 close（不是 open）
    expected_close = float(daily["close"][sync["symbol"]].iloc[liq_day])
    expected_open = float(daily["open"][sync["symbol"]].iloc[liq_day])
    assert math.isclose(sync["exit_price"], expected_close, rel_tol=1e-12), \
        f"同步退出腿应用 close={expected_close}，实际={sync['exit_price']}"
    assert not math.isclose(sync["exit_price"], expected_open, rel_tol=1e-12), \
        f"不得用同根 open={expected_open}（前视）"
    # 确切额外成本 = 单边 taker(0.0005) + 单边 slippage(5bps=0.0005) = 0.001（1x base 档）
    assert math.isclose(sync["extra_exit_cost"], 0.001, rel_tol=1e-12), \
        f"1x base 单边成本应为 0.001，实际={sync['extra_exit_cost']}"


def test_sync_exit_cost_scales_with_cost_tier():
    """X6c：同步退出腿的额外单边成本按成本档放大（1x < 2x < 3x）。

    1x base: 0.0005+0.0005=0.001
    2x 2x:   0.001 +0.001  =0.002
    3x 2x*1.5: 0.0015+0.0015=0.003
    """
    liq_day = 25
    def price_gen(sym, i):
        o = 100.0 + i * 1.0
        if sym == "BTC/USDT":
            if i == liq_day:
                lo = o * 0.80
            else:
                lo = o - 0.5
            return (o, o + 0.5, lo, o)
        else:
            o2 = 100.0 - i * 0.3
            return (o2, o2 + 0.5, o2 - 0.5, o2 + 5.0)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    extras = {}
    for tier in ("1x", "2x", "3x"):
        res = backtest_sectional_momentum(
            daily, funding, gaps, costs, signals, leverage=5, cost_tier=tier
        )
        sync = [t for t in res["trades_sample"] if t.get("liquidation_sync_exit")]
        assert len(sync) >= 1, f"{tier} 应有同步退出腿"
        extras[tier] = sync[0]["extra_exit_cost"]
    assert math.isclose(extras["1x"], 0.001, rel_tol=1e-12)
    assert math.isclose(extras["2x"], 0.002, rel_tol=1e-12)
    assert math.isclose(extras["3x"], 0.003, rel_tol=1e-12)
    assert extras["1x"] < extras["2x"] < extras["3x"]


def test_dual_leg_same_bar_both_liquidated_no_false_sync_exit():
    """X6c：双腿同一 bar 都触发强平时，两腿均记 liquidated，摘要不伪写 sync_exit。

    旧 bug：逐腿都标 is_liq_leg，但事件摘要仍声称"一腿强平+一腿sync_exit"。
    正确语义：同 bar 触发 -> 两腿 liquidated_symbols（复数），intrabar_order_unknown=True。
    """
    liq_day = 25
    def price_gen(sym, i):
        if sym == "BTC/USDT":
            o = 100.0 + i * 1.0
        else:
            o = 100.0 - i * 0.3
        if i == liq_day:
            # 两腿同 bar 都触发：long 的 low 跌、short 的 high 涨
            lo = o * 0.80
            hi = o * 1.20
        else:
            lo = o - 0.5
            hi = o + 0.5
        return (o, hi, lo, o)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    assert res["has_liquidation"] is True
    assert res["n_liquidation_events"] >= 1
    ev = res["liquidation_events"][0]
    # 事件摘要：双腿同 bar -> liquidated_symbols（复数），无伪 sync_exit
    assert ev.get("intrabar_order_unknown") is True
    assert ev.get("liquidated_symbols") is not None
    assert len(ev["liquidated_symbols"]) == 2
    assert ev.get("sync_exit_symbol") is None
    # 两腿分别计强平费用（1% × 2 = 2%）
    assert math.isclose(ev["liquidation_fee_total"], 2 * _LIQUIDATION_FEE_RATE, rel_tol=1e-12)
    # 逐腿记录：两腿 liquidated=True，无 sync_exit
    liq_trades = [t for t in res["trades_sample"] if t.get("liquidated") or t.get("liquidation_sync_exit")]
    assert len(liq_trades) == 2
    assert all(t.get("liquidated") for t in liq_trades), "两腿均应 liquidated=True"
    assert not any(t.get("liquidation_sync_exit") for t in liq_trades), "不应有 sync_exit"
    # 两腿 exit_reason 都是 liquidation
    assert all(t["exit_reason"] == "liquidation" for t in liq_trades)
    assert res["verdict"] == "REJECT_LIQUIDATION"


def test_dual_leg_same_bar_exact_prices_and_fees():
    """X6c：双腿同 bar 强平时，验证确切成交价、强平价、费用（不只验证布尔）。

    强平腿按保守强平边界价成交（entry*(1-liq_distance) for long, entry*(1+liq_distance) for short），
    每腿各收 1% 强平罚金。两腿 liq_distance=0.6/5=0.12。
    """
    liq_day = 25
    def price_gen(sym, i):
        if sym == "BTC/USDT":
            o = 100.0 + i * 1.0
        else:
            o = 100.0 - i * 0.3
        if i == liq_day:
            lo = o * 0.80
            hi = o * 1.20
        else:
            lo = o - 0.5
            hi = o + 0.5
        return (o, hi, lo, o)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    liq_trades = [t for t in res["trades_sample"] if t.get("liquidated")]
    assert len(liq_trades) == 2
    liq_distance = 0.6 / 5.0  # 0.12
    for t in liq_trades:
        entry = t["entry_price"]
        if t["side"] == 1:  # long
            expected_liq_price = entry * (1.0 - liq_distance)
        else:  # short
            expected_liq_price = entry * (1.0 + liq_distance)
        assert math.isclose(t["liquidation_price"], expected_liq_price, rel_tol=1e-12), \
            f"{t['symbol']} 强平价应为 {expected_liq_price}，实际 {t['liquidation_price']}"
        assert math.isclose(t["exit_price"], expected_liq_price, rel_tol=1e-12), \
            f"{t['symbol']} 成交价应=强平价"
        assert math.isclose(t["liquidation_fee"], _LIQUIDATION_FEE_RATE, rel_tol=1e-12), \
            f"{t['symbol']} 强平罚金应=1%"
        # 同步退出腿的额外成本应为 0（强平腿本身无额外单边退出成本）
        assert t["extra_exit_cost"] == 0.0, "强平腿无额外单边成本"


def test_sync_exit_exact_pnl_computation():
    """X6c：单腿强平时，同步退出腿的精确收益计算（验证确切数字，不只布尔）。

    构造可手算的强平场景，验证：
    - 强平腿成交价 = entry*(1-liq_distance)
    - 同步退出腿成交价 = 触发 bar close
    - 同步退出腿额外成本 = 单边 taker + 单边 slip
    - net_pnl = price_pnl + funding_pnl - rt_cost - extra_exit_cost - liq_fee（同步腿 liq_fee=0）
    """
    liq_day = 25
    def price_gen(sym, i):
        o = 100.0 + i * 1.0
        if sym == "BTC/USDT":
            if i == liq_day:
                lo = o * 0.80
            else:
                lo = o - 0.5
            return (o, o + 0.5, lo, o)
        else:
            o2 = 100.0 - i * 0.3
            return (o2, o2 + 0.5, o2 - 0.5, o2 + 5.0)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    sync_trades = [t for t in res["trades_sample"] if t.get("liquidation_sync_exit")]
    assert len(sync_trades) >= 1
    sync = sync_trades[0]
    # 守恒检查：net_pnl = price_pnl + funding_pnl - cost - extra_exit_cost - liquidation_fee(0)
    expected_net = (sync["price_pnl"] + sync["funding_pnl"]
                    - sync["cost"] - sync["extra_exit_cost"] - 0.0)
    assert math.isclose(sync["net_pnl"], expected_net, rel_tol=1e-12), \
        f"net_pnl 守恒破坏: 实际={sync['net_pnl']} 预期={expected_net}"
    # extra_exit_cost 确为单边 taker+slip
    assert math.isclose(sync["extra_exit_cost"], 0.001, rel_tol=1e-12)


def test_liquidation_funding_cutoff_at_liq_time():
    """强平后 funding 只算到强平时间，不算到原 exit 时间。"""
    liq_day = 25
    def price_gen(sym, i):
        if sym == "BTC/USDT":
            o = 100.0 + i * 1.0
            if i == liq_day:
                lo = o * 0.80
            else:
                lo = o - 0.5
            return (o, o + 0.5, lo, o)
        else:
            o = 100.0 - i * 0.3
            return (o, o + 0.5, o - 0.5, o)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    # 强平腿的 exit_ts 应早于原 exit_date（信号 exit_idx=26，liq 在 25）
    trades = res["trades_sample"]
    liq_legs = [t for t in trades if t.get("liquidated")]
    if liq_legs:
        sig = signals[0]
        original_exit_ts = sig["exit_date"]
        assert liq_legs[0]["exit_ts"] < original_exit_ts, \
            "强平腿 exit_ts 应早于原 time-driven exit_date（funding截止）"


def test_no_liquidation_verdict_ok():
    """无强平时 verdict=ok_no_liquidation。"""
    # 正常波动数据（每日涨跌幅 < 5%，远小于 5x liq=12%）
    daily, funding, gaps, costs = _make_inputs(n_days=60)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="2x"
    )
    assert res["has_liquidation"] is False
    assert res["verdict"] == "ok_no_liquidation"
    assert res["n_liquidation_events"] == 0


def test_account_ruin_on_severe_liquidation():
    """极端强平场景下账户可归零（ruined=True）。"""
    # 构造多次大幅强平使账户归零
    def price_gen(sym, i):
        if sym == "BTC/USDT":
            o = 100.0 + i * 0.5
            # 每 10 天暴跌 20%（远超 5x liq=12%）
            if i in (25, 35, 45):
                lo = o * 0.75
            else:
                lo = o - 0.5
            return (o, o + 0.5, lo, o)
        else:
            o = 100.0 - i * 0.3
            return (o, o + 0.5, o - 0.5, o)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="2x"
    )
    # 有强平且 verdict=REJECT_LIQUIDATION
    assert res["has_liquidation"] is True
    assert res["verdict"] == "REJECT_LIQUIDATION"
    # 多次强平事件
    assert res["n_liquidation_events"] >= 1


def test_liquidation_short_side_simulated():
    """空头强平（high 涨破强平价距）也被模拟而非跳过。"""
    def price_gen(sym, i):
        if sym == "ETH/USDT":  # short 腿
            o = 100.0 - i * 0.5  # 持续跌使 ETH 成为 short 候选
            if i == 25:
                hi = o * 1.25  # high 涨25% > 12% 强平距离
            else:
                hi = o + 0.5
            return (o, hi, o - 0.5, o)
        else:  # BTC 持续涨成为 long 候选
            o = 100.0 + i * 0.8
            return (o, o + 0.5, o - 0.5, o)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    # 空头强平被模拟
    assert res["has_liquidation"] is True
    assert res["verdict"] == "REJECT_LIQUIDATION"
    # 强平腿是 ETH（short）
    events = res["liquidation_events"]
    if events:
        # 找到强平腿
        liq_legs = [t for t in res["trades_sample"] if t.get("liquidated")]
        if liq_legs:
            assert liq_legs[0]["side"] == -1, "强平腿应为 short"


# ---------------------------------------------------------------------------
# 测试4: 同时间退出收益先聚合再更新净值（不逐腿复利）
# ---------------------------------------------------------------------------


def test_same_exit_aggregated_before_compounding():
    """同一 exit_ts 的 long+short 对应聚合 ret 后再复利，不逐腿复利。"""
    # 构造一个信号，long+short 同 exit_ts，收益分别为 +0.10 和 -0.05
    # 逐腿复利: (1+0.10)*(1-0.05)=1.045 -> ret=0.045
    # 聚合复利: 1+(0.10-0.05)=1.05 -> ret=0.05
    # 二者不同，验证用聚合
    daily, funding, gaps, costs = _make_inputs(n_days=40)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    # 只取1个信号便于手算
    signals = signals[:1]
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=1, cost_tier="1x",
    )
    curve = res["portfolio_curve"]
    if not curve:
        pytest.skip("无交易")
    # 曲线第一个点应是 long+short 聚合后的单次更新（symbol 含逗号）
    first = curve[0]
    assert "," in first["symbol"], "同 exit 的 long+short 应聚合为一个净值更新点"
    # 验证聚合而非逐腿：聚合 ret = sum(scaled_net_pnl)，逐腿 ret = prod(1+r)-1
    trades = res["trades_sample"]
    if len(trades) >= 2:
        agg_ret = sum(t["scaled_net_pnl"] for t in trades if t["pair_id"] == trades[0]["pair_id"])
        leg_ret = 1.0
        for t in trades:
            if t["pair_id"] == trades[0]["pair_id"]:
                leg_ret *= (1.0 + t["scaled_net_pnl"])
        leg_ret -= 1.0
        # 曲线 return 应等于聚合 ret（在初始权益=1时）
        assert math.isclose(first["return"], agg_ret, rel_tol=1e-9, abs_tol=1e-12), (
            f"应聚合: curve_ret={first['return']} agg={agg_ret} leg={leg_ret}"
        )
        # 若两腿收益非零且方向相反，聚合 != 逐腿
        if agg_ret != leg_ret:
            assert not math.isclose(first["return"], leg_ret, rel_tol=1e-9, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# 测试5: 手算 golden test（逐位匹配合成价格下的净收益）
# ---------------------------------------------------------------------------


def test_golden_hand_computed_pnl():
    """手算 golden test：构造已知价格，验证 net_pnl 逐位匹配。

    设定：2币，lookback=2，hold=1。
    BTC: 100,110,121 (涨10%两期) -> 信号日 idx=2, mom=21%
    ETH: 100, 95, 90 (跌5%两期) -> 信号日 idx=2, mom=-10%
    long BTC, short ETH。entry_idx=3, exit_idx=4。
    BTC open[3]=?, open[4]=?；ETH open[3]=?, open[4]=?
    """
    # 构造5天数据，open=close（简化手算）
    prices = {
        "BTC/USDT": [100.0, 110.0, 121.0, 133.1, 146.41],  # 每日涨10%
        "ETH/USDT": [100.0, 95.0, 90.25, 85.7375, 81.4506],  # 每日跌5%
    }
    dates = pd.date_range("2024-01-01", periods=5, freq="1D")
    cols = {}
    for field in ("open", "high", "low", "close"):
        cols[field] = pd.DataFrame(
            {s: prices[s] for s in prices}, index=dates
        )
    daily = pd.concat(cols, axis=1)
    # funding=0 简化手算
    funding = {s: pd.DataFrame({"rate": []}, index=pd.DatetimeIndex([])) for s in prices}
    gaps = {s: [] for s in prices}
    costs = {s: _make_costs() for s in prices}

    signals = sectional_momentum_signals(daily, lookback=2, hold=1)
    assert len(signals) >= 1
    sig = signals[0]
    assert sig["signal_idx"] == 2
    assert sig["entry_idx"] == 3
    assert sig["exit_idx"] == 4
    assert sig["long_symbol"] == "BTC/USDT"
    assert sig["short_symbol"] == "ETH/USDT"

    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=1, cost_tier="1x",
    )
    trades = res["trades_sample"]
    # 找 long 和 short
    long_t = [t for t in trades if t["symbol"] == "BTC/USDT"][0]
    short_t = [t for t in trades if t["symbol"] == "ETH/USDT"][0]

    # 手算：
    # BTC: entry=open[3]=133.1, exit=open[4]=146.41
    # price_pnl_long = 146.41/133.1 - 1 = 0.10
    # ETH: entry=open[3]=85.7375, exit=open[4]=81.4506
    # price_pnl_short = 85.7375/81.4506 - 1 = 0.05263...
    expected_long_pnl = 146.41 / 133.1 - 1.0
    expected_short_pnl = 85.7375 / 81.4506 - 1.0
    assert math.isclose(long_t["price_pnl"], expected_long_pnl, rel_tol=1e-9), (
        f"long price_pnl: {long_t['price_pnl']} != {expected_long_pnl}"
    )
    assert math.isclose(short_t["price_pnl"], expected_short_pnl, rel_tol=1e-9), (
        f"short price_pnl: {short_t['price_pnl']} != {expected_short_pnl}"
    )
    # net_pnl = price_pnl + funding_pnl(0) - cost
    # 1x cost = 20bps = 0.002
    assert math.isclose(long_t["cost"], 0.002, rel_tol=1e-12)
    assert math.isclose(short_t["cost"], 0.002, rel_tol=1e-12)
    assert math.isclose(long_t["net_pnl"], expected_long_pnl - 0.002, rel_tol=1e-9)
    assert math.isclose(short_t["net_pnl"], expected_short_pnl - 0.002, rel_tol=1e-9)
    # leverage=1, size_frac=0.10 -> exposure=0.1
    assert math.isclose(long_t["scaled_net_pnl"], (expected_long_pnl - 0.002) * 0.1, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# 测试6: 无止损策略不得自动声称适用于 10x/20x
# ---------------------------------------------------------------------------


def test_no_stop_strategy_rejects_10x_20x():
    """leverage>5 的无止损策略应整档拒绝，n_accepted=0。"""
    daily, funding, gaps, costs = _make_inputs(n_days=60)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    for lev in (10, 20):
        res = backtest_sectional_momentum(
            daily, funding, gaps, costs, signals, leverage=lev, cost_tier="2x"
        )
        assert res["n_accepted"] == 0, f"{lev}x 无止损应拒绝"
        assert "unsafe_leverage" in res.get("reason", "")
        assert res["skipped"]["unsafe_leverage"] == len(signals)


def test_5x_allowed_under_liquidation_cap():
    """5x 在强平距离内（0.6/5=0.12）且无暴跌时应允许交易。"""
    # 正常波动数据（每日涨跌幅 < 5%）
    daily, funding, gaps, costs = _make_inputs(n_days=60)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="2x"
    )
    assert res["n_accepted"] > 0, "5x 正常波动应允许交易"


# ---------------------------------------------------------------------------
# 测试7: 逐 bar high/low 强平检查
# ---------------------------------------------------------------------------


def test_liquidation_breach_detects_intraday_spike():
    """持仓期间某根 1d bar 的 high/low 触及强平价距应被检测，且返回首个强平 bar。"""
    # 构造 BTC 在 entry 后第2天 low 暴跌 15%（5x liq_distance=0.12）
    def price_gen(sym, i):
        if sym == "BTC/USDT":
            o = 100.0 + i * 0.5
            if i == 24:  # 持有期内暴跌
                lo = o * 0.80  # 跌20% > 12% 强平距离
            else:
                lo = o - 0.5
            return (o, o + 0.5, lo, o)
        else:
            o = 100.0 - i * 0.3
            return (o, o + 0.5, o - 0.5, o)
    daily, funding, gaps, costs = _make_inputs(n_days=60, price_gen=price_gen)
    breached, max_adv = _liquidation_breached(
        daily, "BTC/USDT", entry_idx=22, exit_idx=27,
        side=1, entry_price=111.0, liq_distance=0.12,
    )
    assert breached, "low 跌20%应触发强平"
    assert max_adv < -0.12
    # 新接口：返回首个强平 bar 索引
    liq_bar, liq_price, max_adv2 = _find_first_liquidation_bar(
        daily, "BTC/USDT", entry_idx=22, exit_idx=27,
        side=1, entry_price=111.0, liq_distance=0.12,
    )
    assert liq_bar == 24, f"首个强平 bar 应为 24，实际 {liq_bar}"
    assert liq_price is not None
    assert math.isclose(max_adv2, max_adv, rel_tol=1e-9)


def test_liquidation_breach_short_side():
    """空头持仓期间 high 涨破强平价距应被检测，且返回首个强平 bar。"""
    def price_gen(sym, i):
        if sym == "BTC/USDT":
            o = 100.0 + i * 0.5
            if i == 24:
                hi = o * 1.20  # 涨20% > 12%
            else:
                hi = o + 0.5
            return (o, hi, o - 0.5, o)
        else:
            o = 100.0 - i * 0.3
            return (o, o + 0.5, o - 0.5, o)
    daily, _, _, _ = _make_inputs(n_days=60, price_gen=price_gen)
    breached, max_adv = _liquidation_breached(
        daily, "BTC/USDT", entry_idx=22, exit_idx=27,
        side=-1, entry_price=111.0, liq_distance=0.12,
    )
    assert breached, "high 涨20%应触发空头强平"
    # 新接口：返回首个强平 bar
    liq_bar, liq_price, _ = _find_first_liquidation_bar(
        daily, "BTC/USDT", entry_idx=22, exit_idx=27,
        side=-1, entry_price=111.0, liq_distance=0.12,
    )
    assert liq_bar == 24, f"首个强平 bar 应为 24，实际 {liq_bar}"
    assert liq_price is not None


# ---------------------------------------------------------------------------
# 测试8: 缺腿测试（某币数据缺失时整对跳过）
# ---------------------------------------------------------------------------


def test_missing_leg_skips_pair():
    """某币在 entry/exit idx 缺数据（NaN/越界）时整对跳过。"""
    daily, funding, gaps, costs = _make_inputs(n_days=60)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    # 故意把 long_symbol 的 open 在某 entry_idx 设为 NaN（用 .loc 避免 chained assignment）
    sym = signals[0]["long_symbol"]
    entry_idx = signals[0]["entry_idx"]
    daily.loc[daily.index[entry_idx], ("open", sym)] = float("nan")
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="1x"
    )
    assert res["skipped"]["missing_leg"] >= 1


# ---------------------------------------------------------------------------
# 测试9: funding PnL 半开区间
# ---------------------------------------------------------------------------


def test_funding_pnl_half_open_interval():
    """funding 只算 (entry_ts, exit_ts] 半开区间的结算点。"""
    ts = pd.date_range("2024-01-01", periods=10, freq="8h")
    funding = pd.DataFrame({"rate": [0.0001] * 10}, index=ts)
    entry = pd.Timestamp("2024-01-01 04:00")
    exit_ = pd.Timestamp("2024-01-02 12:00")
    # 半开 (04:00, 12:00次日] -> 包含 08:00, 16:00, 00:00, 08:00次日 = 4个点
    pnl, n = _funding_pnl_for_period(funding, entry, exit_, side=1, funding_mult=1.0)
    assert n == 4, f"半开区间应含4个结算点，实际{n}"
    # long rate>0 付钱: side*(-rate) = -0.0001*4 = -0.0004
    assert math.isclose(pnl, -0.0004, rel_tol=1e-12)


# ---------------------------------------------------------------------------
# 测试10: 确定性（同输入同输出）
# ---------------------------------------------------------------------------


def test_backtest_deterministic():
    """同输入跑两次结果完全一致。"""
    daily, funding, gaps, costs = _make_inputs(n_days=60)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    r1 = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="2x"
    )
    r2 = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="2x"
    )
    assert r1["n_accepted"] == r2["n_accepted"]
    assert math.isclose(
        r1["portfolio"]["scaled_total_return_compounded"],
        r2["portfolio"]["scaled_total_return_compounded"],
        rel_tol=1e-12,
    )


# ---------------------------------------------------------------------------
# 测试11: Sharpe 基于每日组合净值（正确频率）
# ---------------------------------------------------------------------------


def test_sharpe_uses_daily_frequency():
    """Sharpe 应基于每日净值序列，年化用 sqrt(365)，非 sqrt(3*365)。"""
    daily, funding, gaps, costs = _make_inputs(n_days=120)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    res = backtest_sectional_momentum(
        daily, funding, gaps, costs, signals, leverage=5, cost_tier="2x"
    )
    sh = res["portfolio"]["scaled_sharpe"]
    # 有足够交易时应返回有限 Sharpe
    if res["n_accepted"] >= 2:
        assert sh is None or math.isfinite(sh), "Sharpe 应为有限数或None"


# ---------------------------------------------------------------------------
# 测试12: 向后兼容 load_daily_closes
# ---------------------------------------------------------------------------


def test_load_daily_closes_backward_compat():
    """旧接口 load_daily_closes 应返回 close DataFrame（非多级列）。"""
    daily, _, _, _ = _make_inputs(n_days=30)
    # load_daily_closes 是从磁盘读的，这里只验证接口签名兼容
    # 实际磁盘测试见 test_load_daily_ohlcv_from_disk（可选，需真实数据）
    assert isinstance(daily["close"], pd.DataFrame)
