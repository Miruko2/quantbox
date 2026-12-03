"""1d 截面动量回测（crossasset-1d-sectional-momentum-v1）。

与 swing_backtest/swing_cross_asset 的单币波段框架正交：
- 1h OHLCV 重采样为完整 1d OHLC（open/high/low/close，非仅 close）
- 每根 1d bar 收盘后截面排名（过去 lookback 日收益率）
- long top1 + short bottom1，持有 hold 日后平仓
- **无止损**（时间驱动退出，非止损驱动）
- 多空对冲市场 beta

本模块是 look_002 的引擎。原实现存在多处口径错误（入场用收盘价而非次日open、
1x/2x成本同档、long/short非原子、逐腿复利、Sharpe频率错误、无强平检查），
已被 X6 纠错审计标记为 INVALIDATED_ENGINE 并重写。重写结果只能作审计复现，
不能晋级或复活该家族（look_002 verdict=REJECT_FAMILY 仍有效）。

成交语义（修正后，严格对齐 swing_backtest 口径）：
- 信号在 1d bar[t] close 确认 -> bar[t+1] open 入场
- 持有 hold 根 1d bar -> 第 hold 根的 open 退出（持有结束后的 open）
- long/short 必须原子接受或原子拒绝：任一腿缺数据、funding 空洞或不安全时整对跳过
- 同一 exit_date 的多笔收益先聚合再更新净值（不逐腿复利）
- 逐 bar high/low 强平检查：持仓期间任一根 1d bar 的不利方向触及强平价距则该对 fail-closed
- 无止损策略不得自动声称适用于 10x/20x（杠杆档受 liq_distance 约束）

复用 swing_cross_asset 的组合层（保证金约束、全局复利）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from quantbox.paths import DATA_DIR
from quantbox.research.swing_backtest import load_costs, load_swing_data
from quantbox.research.swing_cross_asset import (
    _apply_portfolio_constraints,
    _portfolio_equity_curve,
    CrossAssetConfig,
)
from quantbox.research.protective_stops import (
    BasketLegSpec,
    apply_basket_sync_exit,
    find_leg_protective_exit,
    stop_distance_from_fraction,
)


# ---------------------------------------------------------------------------
# 数据加载与重采样
# ---------------------------------------------------------------------------


def load_daily_ohlcv(
    symbols: tuple[str, ...],
    *,
    root: Path | str = DATA_DIR,
    exchange_id: str = "okx",
) -> tuple[pd.DataFrame, dict, dict, dict]:
    """加载5币1h OHLCV，重采样为完整 1d OHLC，对齐到共同时间窗。

    返回 (daily_ohlcv, funding_by_symbol, gaps_by_symbol, costs_by_symbol)。
    daily_ohlcv: 多级列 DataFrame，顶层是 open/high/low/close，二层是 symbol。
    所有币对齐到共同 1d 时间索引（dropna 共同行，避免上市前/停牌 NaN 混入截面排名）。
    """
    opens: dict[str, pd.Series] = {}
    highs: dict[str, pd.Series] = {}
    lows: dict[str, pd.Series] = {}
    closes: dict[str, pd.Series] = {}
    funding_by_symbol: dict[str, pd.DataFrame] = {}
    gaps_by_symbol: dict[str, list] = {}
    costs_by_symbol: dict[str, dict] = {}
    for sym in symbols:
        ohlcv, funding, gaps = load_swing_data(sym, exchange_id=exchange_id, timeframe="1h", root=root)
        # 1h -> 1d 重采样：open=首根open，high=最高，low=最低，close=末根close
        daily = ohlcv.resample("1D").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
        ).dropna(subset=["open", "high", "low", "close"])
        opens[sym] = daily["open"]
        highs[sym] = daily["high"]
        lows[sym] = daily["low"]
        closes[sym] = daily["close"]
        funding_by_symbol[sym] = funding
        gaps_by_symbol[sym] = gaps
        costs_by_symbol[sym] = load_costs(sym, exchange_id=exchange_id, root=root)
    # 组合为多级列，保留所有币各自的时间范围（不 dropna 共同行）。
    # X6c/U3-B 发现：旧实现用 dropna() 对齐到共同时间窗，任一币上市晚(如 LIT 2026-01)会
    # 截断整个数据集到该币的上市后窗口(190 天而非 5 年+)。正确做法是保留各币各自的时间范围，
    # 由 PIT universe snapshot 在信号生成时过滤当日 eligible 币，截面排名时 dropna 处理缺数据币。
    daily_open = pd.DataFrame(opens)
    daily_high = pd.DataFrame(highs).reindex(daily_open.index)
    daily_low = pd.DataFrame(lows).reindex(daily_open.index)
    daily_close = pd.DataFrame(closes).reindex(daily_open.index)
    # 组合为多级列
    daily = pd.concat(
        {"open": daily_open, "high": daily_high, "low": daily_low, "close": daily_close},
        axis=1,
    )
    return daily, funding_by_symbol, gaps_by_symbol, costs_by_symbol


# 向后兼容：旧名 load_daily_closes（只返回 close），保留给可能的外部调用
def load_daily_closes(
    symbols: tuple[str, ...],
    *,
    root: Path | str = DATA_DIR,
    exchange_id: str = "okx",
) -> tuple[pd.DataFrame, dict, dict, dict]:
    """[已弃用] 旧接口只返回 close。新代码应改用 load_daily_ohlcv。"""
    daily, fb, gb, cb = load_daily_ohlcv(symbols, root=root, exchange_id=exchange_id)
    return daily["close"], fb, gb, cb


# ---------------------------------------------------------------------------
# 截面动量信号生成
# ---------------------------------------------------------------------------


def sectional_momentum_signals(
    daily: pd.DataFrame,
    *,
    lookback: int = 20,
    hold: int = 5,
) -> list[dict]:
    """生成截面动量交易信号（基于 1d bar 索引）。

    每根 1d bar[t] 收盘后：
    - 计算各币过去 lookback 日收益率（close.pct_change(lookback)）
    - 截面排名：long rank=最高, short rank=最低
    - 并列时按 symbol 字母序确定性选择
    - 入场在 bar[t+1] open，持有 hold 根后在 bar[t+1+hold] open 退出

    daily: 多级列 DataFrame（open/high/low/close × symbol）或仅 close 的 DataFrame。
    返回信号列表，每项含 {signal_idx, entry_idx, exit_idx, signal_date, entry_date,
    exit_date, long_symbol, short_symbol}。信号在 hold 期内不重复生成。
    """
    close = daily["close"] if isinstance(daily.columns, pd.MultiIndex) else daily
    mom = close.pct_change(lookback)
    signals: list[dict] = []
    n = len(close)
    i = lookback
    dates = close.index
    while i < n - hold - 1:
        row = mom.iloc[i]
        if row.isna().any():
            i += 1
            continue
        # 截面排名：ascending sort，最强在最后；并列时 sort_values 稳定按字母序
        sorted_syms = row.sort_values().index.tolist()
        long_sym = sorted_syms[-1]  # 收益最强
        short_sym = sorted_syms[0]  # 收益最弱
        entry_idx = i + 1  # 下一根 open 入场
        exit_idx = min(i + 1 + hold, n - 1)  # 持有结束后的 open 退出
        if exit_idx <= entry_idx:
            i += hold
            continue
        signals.append({
            "signal_idx": i,
            "entry_idx": entry_idx,
            "exit_idx": exit_idx,
            "signal_date": dates[i],
            "entry_date": dates[entry_idx],
            "exit_date": dates[exit_idx],
            "long_symbol": long_sym,
            "short_symbol": short_sym,
        })
        i += hold  # 持有期内不重复信号
    return signals


# ---------------------------------------------------------------------------
# 成本档映射（修正：1x->base, 2x->2x, 3x->显式压力档）
# ---------------------------------------------------------------------------


def _resolve_cost_tier(costs: dict, cost_tier: str) -> tuple[float, float]:
    """从 costs.json 解析成本档，返回 (rt_cost, funding_mult)。

    costs.json 只有 'base' 和 '2x' 两档（无 '1x'/'3x' 键）。
    - 1x -> base（基础成本，funding_mult=1.0）
    - 2x -> 2x（双倍压力，funding_mult=2.0）
    - 3x -> 显式压力档：在 2x 基础上 fee/slip×1.5、funding_mult×1.5（即 2x 的 1.5 倍）
    旧实现把 '1x' 映射到 costs.get('1x', costs['2x'])，因无 '1x' 键而 fallback 到 2x，
    导致 1x≡2x（look_002 ledger 已记录此 bug）。
    """
    if cost_tier == "1x":
        tier = costs["base"]
        return (
            float(tier["round_trip_taker_cost_bps_ex_funding"]) / 10000.0,
            float(tier["funding_multiplier"]),
        )
    if cost_tier == "2x":
        tier = costs["2x"]
        return (
            float(tier["round_trip_taker_cost_bps_ex_funding"]) / 10000.0,
            float(tier["funding_multiplier"]),
        )
    if cost_tier == "3x":
        # 显式压力档：2x 的 1.5 倍（与 swing_cross_asset._build_leverage_model 一致）
        tier2x = costs["2x"]
        return (
            float(tier2x["round_trip_taker_cost_bps_ex_funding"]) / 10000.0 * 1.5,
            float(tier2x["funding_multiplier"]) * 1.5,
        )
    raise ValueError(f"未知成本档: {cost_tier}; 必须是 '1x'/'2x'/'3x'")


def _resolve_one_side_exit_cost(costs: dict, cost_tier: str) -> float:
    """X6c：强平同步退出腿的额外保守单边成本。

    非强平腿在触发 bar 的 close 退出（open 早于 high/low 触发，不可实现成交，见 5.12.2）。
    这次额外退出按**单边 taker fee + 单边 slippage** 收费（入场往返 rt_cost 已含入场侧），
    并按成本档同源放大：1x->base 单边，2x->2x 单边，3x->2x 单边×1.5。
    所有字段取自 costs.json 真实结构，不引入新魔法数。

    返回值（小数比例）：
      1x -> base.taker + base.slip = 0.0005 + 0.0005 = 0.0010
      2x -> 2x.taker + 2x.slip   = 0.0010 + 0.0010 = 0.0020
      3x -> 2x 上述 ×1.5         = 0.0030
    """
    if cost_tier == "1x":
        tier = costs["base"]
        mult = 1.0
    elif cost_tier == "2x":
        tier = costs["2x"]
        mult = 1.0
    elif cost_tier == "3x":
        tier = costs["2x"]
        mult = 1.5
    else:
        raise ValueError(f"未知成本档: {cost_tier}; 必须是 '1x'/'2x'/'3x'")
    taker = float(tier["taker_fee_rate"])
    slip = float(tier["slippage_bps_per_side"]) / 10000.0
    return (taker + slip) * mult


# ---------------------------------------------------------------------------
# funding PnL
# ---------------------------------------------------------------------------


def _funding_pnl_for_period(
    funding: pd.DataFrame,
    entry_ts: pd.Timestamp,
    exit_ts: pd.Timestamp,
    side: int,
    funding_mult: float,
) -> tuple[float, int]:
    """计算持仓期间的 funding PnL。side=+1 long, -1 short。

    区间 (entry_ts, exit_ts] 半开：只算持仓实际跨过的结算时间戳。
    funding_pnl = sum(side * (-rate)) * funding_mult。
    """
    mask = (funding.index > entry_ts) & (funding.index <= exit_ts)
    settled = funding.loc[mask, "rate"]
    if len(settled) == 0:
        return 0.0, 0
    raw = float((side * (-settled)).sum())
    return raw * funding_mult, int(len(settled))


# ---------------------------------------------------------------------------
# 强平检查与模拟
# ---------------------------------------------------------------------------

# 强平额外罚金（保守估计：OKX 强平清算费率约 0.5%-1.5%，取 1% 作为压力档）
_LIQUIDATION_FEE_RATE = 0.01


def _find_first_liquidation_bar(
    daily: pd.DataFrame,
    sym: str,
    entry_idx: int,
    exit_idx: int,
    side: int,
    entry_price: float,
    liq_distance: float,
) -> tuple[int | None, float, float]:
    """找到持仓期间**第一根**触及强平价距的 1d bar 索引。

    返回 (liq_bar_idx, liq_price, max_adverse)。
    liq_bar_idx=None 表示未强平。liq_price 是强平成交价（保守按强平价距边界成交）。
    max_adverse 是持仓期内最不利价位相对入场价的比例（<=0 为不利）。

    liq_distance = 0.6/leverage（保守估计，与 LeverageModel 一致）。
    long 不利方向是 low 跌破 entry*(1-liq_distance)；
    short 不利方向是 high 涨破 entry*(1+liq_distance)。
    """
    if entry_price <= 0 or liq_distance <= 0:
        return None, 0.0, 0.0
    liq_price_long = entry_price * (1.0 - liq_distance)
    liq_price_short = entry_price * (1.0 + liq_distance)
    highs = daily["high"][sym].iloc[entry_idx:exit_idx]
    lows = daily["low"][sym].iloc[entry_idx:exit_idx]
    if side == 1:  # long
        adverse = lows / entry_price - 1.0
        max_adv = float(adverse.min()) if len(adverse) else 0.0
        breached_mask = lows <= liq_price_long
        if not breached_mask.any():
            return None, 0.0, max_adv
        first_pos = int(breached_mask.values.argmax())  # 第一个 True 的位置
        liq_bar = entry_idx + first_pos
        return liq_bar, liq_price_long, max_adv
    else:  # short
        adverse = entry_price / highs - 1.0
        max_adv = float(adverse.min()) if len(adverse) else 0.0
        breached_mask = highs >= liq_price_short
        if not breached_mask.any():
            return None, 0.0, max_adv
        first_pos = int(breached_mask.values.argmax())
        liq_bar = entry_idx + first_pos
        return liq_bar, liq_price_short, max_adv


# 向后兼容：旧名 _liquidation_breached（只返回是否 breached + max_adverse）
def _liquidation_breached(
    daily: pd.DataFrame,
    sym: str,
    entry_idx: int,
    exit_idx: int,
    side: int,
    entry_price: float,
    liq_distance: float,
) -> tuple[bool, float]:
    """[已弃用] 旧接口只返回 (breached, max_adverse)。新代码用 _find_first_liquidation_bar。"""
    liq_bar, _liq_price, max_adv = _find_first_liquidation_bar(
        daily, sym, entry_idx, exit_idx, side, entry_price, liq_distance
    )
    return (liq_bar is not None), max_adv


# ---------------------------------------------------------------------------
# 回测（原子 long/short 对 + 共享权益 + 逐bar强平）
# ---------------------------------------------------------------------------


def protective_basket_trades(
    daily: pd.DataFrame,
    dates,
    *,
    legs: list[dict],
    entry_idx: int,
    exit_idx: int,
    entry_ts,
    exit_ts,
    signal_date,
    leverage: float,
    stop_fraction: float,
    exposure: float,
) -> tuple[list[dict], dict | None]:
    """双腿与 N 腿**共用**的模拟保护止损执行器（R2-3）。

    legs: 每腿一个 dict，含 symbol/side/weight/entry_price/funding/rt_cost/funding_mult/sync_exit_cost。
    调用 protective_stops.apply_basket_sync_exit 裁决退出 bar/价格/触发归属，再逐腿做
    funding/成本/PnL 记账。pair 引擎传 weight=1.0，basket 引擎传各腿风险权重。

    返回 (trade_recs, liq_event_or_None)。任一触发腿跳空穿强平价（gap_through_liq）
    记 liquidated=True 并生成 liquidation_event（reason=gap_through_liq_despite_stop）。
    退出为**会计意图原子**（basket_exit_intent_ts=各腿 fill_ts=同一同步 bar），
    不代表交易所跨腿原子成交。
    """
    stop_distance = stop_distance_from_fraction(leverage, stop_fraction)
    n_win = exit_idx - entry_idx  # 扫描窗口 [entry_idx, exit_idx)
    specs = [
        BasketLegSpec(
            symbol=lg["symbol"], side=lg["side"], entry_price=lg["entry_price"],
            opens=daily["open"][lg["symbol"]].iloc[entry_idx:exit_idx].tolist(),
            highs=daily["high"][lg["symbol"]].iloc[entry_idx:exit_idx].tolist(),
            lows=daily["low"][lg["symbol"]].iloc[entry_idx:exit_idx].tolist(),
            closes=daily["close"][lg["symbol"]].iloc[entry_idx:exit_idx].tolist(),
        )
        for lg in legs
    ]
    sync_cost = {lg["symbol"]: lg["sync_exit_cost"] for lg in legs}
    be = apply_basket_sync_exit(
        specs, leverage=leverage, stop_distance=stop_distance,
        sync_exit_cost=sync_cost, max_hold=n_win,
    )
    by_sym = {r.symbol: r for r in be.legs}

    if be.any_protective:
        sync_bar = entry_idx + be.exit_offset
        sync_ts = dates[sync_bar]
    else:
        sync_bar = exit_idx
        sync_ts = exit_ts

    trade_recs: list[dict] = []
    gap_liq_syms: list[str] = []
    for lg in legs:
        sym = lg["symbol"]
        side_int = lg["side"]
        weight = lg["weight"]
        entry_price = lg["entry_price"]
        rt_cost = lg["rt_cost"]
        funding_mult = lg["funding_mult"]
        res = by_sym[sym]

        extra_exit_cost = 0.0
        is_stop_leg = False
        is_sync_exit = False
        gap_liq = False

        if be.any_protective:
            actual_exit_ts = sync_ts
            if res.is_trigger:
                is_stop_leg = True
                actual_exit_price = float(res.exit_price)
                gap_liq = bool(res.gap_through_liq)
                exit_reason = res.exit_reason  # "stop" | "stop_gap"
            elif res.is_sync:
                is_sync_exit = True
                actual_exit_price = float(res.exit_price)  # 同步 bar 的 close
                extra_exit_cost = float(res.extra_exit_cost)
                exit_reason = "protective_sync_exit"
            else:
                # 有保护触发但该腿既非触发也非同步 -> 未知状态，fail-closed
                raise RuntimeError(
                    f"保护退出裁决出现未知腿状态: {sym} (既非 trigger 也非 sync)"
                )
        else:
            # 无腿触发保护止损：时间到期，按 exit_idx 的 open 退出（与无止损口径一致）
            actual_exit_ts = exit_ts
            actual_exit_price = float(daily["open"][sym].iloc[exit_idx])
            exit_reason = "time_exit"

        if gap_liq:
            gap_liq_syms.append(sym)

        if side_int == 1:
            price_pnl = actual_exit_price / entry_price - 1.0
        else:
            price_pnl = entry_price / actual_exit_price - 1.0 if actual_exit_price > 0 else 0.0

        fund_pnl, n_settle = _funding_pnl_for_period(
            lg["funding"], entry_ts, actual_exit_ts, side_int, funding_mult
        )
        total_cost = rt_cost + extra_exit_cost
        net_pnl = price_pnl + fund_pnl - total_cost  # 止损无 1% 强平罚金
        scaled_net = net_pnl * weight * exposure

        trade_recs.append({
            "symbol": sym, "side": side_int, "weight": weight,
            "entry_ts": entry_ts, "exit_ts": actual_exit_ts,
            "basket_exit_intent_ts": sync_ts, "fill_ts": actual_exit_ts,
            "entry_price": entry_price, "exit_price": actual_exit_price,
            "price_pnl": price_pnl, "cost": rt_cost, "extra_exit_cost": extra_exit_cost,
            "funding_pnl": fund_pnl, "funding_periods": n_settle,
            "net_pnl": net_pnl, "scaled_net_pnl": scaled_net,
            "signal_date": signal_date,
            "max_adverse": res.max_adverse,
            "pair_id": str(signal_date),
            "liquidated": gap_liq,  # 仅跳空穿强平价才算真强平
            "stop_exit": is_stop_leg,
            "liquidation_sync_exit": is_sync_exit,
            "gap_through_liq": gap_liq,
            "exit_reason": exit_reason,
            "exit_atomicity": "accounting_intent_only",
        })

    liq_event = None
    if gap_liq_syms:
        liq_event = {
            "pair_id": str(signal_date),
            "entry_ts": str(entry_ts),
            "first_liquidation_ts": str(sync_ts),
            "first_liquidation_bar": sync_bar,
            "gap_through_liq_symbols": sorted(gap_liq_syms),
            "reason": "gap_through_liq_despite_stop",
            "stop_distance": stop_distance,
        }
    return trade_recs, liq_event


# 无止损策略允许的最大杠杆（超过则强平距离过小，时间驱动退出无法保护）
_MAX_LEVERAGE_NO_STOP = 5
# 带模拟保护止损时允许的最大杠杆（用户偏好 5-20x）。止损把强平损失转成有界止损损失，
# 但跳空穿越仍是尾部风险（见 protective_stops），故仍设硬上限而非无限放开。
_MAX_LEVERAGE_WITH_STOP = 20


def backtest_sectional_momentum(
    daily: pd.DataFrame,
    funding_by_symbol: dict,
    gaps_by_symbol: dict,
    costs_by_symbol: dict,
    signals: list[dict],
    *,
    leverage: int,
    cost_tier: str,
    size_frac: float = 0.10,
    fit_end: pd.Timestamp | None = None,
    oos_start: pd.Timestamp | None = None,
    stop_fraction: float | None = None,
) -> dict:
    """对截面动量信号回测（修正口径）。

    每个信号产生一对交易（1 long + 1 short），共享 entry/exit 时间。
    **原子性**：long/short 必须同时接受或同时拒绝。任一腿缺数据或 funding 空洞时整对跳过。
    成本：1x->base, 2x->2x, 3x->显式压力档（修正旧 1x≡2x bug）。
    入场：entry_date 的 open（非收盘价）；出场：exit_date 的 open（持有结束后的 open）。
    杠杆：exposure = leverage * size_frac。

    **两种风险层模式（stop_fraction 决定）**：

    A) stop_fraction=None（默认，无止损）——原口径：
    - 无止损策略 leverage>5（_MAX_LEVERAGE_NO_STOP）直接拒绝整档。
    - 逐 bar high/low 检查两腿是否触及强平价距（liq_distance=0.6/leverage）。
    - 若任一腿强平：记录首次强平时间，强平腿按强平价成交 + 强平罚金（1%），
      另一腿在同一 bar 的 close 同步退出（X6c），funding 只算到强平时间。
    - 任意强平使对应杠杆档 REJECT（verdict=REJECT_LIQUIDATION）。

    B) stop_fraction∈(0,1]（opt-in 模拟保护止损，见 protective_stops；非 OKX 原生止损）——解锁 >5x 至 20x：
    - 结构性止损距离 = stop_fraction * (liq_distance*0.5)，永远严格 < liq_distance，
      **不是从回测收益挑的参数**。
    - 逐 bar 用保护止损（先于强平触发）确定退出；触发腿按 stop/stop_gap 价成交，
      整篮在同一 bar 原子同步退出（无孤儿腿），同步腿按 close + 单边成本退出。
    - 正常止损把强平损失转成**有界止损损失**（不收 1% 强平罚金）；
      但**单根 bar 跳空穿过强平价**（gap_through_liq）是止损也救不了的真强平，
      仍标 liquidated=True 并触发 REJECT_LIQUIDATION。
    - leverage>20（_MAX_LEVERAGE_WITH_STOP）仍拒绝整档。
    """
    trades: list[dict] = []
    skipped = {
        "funding_gap": 0, "pre_oos": 0, "missing_leg": 0,
        "unsafe_leverage": 0,
    }

    def _reject_leverage(reason: str) -> dict:
        skipped["unsafe_leverage"] = len(signals)
        return {
            "leverage": leverage,
            "cost_tier": cost_tier,
            "stop_fraction": stop_fraction,
            "n_accepted": 0,
            "n_rejected": 0,
            "portfolio": {
                "scaled_total_return_compounded": 0.0,
                "max_drawdown": 0.0,
                "ruined": False,
                "scaled_sharpe": None,
                "n_trades": 0,
            },
            "portfolio_curve": [],
            "skipped": skipped,
            "trades_sample": [],
            "reason": reason,
            "has_liquidation": False,
            "liquidation_events": [],
            "verdict": f"REJECT_UNSAFE_LEVERAGE_{leverage}x",
        }

    if stop_fraction is None:
        # 无止损策略不得自动声称适用于 10x/20x
        if leverage > _MAX_LEVERAGE_NO_STOP:
            return _reject_leverage(f"unsafe_leverage_no_stop_{leverage}x")
    else:
        if not (0.0 < stop_fraction <= 1.0):
            raise ValueError(f"stop_fraction={stop_fraction} 必须在 (0, 1]")
        if leverage > _MAX_LEVERAGE_WITH_STOP:
            return _reject_leverage(f"unsafe_leverage_with_stop_{leverage}x")

    liq_distance = 0.6 / max(leverage, 1.0)
    exposure = leverage * size_frac
    liquidation_events: list[dict] = []
    has_liquidation = False

    close = daily["close"] if isinstance(daily.columns, pd.MultiIndex) else daily
    dates = daily.index

    for sig in signals:
        entry_idx = sig["entry_idx"]
        exit_idx = sig["exit_idx"]
        entry_ts = sig["entry_date"]
        exit_ts = sig["exit_date"]

        # OOS 过滤
        if oos_start is not None and entry_ts < oos_start:
            skipped["pre_oos"] += 1
            continue

        long_sym = sig["long_symbol"]
        short_sym = sig["short_symbol"]

        # --- 原子性预检：任一腿缺数据/funding空洞整对跳过 ---
        pair_ok = True
        leg_raw: dict[str, dict] = {}
        for side_int, sym in [(1, long_sym), (-1, short_sym)]:
            funding = funding_by_symbol[sym]
            gaps = gaps_by_symbol[sym]

            # funding 空洞检查（任一腿触及空洞整对跳过）
            from quantbox.research.swing_backtest import interval_overlaps_known_funding_gap
            if interval_overlaps_known_funding_gap(entry_ts, exit_ts, gaps):
                skipped["funding_gap"] += 1
                pair_ok = False
                break

            # 入场价：用 1d open（非收盘价）
            try:
                entry_price = float(daily["open"][sym].iloc[entry_idx])
            except (KeyError, IndexError):
                skipped["missing_leg"] += 1
                pair_ok = False
                break
            if not math.isfinite(entry_price) or entry_price <= 0:
                skipped["missing_leg"] += 1
                pair_ok = False
                break

            leg_raw[sym] = {
                "side": side_int,
                "entry_price": entry_price,
                "funding": funding,
            }

        if not pair_ok:
            continue  # 整对跳过，不交易任何腿

        # --- 两腿都通过预检，原子接受 ---
        rt_cost_long, fm_long = _resolve_cost_tier(costs_by_symbol[long_sym], cost_tier)
        rt_cost_short, fm_short = _resolve_cost_tier(costs_by_symbol[short_sym], cost_tier)

        # ===================================================================
        # 模式 B：模拟保护止损 + 整篮同步退出（opt-in，解锁 >5x；非 OKX 原生止损）
        # ===================================================================
        if stop_fraction is not None:
            # 调用双腿/N腿共用执行器（R2-3）：不再内联一份分叉的 pair-only 同步退出逻辑。
            pair_legs = [
                {
                    "symbol": long_sym, "side": 1, "weight": 1.0,
                    "entry_price": leg_raw[long_sym]["entry_price"],
                    "funding": leg_raw[long_sym]["funding"],
                    "rt_cost": rt_cost_long, "funding_mult": fm_long,
                    "sync_exit_cost": _resolve_one_side_exit_cost(costs_by_symbol[long_sym], cost_tier),
                },
                {
                    "symbol": short_sym, "side": -1, "weight": 1.0,
                    "entry_price": leg_raw[short_sym]["entry_price"],
                    "funding": leg_raw[short_sym]["funding"],
                    "rt_cost": rt_cost_short, "funding_mult": fm_short,
                    "sync_exit_cost": _resolve_one_side_exit_cost(costs_by_symbol[short_sym], cost_tier),
                },
            ]
            recs, liq_event = protective_basket_trades(
                daily, dates, legs=pair_legs,
                entry_idx=entry_idx, exit_idx=exit_idx,
                entry_ts=entry_ts, exit_ts=exit_ts, signal_date=sig["signal_date"],
                leverage=leverage, stop_fraction=stop_fraction, exposure=exposure,
            )
            trades.extend(recs)
            if liq_event is not None:
                liq_event["liq_distance"] = liq_distance
                liquidation_events.append(liq_event)
                has_liquidation = True
            continue  # 跳过下方无止损（模式 A）强平逻辑

        # ===================================================================
        # 模式 A：无止损强平模拟（原口径，stop_fraction=None）
        # ===================================================================
        # --- 逐 bar 强平检查：找两腿各自的首个强平 bar ---
        liq_bar_long, liq_price_long, max_adv_long = _find_first_liquidation_bar(
            daily, long_sym, entry_idx, exit_idx, 1, leg_raw[long_sym]["entry_price"], liq_distance
        )
        liq_bar_short, liq_price_short, max_adv_short = _find_first_liquidation_bar(
            daily, short_sym, entry_idx, exit_idx, -1, leg_raw[short_sym]["entry_price"], liq_distance
        )

        # X6c：双腿同一 bar 都触发强平的语义。
        # 旧实现取 min(liq_bar_long, liq_bar_short) 后逐腿判断 this_liq_bar==pair_liq_bar，
        # 当两腿同 bar 触发时两条都被标成 is_liq_leg，但事件摘要仍伪写"一腿强平+一腿sync_exit"。
        # 正确语义：同 bar 触发时两腿均为 liquidated（1d 无法判定谁先触发，标 intrabar_order_unknown）。
        both_legs_liq_same_bar = (
            liq_bar_long is not None
            and liq_bar_short is not None
            and liq_bar_long == liq_bar_short
        )

        pair_liq = False
        pair_liq_bar = None
        pair_liq_ts = None
        if liq_bar_long is not None and liq_bar_short is not None:
            # 两腿都强平，取较早的（首根强平 bar）
            pair_liq = True
            pair_liq_bar = min(liq_bar_long, liq_bar_short)
            pair_liq_ts = dates[pair_liq_bar]
        elif liq_bar_long is not None:
            pair_liq = True
            pair_liq_bar = liq_bar_long
            pair_liq_ts = dates[liq_bar_long]
        elif liq_bar_short is not None:
            pair_liq = True
            pair_liq_bar = liq_bar_short
            pair_liq_ts = dates[liq_bar_short]

        if pair_liq:
            has_liquidation = True

        # X6c：非强平腿同步退出的额外单边成本（close 退出 = 一次额外卖出，收单边 taker+slip）。
        sync_exit_cost_long = _resolve_one_side_exit_cost(costs_by_symbol[long_sym], cost_tier)
        sync_exit_cost_short = _resolve_one_side_exit_cost(costs_by_symbol[short_sym], cost_tier)

        # --- 决定每腿的出场价/出场时间/funding截止 ---
        liq_loss_total = 0.0
        liq_fee_total = 0.0
        for sym, ld in leg_raw.items():
            side_int = ld["side"]
            entry_price = ld["entry_price"]
            funding = ld["funding"]
            rt_cost = rt_cost_long if sym == long_sym else rt_cost_short
            funding_mult = fm_long if sym == long_sym else fm_short
            sync_exit_cost = sync_exit_cost_long if sym == long_sym else sync_exit_cost_short

            # 默认：时间驱动退出（exit_idx 的 open）
            actual_exit_idx = exit_idx
            actual_exit_ts = exit_ts
            actual_exit_price = float(daily["open"][sym].iloc[exit_idx])
            is_liq_leg = False
            is_sync_exit = False
            liq_price_this = None
            extra_exit_cost = 0.0

            if pair_liq:
                # 强平发生：双腿都在 pair_liq_bar 同步退出
                actual_exit_idx = pair_liq_bar
                actual_exit_ts = pair_liq_ts
                # 判断这一腿是不是触发强平的那一腿
                this_liq_bar = liq_bar_long if sym == long_sym else liq_bar_short
                if this_liq_bar == pair_liq_bar:
                    # 这一腿触发强平：按强平价成交 + 强平罚金
                    is_liq_leg = True
                    liq_price_this = liq_price_long if sym == long_sym else liq_price_short
                    actual_exit_price = liq_price_this
                else:
                    # X6c：另一腿同步退出。
                    # 旧实现用 pair_liq_bar 的 open 成交 -> open 早于 high/low 触发，不可实现/前视。
                    # 正确口径：用触发 bar 的 close（close 发生在触发之后，可成交）+ 额外单边成本/滑点。
                    is_sync_exit = True
                    actual_exit_price = float(daily["close"][sym].iloc[pair_liq_bar])
                    extra_exit_cost = sync_exit_cost

            # 价格 PnL（1x名义）
            if side_int == 1:
                price_pnl = actual_exit_price / entry_price - 1.0
            else:
                price_pnl = entry_price / actual_exit_price - 1.0 if actual_exit_price > 0 else 0.0

            # funding 只算到实际退出时间
            fund_pnl, n_settle = _funding_pnl_for_period(
                funding, entry_ts, actual_exit_ts, side_int, funding_mult
            )

            # 强平罚金（仅强平腿）：按名义敞口收 1%
            liq_fee = 0.0
            if is_liq_leg:
                liq_fee = _LIQUIDATION_FEE_RATE
                liq_fee_total += liq_fee

            # 成本：入场往返 rt_cost + （同步退出腿的额外单边退出成本）
            total_cost = rt_cost + extra_exit_cost
            net_pnl = price_pnl + fund_pnl - total_cost - liq_fee
            scaled_net = net_pnl * exposure

            if is_liq_leg:
                liq_loss_total += scaled_net

            trade_rec = {
                "symbol": sym,
                "side": side_int,
                "entry_ts": entry_ts,
                "exit_ts": actual_exit_ts,
                "entry_price": entry_price,
                "exit_price": actual_exit_price,
                "price_pnl": price_pnl,
                "cost": rt_cost,
                "extra_exit_cost": extra_exit_cost,
                "funding_pnl": fund_pnl,
                "funding_periods": n_settle,
                "net_pnl": net_pnl,
                "scaled_net_pnl": scaled_net,
                "signal_date": sig["signal_date"],
                "max_adverse": max_adv_long if sym == long_sym else max_adv_short,
                "pair_id": str(sig["signal_date"]),
                "liquidated": is_liq_leg,
                "liquidation_sync_exit": is_sync_exit,
                "exit_reason": "liquidation" if is_liq_leg else (
                    "liquidation_sync_exit" if is_sync_exit else "time_exit"
                ),
            }
            if is_liq_leg:
                trade_rec["liquidation_bar"] = pair_liq_bar
                trade_rec["liquidation_price"] = liq_price_this
                trade_rec["liquidation_fee"] = liq_fee
            trades.append(trade_rec)

        # 记录强平事件
        # X6c：双腿同 bar 触发时两腿均记入 liquidated_symbols（复数），不伪写 sync_exit。
        if pair_liq:
            ev = {
                "pair_id": str(sig["signal_date"]),
                "entry_ts": str(entry_ts),
                "first_liquidation_ts": str(pair_liq_ts),
                "first_liquidation_bar": pair_liq_bar,
                "liquidation_loss_scaled": liq_loss_total,
                "liquidation_fee_total": liq_fee_total,
                "liq_distance": liq_distance,
            }
            if both_legs_liq_same_bar:
                # 双腿同 bar 触发：1d 无法判定谁先触发，两腿均判 liquidated
                ev["liquidated_symbols"] = [long_sym, short_sym]
                ev["sync_exit_symbol"] = None
                ev["intrabar_order_unknown"] = True
            else:
                # 单腿触发：另一腿按 close 同步退出
                liq_sym = long_sym if liq_bar_long == pair_liq_bar else short_sym
                sync_sym = short_sym if liq_bar_long == pair_liq_bar else long_sym
                ev["liquidated_symbol"] = liq_sym
                ev["sync_exit_symbol"] = sync_sym
                ev["intrabar_order_unknown"] = False
            liquidation_events.append(ev)

    # 组合层：保证金约束 + 复利（共享权益，同 exit 聚合）
    # 截面策略每对2仓(long+short)，总保证金=2*size_frac
    accepted, rejected = _apply_portfolio_constraints(
        trades,
        margin_cap_per_symbol=size_frac,
        max_concurrent_positions=2 * len(close.columns) if isinstance(close, pd.DataFrame) else 2,
        total_margin_cap=2 * size_frac + 1e-12,
    )

    curve, portfolio_metrics = _portfolio_equity_curve(accepted, scaled=True)

    # Sharpe：基于每日组合净值（正确频率），不再用每笔 scaled_net_pnl 配 sqrt(3*365)
    portfolio_sharpe = _daily_portfolio_sharpe(curve)

    portfolio_metrics["scaled_sharpe"] = portfolio_sharpe
    portfolio_metrics["n_trades"] = len(accepted)

    # 5.13.4 点4：has_liquidation/verdict 只按**实际接受**的对计算，
    # 被组合约束拒绝的候选对不得触发 REJECT。
    accepted_pair_ids = {t.get("pair_id") for t in accepted}
    liquidation_events = [ev for ev in liquidation_events
                          if ev.get("pair_id") in accepted_pair_ids]
    has_liquidation = any(t.get("liquidated") for t in accepted)

    # 止损模式的执行统计（只在 stop_fraction 时有意义）
    n_stop_exits = sum(1 for t in accepted if t.get("exit_reason") in ("stop", "stop_gap"))
    n_sync_exits = sum(1 for t in accepted if t.get("exit_reason") == "protective_sync_exit")
    n_gap_through_liq = sum(1 for t in accepted if t.get("gap_through_liq"))

    # verdict：任意（实际接受的）真强平使对应杠杆档 REJECT。
    # 无止损模式：任一腿触及强平价即强平。
    # 止损模式：止损把强平转成有界止损（不算强平）；仅跳空穿过强平价（gap_through_liq）算真强平。
    if has_liquidation:
        verdict = "REJECT_LIQUIDATION"
    elif stop_fraction is not None:
        verdict = "ok_with_stop"
    else:
        verdict = "ok_no_liquidation"

    return {
        "leverage": leverage,
        "cost_tier": cost_tier,
        "stop_fraction": stop_fraction,
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "portfolio": portfolio_metrics,
        "portfolio_curve": curve,
        "skipped": skipped,
        "trades_sample": accepted[:5],
        "has_liquidation": has_liquidation,
        "liquidation_events": liquidation_events[:50],
        "n_liquidation_events": len(liquidation_events),
        "n_stop_exits": n_stop_exits,
        "n_sync_exits": n_sync_exits,
        "n_gap_through_liq": n_gap_through_liq,
        "liquidation_audit": {
            "leverage": leverage,
            "liq_distance": liq_distance,
            "n_breaches": len(liquidation_events),
            "breaches": liquidation_events[:20],
        },
        "verdict": verdict,
    }


def _daily_portfolio_sharpe(curve: list[dict]) -> float | None:
    """基于组合净值曲线的每日收益序列计算年化 Sharpe（正确频率）。

    旧实现用每笔 scaled_net_pnl 序列配 sqrt(3*365)（carry 频率），对 hold=5d 的
    截面策略频率完全错误。正确做法：把按平仓时间复利的组合净值重采样为每日权益，
    算每日收益率，用 sqrt(365) 年化（1d bar 频率）。n_daily<3 或 std==0 返回 None。
    """
    if not curve:
        return None
    eq = pd.Series(
        [float(p["equity"]) for p in curve],
        index=pd.to_datetime([p["time"] for p in curve]),
    ).sort_index()
    daily_eq = eq.resample("1D").last().ffill()
    daily_ret = daily_eq.pct_change().dropna()
    if len(daily_ret) < 3 or float(daily_ret.std(ddof=1)) == 0.0:
        return None
    raw = float(daily_ret.mean() / daily_ret.std(ddof=1))
    return raw * math.sqrt(365)


# ---------------------------------------------------------------------------
# 多窗口诊断
# ---------------------------------------------------------------------------


def multiwindow_diagnostic(
    daily: pd.DataFrame,
    funding_by_symbol: dict,
    gaps_by_symbol: dict,
    costs_by_symbol: dict,
    *,
    lookback: int = 20,
    hold: int = 5,
    n_windows: int = 6,
    leverage: int = 5,
    cost_tier: str = "2x",
) -> dict:
    """6窗口跨 regime 稳健性诊断。每窗分 70% fit / 30% oos。"""
    n = len(daily)
    win_size = n // n_windows
    per_window = []
    for w in range(n_windows):
        start = w * win_size
        end = (w + 1) * win_size if w < n_windows - 1 else n
        win_daily = daily.iloc[start:end]
        if len(win_daily) < lookback + hold + 10:
            per_window.append({"window": w, "status": "skipped_too_few_bars", "n_bars": len(win_daily)})
            continue
        signals = sectional_momentum_signals(win_daily, lookback=lookback, hold=hold)
        # 每窗只看后30%作为oos
        fit_end_idx = int(len(win_daily) * 0.70)
        oos_start_ts = win_daily.index[fit_end_idx]
        res = backtest_sectional_momentum(
            win_daily, funding_by_symbol, gaps_by_symbol, costs_by_symbol, signals,
            leverage=leverage, cost_tier=cost_tier,
            oos_start=oos_start_ts,
        )
        n_t = res["n_accepted"]
        status = "ok" if n_t >= 5 else "insufficient_trades"
        per_window.append({
            "window": w,
            "status": status,
            "n_trades": n_t,
            "scaled_return": res["portfolio"].get("scaled_total_return_compounded"),
            "scaled_sharpe": res["portfolio"].get("scaled_sharpe"),
            "max_drawdown": res["portfolio"].get("max_drawdown"),
            "start": str(win_daily.index[0]),
            "end": str(win_daily.index[-1]),
            "skipped": res["skipped"],
        })

    ok_windows = [w for w in per_window if w.get("status") == "ok"]
    n_positive_ret = sum(1 for w in ok_windows if (w.get("scaled_return") or 0) > 0)
    n_positive_sh = sum(1 for w in ok_windows if (w.get("scaled_sharpe") or 0) > 0)
    returns = [w.get("scaled_return") or 0 for w in ok_windows]
    median_ret = float(pd.Series(returns).median()) if returns else None

    return {
        "n_windows": n_windows,
        "n_windows_ok": len(ok_windows),
        "n_windows_positive_return": n_positive_ret,
        "n_windows_positive_sharpe": n_positive_sh,
        "median_scaled_return": median_ret,
        "cross_regime_robust": bool(
            len(ok_windows) >= 4 and n_positive_ret >= 3 and n_positive_sh >= 3
        ),
        "per_window": per_window,
    }


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def run_sectional_momentum_probe(
    symbols: tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT"),
    *,
    lookback: int = 20,
    hold: int = 5,
    leverage_tiers: tuple[int, ...] = (5, 10, 20),
    cost_tiers: tuple[str, ...] = ("1x", "2x", "3x"),
    fit_frac: float = 0.70,
    output_dir: Path | str | None = None,
    root: Path | str = DATA_DIR,
) -> dict:
    """1d 截面动量 train-only 探针（修正口径，仅审计复现）。"""
    daily, funding_by_sym, gaps_by_sym, costs_by_sym = load_daily_ohlcv(symbols, root=root)
    fit_end_ts = daily.index[int(len(daily) * fit_frac)]
    oos_start_ts = fit_end_ts

    signals = sectional_momentum_signals(daily, lookback=lookback, hold=hold)

    results = []
    for lev in leverage_tiers:
        for ct in cost_tiers:
            res = backtest_sectional_momentum(
                daily, funding_by_sym, gaps_by_sym, costs_by_sym, signals,
                leverage=lev, cost_tier=ct, oos_start=oos_start_ts,
            )
            results.append(res)

    # 多窗口诊断（只用5x/2x）
    mw = multiwindow_diagnostic(
        daily, funding_by_sym, gaps_by_sym, costs_by_sym,
        lookback=lookback, hold=hold, n_windows=6, leverage=5, cost_tier="2x",
    )

    summary = {
        "family_id": "crossasset-1d-sectional-momentum-v1",
        "engine_status": "INVALIDATED_ENGINE_X6_corrective_audit",
        "symbols": list(symbols),
        "lookback": lookback,
        "hold": hold,
        "n_total_signals": len(signals),
        "daily_start": str(daily.index[0]),
        "daily_end": str(daily.index[-1]),
        "fit_end": str(fit_end_ts),
        "results": results,
        "multiwindow_5x_2x": mw,
    }

    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "sectional_momentum_probe.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )

    return summary
