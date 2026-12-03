"""1d 截面动量篮子回测引擎（crossasset-epoch-v2 U4 扩展）。

与 sectional_momentum.py 的 top1/bottom1 不同，本模块支持多空两端各取固定分位
（如 top/bottom 20%，每侧至少 3 个），降低单币特质风险。

复用 X6c 纠错后的 sectional_momentum 引擎原语（成本档、funding、强平时序、双腿同 bar 语义），
但扩展为篮子记账：
- 同批信号原子接受/拒绝：任一腿缺数据/funding 空洞/不安全 -> 整篮跳过
- 风险对称：两侧用波动率归一的风险权重，非等权
- 同 exit 的多腿收益先聚合再更新净值（不逐腿复利）
- 逐 bar 强平检查沿用 X6c：触发 bar 的 close + 单边成本同步退出，双腿同 bar 均 liquidated

本模块是 U4 基础设施，只验证引擎不变量和合成样本，不测试新经济策略，不消耗 look。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from quantbox.research.sectional_momentum import (
    _LIQUIDATION_FEE_RATE,
    _MAX_LEVERAGE_NO_STOP,
    _MAX_LEVERAGE_WITH_STOP,
    _find_first_liquidation_bar,
    _funding_pnl_for_period,
    _liquidation_breached,
    _resolve_cost_tier,
    _resolve_one_side_exit_cost,
    protective_basket_trades,
)
from quantbox.research.swing_cross_asset import (
    _apply_portfolio_constraints,
    _daily_portfolio_sharpe,
    _portfolio_equity_curve,
)


# ---------------------------------------------------------------------------
# 篮子信号生成
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BasketConfig:
    """篮子配置（协议冻结，提交后不得根据结果修改）。

    n_long/n_short: 多空各取的固定数量（不是事后比较挑最好）
    min_per_side: 每侧最少（universe 不足时整篮跳过）
    risk_weighted: 是否用波动率归一风险权重（True）或等权（False）
    """
    lookback: int = 20
    hold: int = 5
    n_long: int = 3
    n_short: int = 3
    min_per_side: int = 3
    risk_weighted: bool = True
    vol_lookback: int = 20  # 波动率归一所用的回看窗口


def sectional_basket_signals(
    daily: pd.DataFrame,
    eligible_by_date: dict | None = None,
    *,
    config: BasketConfig,
    ranking_data: pd.DataFrame | None = None,
    long_is_high: bool = True,
) -> list[dict]:
    """生成截面篮子信号（基于 1d bar 索引）。

    每根 1d bar[t] 收盘后：
    - 按 ranking_data 排名（默认用 close.pct_change(lookback) 动量）
    - 在当日 eligible universe 内截面排名
    - long 取排名最强 n_long 个，short 取最弱 n_short 个
    - 并列时按 symbol 字母序确定性选择
    - 入场在 bar[t+1] open，持有 hold 根后退出

    eligible_by_date: {date_iso: set(symbols)}；None 表示全部 symbols 都 eligible（不推荐用于真实 PIT）
    ranking_data: 自定义排名指标 DataFrame（index=dates, columns=symbols）。
                  None 时用 close.pct_change(lookback) 动量。
    long_is_high: True=排名高(值大)做多（动量）；False=排名低(值小)做多（funding carry：funding最负做多）。
    """
    close = daily["close"] if isinstance(daily.columns, pd.MultiIndex) else daily
    if ranking_data is None:
        rank_metric = close.pct_change(config.lookback)
        _long_is_high = True
    else:
        rank_metric = ranking_data
        _long_is_high = long_is_high
    vol = close.pct_change().rolling(config.vol_lookback).std()
    signals: list[dict] = []
    n = len(close)
    dates = close.index
    i = config.lookback
    while i < n - config.hold - 1:
        row = rank_metric.iloc[i] if i < len(rank_metric) else None
        if row is None or row.isna().all():
            i += 1
            continue
        # PIT universe 过滤：只用当日 eligible 的 symbols
        date_iso = dates[i].isoformat() if hasattr(dates[i], "isoformat") else str(dates[i])
        if eligible_by_date is not None:
            eligible = eligible_by_date.get(date_iso, set())
            row = row[row.index.isin(eligible)]
        if len(row) < config.n_long + config.n_short:
            i += 1
            continue
        # 去掉 NaN（缺数据的 symbol 排除）
        row = row.dropna()
        if len(row) < config.n_long + config.n_short:
            i += 1
            continue
        # 截面排名：ascending sort，最强在最后；并列时 sort_values 稳定按字母序
        sorted_syms = row.sort_values().index.tolist()
        n_avail = len(sorted_syms)
        # 取最强 n_long 和最弱 n_short
        if _long_is_high:
            long_syms = sorted_syms[-config.n_long:]
            short_syms = sorted_syms[:config.n_short]
        else:
            # funding carry: 值最小(funding最负)做多，值最大(funding最正)做空
            long_syms = sorted_syms[:config.n_long]
            short_syms = sorted_syms[-config.n_short:]
        entry_idx = i + 1
        exit_idx = min(i + 1 + config.hold, n - 1)
        if exit_idx <= entry_idx:
            i += config.hold
            continue
        # 风险权重：波动率倒数归一（低波动 -> 高权重）
        if config.risk_weighted:
            vol_row = vol.iloc[i]
            long_weights = _risk_weights(vol_row, long_syms)
            short_weights = _risk_weights(vol_row, short_syms)
        else:
            long_weights = [1.0 / len(long_syms)] * len(long_syms)
            short_weights = [1.0 / len(short_syms)] * len(short_syms)
        signals.append({
            "signal_idx": i,
            "entry_idx": entry_idx,
            "exit_idx": exit_idx,
            "signal_date": dates[i],
            "entry_date": dates[entry_idx],
            "exit_date": dates[exit_idx],
            "long_symbols": long_syms,
            "short_symbols": short_syms,
            "long_weights": long_weights,
            "short_weights": short_weights,
            "n_eligible": n_avail,
        })
        i += config.hold
    return signals


def _risk_weights(vol_row: pd.Series, syms: list[str]) -> list[float]:
    """波动率倒数归一风险权重。低波动 -> 高权重。"""
    inv_vols = []
    for s in syms:
        v = float(vol_row.get(s, 0)) if not pd.isna(vol_row.get(s)) else 0
        inv_vols.append(1.0 / v if v > 1e-12 else 0.0)
    total = sum(inv_vols)
    if total <= 0:
        # 全部 NaN/0 时退化为等权
        n = len(syms)
        return [1.0 / n] * n if n > 0 else []
    return [iv / total for iv in inv_vols]


# ---------------------------------------------------------------------------
# 篮子回测（原子记账 + X6c 强平时序）
# ---------------------------------------------------------------------------


def backtest_sectional_basket(
    daily: pd.DataFrame,
    funding_by_symbol: dict,
    gaps_by_symbol: dict,
    costs_by_symbol: dict,
    signals: list[dict],
    *,
    leverage: int,
    cost_tier: str,
    size_frac: float = 0.10,
    oos_start: pd.Timestamp | None = None,
    stop_fraction: float | None = None,
) -> dict:
    """对截面动量篮子信号回测（原子篮子记账）。

    stop_fraction=None（默认）= 无止损原口径（逐字段兼容，闸 5x，强平模拟）。
    stop_fraction∈(0,1]（opt-in）= 模拟保护止损，解锁到 20x，调用与 sectional_momentum
    双腿引擎**同一个** protective_basket_trades 共享执行器（N 腿），非 OKX 原生止损。

    每个信号产生一个篮子（n_long + n_short 笔交易），共享 entry/exit 时间。
    **原子性**：整篮同时接受或同时拒绝。任一腿缺数据/funding 空洞/不安全 -> 整篮跳过。
    成本/强平时序沿用 X6c 修正口径。
    杠杆：exposure = leverage * size_frac；无止损 leverage>5 直接拒绝整档。

    **强平模拟**：
    - 逐 bar high/low 检查篮内每腿是否触及强平价距。
    - 首个强平 bar 触发整篮同步退出：强平腿按强平价+1%罚金，其余腿按触发 bar close+单边成本。
    - 双腿同 bar 触发时均记 liquidated_symbols（复数），intrabar_order_unknown=true。
    - 任意强平使对应杠杆档 REJECT_LIQUIDATION。
    """
    from quantbox.research.swing_backtest import interval_overlaps_known_funding_gap

    trades: list[dict] = []
    skipped = {
        "pre_oos": 0,
        "funding_gap": 0,
        "missing_leg": 0,
        "insufficient_universe": 0,
        "unsafe_leverage": 0,
    }

    if stop_fraction is not None and not (0.0 < stop_fraction <= 1.0):
        raise ValueError(f"stop_fraction={stop_fraction} 必须在 (0, 1]")
    _max_lev = _MAX_LEVERAGE_WITH_STOP if stop_fraction is not None else _MAX_LEVERAGE_NO_STOP
    if leverage > _max_lev:
        skipped["unsafe_leverage"] = len(signals)
        _reason = (f"REJECT_UNSAFE_LEVERAGE (with-stop, max {_MAX_LEVERAGE_WITH_STOP}x)"
                   if stop_fraction is not None
                   else f"REJECT_UNSAFE_LEVERAGE (no-stop strategy, max {_MAX_LEVERAGE_NO_STOP}x)")
        return {
            "leverage": leverage, "cost_tier": cost_tier, "stop_fraction": stop_fraction,
            "n_accepted": 0, "n_rejected": 0,
            "n_accepted_baskets": 0, "n_rejected_baskets": 0, "n_legs": 0,
            "portfolio": {"scaled_total_return_compounded": 0.0, "max_drawdown": 0.0,
                          "ruined": False, "scaled_ruined": False, "n_trades": 0,
                          "scaled_sharpe": None},
            "portfolio_curve": [], "skipped": skipped, "trades_sample": [],
            "has_liquidation": False, "liquidation_events": [],
            "n_liquidation_events": 0,
            "liquidation_audit": {"leverage": leverage, "n_breaches": 0, "breaches": []},
            "verdict": _reason,
        }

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

        if oos_start is not None and entry_ts < oos_start:
            skipped["pre_oos"] += 1
            continue

        long_syms = sig["long_symbols"]
        short_syms = sig["short_symbols"]
        long_weights = sig["long_weights"]
        short_weights = sig["short_weights"]
        all_legs = []  # (sym, side, weight)

        # --- 原子性预检：整篮所有腿都通过才交易 ---
        pair_ok = True
        for s, w in zip(long_syms, long_weights):
            all_legs.append((s, 1, w))
        for s, w in zip(short_syms, short_weights):
            all_legs.append((s, -1, w))

        # funding 空洞检查（任一腿触及整篮跳过）
        for sym, side, w in all_legs:
            funding = funding_by_symbol.get(sym)
            gaps = gaps_by_symbol.get(sym, [])
            if funding is None:
                skipped["missing_leg"] += 1
                pair_ok = False
                break
            if interval_overlaps_known_funding_gap(entry_ts, exit_ts, gaps):
                skipped["funding_gap"] += 1
                pair_ok = False
                break

        if not pair_ok:
            continue

        # 入场价检查
        leg_meta = {}
        for sym, side, w in all_legs:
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
            leg_meta[sym] = {"side": side, "weight": w, "entry_price": entry_price,
                             "funding": funding_by_symbol[sym],
                             "rt_cost_fm": _resolve_cost_tier(costs_by_symbol[sym], cost_tier),
                             "sync_exit_cost": _resolve_one_side_exit_cost(costs_by_symbol[sym], cost_tier)}

        if not pair_ok:
            continue

        # ===================================================================
        # 模式 B：模拟保护止损（opt-in，解锁 >5x）——调用与双腿引擎共用的执行器
        # ===================================================================
        if stop_fraction is not None:
            legs_for_stop = []
            for sym, side, w in all_legs:
                ld = leg_meta[sym]
                rt_cost, fm = ld["rt_cost_fm"]
                legs_for_stop.append({
                    "symbol": sym, "side": side, "weight": w,
                    "entry_price": ld["entry_price"], "funding": ld["funding"],
                    "rt_cost": rt_cost, "funding_mult": fm,
                    "sync_exit_cost": ld["sync_exit_cost"],
                })
            recs, liq_event = protective_basket_trades(
                daily, dates, legs=legs_for_stop,
                entry_idx=entry_idx, exit_idx=exit_idx,
                entry_ts=entry_ts, exit_ts=exit_ts, signal_date=sig["signal_date"],
                leverage=leverage, stop_fraction=stop_fraction, exposure=exposure,
            )
            trades.extend(recs)
            if liq_event is not None:
                liq_event["liq_distance"] = liq_distance
                liq_event["n_legs_in_basket"] = len(all_legs)
                liquidation_events.append(liq_event)
                has_liquidation = True
            continue  # 跳过下方无止损（模式 A）强平逻辑

        # ===================================================================
        # 模式 A：无止损强平模拟（原口径，stop_fraction=None）
        # ===================================================================
        # --- 逐 bar 强平检查：找篮内每腿的首个强平 bar ---
        leg_liq = {}  # sym -> (liq_bar, liq_price, max_adv)
        for sym, side, w in all_legs:
            lb, lp, ma = _find_first_liquidation_bar(
                daily, sym, entry_idx, exit_idx, side,
                leg_meta[sym]["entry_price"], liq_distance
            )
            leg_liq[sym] = (lb, lp, ma)

        # 篮内首个强平 bar = min(所有强平腿的强平bar)
        liq_bars = {sym: lb for sym, (lb, _, _) in leg_liq.items() if lb is not None}
        basket_liq = bool(liq_bars)
        basket_liq_bar = min(liq_bars.values()) if liq_bars else None
        basket_liq_ts = dates[basket_liq_bar] if basket_liq_bar is not None else None

        # 检测同 bar 多腿触发
        same_bar_liq_syms = (
            [sym for sym, lb in liq_bars.items() if lb == basket_liq_bar]
            if basket_liq else []
        )
        both_or_multi_legs_same_bar = len(same_bar_liq_syms) >= 2

        if basket_liq:
            has_liquidation = True

        # --- 决定每腿的出场价/出场时间/funding截止 ---
        liq_loss_total = 0.0
        liq_fee_total = 0.0
        for sym, side, w in all_legs:
            ld = leg_meta[sym]
            entry_price = ld["entry_price"]
            funding = ld["funding"]
            rt_cost, fm = ld["rt_cost_fm"]
            sync_exit_cost = ld["sync_exit_cost"]

            actual_exit_idx = exit_idx
            actual_exit_ts = exit_ts
            actual_exit_price = float(daily["open"][sym].iloc[exit_idx])
            is_liq_leg = False
            is_sync_exit = False
            liq_price_this = None
            extra_exit_cost = 0.0

            if basket_liq:
                actual_exit_idx = basket_liq_bar
                actual_exit_ts = basket_liq_ts
                this_liq_bar = leg_liq[sym][0]
                if this_liq_bar == basket_liq_bar:
                    is_liq_leg = True
                    liq_price_this = leg_liq[sym][1]
                    actual_exit_price = liq_price_this
                else:
                    is_sync_exit = True
                    actual_exit_price = float(daily["close"][sym].iloc[basket_liq_bar])
                    extra_exit_cost = sync_exit_cost

            if side == 1:
                price_pnl = actual_exit_price / entry_price - 1.0
            else:
                price_pnl = entry_price / actual_exit_price - 1.0 if actual_exit_price > 0 else 0.0

            fund_pnl, n_settle = _funding_pnl_for_period(
                funding, entry_ts, actual_exit_ts, side, fm
            )

            liq_fee = 0.0
            if is_liq_leg:
                liq_fee = _LIQUIDATION_FEE_RATE
                liq_fee_total += liq_fee

            total_cost = rt_cost + extra_exit_cost
            net_pnl = price_pnl + fund_pnl - total_cost - liq_fee
            # 篮子权重：每腿收益按权重缩放，但 exposure 已含 leverage*size_frac
            # 权重 w 是该腿在篮内的风险占比（sum=1 per side），总仓位 = size_frac
            # 所以 scaled_net = net_pnl * w * exposure
            scaled_net = net_pnl * w * exposure

            if is_liq_leg:
                liq_loss_total += scaled_net

            trade_rec = {
                "symbol": sym,
                "side": side,
                "weight": w,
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
                "max_adverse": leg_liq[sym][2],
                "pair_id": str(sig["signal_date"]),
                "liquidated": is_liq_leg,
                "liquidation_sync_exit": is_sync_exit,
                "exit_reason": "liquidation" if is_liq_leg else (
                    "liquidation_sync_exit" if is_sync_exit else "time_exit"
                ),
            }
            if is_liq_leg:
                trade_rec["liquidation_bar"] = basket_liq_bar
                trade_rec["liquidation_price"] = liq_price_this
                trade_rec["liquidation_fee"] = liq_fee
            trades.append(trade_rec)

        # 记录强平事件
        if basket_liq:
            ev = {
                "pair_id": str(sig["signal_date"]),
                "entry_ts": str(entry_ts),
                "first_liquidation_ts": str(basket_liq_ts),
                "first_liquidation_bar": basket_liq_bar,
                "liquidation_loss_scaled": liq_loss_total,
                "liquidation_fee_total": liq_fee_total,
                "liq_distance": liq_distance,
                "n_legs_in_basket": len(all_legs),
            }
            # 5.13.4 点3：liquidated_symbols / sync_exit_symbols 均用复数列表，
            # 单腿强平时其余腿均为同步退出腿（不再误写 sync_exit_symbol=None）。
            sync_exit_syms = [s for (s, _side, _w) in all_legs if s not in same_bar_liq_syms]
            ev["liquidated_symbols"] = same_bar_liq_syms
            ev["sync_exit_symbols"] = sync_exit_syms
            ev["intrabar_order_unknown"] = both_or_multi_legs_same_bar
            liquidation_events.append(ev)

    # 组合层：整篮原子保证金约束（U4-C）+ 复利（同 exit 聚合）。
    # 每腿保证金 = size_frac * weight，双侧总保证金=2*size_frac；total_margin_cap=1.0
    # 允许非重叠篮子正常通过，重叠时整篮原子拒绝（不产生孤儿腿）。
    n_cols = len(close.columns) if isinstance(close, pd.DataFrame) else 6
    accepted, rejected = _apply_portfolio_constraints(
        trades,
        margin_cap_per_symbol=size_frac,
        max_concurrent_positions=4 * n_cols,
        total_margin_cap=1.0,
    )

    curve, portfolio_metrics = _portfolio_equity_curve(accepted, scaled=True)
    portfolio_sharpe = _daily_portfolio_sharpe(curve)
    portfolio_metrics["scaled_sharpe"] = portfolio_sharpe
    portfolio_metrics["n_trades"] = len(accepted)

    # 5.13.4 点4：has_liquidation/verdict 只按**实际接受**的篮子计算，
    # 组合约束拒绝掉的候选篮子不得触发 REJECT。
    accepted_basket_ids = {t.get("pair_id") for t in accepted}
    rejected_basket_ids = {t.get("pair_id") for t in rejected}
    liquidation_events = [ev for ev in liquidation_events
                          if ev.get("pair_id") in accepted_basket_ids]
    has_liquidation = any(t.get("liquidated") for t in accepted)

    n_stop_exits = sum(1 for t in accepted if t.get("exit_reason") in ("stop", "stop_gap"))
    n_sync_exits = sum(1 for t in accepted if t.get("exit_reason") == "protective_sync_exit")
    n_gap_through_liq = sum(1 for t in accepted if t.get("gap_through_liq"))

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
        "n_stop_exits": n_stop_exits,
        "n_sync_exits": n_sync_exits,
        "n_gap_through_liq": n_gap_through_liq,
        "n_accepted": len(accepted),
        "n_rejected": len(rejected),
        "n_accepted_baskets": len(accepted_basket_ids),
        "n_rejected_baskets": len(rejected_basket_ids),
        "n_legs": len(accepted),
        "portfolio": portfolio_metrics,
        "portfolio_curve": curve,
        "skipped": skipped,
        "trades_sample": accepted[:10],
        "has_liquidation": has_liquidation,
        "liquidation_events": liquidation_events[:50],
        "n_liquidation_events": len(liquidation_events),
        "liquidation_audit": {
            "leverage": leverage,
            "liq_distance": liq_distance,
            "n_breaches": len(liquidation_events),
            "breaches": liquidation_events[:20],
        },
        "verdict": verdict,
    }
