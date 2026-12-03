"""跨资产组合回测：在轮74硬化口径上叠加跨币组合资金约束。

设计原则（来自 X1 预注册 crossasset_atr_transfer_v1.json）：
- 复用 swing_backtest.backtest_signals 的单币成交语义（下一根open入场、跳空按open成交、
  stop优先于TP、真实funding时间戳、触及空洞跳过、逐笔stop安全闸、同币单仓）。
- 跨币组合层只做：全局时间排序 + 保证金占用约束 + 按平仓时间复利。
- 不改单币成交语义；不把三条独立曲线简单相加。
- 逐杠杆(5/10/20)/成本档(1x/2x/3x)独立判定。

组合资金约束：
- 每币保证金上限 3%（size_frac=0.03，与单币回测的 0.10 不同）。
- 最多 3 个同时持仓（三币各一）。
- 总保证金 ≤ 10%。
- 三币同时发信号总保证金超 10% 时，按 symbol 字母序（BTC<ETH<SOL）确定性拒绝，
  与未来收益无关。
- 按全局平仓时间排序复利，退出释放保证金后才可接新仓。

注意：单币 backtest_signals 用 size_frac=0.10（10%），跨资产组合用 size_frac=0.03（3%）。
这是因为三币组合下总保证金要控制在 10% 以内，每币只能分 3%。exposure_mult 仍为
leverage*size_frac，所以 5x*3%=15% 名义敞口（而非单币的 5x*10%=50%）。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from quantbox.data.perpetual import dataset_dir
from quantbox.paths import DATA_DIR
from quantbox.research.swing_backtest import (
    LeverageModel,
    SwingConfig,
    backtest_signals,
    closed_trade_equity_curve,
    load_costs,
    load_swing_data,
    stop_safety_report,
    summarize_trades,
    verdict_leverage_gate,
)
from quantbox.research.swing_signals import SIGNAL_REGISTRY


# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrossAssetConfig:
    """跨资产组合配置（X1 预注册冻结）。"""

    symbols: tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT")
    timeframe: str = "1h"
    # 组合资金约束
    margin_cap_per_symbol: float = 0.03  # 每币保证金上限 3%
    max_concurrent_positions: int = 3
    total_margin_cap: float = 0.10  # 总保证金 ≤ 10%
    # 单币回测语义（与轮74一致）
    max_hold_bars: int = 72
    cooldown_bars: int = 48  # 信号生成时的冷却，不是组合层
    warmup_bars: int = 720  # 上市暖机：不足720bar不得交易
    # 成本/杠杆档
    leverage_tiers: tuple[int, ...] = (5, 10, 20)
    cost_tiers: tuple[str, ...] = ("1x", "2x", "3x")
    primary_cost_tier: str = "2x"
    initial_equity: float = 1.0


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------


@dataclass
class AssetData:
    """单个标的的加载结果。"""

    symbol: str
    ohlcv: pd.DataFrame
    funding: pd.DataFrame
    known_gaps: list[dict]
    costs: dict
    listing_bar: int  # 上市后暖机结束的 bar 索引（listing + warmup_bars）


def load_cross_asset_data(
    symbols: tuple[str, ...],
    *,
    timeframe: str = "1h",
    warmup_bars: int = 720,
    root: Path | str = DATA_DIR,
    exchange_id: str = "okx",
) -> dict[str, AssetData]:
    """加载多币数据，计算各币上市暖机结束 bar。

    上市暖机：从该币首根 OHLCV 起，需积累 warmup_bars 根 bar 才允许交易。
    这防止上市初期流动性差/信号不足导致的虚假交易。
    """
    assets: dict[str, AssetData] = {}
    for symbol in symbols:
        ohlcv, funding, known_gaps = load_swing_data(
            symbol, exchange_id=exchange_id, timeframe=timeframe, root=root
        )
        costs = load_costs(symbol, exchange_id=exchange_id, root=root)
        listing_bar = min(warmup_bars, len(ohlcv))  # 从首根起 warmup_bars 后才允许交易
        assets[symbol] = AssetData(
            symbol=symbol,
            ohlcv=ohlcv,
            funding=funding,
            known_gaps=known_gaps,
            costs=costs,
            listing_bar=listing_bar,
        )
    return assets


# ---------------------------------------------------------------------------
# 组合层：保证金约束 + 全局复利
# ---------------------------------------------------------------------------


@dataclass
class _PositionSlot:
    """组合层持仓槽：跟踪某币当前占用保证金。"""

    symbol: str
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    margin_used: float  # 该仓占用的保证金比例（=size_frac）


def _apply_portfolio_constraints(
    all_trades: list[dict],
    *,
    margin_cap_per_symbol: float,
    max_concurrent_positions: int,
    total_margin_cap: float,
    basket_key: str = "pair_id",
) -> tuple[list[dict], list[dict]]:
    """按**篮子**整篮一次性 ACCEPT/REJECT 应用保证金约束（U4-C, 5.13.4）。

    返回 (accepted_trades, rejected_trades)。rejected 含拒绝原因。

    原子性（U4-C 核心）：同一 basket_key（默认 pair_id）的所有腿视为一个**原子篮子**，
    先按整篮计算总保证金、单币冲突和并发上限，整篮一次性 ACCEPT 或 REJECT，再展开逐腿
    记账；绝不产生“部分接受/孤儿腿”（一侧成交另一侧被拒的破缺市场中性篮子）。
    无 basket_key 的 trade 各自成单腿篮子（如单资产 swing），行为与旧逐笔一致。

    保证金按实际权重：每腿保证金 = margin_cap_per_symbol * weight（weight 缺省 1.0）。
    多空各侧权重和=1 时，单侧总保证金=margin_cap_per_symbol，双侧=2*margin_cap_per_symbol，
    不再用 margin_cap_per_symbol * 腿数 高估。

    约束：
    - 篮内不得含重复币；任一腿与活跃仓同币冲突 -> 整篮拒绝。
    - 活跃腿数 + 本篮腿数 <= max_concurrent_positions。
    - sum(活跃仓保证金) + 本篮保证金 <= total_margin_cap。
    拒绝顺序：篮子按 (entry_ts, basket_id) 确定性排序，与未来收益无关。
    """
    # 1. 分组为篮子；无 basket_key 的 trade 各自成单腿篮子（确定性 key）
    baskets: dict[str, list[dict]] = {}
    order: list[str] = []
    for idx, trade in enumerate(all_trades):
        key = trade.get(basket_key)
        key = f"__singleton_{idx}" if key is None else str(key)
        if key not in baskets:
            baskets[key] = []
            order.append(key)
        baskets[key].append(trade)

    def _basket_entry(key: str) -> pd.Timestamp:
        return min(leg["entry_ts"] for leg in baskets[key])

    def _basket_min_symbol(key: str) -> str:
        return min(str(leg["symbol"]) for leg in baskets[key])

    # 确定性排序：入场时间 -> 篮内最小 symbol（单腿篮即该币，保持字母序 tie-break）-> key。
    sorted_keys = sorted(order, key=lambda k: (_basket_entry(k), _basket_min_symbol(k), k))

    accepted: list[dict] = []
    rejected: list[dict] = []
    active: list[_PositionSlot] = []

    for key in sorted_keys:
        legs = baskets[key]
        entry_ts = _basket_entry(key)
        # 释放已平仓的槽位
        active = [s for s in active if s.exit_ts > entry_ts]
        active_symbols = {s.symbol for s in active}
        current_total = sum(s.margin_used for s in active)

        # 逐腿保证金（按权重）+ 篮子符号集
        leg_margins = [margin_cap_per_symbol * float(leg.get("weight", 1.0)) for leg in legs]
        basket_margin = sum(leg_margins)
        basket_symbols = [leg["symbol"] for leg in legs]

        reason: str | None = None
        if len(set(basket_symbols)) != len(basket_symbols):
            reason = "overlap_same_symbol_within_basket"
        elif active_symbols & set(basket_symbols):
            reason = "overlap_same_symbol"
        elif len(active) + len(legs) > max_concurrent_positions:
            reason = "max_concurrent_positions"
        elif current_total + basket_margin > total_margin_cap + 1e-12:
            reason = "total_margin_cap"

        if reason is not None:
            for leg in legs:
                leg["reject_reason"] = reason
                rejected.append(leg)
            continue

        # 整篮接受：逐腿登记保证金和活跃槽
        for leg, m in zip(legs, leg_margins):
            leg["margin_used"] = m
            accepted.append(leg)
            active.append(
                _PositionSlot(
                    symbol=leg["symbol"],
                    entry_ts=entry_ts,
                    exit_ts=leg["exit_ts"],
                    margin_used=m,
                )
            )

    return accepted, rejected


def _portfolio_equity_curve(
    accepted_trades: list[dict],
    *,
    initial_equity: float = 1.0,
    scaled: bool = True,
) -> tuple[list[dict], dict]:
    """按全局平仓时间排序复利生成组合净值曲线。

    **同一 exit_ts 退出的多笔交易（如截面动量的 long+short 对）必须先聚合收益再更新净值**，
    不能逐腿 `equity *= (1+ret)`--否则会引入虚假的交叉乘积项
    （(1+a)(1+b) = 1+a+b+ab != 1+(a+b)）。聚合后 equity *= (1 + sum(rets))。
    返回 (curve, metrics)。curve 每项 {time, equity, return, symbol}。
    """
    if not accepted_trades:
        return [], {
            "total_return_compounded": 0.0,
            "scaled_total_return_compounded": 0.0,
            "max_drawdown": 0.0,
            "ruined": False,
            "n_trades": 0,
        }
    col = "scaled_net_pnl" if scaled else "net_pnl"
    # 按平仓时间稳定排序
    ordered = sorted(accepted_trades, key=lambda t: t["exit_ts"])
    # 同一 exit_ts 的交易聚合为一个净值更新点
    groups: list[tuple[pd.Timestamp, list[dict]]] = []
    for trade in ordered:
        if groups and groups[-1][0] == trade["exit_ts"]:
            groups[-1][1].append(trade)
        else:
            groups.append((trade["exit_ts"], [trade]))
    equity = float(initial_equity)
    curve: list[dict] = []
    peak = equity
    max_dd = 0.0
    for exit_ts, grp in groups:
        ret = sum(float(t.get(col, 0.0)) for t in grp)
        equity *= 1.0 + ret
        if equity <= 0.0:
            equity = 0.0
        peak = max(peak, equity)
        if peak > 0:
            dd = (peak - equity) / peak
            max_dd = max(max_dd, dd)
        curve.append(
            {
                "time": str(exit_ts),
                "equity": float(equity),
                "return": ret,
                "symbol": ",".join(t["symbol"] for t in grp),
            }
        )
    ruined = equity <= 0.0
    total_ret = equity / initial_equity - 1.0 if initial_equity > 0 else 0.0
    metrics = {
        "total_return_compounded": total_ret if not scaled else None,
        "scaled_total_return_compounded": total_ret if scaled else None,
        "max_drawdown": float(max_dd),
        "ruined": ruined,
        "scaled_ruined": ruined,
        "n_trades": len(ordered),
    }
    return curve, metrics


# ---------------------------------------------------------------------------
# 主回测：逐币 backtest_signals + 组合层叠加
# ---------------------------------------------------------------------------


def _daily_portfolio_sharpe(curve: list[dict]) -> float | None:
    """基于组合净值曲线的每日收益序列计算年化 Sharpe（正确频率）。

    旧实现用每笔 scaled_net_pnl 序列配 sqrt(3*365)，假设约3笔/天(carry频率)，
    对持有72bar(3天)的方向策略频率完全错误。正确做法：把按平仓时间复利的
    组合净值重采样为每日权益，算每日收益率，用 sqrt(365) 年化（1d bar 频率）。
    n_daily<3 或 std==0 返回 None。
    """
    if not curve:
        return None
    eq = pd.Series(
        [float(p["equity"]) for p in curve],
        index=pd.to_datetime([p["time"] for p in curve]),
    ).sort_index()
    # 重采样为日频，取每日最末已知权益（forward-fill 直到下一成交点）
    daily_eq = eq.resample("1D").last().ffill()
    daily_ret = daily_eq.pct_change().dropna()
    if len(daily_ret) < 3 or float(daily_ret.std(ddof=1)) == 0.0:
        return None
    raw = float(daily_ret.mean() / daily_ret.std(ddof=1))
    return raw * math.sqrt(365)


def _build_leverage_model(costs: dict, leverage: int, size_frac: float) -> LeverageModel:
    """从 costs.json 构建 LeverageModel，支持 3x 成本档。"""
    # LeverageModel.from_costs 只读 base/2x；3x 需手动构造
    if leverage <= 0:
        raise ValueError(f"杠杆必须为正: {leverage}")
    base = costs.get("base", {})
    tier2x = costs.get("2x", {})
    # 3x 档：在 2x 基础上再放大（保守：fee/slip×3, funding_mult×3）
    tier3x = costs.get("3x")
    if tier3x is None:
        tier3x = {
            "maker_fee_rate": float(tier2x.get("maker_fee_rate", 0.0004)) * 1.5,
            "taker_fee_rate": float(tier2x.get("taker_fee_rate", 0.001)) * 1.5,
            "slippage_bps_per_side": float(tier2x.get("slippage_bps_per_side", 10.0)) * 1.5,
            "funding_multiplier": float(tier2x.get("funding_multiplier", 2.0)) * 1.5,
            "round_trip_taker_cost_bps_ex_funding": float(
                tier2x.get("round_trip_taker_cost_bps_ex_funding", 40.0)
            ) * 1.5,
        }
    # 构造 LeverageModel（复用 from_costs 的 base/2x，再补 3x）
    lev = LeverageModel.from_costs(costs, leverage=leverage, size_frac=size_frac)
    # 注入 3x 档（LeverageModel 是 dataclass，可改字段）
    object.__setattr__(lev, "rt_cost_3x", tier3x["round_trip_taker_cost_bps_ex_funding"] / 10000.0)
    object.__setattr__(lev, "funding_mult_3x", tier3x["funding_multiplier"])
    return lev


def _rt_cost_for_tier(lev: LeverageModel, cost_tier: str) -> float:
    """按成本档取 round-trip taker cost。"""
    if cost_tier == "1x":
        return lev.rt_cost_1x
    if cost_tier == "2x":
        return lev.rt_cost_2x
    if cost_tier == "3x":
        return getattr(lev, "rt_cost_3x", lev.rt_cost_2x * 1.5)
    raise ValueError(f"未知成本档: {cost_tier}")


def _funding_mult_for_tier(lev: LeverageModel, cost_tier: str) -> float:
    """按成本档取 funding multiplier。"""
    if cost_tier == "1x":
        return lev.funding_mult_1x
    if cost_tier == "2x":
        return lev.funding_mult_2x
    if cost_tier == "3x":
        return getattr(lev, "funding_mult_3x", lev.funding_mult_2x * 1.5)
    raise ValueError(f"未知成本档: {cost_tier}")


def run_cross_asset_backtest(
    assets: dict[str, AssetData],
    signals_by_symbol: dict[str, pd.DataFrame],
    *,
    cfg: CrossAssetConfig,
    leverage: int,
    cost_tier: str,
    fit_end: pd.Timestamp | None = None,
    oos_start: pd.Timestamp | None = None,
) -> dict:
    """对冻结配置运行一次跨资产组合回测。

    signals_by_symbol: 每币的信号 DataFrame（含 entry_bar/side/stop_distance/
    take_profit_distance 列）。必须由调用方按 fit 段冻结参数生成。

    fit_end/oos_start: 若提供，只统计 OOS 段（entry_ts >= oos_start）的 trades，
    但 backtest 仍跑全段以保证持仓连续性（避免在 OOS 边界强行平仓）。

    返回 {per_symbol, portfolio, verdict, skipped}。
    """
    if leverage not in cfg.leverage_tiers:
        raise ValueError(f"杠杆 {leverage} 不在允许档 {cfg.leverage_tiers}")
    if cost_tier not in cfg.cost_tiers:
        raise ValueError(f"成本档 {cost_tier} 不在允许档 {cfg.cost_tiers}")

    size_frac = cfg.margin_cap_per_symbol
    cfg_single = SwingConfig(
        max_hold_bars=cfg.max_hold_bars,
        stop_distance=0.03,
        take_profit_distance=0.06,
    )

    per_symbol_results: dict[str, dict] = {}
    all_trades: list[dict] = []
    skipped = {
        "overlap": 0,
        "funding_gap": 0,
        "unsafe_stop": 0,
        "warmup": 0,
        "pre_oos": 0,
    }

    for symbol, asset in assets.items():
        ohlcv = asset.ohlcv
        funding = asset.funding
        known_gaps = asset.known_gaps
        signals = signals_by_symbol.get(symbol)
        if signals is None or signals.empty:
            per_symbol_results[symbol] = {
                "n_trades": 0, "trades": [], "reason": "no_signals"
            }
            continue

        # 上市暖机过滤：entry_bar < listing_bar 的信号跳过
        listing_bar = asset.listing_bar
        pre_warmup = signals[signals["entry_bar"] < listing_bar]
        skipped["warmup"] += int(len(pre_warmup))
        signals = signals[signals["entry_bar"] >= listing_bar].copy()
        if signals.empty:
            per_symbol_results[symbol] = {
                "n_trades": 0, "trades": [], "reason": "all_warmup_filtered"
            }
            continue

        lev = _build_leverage_model(asset.costs, leverage, size_frac)

        # stop 安全闸：不安全整批拒绝该杠杆档
        safety = stop_safety_report(signals, cfg_single, lev)
        if not safety["passed"]:
            skipped["unsafe_stop"] += int(safety["n_unsafe"])
            per_symbol_results[symbol] = {
                "n_trades": 0,
                "trades": [],
                "reason": f"unsafe_stop_{leverage}x",
                "n_unsafe": int(safety["n_unsafe"]),
                "stop_distance_cap": float(safety["stop_distance_cap"]),
            }
            continue

        # 单币 backtest_signals（复用轮74语义）
        # 注意：backtest_signals 的 cost_tier 只支持 "1x"/"2x"，3x 需后处理
        bt_cost_tier = cost_tier if cost_tier in ("1x", "2x") else "2x"
        trades = backtest_signals(
            ohlcv,
            signals,
            lev=lev,
            cfg=cfg_single,
            funding=funding,
            cost_tier=bt_cost_tier,
            known_funding_gaps=known_gaps,
        )
        skipped["overlap"] += int(trades.attrs.get("skipped_overlapping_signals", 0))
        skipped["funding_gap"] += int(trades.attrs.get("skipped_funding_gap_signals", 0))

        if trades.empty:
            per_symbol_results[symbol] = {
                "n_trades": 0, "trades": [], "reason": "no_closed_trades"
            }
            continue

        # 3x 成本档：在 2x 基础上补算额外成本与额外 funding，并保持逐笔守恒
        # （cost 列也必须升到 3x，否则 price_pnl+funding_pnl-cost != net_pnl，守恒测试会破）。
        if cost_tier == "3x":
            rt_3x = _rt_cost_for_tier(lev, "3x")
            rt_2x = _rt_cost_for_tier(lev, "2x")
            fm_3x = _funding_mult_for_tier(lev, "3x")
            fm_2x = _funding_mult_for_tier(lev, "2x")
            trades = trades.copy()
            exposure = lev.exposure_mult()
            # funding_pnl 列当前是 raw_funding_sum * fm_2x；还原 raw 再乘 fm_3x
            raw_funding = trades["funding_pnl"] / fm_2x
            trades["funding_pnl"] = raw_funding * fm_3x
            # cost 列升到 3x（往返 taker 成本含费+滑点，不含 funding）
            trades["cost"] = rt_3x
            # net_pnl = price_pnl + funding_pnl - cost（逐笔守恒）
            trades["net_pnl"] = trades["price_pnl"] + trades["funding_pnl"] - trades["cost"]
            trades["scaled_net_pnl"] = trades["net_pnl"] * exposure

        # 转为 dict 列表，附加 symbol。
        # entry_ts/exit_ts 直接取 backtest_signals 已写入的列（entry 在信号bar的下一根 open），
        # 不能用 ohlcv.index[entry_bar]——entry_bar 是信号bar索引，真实成交锚点是 entry_bar+1。
        # 历史bug曾用 ohlcv.index[entry_bar] 覆盖，使跨资产 entry_ts 比真实成交早一根bar，
        # 导致组合层保证金占用判断偏移一根bar（X1预注册要求的入场时点被破坏）。
        trade_records: list[dict] = []
        for row in trades.itertuples(index=False):
            rec = {
                "symbol": symbol,
                "entry_bar": int(row.entry_bar),
                "exit_bar": int(row.exit_bar),
                "side": int(row.side),
                "entry_ts": pd.Timestamp(row.entry_ts) if pd.notna(row.entry_ts) else None,
                "exit_ts": pd.Timestamp(row.exit_ts) if pd.notna(row.exit_ts) else None,
                "entry_price": float(row.entry_price),
                "exit_price": float(row.exit_price),
                "hold_bars": int(row.hold_bars),
                "exit_reason": row.exit_reason,
                "price_pnl": float(row.price_pnl),
                "cost": float(row.cost),
                "funding_pnl": float(row.funding_pnl),
                "net_pnl": float(row.net_pnl),
                "scaled_net_pnl": float(row.scaled_net_pnl),
                "funding_periods": int(getattr(row, "funding_periods", 0)),
                "max_favorable": float(getattr(row, "max_favorable", 0.0)),
                "max_adverse": float(getattr(row, "max_adverse", 0.0)),
            }
            if rec["entry_ts"] is not None and rec["exit_ts"] is not None:
                trade_records.append(rec)

        # OOS 过滤：若提供 oos_start，只保留 entry_ts >= oos_start 的 trades
        if oos_start is not None:
            pre_oos = [r for r in trade_records if r["entry_ts"] < oos_start]
            skipped["pre_oos"] += len(pre_oos)
            trade_records = [r for r in trade_records if r["entry_ts"] >= oos_start]

        per_symbol_results[symbol] = {
            "n_trades": len(trade_records),
            "trades": trade_records,
            "reason": "ok" if trade_records else "no_oos_trades",
        }
        all_trades.extend(trade_records)

    # 组合层：保证金约束 + 全局复利
    accepted, rejected = _apply_portfolio_constraints(
        all_trades,
        margin_cap_per_symbol=cfg.margin_cap_per_symbol,
        max_concurrent_positions=cfg.max_concurrent_positions,
        total_margin_cap=cfg.total_margin_cap,
    )

    curve, portfolio_metrics = _portfolio_equity_curve(
        accepted, initial_equity=cfg.initial_equity, scaled=True
    )

    # 逐币复利（用于 worst_symbol_gate）
    per_symbol_compound: dict[str, float] = {}
    for symbol in assets:
        sym_trades = [t for t in accepted if t["symbol"] == symbol]
        if not sym_trades:
            per_symbol_compound[symbol] = 0.0
            continue
        eq = cfg.initial_equity
        for t in sorted(sym_trades, key=lambda x: x["exit_ts"]):
            eq *= 1.0 + float(t["scaled_net_pnl"])
            if eq <= 0:
                eq = 0.0
                break
        per_symbol_compound[symbol] = eq / cfg.initial_equity - 1.0

    # 组合 sharpe：基于每日组合净值（正确频率），不再用每笔 scaled_net_pnl 配 sqrt(3*365)
    n_trades = len(accepted)
    portfolio_sharpe = _daily_portfolio_sharpe(curve)

    portfolio_metrics["scaled_sharpe"] = portfolio_sharpe
    portfolio_metrics["n_trades"] = n_trades

    # 逐bar强平审计：检查是否有交易的最大不利波动触及/越过保守强平距离。
    # liq_distance = 0.6/leverage；max_adverse 是持仓期最不利价位相对入场价的比例。
    # 若 |max_adverse| >= liq_distance，说明盘中曾触及强平价，即使止损先成交也属高风险。
    liq_distance = 0.6 / max(leverage, 1.0)
    liq_breach = [
        {"symbol": t["symbol"], "entry_ts": str(t["entry_ts"]),
         "max_adverse": float(t.get("max_adverse", 0.0)), "liq_distance": liq_distance}
        for t in accepted
        if abs(float(t.get("max_adverse", 0.0))) >= liq_distance
    ]

    return {
        "leverage": leverage,
        "cost_tier": cost_tier,
        "per_symbol": per_symbol_results,
        "per_symbol_compound_return": per_symbol_compound,
        "portfolio": portfolio_metrics,
        "portfolio_curve": curve,
        "n_accepted": n_trades,
        "n_rejected": len(rejected),
        "rejected_sample": rejected[:10],
        "skipped": skipped,
        "liquidation_audit": {
            "leverage": leverage,
            "liq_distance": liq_distance,
            "n_breaches": len(liq_breach),
            "breaches": liq_breach[:20],
        },
        "verdict": _portfolio_verdict(
            portfolio_metrics, per_symbol_compound, cfg=cfg, leverage=leverage
        ),
    }


def _portfolio_verdict(
    portfolio: dict,
    per_symbol_compound: dict[str, float],
    *,
    cfg: CrossAssetConfig,
    leverage: int,
) -> str:
    """组合级 verdict（不是最终晋级 verdict，只是 X4 门槛判断）。"""
    n = portfolio.get("n_trades", 0)
    if n == 0:
        return "reject_no_trades"
    if portfolio.get("ruined"):
        return "reject_ruined"
    # 样本门：三币合计 >=60 且每币 >=15（调用方需用 per_symbol 检查每币）
    # 这里只检查合计
    if n < 60:
        return "reject_insufficient_total_trades"
    ret = portfolio.get("scaled_total_return_compounded", 0.0) or 0.0
    sh = portfolio.get("scaled_sharpe")
    if ret <= 0:
        return "reject_nonpositive_return"
    if sh is None or sh <= 0:
        return "reject_nonpositive_sharpe"
    # worst symbol gate（5x: -10%）
    if leverage == 5:
        worst = min(per_symbol_compound.values()) if per_symbol_compound else 0.0
        if worst < -0.10:
            return "reject_worst_symbol_5x"
    return "needs_statistical_stress"


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------


def run_cross_asset_probe(
    family_id: str = "atr_trailing",
    symbols: tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT"),
    *,
    leverage_tiers: tuple[int, ...] = (5, 10, 20),
    cost_tiers: tuple[str, ...] = ("1x", "2x", "3x"),
    fit_frac: float = 0.70,
    root: Path | str = DATA_DIR,
    output_dir: Path | str | None = None,
) -> dict:
    """跨资产迁移诊断探针：对冻结配置跑所有杠杆×成本档组合。

    fit_frac: fit 段占比（前 70% fit，后 30% OOS），与单币 multiwindow 一致。
    """
    cfg = CrossAssetConfig(symbols=symbols, leverage_tiers=leverage_tiers, cost_tiers=cost_tiers)
    assets = load_cross_asset_data(symbols, timeframe=cfg.timeframe, warmup_bars=cfg.warmup_bars, root=root)

    # 用最早币的起点和最晚币的终点定全段（各币长度不同）
    all_starts = [a.ohlcv.index[0] for a in assets.values()]
    all_ends = [a.ohlcv.index[-1] for a in assets.values()]
    global_start = max(all_starts)  # 三币都有数据的起点
    global_end = min(all_ends)
    fit_end_ts = global_start + (global_end - global_start) * fit_frac
    oos_start_ts = fit_end_ts

    # 生成信号（每币独立，用各自全段数据，fit 段冻结参数）
    signal_fn = SIGNAL_REGISTRY.get(family_id)
    if signal_fn is None:
        raise ValueError(f"未知信号家族: {family_id}; 可用: {list(SIGNAL_REGISTRY.keys())}")

    signals_by_symbol: dict[str, pd.DataFrame] = {}
    fit_params_by_symbol: dict[str, dict] = {}
    for symbol, asset in assets.items():
        ohlcv = asset.ohlcv
        # fit 段：从 global_start 到 fit_end_ts
        fit_mask = (ohlcv.index >= global_start) & (ohlcv.index < fit_end_ts)
        fit_ohlcv = ohlcv.loc[fit_mask]
        if len(fit_ohlcv) < 200:
            signals_by_symbol[symbol] = pd.DataFrame()
            continue
        # 信号函数可能在 fit 段冻结参数（freeze_params）
        freeze_fn_name = f"{family_id}_freeze_params"
        freeze_fn = None
        try:
            import quantbox.research.swing_signals as sigmod
            freeze_fn = getattr(sigmod, freeze_fn_name, None)
        except Exception:
            pass
        fit_params = {}
        if freeze_fn is not None:
            try:
                fit_params = freeze_fn(fit_ohlcv) or {}
            except Exception:
                fit_params = {}
        fit_params_by_symbol[symbol] = fit_params

        # 用全段数据生成信号（参数已在 fit 冻结）
        compute_fn_name = f"{family_id}_compute"
        try:
            import quantbox.research.swing_signals as sigmod
            compute_fn = getattr(sigmod, compute_fn_name, None)
        except Exception:
            compute_fn = None
        if compute_fn is None:
            # 回退到 registry 注册的函数
            compute_fn = signal_fn
        try:
            sig = compute_fn(ohlcv, **fit_params) if fit_params else compute_fn(ohlcv)
        except Exception:
            sig = signal_fn(ohlcv)
        # 统一为 DataFrame
        if isinstance(sig, pd.Series):
            from quantbox.research.swing_signals import signals_to_entries
            sig = signals_to_entries(sig, ohlcv, cooldown_bars=cfg.cooldown_bars)
        signals_by_symbol[symbol] = sig if sig is not None else pd.DataFrame()

    # 逐杠杆×成本档跑
    results: list[dict] = []
    for leverage in leverage_tiers:
        for cost_tier in cost_tiers:
            res = run_cross_asset_backtest(
                assets,
                signals_by_symbol,
                cfg=cfg,
                leverage=leverage,
                cost_tier=cost_tier,
                fit_end=fit_end_ts,
                oos_start=oos_start_ts,
            )
            results.append(res)

    summary = {
        "family_id": family_id,
        "symbols": list(symbols),
        "global_start": str(global_start),
        "global_end": str(global_end),
        "fit_end": str(fit_end_ts),
        "oos_start": str(oos_start_ts),
        "fit_params_by_symbol": fit_params_by_symbol,
        "results": results,
    }

    # 落盘证据
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"cross_asset_{family_id}_probe.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
        )

    return summary
