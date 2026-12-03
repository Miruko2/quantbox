"""Frozen Binance metrics v3 / M3 large-trader-tilt sectional signal.

Only point-in-time top-trader ratios and registered next-bar timestamps are read.
The module builds decisions, directions, and equal-weight legs without reading prices,
returns, PnL, labels, or gate outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.research.binance_metrics_v3_join import DEFAULT_JOIN_PATH
from quantbox.research.candidate_spec_v2 import (
    AUDIT_PASSED_SYMBOLS,
    FROZEN_COST_ASSUMPTION,
    M3_FIXED_ENTRY_RULE,
    M3_FIXED_HOLD_HOURS,
    M3_FIXED_WINDOW,
)

M3_SPEC_ID = "binance_metrics_v3_m3_large_trader_tilt_sectional_001"
M3_REQUIRED_PANEL_COLUMNS = (
    "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio",
    "entry_bar_open_ts",
    "m3_join_ready",
)

M3_FORMAL_SPEC: dict[str, Any] = {
    "spec_id": M3_SPEC_ID,
    "created_at": "2026-08-22T00:00:00+00:00",
    "hunting_ground": "large_trader_tilt_sectional",
    "symbols": sorted(AUDIT_PASSED_SYMBOLS),
    "entry_rule": {
        "description": (
            "每天 UTC 00:00 决策：large_trader_tilt = "
            "log(sum_toptrader_long_short_ratio) - "
            "log(count_toptrader_long_short_ratio)；在当时合格币集中做多最高 3 币、"
            "做空最低 3 币，UTC 01:00 下一根开盘入场，6 腿总名义等分"
        ),
        **M3_FIXED_ENTRY_RULE,
    },
    "exit_rule": {
        "description": "固定持有 24h，在入场后第 24 小时开盘退出；不扫描持有期",
        "fixed_hold_hours": M3_FIXED_HOLD_HOURS,
    },
    "cost_assumption": dict(FROZEN_COST_ASSUMPTION),
    "economic_mechanism": (
        "同一 top-trader 人群中，持仓量多空比相对账户数多空比更高，表示较大"
        "账户的名义仓位更偏多；反之更偏空。若头部资金包含信息，最高倾斜组应"
        "相对最低倾斜组产生正的截面收益"
    ),
    "falsifiable_prediction": {
        "statement": (
            "24h 成本后多空篮子收益必须为正，且所选多腿平均 tilt 减空腿平均 "
            "tilt 的差越大，篮子 edge 应越强"
        ),
        "check_method": "edge_increases_in_entry_abs_z",
    },
    "orthogonality_claim": (
        "alpha 排序键只来自 Binance top-trader 持仓量/账户数比率差，不使用价格"
        "动量、basis 或 funding 作为排序信号；仍对冻结参照家族执行持仓重合检验"
    ),
    "backtest_window": dict(M3_FIXED_WINDOW),
}


@dataclass(frozen=True)
class M3SignalBuild:
    basket_legs: pd.DataFrame
    audit: dict[str, Any]


def load_m3_pit_panel(
    *,
    path: str | Path = DEFAULT_JOIN_PATH,
    as_of: str = "2026-07-12",
    symbols: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Load only point-in-time M3 ranking columns and enforce the as-of bound."""
    selected = tuple(sorted(AUDIT_PASSED_SYMBOLS if symbols is None else symbols))
    panel = pd.read_parquet(Path(path), columns=list(M3_REQUIRED_PANEL_COLUMNS))
    if not isinstance(panel.index, pd.MultiIndex) or list(panel.index.names) != [
        "decision_ts", "ccy",
    ]:
        raise ValueError("M3 PIT panel 索引必须是 decision_ts × ccy")
    decisions = pd.DatetimeIndex(panel.index.get_level_values("decision_ts"))
    ccys = panel.index.get_level_values("ccy")
    mask = (decisions <= pd.Timestamp(as_of)) & ccys.isin(selected)
    out = panel.loc[mask].sort_index()
    if out.empty or set(out.index.get_level_values("ccy")) != set(selected):
        raise ValueError("M3 PIT panel 在 as_of 前未覆盖完整正式币池")
    return out


def _cutoff_is_tied(values: np.ndarray, *, basket_size: int) -> tuple[bool, bool]:
    """Return whether either selected cutoff ties its first excluded neighbour."""
    low_tied = bool(values[basket_size - 1] == values[basket_size])
    high_tied = bool(values[-basket_size] == values[-basket_size - 1])
    return low_tied, high_tied


def build_m3_basket_frame(
    panel: pd.DataFrame,
    *,
    spec: dict[str, Any] = M3_FORMAL_SPEC,
) -> M3SignalBuild:
    """Build daily equal-weight M3 legs from decision-time fields only."""
    if not isinstance(panel.index, pd.MultiIndex) or list(panel.index.names) != [
        "decision_ts", "ccy",
    ]:
        raise ValueError("M3 panel 索引必须是 decision_ts × ccy")
    missing = sorted(set(M3_REQUIRED_PANEL_COLUMNS) - set(panel.columns))
    if missing:
        raise ValueError(f"M3 panel 缺列: {missing}")

    er = spec["entry_rule"]
    start = pd.Timestamp(spec["backtest_window"]["start"])
    end = pd.Timestamp(spec["backtest_window"]["end"])
    decision_hour = int(er["decision_hour_utc"])
    entry_delay = pd.Timedelta(hours=int(er["entry_delay_hours"]))
    hold = pd.Timedelta(hours=int(spec["exit_rule"]["fixed_hold_hours"]))
    basket_size = int(er["basket_size"])
    min_width = int(er["min_cross_section_width"])
    selected = tuple(spec["symbols"])

    ccys = panel.index.get_level_values("ccy")
    work = panel.loc[ccys.isin(selected)].sort_index().copy()
    if set(work.index.get_level_values("ccy")) != set(selected):
        raise ValueError("M3 panel 未覆盖规格里的完整币池")

    count_ratio = pd.to_numeric(
        work["count_toptrader_long_short_ratio"], errors="coerce"
    ).where(lambda s: s > 0)
    sum_ratio = pd.to_numeric(
        work["sum_toptrader_long_short_ratio"], errors="coerce"
    ).where(lambda s: s > 0)
    work["large_trader_tilt"] = np.log(sum_ratio) - np.log(count_ratio)
    work["entry_bar_open_ts"] = pd.to_datetime(work["entry_bar_open_ts"])

    decisions = pd.DatetimeIndex(work.index.get_level_values("decision_ts"))
    entries = pd.DatetimeIndex(work["entry_bar_open_ts"])
    exits = entries + hold
    base_mask = (
        work["m3_join_ready"].fillna(False).astype(bool)
        & work["large_trader_tilt"].notna()
        & np.isfinite(work["large_trader_tilt"])
        & (decisions.hour == decision_hour)
        & (decisions >= start)
        & (entries == decisions + entry_delay)
        & (exits <= end)
    )
    eligible = work.loc[base_mask, [
        "large_trader_tilt", "entry_bar_open_ts",
    ]].copy()
    if eligible.empty:
        raise ValueError("M3 冻结规则未产生合格排名行")

    width = eligible.groupby(level="decision_ts").size().astype(int)
    rows: list[dict[str, Any]] = []
    low_cutoff_ties = 0
    high_cutoff_ties = 0
    skipped_narrow = 0
    for decision_ts, group in eligible.groupby(level="decision_ts", sort=True):
        ranked = group.reset_index().sort_values(
            ["large_trader_tilt", "ccy"], kind="mergesort"
        )
        n = len(ranked)
        if n < min_width or n < 2 * basket_size:
            skipped_narrow += 1
            continue
        values = ranked["large_trader_tilt"].to_numpy(dtype=float)
        low_tied, high_tied = _cutoff_is_tied(values, basket_size=basket_size)
        low_cutoff_ties += int(low_tied)
        high_cutoff_ties += int(high_tied)
        if low_tied or high_tied:
            continue

        shorts = ranked.iloc[:basket_size].copy()
        longs = ranked.iloc[-basket_size:].copy()
        tilt_spread = float(
            longs["large_trader_tilt"].mean()
            - shorts["large_trader_tilt"].mean()
        )
        rank_pct = ranked.set_index("ccy")["large_trader_tilt"].rank(
            method="average", pct=True
        )
        for direction, legs in ((-1, shorts), (1, longs)):
            for leg in legs.itertuples(index=False):
                entry_ts = pd.Timestamp(leg.entry_bar_open_ts)
                rows.append({
                    "decision_ts": pd.Timestamp(decision_ts),
                    "ccy": str(leg.ccy),
                    "entry_bar_open_ts": entry_ts,
                    "exit_bar_open_ts": entry_ts + hold,
                    "direction": direction,
                    "large_trader_tilt": float(leg.large_trader_tilt),
                    "tilt_rank_pct": float(rank_pct.loc[str(leg.ccy)]),
                    "basket_tilt_spread": tilt_spread,
                    "cross_section_width": n,
                    "leg_weight": 1.0 / (2 * basket_size),
                })

    if not rows:
        raise ValueError("M3 合格截面不足或全部在入选边界并列")
    legs = pd.DataFrame(rows).set_index(["decision_ts", "ccy"]).sort_index()
    basket_counts = legs.groupby(level="decision_ts").size()
    if not bool((basket_counts == 2 * basket_size).all()):
        raise ValueError("M3 篮子腿数不完整")

    basket_decisions = pd.DatetimeIndex(basket_counts.index)
    selected_counts = {
        str(ccy): int(count)
        for ccy, count in legs.groupby(level="ccy").size().sort_index().items()
    }
    audit = {
        "formal_spec_id": spec["spec_id"],
        "window": dict(spec["backtest_window"]),
        "symbols": len(selected),
        "decision_hour_utc": decision_hour,
        "entry_delay_hours": int(entry_delay / pd.Timedelta(hours=1)),
        "fixed_hold_hours": int(hold / pd.Timedelta(hours=1)),
        "basket_size_per_side": basket_size,
        "min_cross_section_width": min_width,
        "daily_decisions_with_any_eligible_symbol": int(len(width)),
        "daily_decisions_width_ge_min": int((width >= min_width).sum()),
        "daily_decisions_skipped_narrow": skipped_narrow,
        "low_cutoff_ties_skipped": low_cutoff_ties,
        "high_cutoff_ties_skipped": high_cutoff_ties,
        "independent_baskets": int(len(basket_counts)),
        "basket_legs": int(len(legs)),
        "first_decision_ts": str(basket_decisions.min()),
        "last_decision_ts": str(basket_decisions.max()),
        "eligible_width": {
            "min": int(width.min()),
            "median": float(width.median()),
            "max": int(width.max()),
        },
        "selected_legs_by_symbol": selected_counts,
        "tilt_formula": (
            "log(sum_toptrader_long_short_ratio) - "
            "log(count_toptrader_long_short_ratio)"
        ),
        "input_columns_read": list(M3_REQUIRED_PANEL_COLUMNS),
        "entry_or_exit_price_values_read": False,
        "future_prices_read": False,
        "performance_labels_read": False,
        "parameter_or_horizon_scan": False,
    }
    return M3SignalBuild(basket_legs=legs, audit=audit)
