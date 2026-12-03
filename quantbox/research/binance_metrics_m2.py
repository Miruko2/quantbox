"""Binance metrics v3 / M2 新增杠杆主动流延续的冻结信号规格。

本模块只构造正式信号与“去掉 oi24>0”反事实的时点/方向，不读取成交价或收益。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.research.binance_metrics_m1 import expanding_prior_percentile
from quantbox.research.binance_metrics_v3_join import DEFAULT_JOIN_PATH
from quantbox.research.candidate_spec_v2 import (
    AUDIT_PASSED_SYMBOLS,
    FROZEN_COST_ASSUMPTION,
    M2_FIXED_ENTRY_RULE,
    M2_FIXED_HOLD_HOURS,
    M2_FIXED_WINDOW,
)

M2_SPEC_ID = "binance_metrics_v3_m2_oi_taker_flow_continuation_001"
M2_REQUIRED_PANEL_COLUMNS = (
    "sum_open_interest_value",
    "sum_taker_long_short_vol_ratio",
    "closed_close",
    "entry_bar_open_ts",
    "oi_1h_structure_ok",
    "m2_join_ready",
)

M2_FORMAL_SPEC: dict[str, Any] = {
    "spec_id": M2_SPEC_ID,
    "created_at": "2026-08-22T00:00:00+00:00",
    "hunting_ground": "oi_taker_flow_continuation",
    "symbols": sorted(AUDIT_PASSED_SYMBOLS),
    "entry_rule": {
        "description": (
            "决策 t：oi24>0，最近 3 个点时小时的 log(taker long/short ratio) "
            "均值与前 24 个已闭合小时价格方向一致，且 |flow3| 进入本币先验 "
            "expanding 前 10%；t+1h 开盘顺主动流方向入场，同币持仓期内不重入"
        ),
        **M2_FIXED_ENTRY_RULE,
    },
    "exit_rule": {
        "description": "入场后固定持有 8h，在第 8 小时结束时的开盘价退出；不扫描持有期",
        "fixed_hold_hours": M2_FIXED_HOLD_HOURS,
    },
    "cost_assumption": dict(FROZEN_COST_ASSUMPTION),
    "economic_mechanism": (
        "主动成交方向、价格方向与新增 OI 同时确认，区别于只有价格而没有新增仓位的"
        "被动挤压；短期订单流惯性应延续"
    ),
    "falsifiable_prediction": {
        "statement": (
            "8h 成本后顺主动流收益应为正，且移除 oi24>0 过滤后效应应显著减弱"
        ),
        "check_method": "edge_weakens_without_oi_growth",
    },
    "orthogonality_claim": (
        "alpha 输入由 Binance 主动成交比率与 OI 新增共同确认，不是单独价格动量或 "
        "funding carry；仍对四个冻结参照家族执行持仓重合检验"
    ),
    "backtest_window": dict(M2_FIXED_WINDOW),
}


@dataclass(frozen=True)
class M2SignalBuild:
    signals: pd.DataFrame
    without_oi_growth_signals: pd.DataFrame
    audit: dict[str, Any]


def load_m2_pit_panel(
    *,
    path: str | Path = DEFAULT_JOIN_PATH,
    as_of: str = "2026-07-12",
    symbols: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """只装 M2 信号所需点时列，并在装载层执行 as-of 截断。"""
    selected = tuple(sorted(AUDIT_PASSED_SYMBOLS if symbols is None else symbols))
    panel = pd.read_parquet(Path(path), columns=list(M2_REQUIRED_PANEL_COLUMNS))
    if not isinstance(panel.index, pd.MultiIndex) or list(panel.index.names) != [
        "decision_ts", "ccy",
    ]:
        raise ValueError("M2 PIT panel 索引必须是 decision_ts × ccy")
    decisions = pd.DatetimeIndex(panel.index.get_level_values("decision_ts"))
    ccys = panel.index.get_level_values("ccy")
    mask = (decisions <= pd.Timestamp(as_of)) & ccys.isin(selected)
    out = panel.loc[mask].sort_index()
    if out.empty or set(out.index.get_level_values("ccy")) != set(selected):
        raise ValueError("M2 PIT panel 在 as_of 前未覆盖完整正式币池")
    return out


def _symbol_features(rows: pd.DataFrame, *, min_prior: int) -> pd.DataFrame:
    close_raw = pd.to_numeric(rows["closed_close"], errors="coerce")
    close = close_raw.where(close_raw > 0)
    oi_raw = pd.to_numeric(rows["sum_open_interest_value"], errors="coerce")
    oi = oi_raw.where(oi_raw > 0)
    ratio_raw = pd.to_numeric(
        rows["sum_taker_long_short_vol_ratio"], errors="coerce"
    )
    ratio = ratio_raw.where(ratio_raw > 0)

    r24 = np.log(close / close.shift(24))
    oi24 = np.log(oi / oi.shift(24))
    flow3 = np.log(ratio).rolling(3, min_periods=3).mean()
    abs_flow3 = flow3.abs()
    abs_flow_prior_pct = expanding_prior_percentile(
        abs_flow3, min_prior=min_prior
    )
    prior_abs_flow_n = abs_flow3.notna().cumsum() - abs_flow3.notna().astype(int)
    structure_path_ok = (
        rows["oi_1h_structure_ok"].fillna(False).astype(bool)
        .rolling(24, min_periods=24).sum().eq(24)
    )
    return pd.DataFrame({
        "r24": r24,
        "oi24": oi24,
        "flow3": flow3,
        "abs_flow_prior_pct": abs_flow_prior_pct,
        "prior_abs_flow_valid_hours": prior_abs_flow_n.astype("int64"),
        "oi_structure_path_24h_ok": structure_path_ok,
    }, index=rows.index)


def _apply_cooldown(raw: pd.DataFrame, *, cooldown: pd.Timedelta) -> pd.DataFrame:
    kept: list[tuple[pd.Timestamp, str]] = []
    for ccy in raw.index.get_level_values("ccy").unique():
        next_allowed: pd.Timestamp | None = None
        ccy_mask = raw.index.get_level_values("ccy") == ccy
        decisions = raw.index[ccy_mask].get_level_values("decision_ts")
        for decision_ts in decisions:
            if next_allowed is None or decision_ts >= next_allowed:
                kept.append((decision_ts, str(ccy)))
                next_allowed = decision_ts + cooldown
    if not kept:
        return raw.iloc[0:0].copy()
    index = pd.MultiIndex.from_tuples(
        sorted(kept), names=["decision_ts", "ccy"]
    )
    return raw.loc[index].sort_index()


def build_m2_signal_frame(
    panel: pd.DataFrame,
    *,
    spec: dict[str, Any] = M2_FORMAL_SPEC,
) -> M2SignalBuild:
    """机械构造 M2 与无 OI 增长过滤的反事实信号；不读任何未来价格。"""
    if not isinstance(panel.index, pd.MultiIndex) or list(panel.index.names) != [
        "decision_ts", "ccy",
    ]:
        raise ValueError("M2 panel 索引必须是 decision_ts × ccy")
    missing = sorted(set(M2_REQUIRED_PANEL_COLUMNS) - set(panel.columns))
    if missing:
        raise ValueError(f"M2 panel 缺列: {missing}")

    er = spec["entry_rule"]
    start = pd.Timestamp(spec["backtest_window"]["start"])
    end = pd.Timestamp(spec["backtest_window"]["end"])
    min_prior = int(er["min_prior_valid_hours"])
    min_width = int(er["min_cross_section_width"])
    cooldown = pd.Timedelta(hours=int(er["same_symbol_cooldown_hours"]))
    hold = pd.Timedelta(hours=int(spec["exit_rule"]["fixed_hold_hours"]))
    selected = tuple(spec["symbols"])

    ccys = panel.index.get_level_values("ccy")
    work = panel.loc[ccys.isin(selected)].sort_index()
    if set(work.index.get_level_values("ccy")) != set(selected):
        raise ValueError("M2 panel 未覆盖规格里的完整币池")
    width = (
        work["m2_join_ready"].fillna(False).astype(bool)
        .groupby(level="decision_ts").sum().astype(int)
    )

    parts: list[pd.DataFrame] = []
    for ccy in selected:
        rows = work.xs(ccy, level="ccy").sort_index()
        features = _symbol_features(rows, min_prior=min_prior)
        features["entry_bar_open_ts"] = pd.to_datetime(rows["entry_bar_open_ts"])
        features["m2_join_ready"] = rows["m2_join_ready"].fillna(False).astype(bool)
        features["cross_section_width"] = width.reindex(rows.index).fillna(0).astype(int)
        features["ccy"] = ccy
        parts.append(features.set_index("ccy", append=True))
    features = pd.concat(parts).sort_index()

    decisions = pd.DatetimeIndex(features.index.get_level_values("decision_ts"))
    expected_entry = decisions + pd.Timedelta(hours=1)
    entry_ts = pd.DatetimeIndex(features["entry_bar_open_ts"])
    exit_ts = entry_ts + hold
    base_mask = (
        features["m2_join_ready"]
        & features["oi_structure_path_24h_ok"]
        & features["r24"].notna()
        & features["r24"].ne(0.0)
        & features["oi24"].notna()
        & features["flow3"].notna()
        & features["flow3"].ne(0.0)
        & (features["r24"] * features["flow3"] > 0.0)
        & features["abs_flow_prior_pct"].ge(float(er["abs_flow_prior_quantile"]))
        & features["cross_section_width"].ge(min_width)
        & (entry_ts == expected_entry)
        & (decisions >= start)
        & (exit_ts <= end)
    )
    without_oi_raw = features.loc[base_mask].copy()
    primary_raw = features.loc[base_mask & features["oi24"].gt(0.0)].copy()
    for raw in (without_oi_raw, primary_raw):
        raw["direction"] = np.where(raw["flow3"] > 0.0, 1, -1).astype("int8")
        raw["exit_bar_open_ts"] = pd.to_datetime(raw["entry_bar_open_ts"]) + hold

    without_oi = _apply_cooldown(without_oi_raw, cooldown=cooldown)
    primary = _apply_cooldown(primary_raw, cooldown=cooldown)
    if primary.empty or without_oi.empty:
        raise ValueError("M2 冻结规则或无 OI 反事实未产生信号")

    audit = {
        "formal_spec_id": spec["spec_id"],
        "window": dict(spec["backtest_window"]),
        "symbols": len(selected),
        "min_cross_section_width": min_width,
        "hours_width_ge_min": int((width >= min_width).sum()),
        "primary_raw_triggers_before_cooldown": int(len(primary_raw)),
        "primary_independent_events_after_cooldown": int(len(primary)),
        "without_oi_raw_triggers_before_cooldown": int(len(without_oi_raw)),
        "without_oi_independent_events_after_cooldown": int(len(without_oi)),
        "first_primary_decision_ts": str(
            primary.index.get_level_values("decision_ts").min()
        ),
        "last_primary_decision_ts": str(
            primary.index.get_level_values("decision_ts").max()
        ),
        "future_prices_read": False,
        "performance_labels_read": False,
        "ablation_changes_only": "oi24>0 filter and the resulting 8h cooldown path",
    }
    return M2SignalBuild(
        signals=primary,
        without_oi_growth_signals=without_oi,
        audit=audit,
    )

