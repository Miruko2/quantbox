"""Binance metrics v3 / M1 去杠杆衰竭反转的冻结信号规格。

本模块只把点时输入转换成信号时刻、方向和固定退出时刻，不读取成交价或未来收益。
真正的价格/资金费结算仍由 :mod:`v2_execution_shell` 的统一执行壳完成。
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
    M1_FIXED_ENTRY_RULE,
    M1_FIXED_HOLD_HOURS,
    M1_FIXED_WINDOW,
)

M1_SPEC_ID = "binance_metrics_v3_m1_deleveraging_reversal_001"
M1_REQUIRED_PANEL_COLUMNS = (
    "sum_open_interest_value",
    "closed_close",
    "entry_bar_open_ts",
    "oi_1h_structure_ok",
    "m1_join_ready",
)

# created_at 不进入 trial_id 的实质哈希；固定写值仅为了制品可复现。
M1_FORMAL_SPEC: dict[str, Any] = {
    "spec_id": M1_SPEC_ID,
    "created_at": "2026-08-22T00:00:00+00:00",
    "hunting_ground": "oi_deleveraging_reversal",
    "symbols": sorted(AUDIT_PASSED_SYMBOLS),
    "entry_rule": {
        "description": (
            "决策 t：前 24 个已闭合小时 |r24| 进入本币先验 expanding 前 10%，"
            "且 Binance OI 名义金额 oi24<0；在 t+1h 开盘反向入场，同币持仓期内不重入"
        ),
        **M1_FIXED_ENTRY_RULE,
    },
    "exit_rule": {
        "description": "入场后固定持有 24h，在第 24 小时结束时的开盘价退出；不扫描持有期",
        "fixed_hold_hours": M1_FIXED_HOLD_HOURS,
    },
    "cost_assumption": dict(FROZEN_COST_ASSUMPTION),
    "economic_mechanism": (
        "价格急动而 OI 名义金额收缩更像平仓、强平或轧空造成的去杠杆，"
        "缺少新增仓位确认，随后 24 小时应出现反转"
    ),
    "falsifiable_prediction": {
        "statement": (
            "24h 成本后反向收益应为正，且 OI 收缩越强，反转收益应单调增强"
        ),
        "check_method": "edge_monotonic_in_condition_quantile",
        "parameters": {
            "var": "oi_contraction_strength_24h",
            "direction": "increasing",
        },
    },
    "orthogonality_claim": (
        "输入为 Binance OI 去杠杆而非仅价格或 funding 极端；固定 24h 单币事件，"
        "与既有 ATR、截面动量、funding carry 和八周反转家族分别做持仓重合检验"
    ),
    "backtest_window": dict(M1_FIXED_WINDOW),
}


@dataclass(frozen=True)
class M1SignalBuild:
    signals: pd.DataFrame
    audit: dict[str, Any]


def expanding_prior_percentile(
    values: pd.Series, *, min_prior: int
) -> pd.Series:
    """当前值相对**此前**有效样本的经验分位；当前值不进入阈值样本。

    ``expanding.rank(method="max")`` 给出当前值在「历史+当前」中的最大秩。
    减去当前这一项后，恰为此前 ``<= current`` 的样本数，因此没有前视，也没有
    把当前极端点先塞进阈值再判断自己的隐性自包含。
    """
    if min_prior < 1:
        raise ValueError("min_prior 必须 >= 1")
    numeric = pd.to_numeric(values, errors="coerce").astype(float)
    finite = numeric.where(np.isfinite(numeric))
    prior_n = finite.notna().cumsum() - finite.notna().astype(int)
    rank_including_current = finite.expanding(min_periods=1).rank(
        method="max", pct=False
    )
    out = (rank_including_current - 1.0) / prior_n.where(prior_n > 0)
    return out.where(finite.notna() & (prior_n >= min_prior))


def load_m1_pit_panel(
    *,
    path: str | Path = DEFAULT_JOIN_PATH,
    as_of: str = "2026-07-12",
    symbols: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """只装 M1 信号所需的点时列，并在装载层执行 as-of 截断。"""
    selected = tuple(sorted(AUDIT_PASSED_SYMBOLS if symbols is None else symbols))
    panel = pd.read_parquet(Path(path), columns=list(M1_REQUIRED_PANEL_COLUMNS))
    if not isinstance(panel.index, pd.MultiIndex) or list(panel.index.names) != [
        "decision_ts", "ccy",
    ]:
        raise ValueError("M1 PIT panel 索引必须是 decision_ts × ccy")
    decisions = pd.DatetimeIndex(panel.index.get_level_values("decision_ts"))
    ccys = panel.index.get_level_values("ccy")
    mask = (decisions <= pd.Timestamp(as_of)) & ccys.isin(selected)
    out = panel.loc[mask].sort_index()
    if out.empty or set(out.index.get_level_values("ccy")) != set(selected):
        raise ValueError("M1 PIT panel 在 as_of 前未覆盖完整正式币池")
    return out


def _symbol_features(rows: pd.DataFrame, *, min_prior: int) -> pd.DataFrame:
    """单币 M1 输入特征；所有滚动量只用决策时点可见的点时列。"""
    close = pd.to_numeric(rows["closed_close"], errors="coerce").where(
        pd.to_numeric(rows["closed_close"], errors="coerce") > 0
    )
    oi = pd.to_numeric(rows["sum_open_interest_value"], errors="coerce").where(
        pd.to_numeric(rows["sum_open_interest_value"], errors="coerce") > 0
    )
    r24 = np.log(close / close.shift(24))
    oi24 = np.log(oi / oi.shift(24))

    # oi24 横跨 24 个一小时变化；任一小时触发结构异常都拒绝该跨度，避免一个旧的
    # 合约规格跳变在 24h 后仍被当成真实去杠杆信号。
    structure_path_ok = (
        rows["oi_1h_structure_ok"].fillna(False).astype(bool)
        .rolling(24, min_periods=24).sum().eq(24)
    )
    abs_r24 = r24.abs()
    abs_r24_prior_pct = expanding_prior_percentile(abs_r24, min_prior=min_prior)
    contraction = (-oi24).where(structure_path_ok)
    contraction_prior_pct = expanding_prior_percentile(
        contraction, min_prior=min_prior
    )
    prior_abs_r24_n = abs_r24.notna().cumsum() - abs_r24.notna().astype(int)

    return pd.DataFrame({
        "r24": r24,
        "oi24": oi24,
        "abs_r24_prior_pct": abs_r24_prior_pct,
        "oi_contraction_prior_pct": contraction_prior_pct,
        "prior_abs_r24_valid_hours": prior_abs_r24_n.astype("int64"),
        "oi_structure_path_24h_ok": structure_path_ok,
    }, index=rows.index)


def build_m1_signal_frame(
    panel: pd.DataFrame,
    *,
    spec: dict[str, Any] = M1_FORMAL_SPEC,
) -> M1SignalBuild:
    """把 PIT 输入机械转换成不重叠 M1 信号；不读取 entry/exit price。"""
    if not isinstance(panel.index, pd.MultiIndex) or list(panel.index.names) != [
        "decision_ts", "ccy",
    ]:
        raise ValueError("M1 panel 索引必须是 decision_ts × ccy")
    missing = sorted(set(M1_REQUIRED_PANEL_COLUMNS) - set(panel.columns))
    if missing:
        raise ValueError(f"M1 panel 缺列: {missing}")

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
        raise ValueError("M1 panel 未覆盖规格里的完整币池")

    width = (
        work["m1_join_ready"].fillna(False).astype(bool)
        .groupby(level="decision_ts").sum().astype(int)
    )
    feature_parts: list[pd.DataFrame] = []
    for ccy in selected:
        rows = work.xs(ccy, level="ccy").sort_index()
        features = _symbol_features(rows, min_prior=min_prior)
        features["entry_bar_open_ts"] = pd.to_datetime(rows["entry_bar_open_ts"])
        features["m1_join_ready"] = rows["m1_join_ready"].fillna(False).astype(bool)
        features["cross_section_width"] = width.reindex(rows.index).fillna(0).astype(int)
        features["ccy"] = ccy
        feature_parts.append(features.set_index("ccy", append=True))
    features = pd.concat(feature_parts).sort_index()
    decisions = pd.DatetimeIndex(features.index.get_level_values("decision_ts"))
    expected_entry = decisions + pd.Timedelta(hours=1)
    entry_ts = pd.DatetimeIndex(features["entry_bar_open_ts"])
    exit_ts = entry_ts + hold

    raw_mask = (
        features["m1_join_ready"]
        & features["oi_structure_path_24h_ok"]
        & features["r24"].notna()
        & features["oi24"].lt(0.0)
        & features["abs_r24_prior_pct"].ge(float(er["abs_return_prior_quantile"]))
        & features["oi_contraction_prior_pct"].notna()
        & features["cross_section_width"].ge(min_width)
        & (entry_ts == expected_entry)
        & (decisions >= start)
        & (exit_ts <= end)
    )
    raw = features.loc[raw_mask].copy()
    raw["direction"] = np.where(raw["r24"] > 0.0, -1, 1).astype("int8")
    raw["exit_bar_open_ts"] = pd.to_datetime(raw["entry_bar_open_ts"]) + hold

    kept: list[tuple[pd.Timestamp, str]] = []
    for ccy in selected:
        next_allowed: pd.Timestamp | None = None
        ccy_mask = raw.index.get_level_values("ccy") == ccy
        ccy_decisions = raw.index[ccy_mask].get_level_values("decision_ts")
        for decision_ts in ccy_decisions:
            if next_allowed is None or decision_ts >= next_allowed:
                kept.append((decision_ts, ccy))
                next_allowed = decision_ts + cooldown
    signal_index = pd.MultiIndex.from_tuples(
        sorted(kept), names=["decision_ts", "ccy"]
    )
    signals = raw.loc[signal_index].sort_index() if kept else raw.iloc[0:0].copy()
    if signals.empty:
        raise ValueError("M1 冻结规则未产生任何信号")

    audit = {
        "formal_spec_id": spec["spec_id"],
        "window": dict(spec["backtest_window"]),
        "symbols": len(selected),
        "min_cross_section_width": min_width,
        "hours_width_ge_min": int((width >= min_width).sum()),
        "raw_trigger_rows_before_same_symbol_cooldown": int(raw_mask.sum()),
        "independent_events_after_cooldown": int(len(signals)),
        "first_decision_ts": str(signals.index.get_level_values("decision_ts").min()),
        "last_decision_ts": str(signals.index.get_level_values("decision_ts").max()),
        "future_prices_read": False,
        "performance_labels_read": False,
    }
    return M1SignalBuild(signals=signals, audit=audit)
