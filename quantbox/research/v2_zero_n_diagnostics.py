"""Crypto v2 零 N 机制前置体检模块（不读未来价格、不算任何收益、不碰账本 N）。

设计初衷（对应 `reports/gates_scorecard_20261106.md` 与 `V2_MINER_NEXT_SESSION.md` §8.6）：
过去 86 次 look 里，30 次完整门禁记录有 30/30 死在资金费逆风、27/28 死在成本门、
M1 用美元名义 OI 导致 99%+ 偏多且机制相关仅 0.0135、模板三落入静态名单陷阱。

本模块在**消费 0 次 N**的前提下，仅使用决策时刻 `decision_ts <= HISTORY_END` 已知的
点时状态（绝不接触未来 K 线、成交价、收益或执行壳），对任意候选信号流做四项结构性体检：
1. 方向对称性（多空比，排查名义值缩放导致的单边失真）；
2. 事件密度与同日扎堆度（排查 20+ 山寨币同日共跌造成的隐性 Beta 集中）；
3. 入场资金费顺逆风比例（从设计源头筛选“资金费友好”结构，对抗 30/30 资金费击穿）；
4. 静态名单集中度（排查假动态、真固定挑某几个币的退化形态）。

安全边界：
- 严格执行 `decision_ts <= history_sandbox_cutoff()`（`HISTORY_END`），越界行强制剔除；
- 禁止 import `v2_execution_shell`、`v2_trial_ledger`、`v2_look_log` 或结算任何 PnL。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.research.binance_metrics_m1 import expanding_prior_percentile
from quantbox.research.binance_metrics_v3_join import DEFAULT_JOIN_PATH
from quantbox.research.candidate_spec_v2 import AUDIT_PASSED_SYMBOLS, HISTORY_END
from quantbox.research.history_sandbox import history_sandbox_cutoff

# 严格锁死与 M1/M2/M3 同源的段 1 历史沙盒窗口（仅用于非收益结构体检）
SEGMENT1_START = pd.Timestamp("2022-02-27 00:00:00")
SEGMENT1_END = pd.Timestamp("2025-09-06 23:00:00")


@dataclass(frozen=True)
class StructuralProfile:
    name: str
    n_events: int
    total_days: int
    events_per_day: float
    active_days: int
    active_day_ratio: float
    long_count: int
    short_count: int
    long_ratio: float
    max_events_same_day: int
    p95_events_per_active_day: float
    top3_days_event_share: float
    funding_known_count: int
    funding_tailwind_rate: float
    funding_headwind_rate: float
    mean_entry_signed_funding_bps: float
    n_unique_symbols: int
    top3_symbol_concentration_vs_uniform: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_events": self.n_events,
            "total_days": self.total_days,
            "events_per_day": round(self.events_per_day, 4),
            "active_days": self.active_days,
            "active_day_ratio": round(self.active_day_ratio, 4),
            "long_count": self.long_count,
            "short_count": self.short_count,
            "long_ratio": round(self.long_ratio, 4),
            "max_events_same_day": self.max_events_same_day,
            "p95_events_per_active_day": round(self.p95_events_per_active_day, 2),
            "top3_days_event_share": round(self.top3_days_event_share, 4),
            "funding_known_count": self.funding_known_count,
            "funding_tailwind_rate": round(self.funding_tailwind_rate, 4),
            "funding_headwind_rate": round(self.funding_headwind_rate, 4),
            "mean_entry_signed_funding_bps": round(self.mean_entry_signed_funding_bps, 4),
            "n_unique_symbols": self.n_unique_symbols,
            "top3_symbol_concentration_vs_uniform": round(
                self.top3_symbol_concentration_vs_uniform, 4
            ),
        }


def audit_signal_structural_profile(
    signals: pd.DataFrame,
    *,
    name: str,
    total_days: int,
    universe_size: int = len(AUDIT_PASSED_SYMBOLS),
) -> StructuralProfile:
    """对候选信号表做纯非收益结构体检。

    必需列：`decision_ts`、`ccy`、`side`（+1 多 / -1 空）；可选列：`funding_rate`（入场时已结算费率）。
    资金费方向约定：正 `funding_rate` 表示多头付给空头，因此
    `signed_funding = -side * funding_rate` > 0 为顺风（收钱）、< 0 为逆风（付钱）。
    """
    if signals is None or signals.empty:
        return StructuralProfile(
            name=name,
            n_events=0,
            total_days=max(int(total_days), 1),
            events_per_day=0.0,
            active_days=0,
            active_day_ratio=0.0,
            long_count=0,
            short_count=0,
            long_ratio=0.0,
            max_events_same_day=0,
            p95_events_per_active_day=0.0,
            top3_days_event_share=0.0,
            funding_known_count=0,
            funding_tailwind_rate=0.0,
            funding_headwind_rate=0.0,
            mean_entry_signed_funding_bps=0.0,
            n_unique_symbols=0,
            top3_symbol_concentration_vs_uniform=0.0,
        )

    df = signals.copy()
    cutoff = history_sandbox_cutoff()
    ts = pd.to_datetime(df["decision_ts"])
    # 强制沙盒边界：绝不统计 HISTORY_END 之后的任何事件
    df = df.loc[ts <= cutoff].copy()
    ts = pd.to_datetime(df["decision_ts"])
    n_events = int(len(df))
    if n_events == 0:
        return audit_signal_structural_profile(
            pd.DataFrame(), name=name, total_days=total_days, universe_size=universe_size
        )

    days_denom = max(int(total_days), 1)
    side = df["side"].astype(int)
    long_count = int((side > 0).sum())
    short_count = int((side < 0).sum())
    long_ratio = long_count / n_events

    per_day = ts.dt.floor("D").value_counts().sort_values(ascending=False)
    active_days = int(len(per_day))
    max_same_day = int(per_day.iloc[0])
    p95_same_day = float(np.percentile(per_day.values, 95))
    top3_days_share = float(per_day.iloc[:3].sum() / n_events)

    # 资金费顺逆风（严格使用决策时已结算 funding_rate）
    if "funding_rate" in df.columns:
        valid_f = df["funding_rate"].notna()
        funding_known = int(valid_f.sum())
        if funding_known > 0:
            # 多头遇到负费率顺风；空头遇到正费率顺风 -> -side * rate > 0
            signed_f = -side.loc[valid_f].astype(float) * df.loc[valid_f, "funding_rate"].astype(float)
            tailwind_rate = float((signed_f > 0.0).mean())
            headwind_rate = float((signed_f < 0.0).mean())
            mean_signed_bps = float(signed_f.mean() * 10000.0)
        else:
            tailwind_rate = 0.0
            headwind_rate = 0.0
            mean_signed_bps = 0.0
    else:
        funding_known = 0
        tailwind_rate = 0.0
        headwind_rate = 0.0
        mean_signed_bps = 0.0

    sym_counts = df["ccy"].astype(str).value_counts()
    n_unique = int(len(sym_counts))
    uniform_top3 = min(3, max(universe_size, 1)) / max(universe_size, 1)
    top3_sym_share = float(sym_counts.iloc[:3].sum() / n_events)
    conc_vs_uniform = top3_sym_share / uniform_top3 if uniform_top3 > 0 else 0.0

    return StructuralProfile(
        name=name,
        n_events=n_events,
        total_days=days_denom,
        events_per_day=n_events / days_denom,
        active_days=active_days,
        active_day_ratio=active_days / days_denom,
        long_count=long_count,
        short_count=short_count,
        long_ratio=long_ratio,
        max_events_same_day=max_same_day,
        p95_events_per_active_day=p95_same_day,
        top3_days_event_share=top3_days_share,
        funding_known_count=funding_known,
        funding_tailwind_rate=tailwind_rate,
        funding_headwind_rate=headwind_rate,
        mean_entry_signed_funding_bps=mean_signed_bps,
        n_unique_symbols=n_unique,
        top3_symbol_concentration_vs_uniform=conc_vs_uniform,
    )


def _apply_symbol_cooldown(df: pd.DataFrame, cooldown_hours: int = 24) -> pd.DataFrame:
    """同币冷却去重（纯时序过滤，与收益无关）。"""
    if df.empty:
        return df
    out_idx: list[Any] = []
    td = pd.Timedelta(hours=cooldown_hours)
    for _, grp in df.sort_values("decision_ts").groupby("ccy", sort=False):
        last_ts: pd.Timestamp | None = None
        for idx, row in grp.iterrows():
            ts = pd.Timestamp(row["decision_ts"])
            if last_ts is None or (ts - last_ts) >= td:
                out_idx.append(idx)
                last_ts = ts
    return df.loc[out_idx].sort_values(["decision_ts", "ccy"])


def load_sandbox_pit_features(
    path: Path | str = DEFAULT_JOIN_PATH,
    *,
    start: pd.Timestamp = SEGMENT1_START,
    end: pd.Timestamp = SEGMENT1_END,
) -> pd.DataFrame:
    """只读加载历史沙盒内的点时特征表（严格截断至 HISTORY_END，不读未来价格）。"""
    cutoff = min(pd.Timestamp(end), history_sandbox_cutoff())
    cols = [
        "closed_close",
        "sum_open_interest",
        "sum_open_interest_value",
        "count_toptrader_long_short_ratio",
        "sum_toptrader_long_short_ratio",
        "count_long_short_ratio",
        "sum_taker_long_short_vol_ratio",
        "funding_rate",
        "m1_join_ready",
        "research_ready",
    ]
    df = pd.read_parquet(Path(path), columns=cols).reset_index()
    if "decision_ts" not in df.columns or "ccy" not in df.columns:
        df = pd.read_parquet(Path(path)).reset_index()
    df["decision_ts"] = pd.to_datetime(df["decision_ts"])
    df = df.loc[(df["decision_ts"] >= pd.Timestamp(start)) & (df["decision_ts"] <= cutoff)].copy()
    return df.sort_values(["ccy", "decision_ts"]).reset_index(drop=True)


def run_zero_n_feature_diagnostics(
    pit_df: pd.DataFrame,
    *,
    cooldown_hours: int = 24,
) -> dict[str, Any]:
    """在零 N 下对比四个候选机制的结构特征（绝不计算任何收益或前瞻价格）：

    1. `m1_usd_notional_oi`：M1 原口径（24h |r24| 前 10% + 美元名义 OI 收缩），复现其 99% 偏多成因；
    2. `contract_oi_deleveraging`：改用币本位张数 `sum_open_interest` 收缩（真实平仓/强平去杠杆）；
    3. `contract_oi_plus_funding_tailwind`：真·币本位去杠杆 + 入场资金费顺风硬过滤；
    4. `whale_vs_retail_plus_funding_tailwind`：鲸鱼持仓比 vs 散户账户比极端背离 + 资金费顺风硬过滤。
    """
    cutoff = history_sandbox_cutoff()
    df = pit_df.copy()
    df["decision_ts"] = pd.to_datetime(df["decision_ts"])
    df = df.loc[df["decision_ts"] <= cutoff].sort_values(["ccy", "decision_ts"]).copy()
    if df.empty:
        raise ValueError("沙盒特征表为空")

    total_days = max(
        int((df["decision_ts"].max() - df["decision_ts"].min()).total_seconds() // 86400) + 1,
        1,
    )
    universe_size = int(df["ccy"].nunique())

    frames_out: list[pd.DataFrame] = []
    for _, grp in df.groupby("ccy", sort=False):
        g = grp.copy()
        # 严格只用历史滞后 shift(+24)，零前瞻
        g["r24"] = g["closed_close"] / g["closed_close"].shift(24) - 1.0
        g["abs_r24"] = g["r24"].abs()
        g["abs_r24_pct"] = expanding_prior_percentile(g["abs_r24"], min_prior=24 * 30)
        g["oi_usd_24h"] = g["sum_open_interest_value"] / g["sum_open_interest_value"].shift(24) - 1.0
        g["oi_coin_24h"] = g["sum_open_interest"] / g["sum_open_interest"].shift(24) - 1.0

        # 鲸鱼 vs 散户多空比对数背离（仅当两列均 > 0）
        valid_wr = (g["sum_toptrader_long_short_ratio"] > 0) & (g["count_long_short_ratio"] > 0)
        g["whale_retail_div"] = np.nan
        g.loc[valid_wr, "whale_retail_div"] = np.log(
            g.loc[valid_wr, "sum_toptrader_long_short_ratio"]
        ) - np.log(g.loc[valid_wr, "count_long_short_ratio"])
        g["abs_wr_pct"] = expanding_prior_percentile(g["whale_retail_div"].abs(), min_prior=24 * 30)
        frames_out.append(g)

    feat = pd.concat(frames_out, ignore_index=True)
    ready = feat.loc[feat["m1_join_ready"].astype(bool) & feat["abs_r24_pct"].notna()].copy()

    # 1. M1 原口径（美元名义 OI）
    m1_raw = ready.loc[(ready["abs_r24_pct"] >= 0.90) & (ready["oi_usd_24h"] < 0.0)].copy()
    m1_raw["side"] = np.where(m1_raw["r24"] > 0.0, -1, 1)
    m1_events = _apply_symbol_cooldown(m1_raw, cooldown_hours=cooldown_hours)

    # 诊断：M1 原触发中，有多少其实币本位张数并未下降（纯价格下跌造成的名义值缩水）
    m1_true_coin_drop_rate = (
        float((m1_events["oi_coin_24h"] < 0.0).mean()) if not m1_events.empty else 0.0
    )

    # 2. 真·币本位张数去杠杆（sum_open_interest 下降，且要求 >= 2% 实质减仓以避开微小噪声）
    coin_raw = ready.loc[(ready["abs_r24_pct"] >= 0.90) & (ready["oi_coin_24h"] <= -0.02)].copy()
    coin_raw["side"] = np.where(coin_raw["r24"] > 0.0, -1, 1)
    coin_events = _apply_symbol_cooldown(coin_raw, cooldown_hours=cooldown_hours)

    # 3. 真·币本位去杠杆 + 资金费顺风硬过滤（-side * funding_rate > 0）
    coin_tw_raw = coin_raw.loc[
        coin_raw["funding_rate"].notna()
        & ((-coin_raw["side"].astype(float) * coin_raw["funding_rate"].astype(float)) > 0.0)
    ].copy()
    coin_tw_events = _apply_symbol_cooldown(coin_tw_raw, cooldown_hours=cooldown_hours)

    # 4. 鲸鱼 vs 散户极端背离（top 5% 极端）+ 资金费顺风硬过滤
    wr_ready = feat.loc[
        feat["research_ready"].astype(bool) & feat["abs_wr_pct"].notna() & feat["funding_rate"].notna()
    ].copy()
    wr_raw = wr_ready.loc[wr_ready["abs_wr_pct"] >= 0.95].copy()
    wr_raw["side"] = np.where(wr_raw["whale_retail_div"] > 0.0, 1, -1)
    wr_tw_raw = wr_raw.loc[
        (-wr_raw["side"].astype(float) * wr_raw["funding_rate"].astype(float)) > 0.0
    ].copy()
    wr_tw_events = _apply_symbol_cooldown(wr_tw_raw, cooldown_hours=cooldown_hours)

    profiles = {
        "m1_usd_notional_oi": audit_signal_structural_profile(
            m1_events, name="m1_usd_notional_oi", total_days=total_days, universe_size=universe_size
        ).to_dict(),
        "contract_oi_deleveraging": audit_signal_structural_profile(
            coin_events, name="contract_oi_deleveraging", total_days=total_days, universe_size=universe_size
        ).to_dict(),
        "contract_oi_plus_funding_tailwind": audit_signal_structural_profile(
            coin_tw_events,
            name="contract_oi_plus_funding_tailwind",
            total_days=total_days,
            universe_size=universe_size,
        ).to_dict(),
        "whale_vs_retail_plus_funding_tailwind": audit_signal_structural_profile(
            wr_tw_events,
            name="whale_vs_retail_plus_funding_tailwind",
            total_days=total_days,
            universe_size=universe_size,
        ).to_dict(),
    }

    return {
        "schema_version": 1,
        "zero_n_guarantee": True,
        "returns_computed": False,
        "history_end_cutoff": HISTORY_END,
        "window_days": total_days,
        "universe_size": universe_size,
        "m1_notional_vs_contract_finding": {
            "m1_events_checked": int(len(m1_events)),
            "fraction_with_true_contract_oi_drop": round(m1_true_coin_drop_rate, 4),
            "fraction_price_drop_artifact_only": round(1.0 - m1_true_coin_drop_rate, 4),
        },
        "profiles": profiles,
    }
