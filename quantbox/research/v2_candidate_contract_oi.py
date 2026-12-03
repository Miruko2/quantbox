"""2027-01-01 推进前零 N 候选模板 A：真·币本位去杠杆 + 资金费顺风 + 组合风控包装。

核心改进（对照 M1 与全项目 30 次门禁台账）：
1. 用币本位持仓张数 `sum_open_interest`（`oi_coin_24h <= -2%`）替代 M1 的美元名义金额
   `sum_open_interest_value`，剔除 31.9% “张数没降、纯价格下跌”的伪触发，多空比例从 89% 回归 58%；
2. 把资金费顺风（`-side * funding_rate > 0`，即入场时收资金费而非付资金费）写为入场硬前提，
   从机制源头对抗历史上 30/30 的资金费持续性击穿；
3. 原生绑定 `PortfolioOverlayConfig`（2x 杠杆、灾难硬止损、同向 ≤6、高相关簇 ≤3、逆波动率定仓），
   在信号层即输出点时 `atr_20h_pct` 与 `signal_strength` 供组合择优限额。

严格零 N 边界：
- 本模块只构造决策时点信号与非收益结构审计，绝不读取未来成交价、不计算任何收益/PnL、
  不导入 `v2_execution_shell` / `v2_trial_ledger` / `v2_look_log`；
- 严格执行 `decision_ts <= history_sandbox_cutoff()`；
- 在 `2027-01-01` `HISTORY_END` 按协议推进且用户明确授权花 N 之前，保持零 N 草案状态。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.research.binance_metrics_m1 import expanding_prior_percentile
from quantbox.research.binance_metrics_v3_join import DEFAULT_JOIN_PATH
from quantbox.research.candidate_spec_v2 import AUDIT_PASSED_SYMBOLS, HISTORY_END
from quantbox.research.history_sandbox import history_sandbox_cutoff
from quantbox.research.v2_zero_n_diagnostics import (
    SEGMENT1_END,
    SEGMENT1_START,
    _apply_symbol_cooldown,
    audit_signal_structural_profile,
)
from quantbox.risk.portfolio_overlay import (
    CandidateEntry,
    PortfolioOverlayConfig,
    PortfolioOverlayState,
    select_and_size_entries,
)


@dataclass(frozen=True)
class ContractOiTailwindSpec:
    spec_id: str = "v2_contract_oi_funding_tailwind_v1_draft"
    status: str = "zero_n_prereg_draft"
    hunting_ground: str = "contract_oi_deleveraging_funding_tailwind"
    symbols: tuple[str, ...] = tuple(sorted(AUDIT_PASSED_SYMBOLS))
    lookback_hours: int = 24
    abs_r24_min_percentile: float = 0.90
    min_prior_hours: int = 24 * 30
    max_contract_oi_change_24h: float = -0.02    # 币本位张数真实下降 >= 2%
    require_funding_tailwind: bool = True        # 硬约束：-side * funding_rate > 0
    cooldown_hours: int = 24
    hold_hours: int = 24
    significance_policy: str = "validation_channel_v1"
    cost_model_version: str = "measured_taker_v3"
    leverage: float = 2.0
    stop_fraction: float = 0.50

    def canonical_sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


CONTRACT_OI_TAILWIND_V1_DRAFT_SPEC = ContractOiTailwindSpec()

CONTRACT_OI_DEFAULT_OVERLAY = PortfolioOverlayConfig(
    leverage=2.0,
    base_margin_pct=0.015,
    min_scale=0.50,
    max_scale=1.50,
    max_concurrent_positions=8,
    max_same_direction_positions=6,
    max_total_margin_pct=0.15,
    max_cluster_positions=3,
    corr_threshold=0.80,
    daily_loss_limit_pct=0.015,
    weekly_loss_limit_pct=0.040,
    enable_catastrophe_stop=True,
    catastrophe_stop_liq_fraction=0.75,
)


def load_contract_oi_pit_inputs(
    path: Path | str = DEFAULT_JOIN_PATH,
    *,
    start: pd.Timestamp = SEGMENT1_START,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """只读加载点时特征列（严格截断至 HISTORY_END，不读未来价格）。"""
    cutoff = history_sandbox_cutoff()
    eff_end = min(pd.Timestamp(end), cutoff) if end is not None else min(SEGMENT1_END, cutoff)
    cols = [
        "closed_high",
        "closed_low",
        "closed_close",
        "sum_open_interest",
        "funding_rate",
        "m1_join_ready",
    ]
    df = pd.read_parquet(Path(path), columns=cols).reset_index()
    df["decision_ts"] = pd.to_datetime(df["decision_ts"])
    df = df.loc[(df["decision_ts"] >= pd.Timestamp(start)) & (df["decision_ts"] <= eff_end)].copy()
    return df.sort_values(["ccy", "decision_ts"]).reset_index(drop=True)


def build_contract_oi_tailwind_signals(
    pit_df: pd.DataFrame,
    spec: ContractOiTailwindSpec = CONTRACT_OI_TAILWIND_V1_DRAFT_SPEC,
) -> pd.DataFrame:
    """纯点时信号构造：输出决策时点、标的、方向、强度与点时波动率（零收益、零前视）。"""
    cutoff = history_sandbox_cutoff()
    df = pit_df.copy()
    df["decision_ts"] = pd.to_datetime(df["decision_ts"])
    df = df.loc[df["decision_ts"] <= cutoff].sort_values(["ccy", "decision_ts"]).copy()
    if df.empty:
        return pd.DataFrame(
            columns=[
                "decision_ts", "ccy", "side", "signal_strength",
                "r24", "oi_coin_24h", "funding_rate", "atr_20h_pct",
            ]
        )

    parts: list[pd.DataFrame] = []
    lb = int(spec.lookback_hours)
    for _, grp in df.groupby("ccy", sort=False):
        g = grp.copy()
        g["r24"] = g["closed_close"] / g["closed_close"].shift(lb) - 1.0
        g["abs_r24_pct"] = expanding_prior_percentile(g["r24"].abs(), min_prior=spec.min_prior_hours)
        g["oi_coin_24h"] = g["sum_open_interest"] / g["sum_open_interest"].shift(lb) - 1.0
        # 点时 20h 真实波幅占比（用于组合逆波动率定仓）
        prev_c = g["closed_close"].shift(1)
        tr = pd.concat(
            [
                g["closed_high"] - g["closed_low"],
                (g["closed_high"] - prev_c).abs(),
                (g["closed_low"] - prev_c).abs(),
            ],
            axis=1,
        ).max(axis=1)
        g["atr_20h_pct"] = (tr.rolling(20, min_periods=20).mean() / g["closed_close"]).clip(lower=1e-4)
        parts.append(g)

    feat = pd.concat(parts, ignore_index=True)
    mask = (
        feat["m1_join_ready"].astype(bool)
        & feat["abs_r24_pct"].notna()
        & feat["oi_coin_24h"].notna()
        & feat["atr_20h_pct"].notna()
        & (feat["abs_r24_pct"] >= spec.abs_r24_min_percentile)
        & (feat["oi_coin_24h"] <= spec.max_contract_oi_change_24h)
    )
    raw = feat.loc[mask].copy()
    if raw.empty:
        return pd.DataFrame(
            columns=[
                "decision_ts", "ccy", "side", "signal_strength",
                "r24", "oi_coin_24h", "funding_rate", "atr_20h_pct",
            ]
        )

    # 反转方向：急跌做多(+1)，急涨做空(-1)
    raw["side"] = np.where(raw["r24"] > 0.0, -1, 1)

    if spec.require_funding_tailwind:
        raw = raw.loc[
            raw["funding_rate"].notna()
            & ((-raw["side"].astype(float) * raw["funding_rate"].astype(float)) > 0.0)
        ].copy()

    # 信号强度（用于同 bar 并发择优 Top-K）：去杠杆幅度 × 资金费顺风基点锚定
    signed_funding_bps = (-raw["side"].astype(float) * raw["funding_rate"].astype(float)) * 10000.0
    raw["signal_strength"] = raw["oi_coin_24h"].abs() * (1.0 + signed_funding_bps.clip(lower=0.0) / 10.0)

    cooled = _apply_symbol_cooldown(raw, cooldown_hours=spec.cooldown_hours)
    keep = [
        "decision_ts", "ccy", "side", "signal_strength",
        "r24", "oi_coin_24h", "funding_rate", "atr_20h_pct",
    ]
    return cooled[keep].sort_values(["decision_ts", "ccy"]).reset_index(drop=True)


def audit_contract_oi_template_readiness(
    pit_df: pd.DataFrame,
    *,
    spec: ContractOiTailwindSpec = CONTRACT_OI_TAILWIND_V1_DRAFT_SPEC,
    overlay_cfg: PortfolioOverlayConfig = CONTRACT_OI_DEFAULT_OVERLAY,
) -> dict[str, Any]:
    """零 N 预注册可行性与组合限额效果审计（纯非收益，不花 N）。"""
    signals = build_contract_oi_tailwind_signals(pit_df, spec=spec)
    ts_all = pd.to_datetime(pit_df["decision_ts"])
    ts_all = ts_all[ts_all <= history_sandbox_cutoff()]
    total_days = max(int((ts_all.max() - ts_all.min()).total_seconds() // 86400) + 1, 1)
    universe_size = int(pit_df["ccy"].nunique())

    profile = audit_signal_structural_profile(
        signals, name=spec.spec_id, total_days=total_days, universe_size=universe_size
    ).to_dict()

    # 非收益组合限额模拟：检验同日并发被 PortfolioOverlayConfig 压制了多少（纯闸门计数，不算盈亏）
    accepted_total = 0
    skipped_by_gate: dict[str, int] = {}
    peak_open = 0
    peak_margin_pct = 0.0
    if not signals.empty:
        hold_td = pd.Timedelta(hours=spec.hold_hours)
        state = PortfolioOverlayState(equity=10_000.0)
        for dec_ts, grp in signals.groupby("decision_ts", sort=True):
            ts_utc = pd.Timestamp(dec_ts).to_pydatetime().replace(tzinfo=timezone.utc)
            # 先释放已到期仓位（仅按时间释放，不计算收益）
            state.open_positions = [
                p for p in state.open_positions if (ts_utc - p.entry_ts) < hold_td
            ]
            med_vol = float(grp["atr_20h_pct"].median())
            cands = [
                CandidateEntry(
                    symbol=str(r["ccy"]),
                    side=int(r["side"]),
                    signal_strength=float(r["signal_strength"]),
                    asset_vol=float(r["atr_20h_pct"]),
                    entry_ts=ts_utc,
                )
                for _, r in grp.iterrows()
            ]
            acc, sk = select_and_size_entries(cands, state, overlay_cfg, median_vol=med_vol)
            accepted_total += len(acc)
            for s in sk:
                skipped_by_gate[s.gate] = skipped_by_gate.get(s.gate, 0) + 1
            peak_open = max(peak_open, len(state.open_positions))
            used_pct = sum(p.margin_usdt for p in state.open_positions) / state.equity
            peak_margin_pct = max(peak_margin_pct, used_pct)

    checks = {
        "events_per_day_ge_1": profile["events_per_day"] >= 1.0,
        "funding_tailwind_100pct": profile["funding_tailwind_rate"] >= 0.9999 if profile["n_events"] > 0 else False,
        "two_way_balanced_35_65": 0.35 <= profile["long_ratio"] <= 0.65,
        "no_static_roster_trap": profile["top3_symbol_concentration_vs_uniform"] < 2.5,
        "overlay_caps_peak_open": peak_open <= overlay_cfg.max_concurrent_positions,
        "overlay_caps_peak_margin": peak_margin_pct <= overlay_cfg.max_total_margin_pct + 1e-6,
    }
    return {
        "spec_id": spec.spec_id,
        "spec_sha256": spec.canonical_sha256(),
        "status": spec.status,
        "zero_n_guarantee": True,
        "returns_computed": False,
        "history_end": HISTORY_END,
        "ready_to_propose_after_history_end_advance": all(checks.values()),
        "readiness_checks": checks,
        "structural_profile": profile,
        "overlay_capacity_audit": {
            "leverage": overlay_cfg.leverage,
            "max_concurrent_positions": overlay_cfg.max_concurrent_positions,
            "max_same_direction_positions": overlay_cfg.max_same_direction_positions,
            "max_total_margin_pct": overlay_cfg.max_total_margin_pct,
            "catastrophe_stop_distance_pct": round(overlay_cfg.catastrophe_stop_distance_pct, 4),
            "raw_signals": profile["n_events"],
            "accepted_signals": accepted_total,
            "skipped_by_gate": skipped_by_gate,
            "peak_open_positions": peak_open,
            "peak_margin_pct": round(peak_margin_pct, 4),
        },
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
