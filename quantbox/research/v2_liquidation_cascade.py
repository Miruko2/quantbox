"""2027-01-01 推进前零 N 候选模板 B：真实强平瀑布 + OKX 29 币盘口微结构装载器。

背景：
服务器自 2026-08-19 起持续采集 Binance 公开强平流（`!forceOrder@arr`，70,000+ 文件）
与 OKX 29 币盘口/成交通道微结构（`microstructure_ws_universe`，2,350+ 文件）。这些输入
全部位于当前 `HISTORY_END = 2026-07-12` 之后，按协议将于 **2027-01-01 00:00 UTC** 首次
进入发现期沙盒。

本模块提前在**零 N**下把解析、小时聚合与点时特征构造写好并测通：
1. **Binance 强平流聚合**（`load_binance_liquidation_hourly`）：
   - 严格区分方向：`side == "SELL"` = 多头被强平（被迫砸卖盘），`side == "BUY"` = 空头被强平；
   - 按整点聚合 `long_liq_usd`、`short_liq_usd`、`total_liq_usd`、`liq_events`、
     `liq_imbalance = (long_liq_usd - short_liq_usd) / total_liq_usd`；
   - 诚实披露采样流边界（每币每秒最多 1 条快照）。
2. **OKX 盘口/成交微结构聚合**（`load_okx_microstructure_hourly`）：
   - 聚合每小时 `spread_bps_mean`、`spread_bps_max`、`book_imbalance_top5_mean`
     （买五档相对卖五档的流动性回补度）与 `taker_buy_ratio`（主动买量占比）。
3. **强制历史沙盒闸（fail-closed）**：
   - 默认所有输出严格截断至 `history_sandbox_cutoff()`（`HISTORY_END`）；
   - 在 `2027-01-01` 推进 `HISTORY_END` 之前，本模块对真实前瞻区数据不会泄露任何信号；
     一到推进日即可直接无缝产出约 4.5 个月的强平 × 微结构小时特征面板。

安全边界：不读 OHLCV 未来收益、不导入执行壳或账本、零 N 消耗。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.research.binance_metrics_m1 import expanding_prior_percentile
from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.history_sandbox import history_sandbox_cutoff

BINANCE_LIQ_HOURLY_COLS = [
    "hour_ts",
    "symbol",
    "liq_events",
    "long_liq_usd",
    "short_liq_usd",
    "total_liq_usd",
    "liq_imbalance",
]

OKX_MICRO_HOURLY_COLS = [
    "hour_ts",
    "inst_id",
    "buckets",
    "spread_bps_mean",
    "spread_bps_max",
    "book_imbalance_top5_mean",
    "taker_buy_notional",
    "taker_sell_notional",
    "taker_buy_ratio",
]


def _clamp_hourly_frame(df: pd.DataFrame, *, clamp_sandbox: bool) -> pd.DataFrame:
    if df.empty or not clamp_sandbox:
        return df
    cutoff = history_sandbox_cutoff()
    ts = pd.to_datetime(df["hour_ts"])
    return df.loc[ts <= cutoff].reset_index(drop=True)


def parse_binance_liq_jsonl_files(
    files: list[Path],
    *,
    clamp_sandbox: bool = True,
) -> pd.DataFrame:
    """将 Binance `liq_YYYYMMDD.jsonl` 文件列表聚合成小时级强平强度特征表（零收益）。"""
    rows: list[dict[str, Any]] = []
    for path in sorted(files):
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ts_ms = rec.get("event_ms") or rec.get("ts_ms")
                sym = str(rec.get("symbol") or "").strip().upper()
                side = str(rec.get("side") or "").strip().upper()
                if not ts_ms or not sym or side not in ("BUY", "SELL"):
                    continue
                qty = float(rec.get("cum_filled_qty") or rec.get("qty") or 0.0)
                px = float(rec.get("avg_price") or rec.get("price") or 0.0)
                notional = qty * px
                if not (np.isfinite(notional) and notional > 0.0):
                    continue
                # 整点闭合标签：位于 [h-1, h) 内的强平事件，归入决策时刻 h（严格因果：<= h 可见）
                ev_ts = pd.Timestamp(int(ts_ms), unit="ms", tz="UTC").tz_localize(None)
                decision_hour = ev_ts.floor("h") + pd.Timedelta(hours=1)
                rows.append({
                    "hour_ts": decision_hour,
                    "symbol": sym,
                    "long_liq_usd": notional if side == "SELL" else 0.0,
                    "short_liq_usd": notional if side == "BUY" else 0.0,
                })

    if not rows:
        return pd.DataFrame(columns=BINANCE_LIQ_HOURLY_COLS)

    raw = pd.DataFrame(rows)
    agg = (
        raw.groupby(["hour_ts", "symbol"], as_index=False)
        .agg(
            liq_events=("long_liq_usd", "size"),
            long_liq_usd=("long_liq_usd", "sum"),
            short_liq_usd=("short_liq_usd", "sum"),
        )
        .sort_values(["symbol", "hour_ts"])
        .reset_index(drop=True)
    )
    agg["total_liq_usd"] = agg["long_liq_usd"] + agg["short_liq_usd"]
    agg["liq_imbalance"] = np.where(
        agg["total_liq_usd"] > 0.0,
        (agg["long_liq_usd"] - agg["short_liq_usd"]) / agg["total_liq_usd"],
        0.0,
    )
    return _clamp_hourly_frame(agg[BINANCE_LIQ_HOURLY_COLS], clamp_sandbox=clamp_sandbox)


def parse_okx_micro_jsonl_files(
    files: list[Path],
    *,
    clamp_sandbox: bool = True,
) -> pd.DataFrame:
    """将 OKX `micro_YYYYMMDD.jsonl` 桶文件列表聚合成小时级盘口/主动流特征表（零收益）。"""
    rows: list[dict[str, Any]] = []
    for path in sorted(files):
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                inst_id = str(rec.get("inst_id") or "").strip().upper()
                b_time = rec.get("bucket_time")
                if not inst_id or not b_time:
                    continue
                ts = pd.Timestamp(b_time)
                if ts.tzinfo is not None:
                    ts = ts.tz_convert("UTC").tz_localize(None)
                # 桶位于 [h-1, h) 内，闭合于决策整点 h（严格因果）
                decision_hour = ts.floor("h") + pd.Timedelta(hours=1)

                bbo = rec.get("bbo") or {}
                books5 = rec.get("books5") or {}
                trades = rec.get("trades") or {}

                sp_mean = bbo.get("spread_bps_mean")
                sp_max = bbo.get("spread_bps_max")
                imb = books5.get("imbalance_top5")
                buy_not = float(trades.get("buy_px_contracts") or 0.0)
                sell_not = float(trades.get("sell_px_contracts") or 0.0)

                rows.append({
                    "hour_ts": decision_hour,
                    "inst_id": inst_id,
                    "spread_bps_mean": float(sp_mean) if sp_mean is not None else np.nan,
                    "spread_bps_max": float(sp_max) if sp_max is not None else np.nan,
                    "book_imbalance_top5": float(imb) if imb is not None else np.nan,
                    "taker_buy_notional": buy_not,
                    "taker_sell_notional": sell_not,
                })

    if not rows:
        return pd.DataFrame(columns=OKX_MICRO_HOURLY_COLS)

    raw = pd.DataFrame(rows)
    agg = (
        raw.groupby(["hour_ts", "inst_id"], as_index=False)
        .agg(
            buckets=("taker_buy_notional", "size"),
            spread_bps_mean=("spread_bps_mean", "mean"),
            spread_bps_max=("spread_bps_max", "max"),
            book_imbalance_top5_mean=("book_imbalance_top5", "mean"),
            taker_buy_notional=("taker_buy_notional", "sum"),
            taker_sell_notional=("taker_sell_notional", "sum"),
        )
        .sort_values(["inst_id", "hour_ts"])
        .reset_index(drop=True)
    )
    tot_trade = agg["taker_buy_notional"] + agg["taker_sell_notional"]
    agg["taker_buy_ratio"] = np.where(tot_trade > 0.0, agg["taker_buy_notional"] / tot_trade, 0.5)
    return _clamp_hourly_frame(agg[OKX_MICRO_HOURLY_COLS], clamp_sandbox=clamp_sandbox)


def build_liquidation_exhaustion_signals(
    liq_hourly: pd.DataFrame,
    micro_hourly: pd.DataFrame,
    *,
    min_prior_hours: int = 24 * 14,
    liq_intensity_pct_threshold: float = 0.95,
    min_abs_liq_imbalance: float = 0.50,
    min_book_replenishment: float = 0.05,
    max_spread_bps: float = 15.0,
    clamp_sandbox: bool = True,
) -> pd.DataFrame:
    """强平瀑布 + 盘口回补衰竭候选信号构造器（纯非收益特征，2027-01-01 推进后自动解锁）。

    经济学机制（单边稀缺高赔率事件，不同时多空）：
    - 当单小时真实强平名义金额进入本币先验 expanding 前 5%，且方向高度单边（|liq_imbalance| >= 0.50）；
    - 同时 OKX 盘口点差未崩坏（spread_bps_mean <= 15 bps）且五档盘口出现反向流动性承接
      （多头强平瀑布后买盘五档回补 `book_imbalance_top5_mean >= +0.05` -> 做多；
      空头强平逼空后卖盘五档回补 `book_imbalance_top5_mean <= -0.05` -> 做空）。
    """
    liq = _clamp_hourly_frame(liq_hourly.copy(), clamp_sandbox=clamp_sandbox)
    micro = _clamp_hourly_frame(micro_hourly.copy(), clamp_sandbox=clamp_sandbox)
    out_cols = [
        "decision_ts", "ccy", "side", "signal_strength",
        "total_liq_usd", "liq_imbalance", "liq_intensity_pct",
        "book_imbalance_top5_mean", "spread_bps_mean",
    ]
    if liq.empty or micro.empty:
        return pd.DataFrame(columns=out_cols)

    # 统一币种键：BTCUSDT / BTC-USDT-SWAP -> BTC
    liq["ccy"] = liq["symbol"].str.replace("USDT", "", regex=False).str.replace("1000", "", regex=False)
    micro["ccy"] = micro["inst_id"].str.split("-").str[0]

    merged = pd.merge(
        liq,
        micro,
        on=["hour_ts", "ccy"],
        how="inner",
    ).sort_values(["ccy", "hour_ts"]).reset_index(drop=True)
    if merged.empty:
        return pd.DataFrame(columns=out_cols)

    parts: list[pd.DataFrame] = []
    for _, grp in merged.groupby("ccy", sort=False):
        g = grp.copy()
        g["liq_intensity_pct"] = expanding_prior_percentile(
            g["total_liq_usd"], min_prior=min_prior_hours
        )
        parts.append(g)
    feat = pd.concat(parts, ignore_index=True)

    # 多头被强平（liq_imbalance > 0）且买盘承接（book_imbalance >= +thr）-> 反抽做多(+1)
    long_cond = (
        (feat["liq_intensity_pct"] >= liq_intensity_pct_threshold)
        & (feat["liq_imbalance"] >= min_abs_liq_imbalance)
        & (feat["book_imbalance_top5_mean"] >= min_book_replenishment)
        & (feat["spread_bps_mean"] <= max_spread_bps)
    )
    # 空头被强平（liq_imbalance < 0）且卖盘压制回补（book_imbalance <= -thr）-> 衰竭做空(-1)
    short_cond = (
        (feat["liq_intensity_pct"] >= liq_intensity_pct_threshold)
        & (feat["liq_imbalance"] <= -min_abs_liq_imbalance)
        & (feat["book_imbalance_top5_mean"] <= -min_book_replenishment)
        & (feat["spread_bps_mean"] <= max_spread_bps)
    )

    sig = feat.loc[long_cond | short_cond].copy()
    if sig.empty:
        return pd.DataFrame(columns=out_cols)

    sig["decision_ts"] = sig["hour_ts"]
    sig["side"] = np.where(long_cond.loc[sig.index], 1, -1)
    sig["signal_strength"] = sig["liq_intensity_pct"] * sig["liq_imbalance"].abs() * (
        1.0 + sig["book_imbalance_top5_mean"].abs()
    )
    return sig[out_cols].sort_values(["decision_ts", "ccy"]).reset_index(drop=True)


def liquidation_module_boundary_info() -> dict[str, Any]:
    return {
        "history_end": HISTORY_END,
        "zero_n_guarantee": True,
        "returns_computed": False,
        "unlocks_on": "2027-01-01",
    }
