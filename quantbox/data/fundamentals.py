"""A股基本面数据层(PIT 纪律): 单季 ROE/净利同比/营收同比, 按公告日对齐。

PIT(Point-In-Time) 纪律:
- 财务数据必须按"公告日"对齐, 不能按"报告期"对齐(否则用未来函数)
- get_asof(symbol, date) 只返回 ann_date <= date 的最新一期财报
- 这样回测/训练时用的是"信号日当时投资者可见的最新财报"

数据源: akshare stock_yjbb_em(业绩报表), 按季度末日期拉取。
缓存: data/fundamentals.parquet, 按 (symbol, period) 去重, 构建时合并最近6期。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import akshare as ak
import pandas as pd

from quantbox.config import get_config
from quantbox.data._util import call_with_timeout as _call
from quantbox.paths import DATA_DIR

_FUND_PATH = DATA_DIR / "fundamentals.parquet"
_CACHE: pd.DataFrame | None = None
_CACHE_TS: datetime | None = None


def _quarter_ends(n: int = 6, now: datetime | None = None) -> list[str]:
    """最近 n 个季度末日期(YYYYMMDD), 从当前往前推。"""
    now = now or datetime.now()
    d = now.date().replace(day=1)
    # 先跳到上一个季度末
    while d.month not in (3, 6, 9, 12):
        d = (d - timedelta(days=1)).replace(day=1)
    out: list[str] = []
    for _ in range(n * 2):  # 多取些以防跳过
        nxt = (d + timedelta(days=32)).replace(day=1)
        qend = (nxt - timedelta(days=1)).strftime("%Y%m%d")
        out.append(qend)
        d = (d - timedelta(days=1)).replace(day=1)
        while d.month not in (3, 6, 9, 12):
            d = (d - timedelta(days=1)).replace(day=1)
        if len(out) >= n:
            break
    return out


def fetch_quarter(period: str) -> pd.DataFrame:
    """拉一个季度的业绩报表, 返回标准化 DataFrame。

    period: 季度末日期 YYYYMMDD(如 "20251231")
    返回列: symbol, period, ann_date, net_profit, np_yoy, rev_yoy, roe
    """
    raw = _call(ak.stock_yjbb_em, date=period, timeout=get_config().data_source.event_forecast_timeout_s)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["symbol", "period", "ann_date", "net_profit", "np_yoy", "rev_yoy", "roe"])
    # 列名映射(已实测 stock_yjbb_em 返回结构)
    col_map = {
        "股票代码": "symbol",
        "净利润-净利润": "net_profit",
        "净利润-同比增长": "np_yoy",
        "营业总收入-同比增长": "rev_yoy",
        "净资产收益率": "roe",
        "最新公告日期": "ann_date",
    }
    keep = [c for c in col_map if c in raw.columns]
    if not keep:
        return pd.DataFrame(columns=["symbol", "period", "ann_date", "net_profit", "np_yoy", "rev_yoy", "roe"])
    # akshare header 漂移保护: 缺关键列时报警(非静默丢列), 缺失列补 NaN 占位
    missing = [k for k in col_map if k not in raw.columns]
    if missing:
        print(f"  ⚠ stock_yjbb_em 缺少列(可能 akshare 版本漂移): {missing}")
    df = raw[keep].rename(columns=col_map)
    df["period"] = period
    df["ann_date"] = pd.to_datetime(df["ann_date"], errors="coerce")
    for c in ("net_profit", "np_yoy", "rev_yoy", "roe"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    df = df.dropna(subset=["ann_date"])
    out_cols = ["symbol", "period", "ann_date", "net_profit", "np_yoy", "rev_yoy", "roe"]
    out_cols = [c for c in out_cols if c in df.columns]
    return df[out_cols].reset_index(drop=True)


def build_fundamentals(n_quarters: int = 6, verbose: bool = True) -> pd.DataFrame:
    """拉最近 n 个季度的业绩报表, 合并存 data/fundamentals.parquet。

    按 (symbol, period) 去重(同一季度可能多次更新, 保留最新公告日期的)。
    """
    frames: list[pd.DataFrame] = []
    for q in _quarter_ends(n_quarters):
        if verbose:
            print(f"  拉业绩报表 {q}...")
        try:
            df = fetch_quarter(q)
        except Exception:  # noqa: BLE001 未披露完的季度接口可能报错, 跳过
            if verbose:
                print(f"  {q} 不可用(可能仍在披露期), 跳过")
            continue
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    full = pd.concat(frames, ignore_index=True)
    # 同一(symbol, period)保留最新公告日的记录
    full = full.sort_values("ann_date").drop_duplicates(["symbol", "period"], keep="last")
    full.to_parquet(_FUND_PATH, index=False)
    if verbose:
        print(f"  基本面数据: {len(full)} 条, {full['symbol'].nunique()} 只股票, 存 {_FUND_PATH.name}")
    return full


def _load() -> pd.DataFrame:
    """加载缓存(进程内 + 磁盘), 不存在返回空 DataFrame。"""
    global _CACHE, _CACHE_TS
    # 注意: timedelta.seconds 是"去掉整天后的余数秒"(0-86399), 不是总秒数——
    # 缓存超过1天后 .seconds 会回绕到 <3600 导致永不过期。必须用 total_seconds()。
    if _CACHE is not None and _CACHE_TS is not None and (datetime.now() - _CACHE_TS).total_seconds() < 3600:
        return _CACHE
    if _FUND_PATH.exists():
        _CACHE = pd.read_parquet(_FUND_PATH)
        _CACHE_TS = datetime.now()
        return _CACHE
    return pd.DataFrame(columns=["symbol", "period", "ann_date", "net_profit", "np_yoy", "rev_yoy", "roe"])


def get_asof(symbol: str, date: str | pd.Timestamp) -> dict | None:
    """PIT 查询: 返回 ann_date <= date 的最新一期基本面数据。

    铁律: 只用信号日及之前已公告的财报, 杜绝未来函数。
    返回 {net_profit, np_yoy, rev_yoy, roe, period, ann_date} 或 None。
    """
    df = _load()
    if df.empty:
        return None
    sym = str(symbol).zfill(6)
    d = pd.Timestamp(date)
    sub = df[(df["symbol"] == sym) & (df["ann_date"] <= d)]
    if sub.empty:
        return None
    latest = sub.sort_values("ann_date").iloc[-1]
    return {
        "net_profit": float(latest["net_profit"]) if pd.notna(latest["net_profit"]) else None,
        "np_yoy": float(latest["np_yoy"]) if pd.notna(latest["np_yoy"]) else None,
        "rev_yoy": float(latest["rev_yoy"]) if pd.notna(latest["rev_yoy"]) else None,
        "roe": float(latest["roe"]) if pd.notna(latest["roe"]) else None,
        "period": str(latest["period"]),
        "ann_date": str(latest["ann_date"].date()) if pd.notna(latest["ann_date"]) else None,
    }


def latest_net_profit(symbol: str, asof: str | pd.Timestamp | None = None) -> float | None:
    """取最近一期净利润绝对额(元), 用于预增榜低基数过滤。

    asof: 若提供, 只取 ann_date <= asof 的最新一期(PIT 安全, 供回测调用);
          None(默认)取全局最新一期(仅适合线上"今天"场景, 回测勿用 None)。
    """
    df = _load()
    if df.empty or "net_profit" not in df.columns:
        return None
    sym = str(symbol).zfill(6)
    sub = df[df["symbol"] == sym]
    if asof is not None:
        sub = sub[sub["ann_date"] <= pd.Timestamp(asof)]
    if sub.empty:
        return None
    latest = sub.sort_values("ann_date").iloc[-1]
    return float(latest["net_profit"]) if pd.notna(latest["net_profit"]) else None


def ensure_built(verbose: bool = False) -> pd.DataFrame:
    """确保基本面数据已构建(不存在则拉取), 返回 DataFrame。"""
    df = _load()
    if df.empty:
        if verbose:
            print("  基本面数据缺失, 自动拉取最近6个季度...")
        df = build_fundamentals(verbose=verbose)
    return df
