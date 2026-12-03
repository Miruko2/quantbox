"""加密货币数据源(ccxt), 默认OKX公共行情(国内网络可直连), 无需API key。"""

from __future__ import annotations

import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd

from quantbox.paths import DATA_DIR

COLUMNS = ["open", "high", "low", "close", "volume"]


def _system_proxies() -> dict[str, str]:
    """读取系统代理(Windows 注册表/环境变量), 供境外交易所使用。

    加密货币交易所(OKX/Binance)是境外主机, 国内网络需经代理直达; 而 A 股数据源
    是境内站点应直连——两者分离: 此处只给 ccxt 配代理, ashare 的 requests 不受影响
    (它不读注册表代理, 且未设 HTTP(S)_PROXY 环境变量, 因此保持直连)。
    """
    proxies = urllib.request.getproxies()  # Windows 下读 WinINET 注册表设置
    out: dict[str, str] = {}
    for scheme in ("http", "https"):
        url = proxies.get(scheme) or proxies.get("https") or proxies.get("http")
        if url:
            out[scheme] = url
    return out


def make_exchange(exchange_id: str = "okx", proxies: dict | None = None, **kwargs) -> ccxt.Exchange:
    cls = getattr(ccxt, exchange_id)
    ex = cls({"enableRateLimit": True, **kwargs})
    # 显式传入 proxies 则用之, 否则自动探测系统代理(境外交易所需要)
    proxies = proxies if proxies is not None else _system_proxies()
    if proxies:
        ex.proxies = proxies
    return ex


def fetch_ohlcv(
    symbol: str,
    timeframe: str = "1d",
    since: datetime | None = None,
    exchange: ccxt.Exchange | None = None,
    max_bars: int = 200_000,
    params: dict | None = None,
) -> pd.DataFrame:
    """分页拉取OHLCV。symbol如 'BTC/USDT', timeframe如 '1d' '4h' '1h'。"""
    ex = exchange or make_exchange()
    since_ms = int(since.replace(tzinfo=timezone.utc).timestamp() * 1000) if since else None

    all_rows: list[list] = []
    while True:
        kwargs = {
            "timeframe": timeframe,
            "since": since_ms,
            "limit": 1000,
        }
        # CCXT uses the public ``price`` selector for derivative mark/index
        # candles.  Keep the argument absent for ordinary trade candles so
        # existing exchanges and lightweight test doubles remain compatible.
        if params:
            kwargs["params"] = dict(params)
        rows = ex.fetch_ohlcv(symbol, **kwargs)
        if not rows:
            break
        # 只保留比已有数据更新的行(不同交易所单页上限不同, 以时间戳是否推进判断终止)
        if all_rows:
            rows = [r for r in rows if r[0] > all_rows[-1][0]]
        if not rows:
            break
        all_rows.extend(rows)
        if len(all_rows) >= max_bars:
            break
        since_ms = rows[-1][0] + 1
        time.sleep(ex.rateLimit / 1000)

    if not all_rows:
        return pd.DataFrame(columns=COLUMNS)

    df = pd.DataFrame(all_rows, columns=["ts", *COLUMNS])
    df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None)
    df = df.set_index("dt")[COLUMNS].astype(float)
    # 丢弃最后一根未收盘的bar
    if len(df) > 1:
        df = df.iloc[:-1]
    return df


def fetch_funding_history(
    symbol: str,
    exchange: ccxt.Exchange | None = None,
    since: datetime | None = None,
    max_pages: int = 100,
) -> pd.DataFrame:
    """拉取永续合约资金费率历史(OKX 8h结算一次), 返回 DataFrame(dt, rate)。

    增量追加到 data/crypto/funding_{sym}.parquet(费率历史不可变, 增量安全)。
    rate 是小数(0.0001=0.01%)。symbol 如 'BTC/USDT' 自动转为 OKX 合约符号 'BTC/USDT:USDT'。
    """
    ex = exchange or make_exchange()
    # OKX 费率接口需合约符号: BTC/USDT -> BTC/USDT:USDT(USDT本位)
    api_sym = symbol if ":" in symbol else f"{symbol}:USDT"
    cache_sym = symbol.replace("/", "_")
    cache_path = DATA_DIR / "crypto" / f"funding_{cache_sym}.parquet"
    cache_path.parent.mkdir(exist_ok=True)
    existing = pd.read_parquet(cache_path) if cache_path.exists() else pd.DataFrame()
    since_ms = None
    if not existing.empty:
        # 缓存索引是 naive-UTC(pd.Timestamp(unit="ms") 不带时区)。
        # .timestamp() 对 naive 按本地时区解读会偏移, 必须 tz_localize("UTC") 再转毫秒。
        since_ms = int(existing.index[-1].tz_localize("UTC").timestamp() * 1000) + 1
    if since is not None:
        ms = int(since.replace(tzinfo=timezone.utc).timestamp() * 1000)
        since_ms = ms if since_ms is None else max(since_ms, ms)

    all_rows: list[list] = []
    for _ in range(max_pages):
        try:
            rows = ex.fetch_funding_rate_history(api_sym, since=since_ms, limit=1000)
        except Exception:  # noqa: BLE001 部分币种/时段无费率数据, 返回已有缓存
            break
        if not rows:
            break
        all_rows.extend(rows)
        since_ms = rows[-1]["timestamp"] + 1
        time.sleep(ex.rateLimit / 1000)
        if len(rows) < 1000:
            break

    if not all_rows and existing.empty:
        return pd.DataFrame(columns=["rate"])
    new_df = pd.DataFrame(
        [{"dt": pd.Timestamp(r["timestamp"], unit="ms"), "rate": float(r["fundingRate"])} for r in all_rows]
    ).set_index("dt") if all_rows else pd.DataFrame(columns=["rate"])
    if not existing.empty and not new_df.empty:
        full = pd.concat([existing, new_df[~new_df.index.isin(existing.index)]])
    elif existing.empty:
        full = new_df
    else:
        full = existing
    if not full.empty:
        full = full[~full.index.duplicated(keep="last")].sort_index()
        full.to_parquet(cache_path)
    return full
