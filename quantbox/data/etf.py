"""A股场内 ETF 后复权日线数据源与本地缓存（Baostock 主源 + 腾讯/东财降级）。

为什么用后复权（HFQ）而非前复权（QFQ）：
- 红利 ETF（510880）和国债 ETF（511010）存在持续分红/拆分；不复权会在除息日制造假暴跌。
- 前复权每次分红都会重算整段历史基准，导致不同时间拉取的历史价格漂移、破坏可复现性。
- Baostock `adjustflag="1"` 提供 10 位小数后复权、免 token、无反爬断连，且对所有目标旗舰 ETF
  覆盖 2015-01 至今的完整交易日。

本模块只读公开行情、落盘本地 `data/etf/` 与完整性清单，不触碰任何 A 股 PIT 快照、
Crypto 语料或研究账本。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import pandas as pd

from quantbox.data.ashare import (
    _ensure_baostock_login,
    _no_proxy_env,
    _restore_proxy_env,
)
from quantbox.data.perpetual import _atomic_write_json, _atomic_write_parquet
from quantbox.paths import DATA_DIR

ETF_COLUMNS = ["open", "high", "low", "close", "volume", "amount"]
DEFAULT_ETF_DIR = DATA_DIR / "etf"
DEFAULT_ETF_START = "2015-01-01"

# 预声明跨资产旗舰 ETF 宇宙（按资产类别代表性 + 2014 前上市 + 高流动性固定选定，
# 严禁按历史收益事后挑选）。
CROSS_ASSET_ETF_UNIVERSE: dict[str, dict[str, str]] = {
    "510300": {"name": "沪深300ETF", "sleeve": "cn_large", "role": "risk"},
    "510500": {"name": "中证500ETF", "sleeve": "cn_mid", "role": "risk"},
    "159915": {"name": "创业板ETF", "sleeve": "cn_growth", "role": "risk"},
    "510880": {"name": "红利ETF", "sleeve": "cn_dividend", "role": "risk"},
    "513100": {"name": "纳指100ETF", "sleeve": "us_tech_qdii", "role": "risk"},
    "518880": {"name": "黄金ETF", "sleeve": "gold", "role": "risk"},
    "511010": {"name": "5年国债ETF", "sleeve": "cn_treasury", "role": "defensive"},
}

RISK_ETF_SYMBOLS: tuple[str, ...] = tuple(
    sym for sym, meta in CROSS_ASSET_ETF_UNIVERSE.items() if meta["role"] == "risk"
)
DEFENSIVE_ETF_SYMBOL: str = "511010"


class EtfDataError(RuntimeError):
    """ETF 数据缺失或未通过完整性审计（fail-closed）。"""


def etf_exchange_prefix(symbol: str) -> str:
    """场内 ETF 代码交易所前缀：5 开头为上交所（sh），1 开头为深交所（sz）。"""
    code = str(symbol).strip()
    if len(code) != 6 or not code.isdigit():
        raise ValueError(f"非法 A 股 ETF 代码: {symbol!r}")
    if code.startswith("5"):
        return "sh"
    if code.startswith("1"):
        return "sz"
    raise ValueError(f"无法识别 ETF 交易所前缀（应以 5 或 1 开头）: {symbol!r}")


def baostock_etf_code(symbol: str) -> str:
    return f"{etf_exchange_prefix(symbol)}.{str(symbol).strip()}"


def prefixed_etf_code(symbol: str) -> str:
    return f"{etf_exchange_prefix(symbol)}{str(symbol).strip()}"


def _normalise_etf_frame(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=ETF_COLUMNS)
    df = raw.copy()
    if "dt" in df.columns:
        df["dt"] = pd.to_datetime(df["dt"])
        df = df.set_index("dt")
    elif "date" in df.columns:
        df["dt"] = pd.to_datetime(df["date"])
        df = df.set_index("dt")
    elif "日期" in df.columns:
        df["dt"] = pd.to_datetime(df["日期"])
        df = df.set_index("dt")
    else:
        df.index = pd.to_datetime(df.index)
    df.index.name = "dt"
    rename_map = {
        "开盘": "open",
        "最高": "high",
        "最低": "low",
        "收盘": "close",
        "成交量": "volume",
        "成交额": "amount",
    }
    df = df.rename(columns=rename_map)
    for col in ETF_COLUMNS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[ETF_COLUMNS]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df.astype(float)


def _fetch_etf_baostock(
    symbol: str, start: str, end: str, adjust: str = "hfq"
) -> pd.DataFrame:
    if not _ensure_baostock_login():
        raise RuntimeError("baostock 登录失败")
    import baostock as bs

    adj_flag = {"hfq": "1", "qfq": "2", "": "3"}.get(adjust)
    if adj_flag is None:
        raise ValueError(f"不支持的复权方式: {adjust!r}")
    rs = bs.query_history_k_data_plus(
        baostock_etf_code(symbol),
        "date,open,high,low,close,volume,amount",
        start_date=start,
        end_date=end,
        frequency="d",
        adjustflag=adj_flag,
    )
    if rs.error_code != "0":
        raise RuntimeError(f"baostock 错误 {rs.error_code}: {rs.error_msg}")
    rows: list[list[str]] = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pd.DataFrame(columns=ETF_COLUMNS)
    df = pd.DataFrame(rows, columns=rs.fields)
    return _normalise_etf_frame(df)


def _fetch_etf_tx(
    symbol: str, start: str, end: str, adjust: str = "hfq"
) -> pd.DataFrame:
    """腾讯 ETF 后复权日线（正确处理分红与份额拆分；amount 列实为成交量/手）。"""
    import akshare as ak

    raw = ak.stock_zh_a_hist_tx(
        symbol=prefixed_etf_code(symbol),
        start_date=start.replace("-", ""),
        end_date=end.replace("-", ""),
        adjust=adjust,
    )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=ETF_COLUMNS)
    df = raw.rename(columns={"date": "dt", "amount": "volume"})
    return _normalise_etf_frame(df)


def _fetch_etf_em(
    symbol: str, start: str, end: str, adjust: str = "hfq"
) -> pd.DataFrame:
    import akshare as ak

    raw = ak.fund_etf_hist_em(
        symbol=str(symbol).strip(),
        period="daily",
        start_date=start.replace("-", ""),
        end_date=end.replace("-", ""),
        adjust=adjust,
    )
    return _normalise_etf_frame(raw)


def fetch_etf_daily(
    symbol: str,
    *,
    start: str = DEFAULT_ETF_START,
    end: str | None = None,
    adjust: str = "hfq",
) -> tuple[pd.DataFrame, str]:
    """拉取单只场内 ETF 日线并在源内执行完整性校验，返回 (DataFrame, source_name)。

    顺序：Baostock HFQ（10 位小数、快）-> 腾讯 HFQ（完整修复部分 ETF 拆分因子异常如 510500）
    -> 东财 HFQ。任一源若未通过 `validate_etf_frame`（如疑似未复权跳变）自动降级到下一源。
    """
    end_str = end or datetime.now().strftime("%Y-%m-%d")
    old_env = _no_proxy_env()
    last_exc: Exception | None = None
    try:
        for name, fn in (
            ("baostock_hfq", _fetch_etf_baostock),
            ("tencent_hfq", _fetch_etf_tx),
            ("eastmoney_hfq", _fetch_etf_em),
        ):
            try:
                df = fn(symbol, start, end_str, adjust)
                if not df.empty:
                    validate_etf_frame(symbol, df)
                    return df, name
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                continue
    finally:
        _restore_proxy_env(old_env)
    raise EtfDataError(f"ETF {symbol} 所有数据源均失败或未通过校验: {last_exc}")


def validate_etf_frame(
    symbol: str,
    df: pd.DataFrame,
    *,
    max_abs_daily_ret: float = 0.25,
) -> dict[str, Any]:
    """对单只 ETF 日线执行 fail-closed 完整性审计。"""
    if df is None or df.empty:
        raise EtfDataError(f"{symbol}: 数据为空")
    missing_cols = [c for c in ("open", "high", "low", "close") if c not in df.columns]
    if missing_cols:
        raise EtfDataError(f"{symbol}: 缺少列 {missing_cols}")
    if not df.index.is_monotonic_increasing:
        raise EtfDataError(f"{symbol}: 日期索引非单调递增")
    if df.index.has_duplicates:
        raise EtfDataError(f"{symbol}: 存在重复交易日")

    prices = df[["open", "high", "low", "close"]]
    if prices.isna().any().any():
        raise EtfDataError(f"{symbol}: OHLC 含 NaN")
    if (prices <= 0.0).any().any():
        raise EtfDataError(f"{symbol}: OHLC 含非正价格")
    if (df["high"] < df["low"] - 1e-9).any():
        raise EtfDataError(f"{symbol}: 存在 high < low")

    daily_ret = df["close"].pct_change().dropna()
    max_jump = float(daily_ret.abs().max()) if not daily_ret.empty else 0.0
    anomalous_jumps = int((daily_ret.abs() > max_abs_daily_ret).sum())
    if anomalous_jumps > 0:
        bad_dates = [
            str(d.date())
            for d in daily_ret.index[daily_ret.abs() > max_abs_daily_ret][:5]
        ]
        raise EtfDataError(
            f"{symbol}: 检测到 {anomalous_jumps} 处超过 {max_abs_daily_ret:.0%} 的疑似未复权跳变: "
            f"{bad_dates}"
        )

    med_amount_250 = (
        float(df["amount"].tail(250).median())
        if "amount" in df.columns and len(df) > 0
        else 0.0
    )
    return {
        "symbol": symbol,
        "rows": int(len(df)),
        "start_date": str(df.index[0].date()),
        "end_date": str(df.index[-1].date()),
        "max_abs_daily_ret": round(max_jump, 6),
        "median_amount_250d_rmb": round(med_amount_250, 2),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class EtfCorpus:
    frames: dict[str, pd.DataFrame]
    manifest: dict[str, Any]
    corpus_sha256: str


def sync_etf_universe(
    symbols: Iterable[str] | None = None,
    *,
    root: Path | str = DEFAULT_ETF_DIR,
    start: str = DEFAULT_ETF_START,
    end: str | None = None,
    adjust: str = "hfq",
    fetcher: Callable[..., tuple[pd.DataFrame, str]] = fetch_etf_daily,
) -> dict[str, Any]:
    """全量拉取并校验 ETF 宇宙，原子落盘 parquet + manifest.json。"""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    syms = tuple(symbols) if symbols is not None else tuple(CROSS_ASSET_ETF_UNIVERSE.keys())
    if not syms:
        raise EtfDataError("ETF 列表为空")

    files_meta: dict[str, dict[str, Any]] = {}
    for sym in syms:
        df, source = fetcher(sym, start=start, end=end, adjust=adjust)
        audit = validate_etf_frame(sym, df)
        out_path = root_path / f"{sym}_1d_{adjust}.parquet"
        _atomic_write_parquet(out_path, df)
        files_meta[sym] = {
            **audit,
            "name": CROSS_ASSET_ETF_UNIVERSE.get(sym, {}).get("name", sym),
            "role": CROSS_ASSET_ETF_UNIVERSE.get(sym, {}).get("role", "risk"),
            "sleeve": CROSS_ASSET_ETF_UNIVERSE.get(sym, {}).get("sleeve", "custom"),
            "source": source,
            "adjust": adjust,
            "filename": out_path.name,
            "sha256": _sha256_file(out_path),
        }

    # 计算语料整体确定性内容哈希
    digest = hashlib.sha256()
    for sym in sorted(files_meta):
        digest.update(f"{sym}:{files_meta[sym]['sha256']}\n".encode("utf-8"))
    corpus_sha = digest.hexdigest()

    manifest = {
        "schema_version": 1,
        "adjust": adjust,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_sha256": corpus_sha,
        "symbols": list(syms),
        "files": files_meta,
    }
    _atomic_write_json(root_path / "manifest.json", manifest)
    return manifest


def load_etf_corpus(
    symbols: Iterable[str] | None = None,
    *,
    root: Path | str = DEFAULT_ETF_DIR,
    adjust: str = "hfq",
    verify_manifest: bool = True,
) -> EtfCorpus:
    """加载本地已落盘 ETF 语料并执行哈希/完整性校验（零联网）。"""
    root_path = Path(root)
    manifest_path = root_path / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    elif verify_manifest:
        raise EtfDataError(f"缺少 ETF 清单文件: {manifest_path}")

    syms = tuple(symbols) if symbols is not None else tuple(CROSS_ASSET_ETF_UNIVERSE.keys())
    frames: dict[str, pd.DataFrame] = {}
    digest = hashlib.sha256()

    for sym in syms:
        path = root_path / f"{sym}_1d_{adjust}.parquet"
        if not path.is_file():
            raise EtfDataError(f"缺少本地 ETF 数据文件: {path}")
        actual_sha = _sha256_file(path)
        if verify_manifest:
            expected_sha = (manifest.get("files") or {}).get(sym, {}).get("sha256")
            if not expected_sha or actual_sha != expected_sha:
                raise EtfDataError(
                    f"{sym}: parquet sha256 与 manifest 不一致（expected={expected_sha}, actual={actual_sha}）"
                )
        df = pd.read_parquet(path)
        df = _normalise_etf_frame(df)
        validate_etf_frame(sym, df)
        frames[sym] = df
        digest.update(f"{sym}:{actual_sha}\n".encode("utf-8"))

    return EtfCorpus(
        frames=frames,
        manifest=manifest,
        corpus_sha256=digest.hexdigest(),
    )


# ---------------------------------------------------------------------------
# QDII / ETF 实时二级市场溢价率检查（新浪公开行情 + 官方净值，零密钥）
# ---------------------------------------------------------------------------

SINA_HQ_URL = "https://hq.sinajs.cn/list="
SINA_HQ_HEADERS = {"Referer": "https://finance.sina.com.cn/"}


def parse_sina_etf_premium(
    symbol: str,
    raw_text: str,
    *,
    max_nav_age_days: int = 10,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """解析新浪 `hq_str_<exch><sym>` 与 `hq_str_f_<sym>`，计算二级市场溢价率。

    fail-closed：任一字段缺失、非正或净值过期超过 `max_nav_age_days` 天，
    返回 `status="unavailable"`，绝不静默假装溢价率为 0。
    """
    import re

    code = str(symbol).strip()
    pref = prefixed_etf_code(code)
    q_match = re.search(rf'hq_str_{re.escape(pref)}="([^"]*)"', raw_text)
    f_match = re.search(rf'hq_str_f_{re.escape(code)}="([^"]*)"', raw_text)
    if not q_match or not f_match or not q_match.group(1) or not f_match.group(1):
        return {
            "symbol": code,
            "status": "unavailable",
            "reason": "missing_sina_quote_or_nav",
            "premium_pct": None,
        }

    q_parts = q_match.group(1).split(",")
    f_parts = f_match.group(1).split(",")
    if len(q_parts) < 31 or len(f_parts) < 5:
        return {
            "symbol": code,
            "status": "unavailable",
            "reason": "malformed_sina_payload",
            "premium_pct": None,
        }

    try:
        # 新浪行情字段：[0]=名称, [1]=开盘, [2]=昨收, [3]=现价/收盘, [30]=日期
        market_price = float(q_parts[3])
        if market_price <= 0.0:
            market_price = float(q_parts[2])
        quote_date = str(q_parts[30]).strip()
        # 新浪基金净值字段：[0]=名称, [1]=最新单位净值, [2]=累计净值, [3]=前一日净值, [4]=净值日期
        nav = float(f_parts[1])
        nav_date = str(f_parts[4]).strip()
    except (ValueError, IndexError):
        return {
            "symbol": code,
            "status": "unavailable",
            "reason": "numeric_parse_error",
            "premium_pct": None,
        }

    if market_price <= 0.0 or nav <= 0.0:
        return {
            "symbol": code,
            "status": "unavailable",
            "reason": "non_positive_price_or_nav",
            "premium_pct": None,
        }

    try:
        q_dt = pd.Timestamp(as_of_date or quote_date)
        n_dt = pd.Timestamp(nav_date)
        nav_age_days = int((q_dt - n_dt).days)
    except Exception:  # noqa: BLE001
        return {
            "symbol": code,
            "status": "unavailable",
            "reason": "invalid_date",
            "premium_pct": None,
        }

    if nav_age_days > max_nav_age_days or nav_age_days < -2:
        return {
            "symbol": code,
            "status": "unavailable",
            "reason": f"stale_nav_age_days:{nav_age_days}",
            "market_price": round(market_price, 4),
            "nav": round(nav, 4),
            "quote_date": quote_date,
            "nav_date": nav_date,
            "nav_age_days": nav_age_days,
            "premium_pct": None,
        }

    premium_pct = market_price / nav - 1.0
    return {
        "symbol": code,
        "name": q_parts[0].strip(),
        "status": "ok",
        "source": "sina_hq_and_nav",
        "market_price": round(market_price, 4),
        "nav": round(nav, 4),
        "quote_date": quote_date,
        "nav_date": nav_date,
        "nav_age_days": nav_age_days,
        "premium_pct": round(premium_pct, 6),
    }


def fetch_etf_qdii_premium(
    symbol: str = "513100",
    *,
    timeout_s: float = 8.0,
    max_nav_age_days: int = 10,
) -> dict[str, Any]:
    """实时查询单只 ETF（重点为 QDII 如 513100）二级市场相对最新官方净值的溢价率。"""
    import requests

    code = str(symbol).strip()
    pref = prefixed_etf_code(code)
    url = f"{SINA_HQ_URL}{pref},f_{code}"
    old_env = _no_proxy_env()
    try:
        resp = requests.get(url, headers=SINA_HQ_HEADERS, timeout=timeout_s)
        resp.raise_for_status()
        resp.encoding = "gbk"
        return parse_sina_etf_premium(code, resp.text, max_nav_age_days=max_nav_age_days)
    except Exception as exc:  # noqa: BLE001
        return {
            "symbol": code,
            "status": "unavailable",
            "reason": f"network_error:{type(exc).__name__}",
            "premium_pct": None,
        }
    finally:
        _restore_proxy_env(old_env)
