"""A股数据源(akshare免费接口, 多源自动降级)。

- fetch_daily: 单只股票前复权日线 (东财→腾讯→新浪)
- fetch_spot: 全市场实时快照 (东财→新浪, 选股用)
所有外呼带硬超时, 适配"代理拦截部分主机"的网络环境。
"""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from math import ceil
from typing import Iterator

import akshare as ak
import pandas as pd
import requests

from quantbox.config import get_config
from quantbox.data._util import call_with_timeout


def _no_proxy_env():
    """临时清空代理环境变量(A股数据全是国内接口, 不该走代理)。

    返回 (old_env, ) 供 _restore_proxy_env 恢复。akshare 的 requests 读
    HTTP_PROXY/HTTPS_PROXY/NO_PROXY, 临时设 NO_PROXY=* 绕过系统代理,
    避免 crypto 代理拦截东财/新浪导致 screen 崩。
    """
    keys = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "NO_PROXY", "no_proxy")
    old = {k: os.environ.get(k) for k in keys}
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        os.environ.pop(k, None)
    os.environ["NO_PROXY"] = "*"
    return old


def _restore_proxy_env(old):
    for k, v in old.items():
        if v is not None:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)

COLUMNS = ["open", "high", "low", "close", "volume"]

_HIST_RENAME = {
    "日期": "dt",
    "开盘": "open",
    "最高": "high",
    "最低": "low",
    "收盘": "close",
    "成交量": "volume",
    "成交额": "amount",
    "换手率": "turnover",
}

_SPOT_RENAME = {
    "代码": "symbol",
    "名称": "name",
    "最新价": "close",
    "涨跌幅": "pct_change",
    "成交量": "volume",
    "成交额": "amount",
    "换手率": "turnover",
    "市盈率-动态": "pe_ttm",
    "市净率": "pb",
    "总市值": "market_cap",
    "流通市值": "float_cap",
    "60日涨跌幅": "pct_60d",
    "年初至今涨跌幅": "pct_ytd",
}


@dataclass
class _DailySourceCircuitState:
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    empties: int = 0
    skipped: int = 0
    open: bool = False
    last_error: str = ""


class DailyFetchBatch:
    """一次日线批量拉取内共享的数据源熔断状态。

    熔断只对当前批次生效；下一批会重新探测全部数据源，避免临时网络故障
    演变成永久降级。空结果是单只股票层面的中性结果，不计入全源故障。
    """

    def __init__(self, failure_threshold: int = 4) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.failure_threshold = failure_threshold
        self._lock = threading.Lock()
        self._states: dict[str, _DailySourceCircuitState] = {}

    def _state(self, name: str) -> _DailySourceCircuitState:
        return self._states.setdefault(name, _DailySourceCircuitState())

    def allow(self, name: str) -> bool:
        with self._lock:
            state = self._state(name)
            if state.open:
                state.skipped += 1
                return False
            state.attempts += 1
            return True

    def record_success(self, name: str) -> None:
        with self._lock:
            state = self._state(name)
            state.successes += 1
            # 并发中可能已有请求在熔断前发出；其中任一成功都证明源仍可用。
            state.open = False

    def record_empty(self, name: str) -> None:
        with self._lock:
            self._state(name).empties += 1

    def record_failure(self, name: str, exc: Exception) -> bool:
        """记录失败；仅在本次调用刚触发熔断时返回 True。"""
        with self._lock:
            state = self._state(name)
            state.failures += 1
            state.last_error = f"{type(exc).__name__}: {exc}"
            opened_now = (
                not state.open
                and state.successes == 0
                and state.failures >= self.failure_threshold
            )
            if opened_now:
                state.open = True
            return opened_now

    def summary(self) -> dict[str, dict[str, object]]:
        with self._lock:
            return {
                name: {
                    "attempts": state.attempts,
                    "successes": state.successes,
                    "failures": state.failures,
                    "empties": state.empties,
                    "skipped": state.skipped,
                    "open": state.open,
                    "last_error": state.last_error,
                }
                for name, state in self._states.items()
            }


def _format_daily_batch_summary(batch: DailyFetchBatch) -> str:
    parts: list[str] = []
    for name, state in batch.summary().items():
        status = "熔断" if state["open"] else "可用"
        parts.append(
            f"{name}={status} "
            f"尝试{state['attempts']}/成功{state['successes']}/失败{state['failures']}"
            f"/空{state['empties']}/跳过{state['skipped']}"
        )
    return "; ".join(parts)


@contextmanager
def daily_fetch_batch(failure_threshold: int = 4) -> Iterator[DailyFetchBatch]:
    """建立一个线程共享、批次结束即自动复位的日线数据源熔断域。"""
    global _daily_batch, _daily_batch_users, _daily_chain_start

    with _daily_chain_lock:
        if _daily_batch is None:
            _daily_batch = DailyFetchBatch(failure_threshold=failure_threshold)
            _daily_chain_start = 0
        batch = _daily_batch
        _daily_batch_users += 1
    try:
        yield batch
    finally:
        finished_batch: DailyFetchBatch | None = None
        with _daily_chain_lock:
            _daily_batch_users -= 1
            if _daily_batch_users == 0:
                finished_batch = _daily_batch
                _daily_batch = None
                _daily_chain_start = 0
        if finished_batch is not None:
            summary = _format_daily_batch_summary(finished_batch)
            if summary:
                print(f"日线数据源批次汇总: {summary}")


def fetch_daily(
    symbol: str,
    start: datetime | None = None,
    end: datetime | None = None,
    adjust: str = "qfq",
) -> pd.DataFrame:
    """单只A股日线, symbol为6位代码如 '600519'。默认前复权。

    三级降级链: 东财 → 腾讯 → 新浪(代理拦截哪个就跳过哪个, 每级12s硬超时)。
    某级失败后本进程内直接从下一级开始, 避免逐只重试浪费时间。
    A5: _daily_chain_start 在并发下有竞态, 改为"每次调用读一次快照, 成功才回写"。
    """
    from quantbox.data.health import record as _health
    import quantbox.data.ashare as _self_mod  # 用模块引用读写全局, 避免 global 的并发竞态
    chain = [
        ("东财", _fetch_daily_em),
        ("腾讯", _fetch_daily_tx),
        ("新浪", _fetch_daily_sina),
        ("baostock", _fetch_daily_baostock),
    ]
    # 读一次快照作为本次起点(并发下不依赖中途变化)
    with _daily_chain_lock:
        start_idx = _self_mod._daily_chain_start
        batch = _daily_batch
    last_exc: Exception | None = None
    saw_empty = False
    _old = _no_proxy_env()  # A股国内接口不走代理
    try:
        for idx in range(start_idx, len(chain)):
            name, fn = chain[idx]
            if batch is not None and not batch.allow(name):
                continue
            try:
                df = call_with_timeout(fn, symbol, start, end, adjust, timeout=get_config().data_source.daily_chain_timeout_s)
                if df is None or df.empty:
                    saw_empty = True
                    if batch is not None:
                        batch.record_empty(name)
                    # 空结果可能只是该源不支持当前代码；继续尝试下一源，但不触发全局熔断。
                    continue
                if batch is not None:
                    batch.record_success(name)
                # 成功才回写(用 Lock 保护, 防止并发覆盖)
                with _daily_chain_lock:
                    _self_mod._daily_chain_start = idx
                _health(f"daily_{name}", True)
                return df
            except Exception as exc:  # noqa: BLE001 逐级降级
                last_exc = exc
                _health(f"daily_{name}", False, f"{type(exc).__name__}: {exc}")
                opened_now = batch.record_failure(name, exc) if batch is not None else False
                if opened_now:
                    print(f"  ({name}日线连续失败，当前批次已熔断；下批会自动重试)")
                elif batch is None and idx == start_idx:
                    print(f"  ({name}日线不可用, 降级到下一数据源)")
                # 失败时不立即更新全局起点(其他线程可能正在用同一级)
                # 只在本线程内继续下一级
    finally:
        _restore_proxy_env(_old)
    if saw_empty:
        # DataStore 会在所有源都无该代码数据时保留已有缓存。
        return pd.DataFrame(columns=COLUMNS)
    # 单只调用全部失败时重头再试；批量调用则保留批次熔断状态，避免逐股抖动。
    if batch is None:
        with _daily_chain_lock:
            _self_mod._daily_chain_start = 0
    raise RuntimeError(f"{symbol} 所有日线数据源均失败: {last_exc}")


_daily_chain_start: int = 0
_daily_chain_lock = threading.Lock()  # A5: 保护 _daily_chain_start 的并发读写
_daily_batch: DailyFetchBatch | None = None
_daily_batch_users: int = 0


def _fetch_daily_em(
    symbol: str, start: datetime | None, end: datetime | None, adjust: str
) -> pd.DataFrame:
    kwargs = {}
    if start:
        kwargs["start_date"] = start.strftime("%Y%m%d")
    if end:
        kwargs["end_date"] = end.strftime("%Y%m%d")
    raw = ak.stock_zh_a_hist(symbol=symbol, period="daily", adjust=adjust, **kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS)

    df = raw.rename(columns=_HIST_RENAME)
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.set_index("dt").sort_index()
    keep = [c for c in [*COLUMNS, "amount", "turnover"] if c in df.columns]
    return df[keep].astype(float)


def _sina_symbol(symbol: str) -> str:
    if symbol.startswith("92"):  # 北交所新代码段920xxx
        return f"bj{symbol}"
    if symbol.startswith(("6", "9")):
        return f"sh{symbol}"
    if symbol.startswith(("8", "4")):
        return f"bj{symbol}"
    return f"sz{symbol}"


def _fetch_daily_tx(
    symbol: str, start: datetime | None, end: datetime | None, adjust: str
) -> pd.DataFrame:
    """腾讯日线。列: date/open/close/high/low/amount, 其中amount实为成交量(手)。"""
    kwargs = {}
    if start:
        kwargs["start_date"] = start.strftime("%Y%m%d")
    if end:
        kwargs["end_date"] = end.strftime("%Y%m%d")
    raw = ak.stock_zh_a_hist_tx(symbol=_sina_symbol(symbol), adjust=adjust, **kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = raw.rename(columns={"date": "dt", "amount": "volume"})
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.set_index("dt").sort_index()
    keep = [c for c in COLUMNS if c in df.columns]
    return df[keep].astype(float)


def _fetch_daily_sina(
    symbol: str, start: datetime | None, end: datetime | None, adjust: str
) -> pd.DataFrame:
    kwargs = {}
    if start:
        kwargs["start_date"] = start.strftime("%Y%m%d")
    if end:
        kwargs["end_date"] = end.strftime("%Y%m%d")
    raw = ak.stock_zh_a_daily(symbol=_sina_symbol(symbol), adjust=adjust, **kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS)

    df = raw.rename(columns={"date": "dt"})
    df["dt"] = pd.to_datetime(df["dt"])
    df = df.set_index("dt").sort_index()
    keep = [c for c in [*COLUMNS, "amount"] if c in df.columns]
    df = df[keep].astype(float)
    # 新浪成交量单位是股, 东财是手(100股), 统一成手以保证增量合并时口径一致
    df["volume"] = df["volume"] / 100.0
    return df


# baostock 登录是进程级的, 模块级懒初始化(A3: 降级链第四级, 独立域名免 token)
_bs_logged_in = False
_bs_lock = threading.Lock()


def _ensure_baostock_login() -> bool:
    """进程内登录一次 baostock(匿名账号即可)。返回是否可用。"""
    global _bs_logged_in
    if _bs_logged_in:
        return True
    with _bs_lock:
        if _bs_logged_in:
            return True
        try:
            import baostock as bs
            lg = bs.login()
            if lg.error_code == "0":
                _bs_logged_in = True
                return True
            return False
        except Exception:  # noqa: BLE001
            return False


def _baostock_symbol(symbol: str) -> str:
    """6位代码 → baostock 格式 sh.600519 / sz.000001。北交所不支持(baostock 无北交所数据)。"""
    if symbol.startswith(("6", "9")):
        return f"sh.{symbol}"
    return f"sz.{symbol}"


def _fetch_daily_baostock(
    symbol: str, start: datetime | None, end: datetime | None, adjust: str
) -> pd.DataFrame:
    """baostock 日线(降级链第四级, 独立域名免 token)。

    adjustflag: 1=后复权, 2=前复权, 3=不复权。baostock 用数字。
    volume 单位是股, 除以100转手(与东财口径一致)。
    北交所(bj开头)不支持, 返回空表让降级链继续(实际上到第四级已无下一级)。
    """
    if symbol.startswith(("8", "4", "92")):  # 北交所
        return pd.DataFrame(columns=COLUMNS)
    if not _ensure_baostock_login():
        return pd.DataFrame(columns=COLUMNS)
    import baostock as bs
    # adjust 映射: qfq→2, hfq→1, ""→3
    adj_flag = {"qfq": "2", "hfq": "1"}.get(adjust, "3")
    start_str = start.strftime("%Y-%m-%d") if start else "2010-01-01"
    end_str = end.strftime("%Y-%m-%d") if end else datetime.now().strftime("%Y-%m-%d")
    rs = bs.query_history_k_data_plus(
        _baostock_symbol(symbol),
        "date,open,high,low,close,volume,amount",
        start_date=start_str,
        end_date=end_str,
        frequency="d",
        adjustflag=adj_flag,
    )
    if rs.error_code != "0":
        return pd.DataFrame(columns=COLUMNS)
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame(rows, columns=rs.fields)
    df["dt"] = pd.to_datetime(df["date"])
    df = df.set_index("dt").sort_index()
    for c in [*COLUMNS, "amount"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["close"])
    # volume 股→手(与东财/新浪口径统一)
    df["volume"] = df["volume"] / 100.0
    keep = [c for c in [*COLUMNS, "amount"] if c in df.columns]
    return df[keep]


_SINA_SPOT_URL = (
    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
    "Market_Center.getHQNodeData"
)
_SINA_SPOT_COUNT_URL = (
    "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
    "Market_Center.getHQNodeStockCount"
)
_SINA_SPOT_PAGE_SIZE = 80
_SINA_SPOT_REQUEST_TIMEOUT_S = 10.0

# ak.stock_zh_a_spot() 的上游响应本来包含下面这些字段，但 AkShare 1.18.64
# 在最终选列时丢弃了 per/pb/mktcap/nmc/turnoverratio。这里直接解析同一新浪
# JSON，避免“数据源可用、适配层却主动丢字段”的伪降级。
_SINA_RAW_RENAME = {
    "symbol": "symbol",
    "name": "name",
    "trade": "close",
    "changepercent": "pct_change",
    "volume": "volume",
    "amount": "amount",
    "turnoverratio": "turnover",
    "per": "pe_ttm",
    "pb": "pb",
    "mktcap": "market_cap",
    "nmc": "float_cap",
}


def _normalise_spot(
    raw: pd.DataFrame,
    rename: dict[str, str],
    *,
    source: str,
    quality: str,
) -> pd.DataFrame:
    """统一全市场快照 schema，并保留来源/质量标签供 PIT 审计。"""
    from quantbox.data.ashare_third_source import (
        ACCEPTED_SNAPSHOT_QUALITIES,
        KNOWN_SPOT_SOURCES,
    )

    if source not in KNOWN_SPOT_SOURCES:
        raise ValueError(f"未知全市场快照来源: {source!r}")
    if quality not in ACCEPTED_SNAPSHOT_QUALITIES:
        raise ValueError(f"不可进入 PIT 的快照质量: {quality!r}")
    df = raw.rename(columns=rename).copy()
    if "symbol" not in df.columns or "close" not in df.columns:
        raise ValueError(f"{source} 快照缺少 symbol/close")
    df["symbol"] = df["symbol"].astype(str).str.replace(r"^(sh|sz|bj)", "", regex=True)
    keep = [c for c in rename.values() if c in df.columns]
    df = df[keep]
    numeric = [c for c in keep if c not in ("symbol", "name")]
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")
    df["spot_source"] = source
    df["snapshot_quality"] = quality
    return df.dropna(subset=["close"]).reset_index(drop=True)


def _validate_spot_snapshot(df: pd.DataFrame, source: str) -> None:
    """完整快照质量守卫；失败时让降级链继续或 fail-closed。"""
    if len(df) < 3_000:
        raise ValueError(f"{source} 快照行数不足: {len(df)}")
    unique_ratio = df["symbol"].nunique() / len(df)
    if unique_ratio < 0.98:
        raise ValueError(f"{source} 快照代码重复率过高: unique={unique_ratio:.1%}")
    valid_symbol = float(df["symbol"].str.fullmatch(r"\d{6}").fillna(False).mean())
    if valid_symbol < 0.98:
        raise ValueError(f"{source} 快照六位代码比例过低: {valid_symbol:.1%}")
    valid_close = float((df["close"] > 0).mean())
    if valid_close < 0.5:
        raise ValueError(f"{source} 快照有效价格比例过低: {valid_close:.1%}")
    required = {
        "symbol", "name", "close", "pct_change", "volume", "amount", "turnover",
        "pe_ttm", "pb", "market_cap", "float_cap", "spot_source", "snapshot_quality",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{source} 快照缺少关键字段: {sorted(missing)}")
    if set(df["spot_source"].dropna().unique()) != {source}:
        raise ValueError(f"{source} 快照来源标记不一致")
    from quantbox.data.ashare_third_source import ACCEPTED_SNAPSHOT_QUALITIES

    qualities = set(df["snapshot_quality"].dropna().unique())
    if not qualities or not qualities.issubset(ACCEPTED_SNAPSHOT_QUALITIES):
        raise ValueError(f"{source} 快照质量标记不可进入 PIT: {sorted(qualities)}")
    for col in ("amount", "turnover", "pe_ttm", "pb", "market_cap", "float_cap"):
        coverage = float(df[col].notna().mean())
        if coverage < 0.8:
            raise ValueError(f"{source} 快照 {col} 覆盖率过低: {coverage:.1%}")
    positive_cap = float((df["float_cap"] > 0).mean())
    if positive_cap < 0.8:
        raise ValueError(f"{source} 快照有效流通市值比例过低: {positive_cap:.1%}")
    median_cap = float(df.loc[df["float_cap"] > 0, "float_cap"].median())
    if not 1e8 <= median_cap <= 1e13:
        raise ValueError(f"{source} 快照流通市值单位异常: median={median_cap:g}")


def _normalise_sina_spot(raw: pd.DataFrame) -> pd.DataFrame:
    """解析新浪原始 schema，并转换为 QuantBox 统一单位。"""
    missing = set(_SINA_RAW_RENAME) - set(raw.columns)
    if missing:
        raise ValueError(f"新浪原始快照缺少字段: {sorted(missing)}")
    df = _normalise_spot(
        raw,
        _SINA_RAW_RENAME,
        source="sina",
        quality="rich_without_pct_60d",
    )
    df["volume"] = df["volume"] / 100.0  # 股 -> 手
    df["market_cap"] = df["market_cap"] * 10_000.0  # 万元 -> 元
    df["float_cap"] = df["float_cap"] * 10_000.0  # 万元 -> 元
    return df


def _fetch_spot_sina_full() -> pd.DataFrame:
    """新浪全市场快照，保留 AkShare 公共函数丢弃的估值/市值/换手字段。

    新浪原始口径：volume=股，mktcap/nmc=万元；QuantBox 统一成
    volume=手、market_cap/float_cap=元。新浪不提供东财的 pct_60d/pct_ytd，
    因此质量标签明确写 rich_without_pct_60d，不能冒充与东财完全等价。
    """
    session = requests.Session()
    session.trust_env = False  # A股国内源直连，不继承 crypto/系统代理
    count_res = session.get(
        _SINA_SPOT_COUNT_URL,
        params={"node": "hs_a"},
        timeout=_SINA_SPOT_REQUEST_TIMEOUT_S,
    )
    count_res.raise_for_status()
    try:
        total = int(count_res.json())
    except (TypeError, ValueError, requests.JSONDecodeError) as exc:
        raise ValueError(f"新浪快照总数不可解析: {count_res.text[:80]!r}") from exc
    if not 3_000 <= total <= 10_000:
        raise ValueError(f"新浪快照总数异常: {total}")

    rows: list[dict] = []
    base_params = {
        "num": str(_SINA_SPOT_PAGE_SIZE),
        "sort": "symbol",
        "asc": "1",
        "node": "hs_a",
        "symbol": "",
        "_s_r_a": "page",
    }
    for page in range(1, ceil(total / _SINA_SPOT_PAGE_SIZE) + 1):
        res = session.get(
            _SINA_SPOT_URL,
            params={**base_params, "page": str(page)},
            timeout=_SINA_SPOT_REQUEST_TIMEOUT_S,
        )
        res.raise_for_status()
        payload = res.json()
        if not isinstance(payload, list) or not payload:
            raise ValueError(f"新浪快照第 {page} 页为空或格式异常")
        rows.extend(payload)

    raw = pd.DataFrame(rows)
    # 翻页期间上市数量可能轻微变化；大幅缺行则失败关闭，避免保存残页快照。
    if len(raw) < total * 0.98:
        raise ValueError(f"新浪快照分页不完整: {len(raw)}/{total}")
    df = _normalise_sina_spot(raw)
    _validate_spot_snapshot(df, "sina")
    return df


def fetch_spot() -> pd.DataFrame:
    """全市场A股实时快照(约5000+只), 用于选股。

    优先东财(含 pct_60d/pct_ytd); 部分网络下东财被墙则自动降级到新浪
    完整适配器(保留市值/换手/PE/PB，但没有 pct_60d/pct_ytd)。
    东财15s硬超时快速失败; 新浪分页较慢, 给90s总超时且单页10s超时。
    两源全挂时返回空表(带warning), 不抛异常--让 screen 能继续(无候选但不崩)。
    """
    from quantbox.data.health import record as _health
    _old = _no_proxy_env()
    try:
        try:
            raw = call_with_timeout(ak.stock_zh_a_spot_em, timeout=get_config().data_source.spot_em_timeout_s)
            df = _normalise_spot(
                raw,
                _SPOT_RENAME,
                source="eastmoney",
                quality="full",
            )
            _validate_spot_snapshot(df, "eastmoney")
            _health("spot_em", True)
        except Exception as exc:
            _health("spot_em", False, f"{type(exc).__name__}: {exc}")
            print("东财快照不可用, 降级到新浪完整适配器(保留市值/换手/PE/PB, 缺60日涨幅)...")
            try:
                df = call_with_timeout(
                    _fetch_spot_sina_full,
                    timeout=get_config().data_source.spot_sina_timeout_s,
                )
                _health("spot_sina", True)
            except Exception as exc2:
                _health("spot_sina", False, f"{type(exc2).__name__}: {exc2}")
                print(f"⚠ 东财+新浪快照均不可用(代理拦截?), 返回空表。screen 将无候选股, 请检查网络/代理后重试。")
                return pd.DataFrame(columns=["symbol", "name", "close"])
    finally:
        _restore_proxy_env(_old)
    return df


def fetch_delisted() -> pd.DataFrame:
    """A股已退市/终止上市股票列表(上交所 + 深交所)。

    用于回填回测池的历史退市股, 消除幸存者偏差(回测池默认只含"今天还活着"的股)。
    返回 columns=[symbol(6位), name, delist_date]; 合并 SH(暂停上市日期)+SZ(终止上市日期)。
    数据源不可用时返回空表(不抛异常)。
    """
    from quantbox.data.health import record as _health

    frames = []
    _old = _no_proxy_env()
    try:
        try:
            sh = ak.stock_info_sh_delist()
            sh = sh.rename(columns={"公司代码": "symbol", "公司简称": "name", "暂停上市日期": "delist_date"})
            frames.append(sh[["symbol", "name", "delist_date"]])
            _health("delist_sh", True)
        except Exception as exc:  # noqa: BLE001
            _health("delist_sh", False, f"{type(exc).__name__}: {exc}")
        try:
            sz = ak.stock_info_sz_delist(symbol="终止上市公司")
            sz = sz.rename(columns={"证券代码": "symbol", "证券简称": "name", "终止上市日期": "delist_date"})
            frames.append(sz[["symbol", "name", "delist_date"]])
            _health("delist_sz", True)
        except Exception as exc:  # noqa: BLE001
            _health("delist_sz", False, f"{type(exc).__name__}: {exc}")
    finally:
        _restore_proxy_env(_old)

    if not frames:
        return pd.DataFrame(columns=["symbol", "name", "delist_date"])
    df = pd.concat(frames, ignore_index=True)
    df["symbol"] = df["symbol"].astype(str).str.zfill(6)
    df["delist_date"] = pd.to_datetime(df["delist_date"], errors="coerce")
    return df.dropna(subset=["delist_date"]).reset_index(drop=True)


def _normalise_index_daily(raw: pd.DataFrame | None, bars: int) -> pd.DataFrame:
    """Normalize Sina/Eastmoney index daily schemas and reject malformed rows."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = raw.rename(columns={
        "date": "dt", "日期": "dt", "开盘": "open", "最高": "high",
        "最低": "low", "收盘": "close", "成交量": "volume",
    }).copy()
    if "dt" not in df.columns:
        return pd.DataFrame(columns=COLUMNS)
    df["dt"] = pd.to_datetime(df["dt"], errors="coerce")
    df = df.dropna(subset=["dt"]).set_index("dt").sort_index()
    if df.index.has_duplicates:
        return pd.DataFrame(columns=COLUMNS)
    keep = [c for c in COLUMNS if c in df.columns]
    if not {"open", "high", "low", "close"}.issubset(keep):
        return pd.DataFrame(columns=COLUMNS)
    df[keep] = df[keep].apply(pd.to_numeric, errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    positive = (df[["open", "high", "low", "close"]] > 0).all(axis=1)
    return df.loc[positive, keep].astype(float).tail(bars)


def fetch_index_daily(symbol: str = "sh000300", bars: int = 300) -> pd.DataFrame:
    """指数日线(新浪)。默认沪深300, 选股器算相对强度用。

    生产交易日闸门不得直接用本函数判断休市；请用
    :func:`ashare_market_readiness`，它会先查交易日历并在新浪陈旧时回退东财。
    """
    from quantbox.data.health import record as _health
    _old = _no_proxy_env()
    try:
        raw = call_with_timeout(
            ak.stock_zh_index_daily,
            symbol=symbol,
            timeout=get_config().data_source.index_daily_timeout_s,
        )
        df = _normalise_index_daily(raw, bars)
        if df.empty:
            _health("index_sina", False, "返回空或结构无效")
            return df
        _health("index_sina", True)
        return df
    except Exception as exc:
        _health("index_sina", False, f"{type(exc).__name__}: {exc}")
        return pd.DataFrame(columns=COLUMNS)
    finally:
        _restore_proxy_env(_old)


def _fetch_index_daily_em(
    symbol: str, *, start_date: str, end_date: str, bars: int = 30,
) -> pd.DataFrame:
    """Independent Eastmoney index source used only to confirm close readiness."""
    raw = ak.stock_zh_index_daily_em(
        symbol=symbol, start_date=start_date, end_date=end_date,
    )
    return _normalise_index_daily(raw, bars)


def fetch_ashare_trade_dates() -> pd.DatetimeIndex:
    """Fetch the published A-share trading calendar (includes future sessions)."""
    from quantbox.data.health import record as _health

    old = _no_proxy_env()
    try:
        raw = call_with_timeout(
            ak.tool_trade_date_hist_sina,
            timeout=get_config().data_source.index_daily_timeout_s,
        )
        if raw is None or raw.empty or "trade_date" not in raw.columns:
            raise ValueError("交易日历返回空或缺 trade_date")
        values = pd.to_datetime(raw["trade_date"], errors="coerce").dropna()
        idx = pd.DatetimeIndex(values).normalize().sort_values().unique()
        if len(idx) == 0 or idx.has_duplicates:
            raise ValueError("交易日历无有效日期")
        _health("trade_calendar_sina", True)
        return idx
    except Exception as exc:
        _health("trade_calendar_sina", False, f"{type(exc).__name__}: {exc}")
        return pd.DatetimeIndex([])
    finally:
        _restore_proxy_env(old)


def ashare_market_readiness(
    target_date: str | pd.Timestamp,
    *,
    symbol: str = "sh000300",
) -> dict:
    """Resolve trading-day identity separately from close-data readiness.

    The published calendar is authoritative for ``trading_day`` vs
    ``non_trading_day``.  On a trading day, at least one independent index source
    must contain a valid bar dated exactly ``target_date``.  Non-empty but stale
    data is a failure (``market_data_stale``), never a successful holiday skip.
    """
    from quantbox.data.health import record as _health

    target = pd.Timestamp(target_date).normalize()
    calendar = fetch_ashare_trade_dates()
    if len(calendar) == 0 or target > calendar.max():
        return {
            "status": "calendar_unavailable",
            "target_date": target.date().isoformat(),
            "is_trading_day": None,
            "market_date": None,
            "reason": "market_calendar_unavailable_or_stale",
            "providers": [],
        }
    if target not in calendar:
        return {
            "status": "non_trading_day",
            "target_date": target.date().isoformat(),
            "is_trading_day": False,
            "market_date": None,
            "reason": "calendar_confirmed_non_trading_day",
            "providers": [],
        }

    start = (target - pd.Timedelta(days=14)).strftime("%Y%m%d")
    end = target.strftime("%Y%m%d")
    providers: list[dict] = []
    frames: list[tuple[str, pd.DataFrame]] = []

    sina = fetch_index_daily(symbol, bars=30)
    frames.append(("sina", sina))
    old = _no_proxy_env()
    try:
        try:
            em = call_with_timeout(
                _fetch_index_daily_em,
                symbol,
                start_date=start,
                end_date=end,
                bars=30,
                timeout=get_config().data_source.index_daily_timeout_s,
            )
            _health("index_eastmoney", not em.empty,
                    "" if not em.empty else "返回空或结构无效")
        except Exception as exc:
            em = pd.DataFrame(columns=COLUMNS)
            _health("index_eastmoney", False, f"{type(exc).__name__}: {exc}")
    finally:
        _restore_proxy_env(old)
    frames.append(("eastmoney", em))

    ready_source: str | None = None
    latest_dates: list[pd.Timestamp] = []
    for source, frame in frames:
        latest = None if frame is None or frame.empty else pd.Timestamp(frame.index[-1]).normalize()
        if latest is not None:
            latest_dates.append(latest)
        future = latest is not None and latest > target
        ready = latest == target and not future
        providers.append({
            "source": source,
            "latest_date": latest.date().isoformat() if latest is not None else None,
            "ready": ready,
            "error": "future_bar" if future else ("empty" if latest is None else None),
        })
        if ready and ready_source is None:
            ready_source = source

    latest = max(latest_dates) if latest_dates else None
    if ready_source is not None:
        return {
            "status": "ready",
            "target_date": target.date().isoformat(),
            "is_trading_day": True,
            "market_date": target.date().isoformat(),
            "source": ready_source,
            "reason": None,
            "providers": providers,
        }
    return {
        "status": "market_data_stale",
        "target_date": target.date().isoformat(),
        "is_trading_day": True,
        "market_date": latest.date().isoformat() if latest is not None else None,
        "source": None,
        "reason": (
            f"trading_day_close_not_ready: latest_market_date="
            f"{latest.date().isoformat() if latest is not None else 'none'}"
        ),
        "providers": providers,
    }


def is_st(name: str) -> bool:
    return "ST" in name.upper() or "退" in name


def board_of(symbol: str) -> str:
    """主板/创业板/科创板/北交所"""
    if symbol.startswith(("688", "689")):
        return "科创板"
    if symbol.startswith("30"):
        return "创业板"
    if symbol.startswith(("8", "4", "9")):
        return "北交所"
    return "主板"
