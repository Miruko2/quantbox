"""永续合约研究数据地基：可续传、可审计、可指纹化。

这里只访问交易所公共市场数据，不读取账户、不下单。REST 数据按统一 naive-UTC
索引保存；manifest/quality 是运行报告，真正用于 qeval 指纹的是 parquet、规格历史
和稳定成本快照，避免刷新时间本身导致指纹漂移。
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

import pandas as pd

from quantbox.data.crypto import make_exchange
from quantbox.paths import DATA_DIR

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    sha256_file as _sha256_file,
    sha256_payload,
)

SCHEMA_VERSION = 1
CANDLE_COLUMNS = ["open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]
OKX_CDN_SWAPRATE_PREFIXES = (
    "https://www.okx.com/cdn/okex/traderecords/swaprate/daily/",
    "https://static.okx.com/cdn/okex/traderecords/swaprate/daily/",
)
OKX_CDN_USER_AGENT = "Mozilla/5.0 (compatible; quantbox-perp-data/1.0)"
OKX_CDN_SOURCE_NAME = "okx_official_cdn_swaprate"
FUNDING_REGIME_SCHEMA_VERSION = 1
FUNDING_REGIME_KIND = "okx_funding_regime_v1"
FUNDING_REGIME_SOURCE = "okx_public_funding_rate"
FUNDING_REGIME_SOURCE_URL = "https://www.okx.com/api/v5/public/funding-rate"

# 上市前首根 K 线探测参数：当 since 早于标的首根可用 K 线时，OKX 首页返回空。
# 用指数步进向前找首根 K 线，避免把"上市前无数据"误判成"整个标的无数据"。
_PRELISTING_PROBE_MAX = 12  # 最多步进次数（指数翻倍，约覆盖数月到数年）
_PRELISTING_PROBE_MIN_GAP_MS = 7 * 24 * 3600 * 1000  # 7天：cursor 距 now 不足7天不探测


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def _utc_iso(now_ms: int | None = None) -> str:
    dt = datetime.fromtimestamp(now_ms / 1000, timezone.utc) if now_ms is not None else datetime.now(timezone.utc)
    return dt.isoformat()


def _to_utc_ms(value: datetime | pd.Timestamp | str | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    ts = pd.Timestamp(value)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return int(ts.timestamp() * 1000)


def timeframe_ms(timeframe: str) -> int:
    try:
        delta = pd.Timedelta(timeframe.replace("d", "D"))
    except ValueError as exc:
        raise ValueError(f"不支持的周期: {timeframe}") from exc
    ms = int(delta.total_seconds() * 1000)
    if ms <= 0:
        raise ValueError(f"周期必须为正数: {timeframe}")
    return ms


def dataset_dir(root: str | Path, exchange_id: str, inst_id: str) -> Path:
    return Path(root) / "crypto_perp" / _safe_name(exchange_id.lower()) / _safe_name(inst_id)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _staging_path(path)
    try:
        tmp.write_bytes(data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)  # replace 成功后已不存在；失败则不留垃圾


def _staging_path(path: Path) -> Path:
    """原子写的临时文件**放在目标目录里**，不放共享的 data/_tmp。

    2026-08-20 生产事故的根因：原实现把临时文件钉在 `DATA_DIR/_tmp/perpetual/`，
    于是写 `reports/` 下的制品也要求 `data/` 可写。`quantbox-market-brief.service`
    刻意只给 `ReadWritePaths=/opt/quantbox/reports`（只读诊断不得改语料），所以
    简报每天以 `OSError: [Errno 30] Read-only file system` 退出 1，**自 2026-08-19
    上线起一份制品都没产出**，而 timer 显示 enabled+active。

    同目录暂存还顺带修掉两件事：① 跨盘/跨文件系统 rename 失败（本机实测
    `WinError 17`）；② 目标目录不可写时，报错指向真正的目标而不是共享临时目录。
    带 pid 是因为简报与续采可能同时跑，同名临时文件会互相踩。前导点让它落在
    `brief_*.json` / `*.parquet` 这类 glob 之外。
    """
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def _atomic_write_json(path: Path, data: dict) -> None:
    _atomic_write_bytes(
        path,
        (json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8"),
    )


def _atomic_write_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _staging_path(path)  # 同目录暂存，理由见 `_staging_path`
    try:
        frame.to_parquet(tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _load_frame(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{path} 索引不是 DatetimeIndex")
    if frame.index.tz is not None:
        frame.index = frame.index.tz_convert("UTC").tz_localize(None)
    return frame.sort_index()


def _merge_frames(existing: pd.DataFrame, fresh: pd.DataFrame) -> pd.DataFrame:
    if existing.empty:
        merged = fresh.copy()
    elif fresh.empty:
        merged = existing.copy()
    else:
        merged = pd.concat([existing, fresh])
    if merged.empty:
        return merged
    return merged[~merged.index.duplicated(keep="last")].sort_index()


def _candle_resume_cursor(existing: pd.DataFrame, start_ms: int, tf_ms: int) -> int:
    """先补历史首端/最早内部缺口，全部连续后才刷新尾端。

    **`start_ms` 必须是"有效起点" `max(requested_since, listTime)`**，不能是裸的
    请求起点——这是 2026-08-20 查出的生产停滞根因：unit 传 `--since 2021-01-01`，
    而 16 个 2021 年之后才上市的币（ARB 2023-03-23、HYPE 2025-02-21 …）语料起点
    必然晚于它，于是每晚都判定"首端有缺口"、把游标退回 2021-01-01。从 2021 取回
    `n=0` -> 探针找回真实上市点 -> 剩下 19 页全在啃已经存在的历史，**尾端永远轮
    不到刷新**。实测形态：19 个语料起点恰为 2021-01-01 的币全部 ready，16 个晚于
    它的币全部 not ready，相关性 100%、零例外。
    `_apply_coverage` 当时已经在用 `max(start, listTime)`（所以 `start_ok=True`），
    只有这里用裸值——同一仓库两处口径不一致才是真正的缺陷。
    """
    if existing.empty:
        return start_ms
    first_ms = _to_utc_ms(existing.index[0])
    if first_ms > start_ms:
        return start_ms
    diffs = existing.index.to_series().diff()
    gaps = existing.index[diffs != pd.Timedelta(milliseconds=tf_ms)]
    gaps = gaps[1:] if len(gaps) and gaps[0] == existing.index[0] else gaps
    if len(gaps):
        gap_at = gaps[0]
        previous = existing.index[existing.index < gap_at][-1]
        return _to_utc_ms(previous) + tf_ms
    return max(start_ms, _to_utc_ms(existing.index[-1]) - 2 * tf_ms)


def _funding_resume_cursor(existing: pd.DataFrame, start_ms: int) -> int:
    if existing.empty:
        return start_ms
    if _to_utc_ms(existing.index[0]) > start_ms:
        return start_ms
    diffs = existing.index.to_series().diff()
    gaps = existing.index[diffs > pd.Timedelta(hours=24)]
    if len(gaps):
        previous = existing.index[existing.index < gaps[0]][-1]
        return _to_utc_ms(previous) + 1
    return max(start_ms, _to_utc_ms(existing.index[-1]) + 1)


def resolve_swap_market(exchange, symbol: str) -> dict:
    """把 BTC/USDT 或统一swap symbol解析成唯一USDT线性永续。"""
    markets = exchange.load_markets()
    if symbol in markets:
        market = markets[symbol]
        if market.get("swap") and market.get("linear") and market.get("settle") == "USDT":
            return market
    base_symbol = symbol.split(":", 1)[0]
    candidates = [
        market for market in markets.values()
        if market.get("swap")
        and market.get("linear")
        and market.get("settle") == "USDT"
        and f"{market.get('base')}/{market.get('quote')}" == base_symbol
    ]
    if len(candidates) != 1:
        ids = [str(m.get("id")) for m in candidates]
        raise ValueError(f"{symbol} 无法唯一映射到USDT线性永续: {ids}")
    return candidates[0]


def _rows_to_candles(rows: list[list], *, include_volume: bool, now_ms: int, tf_ms: int) -> pd.DataFrame:
    parsed = []
    for row in rows:
        if len(row) < 5:
            continue
        ts = int(row[0])
        if ts + tf_ms > now_ms:  # 当前未收盘bar绝不进入研究数据
            continue
        values = [float(row[i]) for i in range(1, 5)]
        volume = float(row[5]) if include_volume and len(row) > 5 and row[5] is not None else math.nan
        parsed.append([ts, *values, volume])
    if not parsed:
        return pd.DataFrame(columns=CANDLE_COLUMNS if include_volume else PRICE_COLUMNS)
    frame = pd.DataFrame(parsed, columns=["ts", *CANDLE_COLUMNS])
    frame["dt"] = pd.to_datetime(frame.pop("ts"), unit="ms", utc=True).dt.tz_localize(None)
    frame = frame.set_index("dt")
    cols = CANDLE_COLUMNS if include_volume else PRICE_COLUMNS
    return frame[cols].astype(float).sort_index()


def _fetch_candle_pages(
    method: Callable,
    symbol: str,
    timeframe: str,
    since_ms: int,
    *,
    max_pages: int,
    limit: int,
    rate_limit_ms: int,
    include_volume: bool,
    now_ms: int,
) -> pd.DataFrame:
    tf_ms = timeframe_ms(timeframe)
    cursor = since_ms
    rows_all: list[list] = []

    # 首页空且 cursor 远离 now 时，OKX 可能在该标的上市前就返回空。
    # 不能直接放弃（会漏掉上市后才有的数据），用指数步进向前推进 cursor
    # 寻找首根可用 K 线。最多步进 _PRELISTING_PROBE_MAX 次，避免无限循环。
    # 典型场景: SOL/USDT:USDT 的 OHLCV 从 2021-02-01 起，但 instrument
    # listTime 是 2021-01-22，--since 2021-01-01 首页返回空。
    def _probe_first_candle(start_cursor: int) -> int | None:
        """指数步进 + 二分回溯，寻找**真实**首根可用 K 线的时间戳；找不到返回 None。

        OKX ``fetch_ohlcv(since=X)`` 返回 [X, X+limit*tf] 的窗口 K 线，窗口整体早于
        上市即返回空。旧实现只做指数步进，找到首个非空探测点就直接返回其首行——但
        指数步长可能**越过**真实上市点（如 ARB 真实首根 2023-03-23，步进恰落在
        2023-06-09），导致上市后早期历史被永久截断（U3-C1 发现的 16 币截断根因）。
        本实现在找到首个非空探测点后，在 (last_empty, probe_cursor] 区间二分回溯到
        真实首根，消除截断。
        """
        if now_ms - start_cursor <= _PRELISTING_PROBE_MIN_GAP_MS:
            return None
        step = max(_PRELISTING_PROBE_MIN_GAP_MS, tf_ms)
        probe_cursor = start_cursor
        last_empty = start_cursor
        for _ in range(_PRELISTING_PROBE_MAX):
            probe_cursor = min(probe_cursor + step, now_ms)
            rows = method(symbol, timeframe=timeframe, since=probe_cursor, limit=limit)
            rows = sorted((row for row in (rows or []) if int(row[0]) >= probe_cursor), key=lambda r: int(r[0]))
            if rows:
                first_ts = int(rows[0][0])
                # 二分回溯 (last_empty 空, probe_cursor 非空) 之间的真实上市点。
                lo, hi = last_empty, probe_cursor
                while hi - lo > tf_ms:
                    mid = (lo + hi) // 2
                    mrows = method(symbol, timeframe=timeframe, since=mid, limit=limit)
                    mrows = sorted((row for row in (mrows or []) if int(row[0]) >= mid), key=lambda r: int(r[0]))
                    if mrows:
                        hi = mid
                        first_ts = min(first_ts, int(mrows[0][0]))
                    else:
                        lo = mid
                return first_ts
            if probe_cursor >= now_ms:
                return None
            last_empty = probe_cursor
            step *= 2
        return None

    probed = False
    for _ in range(max_pages):
        rows = method(symbol, timeframe=timeframe, since=cursor, limit=limit)
        rows = sorted((row for row in (rows or []) if int(row[0]) >= cursor), key=lambda row: int(row[0]))
        if not rows:
            # 首页空：若还没积累任何数据且没探过，向前找首根 K 线
            if not rows_all and not probed:
                probed = True
                first_ts = _probe_first_candle(cursor)
                if first_ts is not None:
                    cursor = first_ts
                    continue
            break
        rows_all.extend(rows)
        next_cursor = int(rows[-1][0]) + tf_ms
        if next_cursor <= cursor:
            raise RuntimeError("K线分页时间戳未推进，已停止以防死循环")
        cursor = next_cursor
        if len(rows) < limit or cursor + tf_ms > now_ms:
            break
        if rate_limit_ms > 0:
            time.sleep(rate_limit_ms / 1000)
    return _rows_to_candles(rows_all, include_volume=include_volume, now_ms=now_ms, tf_ms=tf_ms)


def _fetch_funding_pages(
    exchange,
    symbol: str,
    since_ms: int,
    *,
    max_pages: int,
    now_ms: int,
) -> pd.DataFrame:
    cursor = since_ms
    records: list[dict] = []
    for _ in range(max_pages):
        rows = exchange.fetch_funding_rate_history(symbol, since=cursor, limit=100) or []
        rows = sorted(
            (row for row in rows if row.get("timestamp") is not None and int(row["timestamp"]) >= cursor),
            key=lambda row: int(row["timestamp"]),
        )
        if not rows:
            break
        for row in rows:
            ts = int(row["timestamp"])
            if ts <= now_ms:
                records.append({
                    "dt": pd.Timestamp(ts, unit="ms"),
                    "rate": float(row["fundingRate"]),
                    "source": "okx_realized",
                })
        next_cursor = int(rows[-1]["timestamp"]) + 1
        if next_cursor <= cursor:
            raise RuntimeError("资金费分页时间戳未推进，已停止以防死循环")
        cursor = next_cursor
        if len(rows) < 100 or cursor > now_ms:
            break
        if getattr(exchange, "rateLimit", 0) > 0:
            time.sleep(exchange.rateLimit / 1000)
    if not records:
        return pd.DataFrame(columns=["rate", "source"])
    return pd.DataFrame(records).set_index("dt").sort_index()


class FundingRegimeError(RuntimeError):
    """The public funding regime cannot be represented without guessing."""


def _required_epoch_ms(row: dict, field: str) -> int:
    value = row.get(field)
    if value is None or isinstance(value, bool) or not str(value).strip().isdigit():
        raise FundingRegimeError(f"OKX funding regime missing integer {field}")
    return int(str(value).strip())


def _optional_finite_float(row: dict, field: str) -> float | None:
    value = row.get(field)
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise FundingRegimeError(f"OKX funding regime invalid {field}: {value!r}") from exc
    if not math.isfinite(parsed):
        raise FundingRegimeError(f"OKX funding regime non-finite {field}: {value!r}")
    return parsed


def _epoch_ms_iso(value: int | None) -> str | None:
    return _utc_iso(value) if value is not None else None


def fetch_okx_funding_regime(
    inst_id: str,
    *,
    exchange,
    captured_at: str | None = None,
) -> dict:
    """Capture the current public funding schedule/caps without account access."""
    method = getattr(exchange, "publicGetPublicFundingRate", None)
    if not callable(method):
        raise FundingRegimeError("exchange lacks OKX public funding-rate endpoint")
    try:
        response = method({"instId": inst_id})
    except Exception as exc:
        raise FundingRegimeError(
            f"OKX public funding-rate request failed: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(response, dict) or str(response.get("code")) != "0":
        code = response.get("code") if isinstance(response, dict) else type(response).__name__
        raise FundingRegimeError(f"OKX public funding-rate returned error: {code}")
    rows = response.get("data")
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise FundingRegimeError("OKX public funding-rate must return exactly one row")
    raw = rows[0]
    if raw.get("instId") != inst_id or raw.get("instType") not in (None, "", "SWAP"):
        raise FundingRegimeError(
            f"OKX funding regime instrument mismatch: expected {inst_id}, got {raw.get('instId')}"
        )

    funding_time_ms = _required_epoch_ms(raw, "fundingTime")
    next_funding_time_ms = _required_epoch_ms(raw, "nextFundingTime")
    if next_funding_time_ms <= funding_time_ms:
        raise FundingRegimeError("OKX nextFundingTime must be later than fundingTime")
    interval_hours = (next_funding_time_ms - funding_time_ms) / 3_600_000.0
    if not math.isfinite(interval_hours) or not 0 < interval_hours <= 24:
        raise FundingRegimeError(
            f"OKX funding interval outside (0, 24] hours: {interval_hours}"
        )
    min_rate = _optional_finite_float(raw, "minFundingRate")
    max_rate = _optional_finite_float(raw, "maxFundingRate")
    if min_rate is None or max_rate is None or min_rate > max_rate:
        raise FundingRegimeError(
            f"OKX funding caps invalid: min={min_rate}, max={max_rate}"
        )
    source_ts_ms = _required_epoch_ms(raw, "ts")
    prev_raw = raw.get("prevFundingTime")
    prev_funding_time_ms = (
        _required_epoch_ms(raw, "prevFundingTime") if prev_raw not in (None, "") else None
    )

    semantics = {
        "schema_version": FUNDING_REGIME_SCHEMA_VERSION,
        "kind": FUNDING_REGIME_KIND,
        "source": FUNDING_REGIME_SOURCE,
        "inst_id": inst_id,
        "settlement_interval_hours": interval_hours,
        "min_funding_rate": min_rate,
        "max_funding_rate": max_rate,
        "formula_type": str(raw.get("formulaType") or "") or None,
        "method": str(raw.get("method") or "") or None,
    }
    snapshot = {
        **semantics,
        "source_url": FUNDING_REGIME_SOURCE_URL,
        "captured_at": captured_at or _utc_iso(),
        "regime_sha256": sha256_payload(semantics),
        "timing_evidence": {
            "prev_funding_time": _epoch_ms_iso(prev_funding_time_ms),
            "funding_time": _epoch_ms_iso(funding_time_ms),
            "next_funding_time": _epoch_ms_iso(next_funding_time_ms),
            "source_ts": _epoch_ms_iso(source_ts_ms),
            "settlement_state": str(raw.get("settState") or "") or None,
        },
        "rate_observation": {
            "funding_rate": _optional_finite_float(raw, "fundingRate"),
            "next_funding_rate": _optional_finite_float(raw, "nextFundingRate"),
            "settled_funding_rate": _optional_finite_float(raw, "settFundingRate"),
        },
    }
    snapshot["snapshot_sha256"] = sha256_payload(snapshot)
    return snapshot


def _validate_funding_regime_snapshot(snapshot: dict) -> None:
    if snapshot.get("schema_version") != FUNDING_REGIME_SCHEMA_VERSION:
        raise FundingRegimeError("unexpected funding regime schema_version")
    if snapshot.get("kind") != FUNDING_REGIME_KIND:
        raise FundingRegimeError("unexpected funding regime kind")
    expected = dict(snapshot)
    observed_hash = expected.pop("snapshot_sha256", None)
    if observed_hash != sha256_payload(expected):
        raise FundingRegimeError("funding regime snapshot hash mismatch")
    semantics = {
        key: snapshot.get(key)
        for key in (
            "schema_version", "kind", "source", "inst_id",
            "settlement_interval_hours", "min_funding_rate", "max_funding_rate",
            "formula_type", "method",
        )
    }
    if snapshot.get("regime_sha256") != sha256_payload(semantics):
        raise FundingRegimeError("funding regime semantic hash mismatch")


def persist_funding_regime(folder: Path | str, snapshot: dict) -> int:
    """Write current state; append history only when funding semantics change."""
    _validate_funding_regime_snapshot(snapshot)
    folder = Path(folder)
    history_path = folder / "funding_regimes.jsonl"
    rows: list[dict] = []
    if history_path.exists():
        try:
            rows = [
                json.loads(line)
                for line in history_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        except (OSError, json.JSONDecodeError) as exc:
            raise FundingRegimeError(f"invalid funding regime history: {exc}") from exc
        for row in rows:
            _validate_funding_regime_snapshot(row)
    if not rows or rows[-1].get("regime_sha256") != snapshot["regime_sha256"]:
        rows.append(snapshot)
        content = "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
            for row in rows
        )
        _atomic_write_bytes(history_path, content.encode("utf-8"))
    _atomic_write_json(folder / "funding_regime_current.json", snapshot)
    return len(rows)


def load_current_funding_regime(
    symbol: str,
    *,
    exchange_id: str = "okx",
    root: str | Path = DATA_DIR,
    now: datetime | pd.Timestamp | None = None,
    max_age: timedelta | None = None,
) -> dict:
    """Read and verify the forward-only regime; optionally reject stale data."""
    base = symbol.split(":", 1)[0]
    inst_id = base.replace("/", "-") + "-SWAP"
    path = dataset_dir(root, exchange_id, inst_id) / "funding_regime_current.json"
    if not path.exists():
        raise FileNotFoundError(f"missing funding regime snapshot: {path}")
    try:
        snapshot = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FundingRegimeError(f"invalid current funding regime: {exc}") from exc
    _validate_funding_regime_snapshot(snapshot)
    if snapshot.get("inst_id") != inst_id:
        raise FundingRegimeError(
            f"funding regime instrument mismatch: expected {inst_id}, got {snapshot.get('inst_id')}"
        )
    if max_age is not None:
        captured = pd.Timestamp(snapshot.get("captured_at"))
        captured = captured.tz_localize("UTC") if captured.tzinfo is None else captured.tz_convert("UTC")
        current = pd.Timestamp(now or datetime.now(timezone.utc))
        current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")
        if current - captured > pd.Timedelta(max_age):
            raise FundingRegimeError(
                f"funding regime snapshot stale: age={current - captured}, max_age={max_age}"
            )
    return snapshot


def _instrument_lifecycle(info: dict) -> dict:
    list_raw = info.get("listTime")
    exp_raw = info.get("expTime")
    list_time_ms = _to_utc_ms(list_raw) if str(list_raw or "").strip() else None
    exp_time_ms = _to_utc_ms(exp_raw) if str(exp_raw or "").strip() else None
    state = str(info.get("state") or "") or None
    if list_time_ms is None or state is None:
        raise ValueError("OKX instrument lifecycle requires listTime and state")
    if exp_time_ms is not None and exp_time_ms < list_time_ms:
        raise ValueError("OKX instrument expTime is earlier than listTime")
    if state == "live":
        order_entry_mode = "taker_and_limit"
    elif state == "post_only":
        order_entry_mode = "post_only_only"
    else:
        order_entry_mode = "unavailable"
    return {
        "source": "okx_public_instruments",
        "listed_at": _epoch_ms_iso(list_time_ms),
        "expires_at": _epoch_ms_iso(exp_time_ms),
        "state": state,
        "delisting_announced": exp_time_ms is not None,
        "order_entry_mode": order_entry_mode,
        "allows_taker_entry": state == "live",
    }


def _spec_payload(market: dict) -> dict:
    info = market.get("info") or {}
    fields = (
        "instType", "instId", "instFamily", "uly", "category", "baseCcy", "quoteCcy", "settleCcy",
        "ctVal", "ctMult", "ctType", "ctValCcy", "optType", "stk", "listTime", "expTime",
        "contTdSwTime", "preMktSwTime", "openType", "instCategory", "lever", "tickSz",
        "lotSz", "minSz", "maxLmtSz", "maxMktSz", "maxTwapSz", "maxIcebergSz", "maxTriggerSz",
        "maxStopSz", "state", "ruleType", "upcChg",
    )
    return {
        "unified": {
            "symbol": market.get("symbol"), "id": market.get("id"), "base": market.get("base"),
            "quote": market.get("quote"), "settle": market.get("settle"), "swap": bool(market.get("swap")),
            "linear": bool(market.get("linear")), "active": market.get("active"),
            "contractSize": market.get("contractSize"), "maker": market.get("maker"), "taker": market.get("taker"),
            "precision": market.get("precision"), "limits": market.get("limits"),
        },
        "okx": {key: info.get(key) for key in fields},
        "lifecycle": _instrument_lifecycle(info),
    }


def _instrument_spec_hash(payload: dict) -> str:
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _append_spec_if_changed(path: Path, market: dict, captured_at: str) -> int:
    payload = _spec_payload(market)
    spec_hash = _instrument_spec_hash(payload)
    rows: list[dict] = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    if not rows or rows[-1].get("spec_hash") != spec_hash:
        rows.append({"captured_at": captured_at, "spec_hash": spec_hash, **payload})
        content = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) + "\n" for row in rows)
        _atomic_write_bytes(path, content.encode("utf-8"))
    return len(rows)


def load_current_instrument_spec(
    symbol: str,
    *,
    exchange_id: str = "okx",
    root: str | Path = DATA_DIR,
    now: datetime | pd.Timestamp | None = None,
    max_age: timedelta | None = None,
) -> dict:
    """Load and verify the newest append-only public instrument specification."""
    base = symbol.split(":", 1)[0]
    inst_id = base.replace("/", "-") + "-SWAP"
    path = dataset_dir(root, exchange_id, inst_id) / "specs.jsonl"
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"missing instrument specs: {path}")
    try:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid instrument specs: {path}") from exc
    if not rows:
        raise ValueError(f"instrument specs are empty: {path}")
    current = rows[-1]
    payload = {
        key: current[key]
        for key in ("unified", "okx", "lifecycle")
        if key in current
    }
    if current.get("spec_hash") != _instrument_spec_hash(payload):
        raise ValueError(f"instrument spec hash mismatch: {path}")
    if (current.get("unified") or {}).get("id") != inst_id:
        raise ValueError(
            f"instrument spec id mismatch: expected {inst_id}, "
            f"got {(current.get('unified') or {}).get('id')}"
        )
    if max_age is not None:
        captured = pd.Timestamp(current.get("captured_at"))
        captured = (
            captured.tz_localize("UTC") if captured.tzinfo is None
            else captured.tz_convert("UTC")
        )
        observed = pd.Timestamp(now or datetime.now(timezone.utc))
        observed = (
            observed.tz_localize("UTC") if observed.tzinfo is None
            else observed.tz_convert("UTC")
        )
        age = observed - captured
        if age < pd.Timedelta(0) or age > pd.Timedelta(max_age):
            raise ValueError(f"instrument spec stale or future-dated: age={age}")
    return current


def build_cost_snapshot(market: dict, slippage_bps: float = 5.0) -> dict:
    maker = float(market.get("maker") if market.get("maker") is not None else 0.0002)
    taker = float(market.get("taker") if market.get("taker") is not None else 0.0005)
    def scenario(multiplier: float) -> dict:
        return {
            "maker_fee_rate": maker * multiplier,
            "taker_fee_rate": taker * multiplier,
            "slippage_bps_per_side": slippage_bps * multiplier,
            "funding_multiplier": multiplier,
            "round_trip_taker_cost_bps_ex_funding": 2 * taker * multiplier * 10_000 + 2 * slippage_bps * multiplier,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "source": "ccxt_okx_public_market_default_not_account_fee_tier",
        "symbol": market.get("symbol"),
        "base": scenario(1.0),
        "2x": scenario(2.0),
    }


# ---------------------------------------------------------------------------
# 分层维持保证金率（OKX position-tiers），供 R2-2 真实强平模型使用
# ---------------------------------------------------------------------------

POSITION_TIERS_SOURCE = "ccxt_okx_public_position_tiers"
POSITION_TIERS_SCHEMA_VERSION = 1
_POSITION_TIERS_FIELDS = ("tier", "minSz", "maxSz", "mmr", "imr", "maxLever", "optMgnFactor", "uly", "instFamily")


def fetch_position_tiers(inst_family: str, *, td_mode: str = "isolated", exchange=None) -> list[dict]:
    """拉取 OKX 分层维持保证金率（公共接口 GET /api/v5/public/position-tiers）。

    只访问公共数据，不读账户、不下单。inst_family 如 'BTC-USDT'。
    返回原始 tier 列表（每项含 tier/minSz/maxSz/mmr/imr/maxLever 等）。fail-closed。
    """
    ex = exchange or make_exchange()
    if not hasattr(ex, "publicGetPublicPositionTiers"):
        raise RuntimeError("当前 ccxt exchange 无 publicGetPublicPositionTiers 方法")
    resp = ex.publicGetPublicPositionTiers({
        "instType": "SWAP",
        "tdMode": td_mode,
        "instFamily": inst_family,
    })
    data = (resp or {}).get("data") or []
    if not data:
        raise RuntimeError(f"position-tiers 返回空: instFamily={inst_family}, tdMode={td_mode}")
    # 只保留关心字段，去掉可能的账户/无关字段
    return [{k: row.get(k) for k in _POSITION_TIERS_FIELDS if k in row} for row in data]


def build_position_tiers_snapshot(
    inst_family: str,
    tiers_raw: list[dict],
    *,
    td_mode: str = "isolated",
    expiry_days: int = 30,
    captured_at: str | None = None,
) -> dict:
    """把分层原始数据打包成带 provenance/SHA256/过期规则的缓存快照。"""
    blob = json.dumps(tiers_raw, sort_keys=True, ensure_ascii=False)
    sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
    return {
        "schema_version": POSITION_TIERS_SCHEMA_VERSION,
        "source": POSITION_TIERS_SOURCE,
        "inst_family": inst_family,
        "td_mode": td_mode,
        "retrieved_at": captured_at or _utc_iso(),
        "expiry_days": int(expiry_days),
        "sha256": sha,
        "tiers": tiers_raw,
    }


def update_position_tiers(
    symbol: str,
    *,
    exchange=None,
    td_mode: str = "isolated",
    expiry_days: int = 30,
    root: Path | str = DATA_DIR,
    exchange_id: str = "okx",
) -> Path:
    """拉取并落盘某标的的分层 MMR 缓存（F 盘），返回缓存路径。

    落 data/crypto_perp/<exchange>/<SAFE_SYMBOL>/position_tiers.json。
    """
    ex = exchange or make_exchange(exchange_id)
    market = resolve_swap_market(ex, symbol)
    info = market.get("info") or {}
    inst_family = info.get("instFamily") or info.get("uly")
    if not inst_family:
        raise RuntimeError(f"{symbol} 无 instFamily/uly，无法取分层 MMR")
    tiers_raw = fetch_position_tiers(inst_family, td_mode=td_mode, exchange=ex)
    snapshot = build_position_tiers_snapshot(
        inst_family, tiers_raw, td_mode=td_mode, expiry_days=expiry_days
    )
    folder = Path(root) / "crypto_perp" / exchange_id / _safe_name(symbol)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "position_tiers.json"
    _atomic_write_json(out, snapshot)
    return out


def build_basis(contract: pd.DataFrame, mark: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    if contract.empty or mark.empty or index.empty:
        return pd.DataFrame(columns=["contract_close", "mark_close", "index_close", "mark_basis_bps", "contract_basis_bps"])
    joined = pd.concat(
        [contract["close"].rename("contract_close"), mark["close"].rename("mark_close"), index["close"].rename("index_close")],
        axis=1,
        join="inner",
    ).dropna()
    joined = joined[joined["index_close"] > 0]
    joined["mark_basis_bps"] = (joined["mark_close"] / joined["index_close"] - 1.0) * 10_000
    joined["contract_basis_bps"] = (joined["contract_close"] / joined["index_close"] - 1.0) * 10_000
    return joined


def _audit_candles(frame: pd.DataFrame, timeframe: str, *, require_volume: bool) -> dict:
    required = CANDLE_COLUMNS if require_volume else PRICE_COLUMNS
    missing = [column for column in required if column not in frame.columns]
    duplicate_count = int(frame.index.duplicated().sum()) if isinstance(frame.index, pd.DatetimeIndex) else len(frame)
    monotonic = isinstance(frame.index, pd.DatetimeIndex) and frame.index.is_monotonic_increasing
    timezone_ok = isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is None
    gap_count = 0
    if len(frame) > 1 and isinstance(frame.index, pd.DatetimeIndex):
        expected = pd.Timedelta(milliseconds=timeframe_ms(timeframe))
        gap_count = int((frame.index.to_series().diff().dropna() != expected).sum())
    invalid_ohlc = 0
    nonfinite = 0
    if not missing and not frame.empty:
        prices = frame[PRICE_COLUMNS]
        nonfinite = int((~prices.map(math.isfinite)).any(axis=1).sum())
        invalid_ohlc = int(((prices["high"] < prices[["open", "close", "low"]].max(axis=1)) |
                            (prices["low"] > prices[["open", "close", "high"]].min(axis=1)) |
                            (prices[PRICE_COLUMNS] <= 0).any(axis=1)).sum())
    passed = bool(len(frame) > 0 and not missing and duplicate_count == 0 and monotonic and timezone_ok
                  and gap_count == 0 and invalid_ohlc == 0 and nonfinite == 0)
    return {
        "passed": passed, "rows": int(len(frame)), "start": str(frame.index[0]) if len(frame) else None,
        "end": str(frame.index[-1]) if len(frame) else None, "missing_columns": missing,
        "duplicates": duplicate_count, "monotonic": monotonic, "timezone": "naive_utc" if timezone_ok else "invalid",
        "gaps": gap_count, "invalid_ohlc": invalid_ohlc, "nonfinite": nonfinite,
    }


def _naive_utc_ts(value: str | pd.Timestamp | datetime) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def _load_funding_known_gaps(folder: Path) -> list[dict]:
    path = Path(folder) / "funding_known_gaps.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    gaps = data.get("gaps") if isinstance(data, dict) else data
    if not isinstance(gaps, list):
        raise ValueError(f"funding_known_gaps.json 格式无效: {path}")
    return gaps


def _partition_funding_gaps(
    gap_events: list[dict],
    known_gaps: list[dict],
    *,
    tolerance: pd.Timedelta = pd.Timedelta(seconds=1),
) -> tuple[list[dict], list[dict]]:
    """把>24h缺口分成未登记(失败)与已登记(允许)。禁止静默吞掉未知空洞。"""
    remaining = list(known_gaps)
    unexpected: list[dict] = []
    allowlisted: list[dict] = []
    for event in gap_events:
        after = _naive_utc_ts(event["after"])
        before = _naive_utc_ts(event["before"])
        matched = None
        for idx, known in enumerate(remaining):
            known_after = _naive_utc_ts(known["after"])
            known_before = _naive_utc_ts(known["before"])
            if abs(after - known_after) <= tolerance and abs(before - known_before) <= tolerance:
                matched = remaining.pop(idx)
                break
        if matched is None:
            unexpected.append(event)
        else:
            allowlisted.append({**event, "reason": matched.get("reason"), "source_url": matched.get("source_url")})
    return unexpected, allowlisted


def register_funding_known_gap(
    symbol: str,
    *,
    after: str,
    before: str,
    reason: str,
    source_url: str,
    exchange_id: str = "okx",
    timeframe: str = "1h",
    root: str | Path = DATA_DIR,
) -> dict:
    """登记已审计的资金费空洞（分段连续协议）。

    仅当 funding.parquet 恰好在 after→before 存在该缺口时才写入；不会填补数据，
    也不会放宽第三方1e-12重叠闸。研究侧必须把该窗视为无结算观测，禁止插值。
    """
    if not reason.strip():
        raise ValueError("reason 必填")
    parsed = urlsplit(source_url.strip())
    if parsed.query or parsed.username or parsed.password:
        raise ValueError("source_url 不得包含查询参数或内嵌凭据")
    safe_url = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", parsed.fragment))
    after_ts = _naive_utc_ts(after)
    before_ts = _naive_utc_ts(before)
    if before_ts <= after_ts:
        raise ValueError("before 必须晚于 after")
    hours = (before_ts - after_ts).total_seconds() / 3600.0
    if hours <= 24:
        raise ValueError("已知空洞必须>24小时，否则不必登记")

    inst_id = _inst_id_from_symbol(symbol)
    folder = dataset_dir(root, exchange_id, inst_id)
    funding = _load_frame(folder / "funding.parquet")
    if funding.empty:
        raise ValueError("缺少 funding.parquet，无法核验空洞")
    if after_ts not in funding.index or before_ts not in funding.index:
        raise ValueError("after/before 必须是 funding.parquet 中已有的结算时间戳")
    # 中间不得已有观测：这才是“空洞”
    between = funding.index[(funding.index > after_ts) & (funding.index < before_ts)]
    if len(between):
        raise ValueError(f"after/before 之间仍有{len(between)}条资金费，不是空洞")

    gap = {
        "after": str(after_ts),
        "before": str(before_ts),
        "hours": hours,
        "reason": reason.strip(),
        "source_url": safe_url,
        "registered_at": _utc_iso(),
        "symbol": symbol,
        "exchange": exchange_id,
    }
    existing = _load_funding_known_gaps(folder)
    # 同边沿去重替换
    kept = [
        item for item in existing
        if not (
            abs(_naive_utc_ts(item["after"]) - after_ts) <= pd.Timedelta(seconds=1)
            and abs(_naive_utc_ts(item["before"]) - before_ts) <= pd.Timedelta(seconds=1)
        )
    ]
    kept.append(gap)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "note": "已登记空洞不插值；carry研究须分段或显式排除该窗",
        "gaps": kept,
    }
    _atomic_write_json(folder / "funding_known_gaps.json", payload)

    # 刷新质量/manifest
    frames = {name: _load_frame(folder / f"{name}_{timeframe}.parquet") for name in ("ohlcv", "mark", "index")}
    manifest_path = folder / f"manifest_{timeframe}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    start_ms = _to_utc_ms(manifest.get("requested_since")) or _to_utc_ms(funding.index[0])
    now_ms = _to_utc_ms(manifest.get("captured_at")) or int(time.time() * 1000)
    specs = []
    specs_path = folder / "specs.jsonl"
    if specs_path.exists():
        specs = [json.loads(line) for line in specs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    list_time_ms = _to_utc_ms(((specs[-1].get("okx") or {}).get("listTime"))) if specs else None
    quality = _apply_coverage(
        audit_dataset(folder, timeframe), frames, funding, start_ms=start_ms, now_ms=now_ms,
        tf_ms=timeframe_ms(timeframe), list_time_ms=list_time_ms,
    )
    _atomic_write_json(folder / f"quality_{timeframe}.json", quality)
    if manifest:
        manifest["funding_known_gaps_file"] = "funding_known_gaps.json"
        manifest["ready"] = bool(not manifest.get("errors") and quality["passed"])
        _atomic_write_json(manifest_path, manifest)
    return {
        "ready": bool(quality["passed"]),
        "gap": gap,
        "gaps_registered": len(kept),
        "quality": quality,
    }


def _find_funding_history_row(
    inst_id: str,
    *,
    new_ms: int,
    new_ts: pd.Timestamp,
    first_after_ms: int,
    fetch_json: Callable[[str, dict], dict],
    sleep_s: float = 0.2,
    max_pages: int = 20,
) -> tuple[dict | None, list[str], int | None]:
    """在 REST 回看窗里找某一根结算行。

    先问 `after=已登记右沿`（复检探针同口径）。右沿卡在滑动窗悬崖时这一页
    会空，再从最新页往回翻，直到找到、越过目标、或撞上更早的回看墙。
    """
    url = "https://www.okx.com/api/v5/public/funding-rate-history"
    seen: list[str] = []
    oldest_ms: int | None = None
    cursors: list[int | None] = [first_after_ms, None]
    used_after: set[int | None] = set()
    while cursors and len(used_after) < max_pages:
        after = cursors.pop(0)
        if after in used_after:
            continue
        used_after.add(after)
        params = {"instId": inst_id, "limit": "100"}
        if after is not None:
            params["after"] = str(after)
        payload = fetch_json(url, params)
        if payload.get("code") not in (None, "0", 0):
            raise ValueError(f"funding-rate-history 错误: {payload.get('code')} {payload.get('msg')}")
        page = payload.get("data") or []
        if not page:
            continue
        page_times: list[int] = []
        for row in page:
            try:
                ft = int(row.get("fundingTime"))
            except (TypeError, ValueError):
                continue
            page_times.append(ft)
            ts = pd.Timestamp(ft, unit="ms", tz="UTC").tz_localize(None)
            seen.append(str(ts))
            if ft == new_ms or abs(ts - new_ts) <= pd.Timedelta(seconds=1):
                return row, seen, oldest_ms
        if page_times:
            page_oldest = min(page_times)
            oldest_ms = page_oldest if oldest_ms is None else min(oldest_ms, page_oldest)
            if page_oldest > new_ms:
                cursors.append(page_oldest)
            if page_oldest <= new_ms:
                break
        if sleep_s > 0:
            time.sleep(sleep_s)
    return None, seen, oldest_ms


def salvage_gap_right_edge(
    symbol: str,
    *,
    new_before: str,
    reason: str,
    source_url: str,
    fetch_json: Callable[[str, dict], dict] | None = None,
    exchange_id: str = "okx",
    timeframe: str = "1h",
    root: str | Path = DATA_DIR,
    sleep_s: float = 0.2,
) -> dict:
    """把已登记空洞的右沿收窄到官方新露出的那根结算行，并补进 parquet。

    不插值：只写入 REST 返回的那一行。旧右沿登记被替换，不留双档。
    """
    inst_id = _inst_id_from_symbol(symbol)
    folder = dataset_dir(root, exchange_id, inst_id)
    funding = _load_frame(folder / "funding.parquet")
    if funding.empty:
        raise ValueError("缺少 funding.parquet")
    new_ts = _naive_utc_ts(new_before)
    existing = _load_funding_known_gaps(folder)
    target = None
    for gap in existing:
        after_ts = _naive_utc_ts(gap["after"])
        before_ts = _naive_utc_ts(gap["before"])
        if after_ts < new_ts < before_ts:
            target = gap
            break
    if target is None:
        raise ValueError(f"{symbol} 没有包含 {new_before} 的已登记空洞")

    fetcher = fetch_json
    if fetcher is None:
        def fetcher(url: str, params: dict) -> dict:
            req = Request(
                url + "?" + urlencode(params),
                headers={"User-Agent": OKX_CDN_USER_AGENT, "Accept": "application/json"},
            )
            with urlopen(req, timeout=30.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

    before_ms = int(pd.Timestamp(target["before"]).tz_localize("UTC").value // 1_000_000)
    new_ms = int(pd.Timestamp(new_ts).tz_localize("UTC").value // 1_000_000)
    match, seen, oldest_ms = _find_funding_history_row(
        inst_id, new_ms=new_ms, new_ts=new_ts, first_after_ms=before_ms,
        fetch_json=fetcher, sleep_s=sleep_s,
    )
    if match is None:
        preview = ", ".join(seen[:8]) if seen else "empty"
        wall = (
            f"；回看墙已到 {pd.Timestamp(oldest_ms, unit='ms', tz='UTC').tz_localize(None)}"
            if oldest_ms is not None else ""
        )
        raise ValueError(
            f"REST 未返回 {new_before} 那一行，拒绝改登记（got {len(seen)}: {preview}{wall}）"
        )
    rate = float(match["fundingRate"])
    if not math.isfinite(rate):
        raise ValueError(f"fundingRate 非有限: {match!r}")

    fresh = pd.DataFrame({"rate": [rate], "source": ["okx_rest_gap_salvage"]}, index=pd.DatetimeIndex([new_ts]))
    merged = _merge_frames(funding, fresh)
    _atomic_write_parquet(folder / "funding.parquet", merged)

    kept = [
        item for item in existing
        if not (
            abs(_naive_utc_ts(item["after"]) - _naive_utc_ts(target["after"])) <= pd.Timedelta(seconds=1)
            and abs(_naive_utc_ts(item["before"]) - _naive_utc_ts(target["before"])) <= pd.Timedelta(seconds=1)
        )
    ]
    _atomic_write_json(folder / "funding_known_gaps.json", {
        "schema_version": SCHEMA_VERSION,
        "note": "已登记空洞不插值；carry研究须分段或显式排除该窗",
        "gaps": kept,
    })
    return register_funding_known_gap(
        symbol,
        after=str(target["after"]),
        before=str(new_ts),
        reason=reason,
        source_url=source_url,
        exchange_id=exchange_id,
        timeframe=timeframe,
        root=root,
    )


def audit_dataset(folder: str | Path, timeframe: str) -> dict:
    folder = Path(folder)
    datasets = {
        "ohlcv": _load_frame(folder / f"ohlcv_{timeframe}.parquet"),
        "mark": _load_frame(folder / f"mark_{timeframe}.parquet"),
        "index": _load_frame(folder / f"index_{timeframe}.parquet"),
        "basis": _load_frame(folder / f"basis_{timeframe}.parquet"),
        "funding": _load_frame(folder / "funding.parquet"),
    }
    checks = {
        "ohlcv": _audit_candles(datasets["ohlcv"], timeframe, require_volume=True),
        "mark": _audit_candles(datasets["mark"], timeframe, require_volume=False),
        "index": _audit_candles(datasets["index"], timeframe, require_volume=False),
    }
    funding = datasets["funding"]
    gaps_hours = funding.index.to_series().diff().dropna().dt.total_seconds().div(3600) if len(funding) > 1 else pd.Series(dtype=float)
    gap_events: list[dict] = []
    if not gaps_hours.empty:
        for ts, hours in gaps_hours.items():
            if float(hours) <= 24:
                continue
            pos = funding.index.get_loc(ts)
            prev_ts = funding.index[pos - 1]
            gap_events.append({
                "after": str(prev_ts),
                "before": str(ts),
                "hours": float(hours),
            })
    known_gaps = _load_funding_known_gaps(folder)
    unexpected_gaps, allowlisted_gaps = _partition_funding_gaps(gap_events, known_gaps)
    gaps_over_24h = len(unexpected_gaps)
    funding_ok = (not funding.empty and "rate" in funding.columns and isinstance(funding.index, pd.DatetimeIndex)
                  and funding.index.tz is None and funding.index.is_monotonic_increasing
                  and not funding.index.duplicated().any() and funding["rate"].map(math.isfinite).all()
                  and gaps_over_24h == 0)
    checks["funding"] = {
        "passed": bool(funding_ok), "rows": int(len(funding)), "start": str(funding.index[0]) if len(funding) else None,
        "end": str(funding.index[-1]) if len(funding) else None,
        "duplicates": int(funding.index.duplicated().sum()) if isinstance(funding.index, pd.DatetimeIndex) else len(funding),
        "interval_hours_min": float(gaps_hours.min()) if not gaps_hours.empty else None,
        "interval_hours_median": float(gaps_hours.median()) if not gaps_hours.empty else None,
        "interval_hours_max": float(gaps_hours.max()) if not gaps_hours.empty else None,
        "gaps_over_24h": gaps_over_24h,
        "known_gaps_allowlisted": len(allowlisted_gaps),
        "known_gaps": allowlisted_gaps,
        "unexpected_gaps": unexpected_gaps,
    }
    basis = datasets["basis"]
    expected_basis_columns = {"contract_close", "mark_close", "index_close", "mark_basis_bps", "contract_basis_bps"}
    basis_ok = (not basis.empty and expected_basis_columns.issubset(basis.columns)
                and basis.index.is_monotonic_increasing and not basis.index.duplicated().any()
                and basis[list(expected_basis_columns)].map(math.isfinite).all().all())
    denominator = max(1, min(len(datasets["ohlcv"]), len(datasets["mark"]), len(datasets["index"])))
    checks["basis"] = {"passed": bool(basis_ok), "rows": int(len(basis)), "alignment_ratio": len(basis) / denominator}
    specs_ok = (folder / "specs.jsonl").exists() and (folder / "costs.json").exists()
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_iso(),
        "passed": bool(all(check["passed"] for check in checks.values()) and specs_ok),
        "checks": checks,
        "mapping_and_specs_present": specs_ok,
    }


def audit_cached_dataset(folder: str | Path, timeframe: str) -> dict:
    """重算结构质量，并继承最近manifest的请求覆盖门槛；全程不联网。"""
    folder = Path(folder)
    report = audit_dataset(folder, timeframe)
    quality_path = folder / f"quality_{timeframe}.json"
    manifest_path = folder / f"manifest_{timeframe}.json"
    saved_quality = json.loads(quality_path.read_text(encoding="utf-8")) if quality_path.exists() else {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    coverage = saved_quality.get("coverage") or {}
    coverage_passed = bool(coverage and all(item.get("passed") for item in coverage.values()))
    report["coverage"] = coverage
    report["effective_requested_start"] = saved_quality.get("effective_requested_start")
    report["manifest_errors"] = manifest.get("errors") or {}
    report["manifest_ready"] = bool(manifest.get("ready"))
    report["passed"] = bool(report["passed"] and coverage_passed and not report["manifest_errors"])
    return report


def _apply_coverage(
    quality: dict,
    frames: dict[str, pd.DataFrame],
    funding: pd.DataFrame,
    *,
    start_ms: int,
    now_ms: int,
    tf_ms: int,
    list_time_ms: int | None,
) -> dict:
    effective_start_ms = max(start_ms, list_time_ms or start_ms)
    latest_closed_ms = (now_ms // tf_ms) * tf_ms - tf_ms
    coverage: dict[str, dict] = {}
    for name in ("ohlcv", "mark", "index"):
        frame = frames[name]
        start_ok = bool(not frame.empty and _to_utc_ms(frame.index[0]) <= effective_start_ms)
        end_ok = bool(not frame.empty and _to_utc_ms(frame.index[-1]) >= latest_closed_ms - tf_ms)
        coverage[name] = {"start_ok": start_ok, "end_ok": end_ok, "passed": start_ok and end_ok}
    funding_start_ok = bool(not funding.empty and _to_utc_ms(funding.index[0]) <= effective_start_ms + 24 * 3600 * 1000)
    funding_end_ok = bool(not funding.empty and _to_utc_ms(funding.index[-1]) >= now_ms - 24 * 3600 * 1000)
    coverage["funding"] = {
        "start_ok": funding_start_ok, "end_ok": funding_end_ok,
        "passed": funding_start_ok and funding_end_ok,
    }
    quality["coverage"] = coverage
    quality["effective_requested_start"] = pd.Timestamp(effective_start_ms, unit="ms", tz="UTC").isoformat()
    quality["passed"] = bool(quality["passed"] and all(item["passed"] for item in coverage.values()))
    return quality


def update_perpetual_dataset(
    symbol: str,
    timeframe: str = "1h",
    since: datetime | pd.Timestamp | str | None = None,
    *,
    exchange=None,
    exchange_id: str = "okx",
    root: str | Path = DATA_DIR,
    max_pages: int = 200,
    now_ms: int | None = None,
    existing_only: bool = False,
) -> dict:
    """更新单个永续数据包。失败的数据集保留旧checkpoint并在manifest中显式报错。"""
    if max_pages < 1:
        raise ValueError("max_pages 必须>=1")
    ex = exchange or make_exchange(exchange_id, options={"defaultType": "swap"})
    market = resolve_swap_market(ex, symbol)
    market_symbol = str(market["symbol"])
    inst_id = str(market["id"])
    folder = dataset_dir(root, exchange_id, inst_id)
    marker = folder / f"ohlcv_{timeframe}.parquet"
    if existing_only and not marker.exists():
        raise FileNotFoundError(
            f"existing-only: refuse to create {folder.name}; "
            f"seed the corpus first (missing {marker.name})"
        )
    folder.mkdir(parents=True, exist_ok=True)
    now_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    captured_at = _utc_iso(now_ms)
    start_ms = _to_utc_ms(since) or _to_utc_ms("2021-01-01")
    # 有效起点：请求起点与上市时间取晚者。续传游标与 `_apply_coverage` 必须用同一个
    # 定义，否则"晚于 since 才上市的币"会被永久判成"首端有缺口"而放弃刷新尾端
    # （见 `_candle_resume_cursor` 的说明）。
    list_time_ms = _to_utc_ms((market.get("info") or {}).get("listTime"))
    effective_start_ms = max(start_ms, list_time_ms or start_ms)
    tf_ms = timeframe_ms(timeframe)
    errors: dict[str, str] = {}

    specs_count = _append_spec_if_changed(folder / "specs.jsonl", market, captured_at)
    costs = build_cost_snapshot(market)
    _atomic_write_json(folder / "costs.json", costs)
    metadata_errors: dict[str, str] = {}
    funding_regime: dict | None = None
    funding_regime_history_count = 0
    try:
        funding_regime = fetch_okx_funding_regime(
            inst_id, exchange=ex, captured_at=captured_at
        )
        funding_regime_history_count = persist_funding_regime(folder, funding_regime)
    except (FundingRegimeError, OSError) as exc:
        metadata_errors["funding_regime"] = f"{type(exc).__name__}: {str(exc)[:300]}"

    candle_jobs = {
        "ohlcv": (ex.fetch_ohlcv, True, 300),
        "mark": (ex.fetch_mark_ohlcv, False, 100),
        "index": (ex.fetch_index_ohlcv, False, 100),
    }
    frames: dict[str, pd.DataFrame] = {}
    for name, (method, include_volume, limit) in candle_jobs.items():
        path = folder / f"{name}_{timeframe}.parquet"
        existing = _load_frame(path)
        cursor = _candle_resume_cursor(existing, effective_start_ms, tf_ms)
        try:
            fresh = _fetch_candle_pages(
                method, market_symbol, timeframe, cursor, max_pages=max_pages, limit=limit,
                rate_limit_ms=int(getattr(ex, "rateLimit", 0) or 0), include_volume=include_volume,
                now_ms=now_ms,
            )
            merged = _merge_frames(existing, fresh)
            if not merged.empty:
                _atomic_write_parquet(path, merged)
            frames[name] = merged
        except Exception as exc:  # 公共端点单项失败仍保留其他checkpoint，但绝不标ready
            errors[name] = f"{type(exc).__name__}: {str(exc)[:300]}"
            frames[name] = existing

    funding_path = folder / "funding.parquet"
    funding_existing = _load_frame(funding_path)
    funding_cursor = _funding_resume_cursor(funding_existing, start_ms)
    try:
        funding_fresh = _fetch_funding_pages(
            ex, market_symbol, funding_cursor, max_pages=max_pages, now_ms=now_ms,
        )
        funding = _merge_frames(funding_existing, funding_fresh)
        if not funding.empty:
            _atomic_write_parquet(funding_path, funding)
    except Exception as exc:
        errors["funding"] = f"{type(exc).__name__}: {str(exc)[:300]}"
        funding = funding_existing

    basis = build_basis(frames["ohlcv"], frames["mark"], frames["index"])
    basis_path = folder / f"basis_{timeframe}.parquet"
    if not basis.empty:
        _atomic_write_parquet(basis_path, basis)

    quality = audit_dataset(folder, timeframe)
    quality = _apply_coverage(
        quality, frames, funding, start_ms=start_ms, now_ms=now_ms,
        tf_ms=tf_ms, list_time_ms=list_time_ms,
    )
    _atomic_write_json(folder / f"quality_{timeframe}.json", quality)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "captured_at": captured_at,
        "exchange": exchange_id,
        "requested_symbol": symbol,
        "market_symbol": market_symbol,
        "inst_id": inst_id,
        "inst_family": (market.get("info") or {}).get("instFamily"),
        "timeframe": timeframe,
        "timezone": "UTC_stored_as_naive_DatetimeIndex",
        "requested_since": pd.Timestamp(start_ms, unit="ms", tz="UTC").isoformat(),
        "max_pages_per_dataset": max_pages,
        "spec_history_count": specs_count,
        "funding_regime_history_count": funding_regime_history_count,
        "rows": {"ohlcv": len(frames["ohlcv"]), "mark": len(frames["mark"]), "index": len(frames["index"]),
                 "funding": len(funding), "basis": len(basis)},
        "errors": errors,
        "metadata_errors": metadata_errors,
        "ready": bool(not errors and quality["passed"]),
        "execution_metadata_ready": bool(
            not metadata_errors
            and funding_regime is not None
            and (_spec_payload(market).get("lifecycle") or {}).get("allows_taker_entry")
        ),
        "quality_file": f"quality_{timeframe}.json",
        "costs_file": "costs.json",
        "funding_regime_current_file": "funding_regime_current.json",
        "funding_regime_history_file": "funding_regimes.jsonl",
    }
    _atomic_write_json(folder / f"manifest_{timeframe}.json", manifest)
    return {
        **manifest,
        "folder": str(folder),
        "quality": quality,
        "costs": costs,
        "funding_regime": funding_regime,
    }
def import_funding_archive(
    source_path: str | Path,
    symbol: str,
    *,
    source_name: str,
    source_url: str,
    timestamp_column: str = "timestamp",
    rate_column: str = "fundingRate",
    rate_unit: str = "decimal",
    expected_sha256: str | None = None,
    min_overlap: int = 3,
    max_overlap_diff: float = 1e-12,
    exchange_id: str = "okx",
    timeframe: str = "1h",
    root: str | Path = DATA_DIR,
) -> dict:
    """导入外部OKX资金费归档，严格校验来源哈希和近期官方API重叠区。

    不下载远端文件；调用者先把CSV/parquet放到F盘。默认至少3个重叠结算点与
    当前OKX公共缓存一致，防止把预测费率、其他交易所或百分比单位误当实际费率。
    """
    path = Path(source_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if not source_name.strip() or not source_url.strip():
        raise ValueError("source_name/source_url 必填，禁止无来源数据进入研究域")
    parsed_url = urlsplit(source_url.strip())
    if parsed_url.query or parsed_url.username or parsed_url.password:
        raise ValueError("source_url 不得包含查询参数或内嵌凭据；请提供不含token的公开来源页")
    safe_source_url = urlunsplit((parsed_url.scheme, parsed_url.netloc, parsed_url.path, "", parsed_url.fragment))
    if min_overlap < 0:
        raise ValueError("min_overlap 必须>=0")
    file_sha = _sha256_file(path)
    if expected_sha256 and file_sha.lower() != expected_sha256.strip().lower():
        raise ValueError(f"源文件SHA256不匹配: expected={expected_sha256}, actual={file_sha}")
    if path.suffix.lower() in {".parquet", ".pq"}:
        raw = pd.read_parquet(path)
    elif path.suffix.lower() in {".csv", ".txt"}:
        raw = pd.read_csv(path)
    else:
        raise ValueError("只支持CSV或parquet资金费归档")
    missing = [column for column in (timestamp_column, rate_column) if column not in raw.columns]
    if missing:
        raise ValueError(f"归档缺少列: {missing}")
    timestamps = raw[timestamp_column]
    if pd.api.types.is_numeric_dtype(timestamps):
        numeric = pd.to_numeric(timestamps, errors="raise")
        unit = "ms" if float(numeric.abs().median()) > 10_000_000_000 else "s"
        idx = pd.to_datetime(numeric, unit=unit, utc=True)
    else:
        idx = pd.to_datetime(timestamps, utc=True, errors="raise")
    rates = pd.to_numeric(raw[rate_column], errors="raise").astype(float)
    multipliers = {"decimal": 1.0, "percent": 0.01, "bps": 0.0001}
    if rate_unit not in multipliers:
        raise ValueError("rate_unit 只能是 decimal|percent|bps")
    archive = pd.DataFrame(
        {"rate": rates.to_numpy() * multipliers[rate_unit], "source": f"archive:{source_name}"},
        index=pd.DatetimeIndex(idx).tz_convert("UTC").tz_localize(None),
    ).sort_index()
    if archive.empty or archive.index.duplicated().any():
        raise ValueError("归档为空或含重复时间戳")
    if not archive["rate"].map(math.isfinite).all():
        raise ValueError("归档含非有限资金费率")
    if (archive["rate"].abs() > 0.05).any():
        raise ValueError("归档资金费率绝对值超过5%，疑似单位错误")
    if archive.index.max() > pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(days=1):
        raise ValueError("归档含未来结算时间")

    inst_id = symbol.split(":", 1)[0].replace("/", "-") + "-SWAP"
    folder = dataset_dir(root, exchange_id, inst_id)
    funding_path = folder / "funding.parquet"
    official = _load_frame(funding_path)
    if official.empty:
        raise ValueError("缺少近期OKX官方资金费缓存，无法交叉验证外部归档")
    overlap = archive.index.intersection(official.index)
    if len(overlap) < min_overlap:
        raise ValueError(f"归档与OKX官方缓存重叠点不足: {len(overlap)} < {min_overlap}")
    overlap_diff = 0.0
    if len(overlap):
        overlap_diff = float((archive.loc[overlap, "rate"] - official.loc[overlap, "rate"]).abs().max())
        if overlap_diff > max_overlap_diff:
            raise ValueError(f"重叠资金费不一致: max_diff={overlap_diff} > {max_overlap_diff}")
    merged = pd.concat([archive, official])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "trust_mode": "third_party_overlap",
        "exchange": exchange_id,
        "symbol": symbol,
        "source_name": source_name,
        "source_url": safe_source_url,
        "source_filename": path.name,
        "source_sha256": file_sha,
        "timestamp_column": timestamp_column,
        "rate_column": rate_column,
        "rate_unit": rate_unit,
        "archive_rows": len(archive),
        "overlap_rows": len(overlap),
        "max_overlap_diff": overlap_diff,
        "min_overlap_required": min_overlap,
    }
    return _commit_funding_merge(
        folder, merged, provenance, timeframe=timeframe,
    )


def _inst_id_from_symbol(symbol: str) -> str:
    return symbol.split(":", 1)[0].replace("/", "-") + "-SWAP"


def okx_cdn_swaprate_url(inst_id: str, day: date, *, mirror: str = "www") -> str:
    host = "www.okx.com" if mirror == "www" else "static.okx.com"
    ds = day.strftime("%Y%m%d")
    pretty = day.strftime("%Y-%m-%d")
    return f"https://{host}/cdn/okex/traderecords/swaprate/daily/{ds}/{inst_id}-swaprate-{pretty}.zip"


def _assert_okx_cdn_source_url(source_url: str) -> str:
    parsed = urlsplit(source_url.strip())
    if parsed.query or parsed.username or parsed.password:
        raise ValueError("source_url 不得包含查询参数或内嵌凭据")
    safe = urlunsplit((parsed.scheme, parsed.netloc, parsed.path, "", parsed.fragment))
    if not any(safe.startswith(prefix) for prefix in OKX_CDN_SWAPRATE_PREFIXES):
        raise ValueError(
            "官方CDN导入只接受 okx.com/cdn/okex/traderecords/swaprate/daily/ 前缀URL；"
            "第三方归档请走 import-funding 的1e-12重叠闸"
        )
    return safe


def _decode_cdn_text(raw: bytes) -> str:
    for encoding in ("gbk", "utf-8-sig", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_cdn_rate(value: str, *, allow_null: bool) -> float:
    text = value.strip()
    if text.lower() in {"", "null", "none", "nan"}:
        if allow_null:
            return float("nan")
        raise ValueError("真实资金费率不能为null")
    return float(text)


def parse_okx_cdn_swaprate_zip(data: bytes) -> pd.DataFrame:
    """解析OKX官方日ZIP：只用 real_funding_rate（本周期真实费率），忽略预测列。"""
    with zipfile.ZipFile(io.BytesIO(data)) as handle:
        names = [name for name in handle.namelist() if not name.endswith("/")]
        if len(names) != 1:
            raise ValueError(f"swaprate zip应恰好含1个数据文件，实际={names}")
        raw = handle.read(names[0])
    text = _decode_cdn_text(raw)
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError("swaprate zip内容为空")
    start = 0
    first_fields = [part.strip() for part in lines[0].split(",")]
    if len(first_fields) < 4 or not first_fields[-1].isdigit():
        start = 1
    rows: list[dict] = []
    for line in lines[start:]:
        fields = [part.strip() for part in line.split(",")]
        if len(fields) < 4:
            raise ValueError(f"swaprate行字段不足: {line[:80]}")
        rows.append(
            {
                "contract_type": fields[0],
                "funding_rate": _parse_cdn_rate(fields[1], allow_null=True),
                "real_funding_rate": _parse_cdn_rate(fields[2], allow_null=False),
                "funding_time": int(fields[3]),
            }
        )
    if not rows:
        raise ValueError("swaprate zip无有效结算行")
    frame = pd.DataFrame(rows)
    if frame["funding_time"].duplicated().any():
        # 2025起CDN偶发同一funding_time两行：real相同、predicted不同；只保留真实费率一致的折叠。
        collapsed: list[dict] = []
        for funding_time, group in frame.groupby("funding_time", sort=False):
            reals = group["real_funding_rate"].round(18).unique()
            if len(reals) != 1:
                raise ValueError(f"同funding_time真实费率不一致: {funding_time}")
            collapsed.append(group.iloc[-1].to_dict())
        frame = pd.DataFrame(collapsed)
    return frame


def _http_get_bytes(url: str, *, timeout: float = 30.0) -> bytes:
    request = Request(url, headers={"User-Agent": OKX_CDN_USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_okx_cdn_funding(
    symbol: str,
    *,
    start: str | date = "2021-01-01",
    end: str | date | None = None,
    exchange_id: str = "okx",
    root: str | Path = DATA_DIR,
    max_workers: int = 12,
    mirror: str = "www",
    http_get: Callable[[str], bytes] | None = None,
) -> dict:
    """断点续传下载OKX官方CDN swaprate日ZIP，并拼成可导入归档。

    只使用 real_funding_rate。不访问账户、不下单。临时ZIP落 F盘 data/_tmp。
    """
    inst_id = _inst_id_from_symbol(symbol)
    folder = dataset_dir(root, exchange_id, inst_id)
    start_day = pd.Timestamp(start, tz="UTC").date()
    end_day = pd.Timestamp(end, tz="UTC").date() if end is not None else date.today() - timedelta(days=1)
    if end_day < start_day:
        raise ValueError("end 必须>= start")
    zip_root = Path(root) / "_tmp" / "okx_cdn_swaprate" / _safe_name(inst_id)
    zip_root.mkdir(parents=True, exist_ok=True)
    getter = http_get or _http_get_bytes
    days: list[date] = []
    cursor = start_day
    while cursor <= end_day:
        days.append(cursor)
        cursor += timedelta(days=1)

    present: list[str] = []
    missing: list[str] = []
    errors: dict[str, str] = {}
    frames: list[pd.DataFrame] = []

    def _one(day: date) -> tuple[str, str, pd.DataFrame | None, str | None]:
        pretty = day.isoformat()
        zip_path = zip_root / f"{inst_id}-swaprate-{pretty}.zip"
        url = okx_cdn_swaprate_url(inst_id, day, mirror=mirror)
        try:
            if zip_path.exists() and zip_path.stat().st_size > 0:
                data = zip_path.read_bytes()
            else:
                data = getter(url)
                _atomic_write_bytes(zip_path, data)
            parsed = parse_okx_cdn_swaprate_zip(data)
            return pretty, "present", parsed, None
        except HTTPError as exc:
            if exc.code == 404:
                return pretty, "missing", None, None
            return pretty, "error", None, f"HTTPError:{exc.code}"
        except (URLError, ValueError, zipfile.BadZipFile, OSError) as exc:
            return pretty, "error", None, f"{type(exc).__name__}:{str(exc)[:200]}"

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = [pool.submit(_one, day) for day in days]
        for future in as_completed(futures):
            pretty, status, parsed, err = future.result()
            if status == "present" and parsed is not None:
                present.append(pretty)
                frames.append(parsed)
            elif status == "missing":
                missing.append(pretty)
            else:
                errors[pretty] = err or "unknown"

    present.sort()
    missing.sort()
    if not frames:
        raise ValueError(f"CDN区间无可用swaprate: {start_day}..{end_day}")
    raw = pd.concat(frames, ignore_index=True)
    raw = raw.sort_values("funding_time")
    if raw["funding_time"].duplicated().any():
        raise ValueError("跨日拼装后出现重复funding_time")
    idx = pd.to_datetime(raw["funding_time"], unit="ms", utc=True)
    archive = pd.DataFrame(
        {
            "timestamp": idx.dt.tz_convert("UTC").dt.tz_localize(None),
            "fundingRate": raw["real_funding_rate"].astype(float).to_numpy(),
            "predictedRate": raw["funding_rate"].astype(float).to_numpy(),
            "contract_type": raw["contract_type"].astype(str).to_numpy(),
        }
    ).sort_values("timestamp")
    archive_path = folder / "funding_cdn_archive.parquet"
    _atomic_write_parquet(archive_path, archive.set_index("timestamp"))
    # 也落一份CSV便于人工审计/外部SHA锁定
    csv_path = folder / "funding_cdn_archive.csv"
    archive.to_csv(csv_path, index=False)
    file_sha = _sha256_file(archive_path)
    source_url = OKX_CDN_SWAPRATE_PREFIXES[0]
    report = {
        "schema_version": SCHEMA_VERSION,
        "trust_mode": "okx_official_cdn",
        "exchange": exchange_id,
        "symbol": symbol,
        "inst_id": inst_id,
        "source_name": OKX_CDN_SOURCE_NAME,
        "source_url": source_url,
        "start": start_day.isoformat(),
        "end": end_day.isoformat(),
        "days_requested": len(days),
        "days_present": len(present),
        "days_missing": len(missing),
        "rows": int(len(archive)),
        "first_timestamp": str(archive["timestamp"].iloc[0]),
        "last_timestamp": str(archive["timestamp"].iloc[-1]),
        "archive_parquet": str(archive_path),
        "archive_csv": str(csv_path),
        "archive_sha256": file_sha,
        "zip_dir": str(zip_root),
        "missing_days": missing,
        "errors": errors,
        "ready_to_import": not errors,
    }
    _atomic_write_json(folder / "funding_cdn_download.json", report)
    return report


def import_okx_cdn_funding(
    symbol: str,
    *,
    archive_path: str | Path | None = None,
    exchange_id: str = "okx",
    timeframe: str = "1h",
    root: str | Path = DATA_DIR,
    source_url: str = OKX_CDN_SWAPRATE_PREFIXES[0],
    max_abs_rate: float = 0.05,
) -> dict:
    """导入OKX官方CDN资金费归档。

    信任模型=官方CDN白名单 + real_funding_rate语义，不走第三方1e-12重叠闸
    （CDN与近期API窗口通常无时间重叠）。第三方数据禁止走本入口。

    max_abs_rate: 资金费率绝对值上限，默认5%（防单位错误）。个别标的在极端
    事件下可能有真实极端值（如 SOL 在 2022-11-10 FTX 崩盘时 real_funding_rate
    达 -5.971%）。确认为真实事件后可显式提高此值，所有超5%的值会记入 provenance
    的 audited_outliers 留痕，不篡改原值。
    """
    safe_source_url = _assert_okx_cdn_source_url(source_url)
    inst_id = _inst_id_from_symbol(symbol)
    folder = dataset_dir(root, exchange_id, inst_id)
    path = Path(archive_path) if archive_path is not None else folder / "funding_cdn_archive.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"缺少CDN归档，请先 fetch-funding-cdn: {path}")
    if path.suffix.lower() in {".parquet", ".pq"}:
        raw = pd.read_parquet(path)
        if isinstance(raw.index, pd.DatetimeIndex):
            raw = raw.reset_index()
            if "timestamp" not in raw.columns:
                raw = raw.rename(columns={raw.columns[0]: "timestamp"})
    elif path.suffix.lower() in {".csv", ".txt"}:
        raw = pd.read_csv(path)
    else:
        raise ValueError("CDN归档只支持CSV或parquet")
    if "fundingRate" not in raw.columns:
        raise ValueError("CDN归档缺少 fundingRate(=real_funding_rate) 列")
    if "timestamp" in raw.columns:
        timestamps = pd.to_datetime(raw["timestamp"], utc=True)
    elif isinstance(raw.index, pd.DatetimeIndex):
        timestamps = pd.DatetimeIndex(raw.index)
        timestamps = timestamps.tz_localize("UTC") if timestamps.tz is None else timestamps.tz_convert("UTC")
    else:
        raise ValueError("CDN归档缺少 timestamp")
    rates = pd.to_numeric(raw["fundingRate"], errors="raise").astype(float)
    archive = pd.DataFrame(
        {"rate": rates.to_numpy(), "source": f"archive:{OKX_CDN_SOURCE_NAME}"},
        index=pd.DatetimeIndex(timestamps).tz_convert("UTC").tz_localize(None),
    ).sort_index()
    if archive.empty or archive.index.duplicated().any():
        raise ValueError("CDN归档为空或含重复时间戳")
    if not archive["rate"].map(math.isfinite).all():
        raise ValueError("CDN归档含非有限资金费率")
    # 资金费率绝对值上限：默认5%防单位错误。极端事件下（如 FTX 崩盘）个别标的
    # 可能有真实极端值，调用方显式提高 max_abs_rate 后放行，但所有超5%的值必须
    # 记入 provenance 留痕，不篡改原值。
    outlier_mask = archive["rate"].abs() > 0.05
    audited_outliers = []
    if outlier_mask.any():
        for ts, row in archive.loc[outlier_mask].iterrows():
            audited_outliers.append({
                "timestamp": str(ts),
                "rate": float(row["rate"]),
                "abs_rate": float(abs(row["rate"])),
            })
    if (archive["rate"].abs() > max_abs_rate).any():
        worst = float(archive["rate"].abs().max())
        raise ValueError(
            f"CDN归档资金费率绝对值超过{max_abs_rate}（最大{worst}），疑似单位错误；"
            f"若确认为真实极端事件，请显式提高 max_abs_rate 并审计超5%的值"
        )
    if archive.index.max() > pd.Timestamp.now(tz="UTC").tz_localize(None) + pd.Timedelta(days=1):
        raise ValueError("CDN归档含未来结算时间")

    official = _load_frame(folder / "funding.parquet")
    overlap = archive.index.intersection(official.index) if not official.empty else archive.index[:0]
    overlap_diff = 0.0
    if len(overlap):
        # 若碰巧重叠（CDN恢复更新后），仍强制1e-12一致，防止混入错误列
        overlap_diff = float((archive.loc[overlap, "rate"] - official.loc[overlap, "rate"]).abs().max())
        if overlap_diff > 1e-12:
            raise ValueError(f"CDN与现有官方缓存重叠不一致: max_diff={overlap_diff} > 1e-12")
    # 重叠处保留官方API缓存：先archive后official，duplicated keep=last
    merged = archive if official.empty else _merge_frames(archive, official)
    file_sha = _sha256_file(path)
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "trust_mode": "okx_official_cdn",
        "exchange": exchange_id,
        "symbol": symbol,
        "source_name": OKX_CDN_SOURCE_NAME,
        "source_url": safe_source_url,
        "source_filename": path.name,
        "source_sha256": file_sha,
        "timestamp_column": "timestamp",
        "rate_column": "fundingRate",
        "rate_unit": "decimal",
        "archive_rows": len(archive),
        "overlap_rows": int(len(overlap)),
        "max_overlap_diff": overlap_diff,
        "min_overlap_required": 0,
        "max_abs_rate_applied": max_abs_rate,
        "audited_outliers_over_5pct": audited_outliers,
        "note": "官方CDN白名单信任；与近期API无重叠时不强制min_overlap",
    }
    return _commit_funding_merge(folder, merged, provenance, timeframe=timeframe)


def _commit_funding_merge(
    folder: Path,
    merged: pd.DataFrame,
    provenance: dict,
    *,
    timeframe: str,
) -> dict:
    funding_path = folder / "funding.parquet"
    _atomic_write_parquet(funding_path, merged)
    _atomic_write_json(folder / "funding_provenance.json", provenance)
    manifest_path = folder / f"manifest_{timeframe}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    start_ms = _to_utc_ms(manifest.get("requested_since")) or _to_utc_ms(merged.index[0])
    now_ms = _to_utc_ms(manifest.get("captured_at")) or int(time.time() * 1000)
    frames = {name: _load_frame(folder / f"{name}_{timeframe}.parquet") for name in ("ohlcv", "mark", "index")}
    specs = []
    specs_path = folder / "specs.jsonl"
    if specs_path.exists():
        specs = [json.loads(line) for line in specs_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    list_time_ms = _to_utc_ms(((specs[-1].get("okx") or {}).get("listTime"))) if specs else None
    quality = _apply_coverage(
        audit_dataset(folder, timeframe), frames, merged, start_ms=start_ms, now_ms=now_ms,
        tf_ms=timeframe_ms(timeframe), list_time_ms=list_time_ms,
    )
    _atomic_write_json(folder / f"quality_{timeframe}.json", quality)
    if manifest:
        manifest["rows"]["funding"] = len(merged)
        manifest["funding_provenance_file"] = "funding_provenance.json"
        manifest["ready"] = bool(not manifest.get("errors") and quality["passed"])
        _atomic_write_json(manifest_path, manifest)
    return {"ready": bool(quality["passed"]), "rows": len(merged), "quality": quality, "provenance": provenance}


def load_cost_snapshot(
    symbols: list[str],
    *,
    exchange_id: str = "okx",
    root: str | Path = DATA_DIR,
    role: str = "taker",
    stress: float = 1.0,
) -> dict:
    """从稳定快照读取回测费率；多币费率不一致时取更保守的最大值。"""
    if role not in {"maker", "taker"}:
        raise ValueError("role 只能是 maker 或 taker")
    rates: list[float] = []
    slips: list[float] = []
    for symbol in symbols:
        base = symbol.split(":", 1)[0]
        inst_id = base.replace("/", "-") + "-SWAP"
        path = dataset_dir(root, exchange_id, inst_id) / "costs.json"
        if not path.exists():
            raise FileNotFoundError(f"缺少永续成本快照: {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        rates.append(float(data["base"][f"{role}_fee_rate"]) * stress)
        slips.append(float(data["base"]["slippage_bps_per_side"]) * stress)
    return {
        "commission_rate": max(rates),
        "slippage_bps": max(slips),
        "funding_multiplier": stress,
        "role": role,
        "source": "perpetual_cost_snapshot",
    }
