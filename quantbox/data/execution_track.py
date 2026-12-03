"""高分辨率执行数据轨（R2-5，AI_HANDOFF_NEXT 5.14.6）。

与 1h/1d 信号数据**分离**、只服务执行质量评估：1m/5m OHLCV（后续可扩 mark/index、
bid/ask/深度、OI、主动成交）。全部落 F 盘、断点续连、带 provenance/UTC/schema/去重/
空洞审计/内容 hash。数据不足时高杠杆不得给可部署结论（由 risk.execution_quality 判定）。

存放：data/crypto_perp/<exchange>/<SAFE_SYMBOL>/exec/ohlcv_{tf}.parquet + exec_manifest.json。
本模块的纯函数（审计/合并/去重/hash/manifest）可离线测试；fetch 部分用 mock exchange 测。
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantbox.data.crypto import fetch_ohlcv, make_exchange
from quantbox.paths import DATA_DIR

EXEC_SCHEMA_VERSION = 2
EXEC_TIMEFRAMES = ("1m", "5m")
EXEC_SOURCE = "ccxt_okx_public_execution_tracks_v2"
_COLS = ["open", "high", "low", "close", "volume"]
FORWARD_CADENCE_SECONDS = 60
FORWARD_COMPLETE_RATIO = 0.95


def _safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)


def exec_dir(symbol: str, *, root: Path | str = DATA_DIR, exchange_id: str = "okx") -> Path:
    return Path(root) / "crypto_perp" / exchange_id / _safe_name(symbol) / "exec"


def _tf_delta(timeframe: str) -> pd.Timedelta:
    return pd.Timedelta(timeframe.replace("m", "min"))


def audit_exec_frame(df: pd.DataFrame, timeframe: str) -> dict:
    """执行数据轨质量审计：列全、单调、无重复、无非有限、按周期检测空洞。"""
    missing = [c for c in _COLS if c not in df.columns]
    is_dt = isinstance(df.index, pd.DatetimeIndex)
    duplicates = int(df.index.duplicated().sum()) if is_dt else len(df)
    monotonic = bool(is_dt and df.index.is_monotonic_increasing)
    tz_ok = bool(is_dt and df.index.tz is None)
    gaps = 0
    if is_dt and len(df) > 1:
        expected = _tf_delta(timeframe)
        gaps = int((df.index.to_series().diff().dropna() != expected).sum())
    nonfinite = 0
    invalid_ohlc = 0
    if not missing and not df.empty:
        px = df[["open", "high", "low", "close"]]
        nonfinite = int((~px.map(lambda v: pd.notna(v) and float(v) == float(v) and abs(float(v)) != float("inf"))).any(axis=1).sum())
        invalid_ohlc = int(((px["high"] < px[["open", "close", "low"]].max(axis=1)) |
                            (px["low"] > px[["open", "close", "high"]].min(axis=1)) |
                            (px <= 0).any(axis=1)).sum())
    passed = bool(len(df) > 0 and not missing and duplicates == 0 and monotonic
                  and tz_ok and gaps == 0 and nonfinite == 0 and invalid_ohlc == 0)
    return {
        "passed": passed, "rows": int(len(df)), "missing_columns": missing,
        "duplicates": duplicates, "monotonic": monotonic,
        "timezone": "naive_utc" if tz_ok else "invalid",
        "gaps": gaps, "nonfinite": nonfinite, "invalid_ohlc": invalid_ohlc,
        "start": str(df.index[0]) if len(df) else None,
        "end": str(df.index[-1]) if len(df) else None,
    }


def merge_exec_frames(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """合并旧+新执行数据轨：按时间索引去重（保留最新）、排序。"""
    if old is None or old.empty:
        merged = new.copy()
    elif new is None or new.empty:
        merged = old.copy()
    else:
        merged = pd.concat([old, new])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    return merged


def frame_content_hash(df: pd.DataFrame) -> str:
    """对帧内容算稳定 SHA256（索引 + OHLCV，规范化 CSV）。"""
    if df.empty:
        return hashlib.sha256(b"empty").hexdigest()
    cols = [c for c in _COLS if c in df.columns]
    canon = df[cols].copy()
    canon.index = canon.index.astype("int64")  # ns 时间戳，稳定
    blob = canon.to_csv().encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def dataframe_content_hash(df: pd.DataFrame | None) -> str:
    """Stable hash for non-OHLCV forward snapshots.

    Column order and timezone display must not change the identity.  The index
    is normalized to integer nanoseconds and all columns are sorted before
    serialization.
    """
    if df is None or df.empty:
        return hashlib.sha256(b"empty").hexdigest()
    canon = df.reindex(sorted(df.columns), axis=1).copy()
    if isinstance(canon.index, pd.DatetimeIndex):
        idx = canon.index
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        canon.index = idx.astype("int64")
    else:
        canon.index = canon.index.map(str)
    blob = canon.to_csv(float_format="%.12g").encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def count_complete_utc_days(df: pd.DataFrame | None, timeframe: str) -> int:
    """Count exact, gap-free UTC natural days; row count alone is insufficient."""
    if df is None or df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return 0
    idx = df.index
    if idx.tz is not None:
        return 0
    delta = _tf_delta(timeframe)
    expected = int(pd.Timedelta(days=1) / delta)
    complete = 0
    for day, group in pd.Series(idx, index=idx).groupby(idx.normalize()):
        unique = pd.DatetimeIndex(group.to_numpy()).unique().sort_values()
        if (
            len(unique) == expected
            and unique[0] == day
            and unique[-1] == day + pd.Timedelta(days=1) - delta
            and (len(unique) < 2 or (unique.to_series().diff().dropna() == delta).all())
        ):
            complete += 1
    return complete


def count_complete_forward_days(
    df: pd.DataFrame | None,
    *,
    cadence_seconds: int = FORWARD_CADENCE_SECONDS,
    min_ratio: float = FORWARD_COMPLETE_RATIO,
) -> int:
    """Count forward snapshot days with near-continuous wall-clock coverage."""
    if (
        df is None or df.empty or not isinstance(df.index, pd.DatetimeIndex)
        or df.index.tz is not None or cadence_seconds <= 0
    ):
        return 0
    cadence = pd.Timedelta(seconds=cadence_seconds)
    expected = int(pd.Timedelta(days=1) / cadence)
    minimum = math.ceil(expected * min_ratio)
    complete = 0
    for day, group in pd.Series(df.index, index=df.index).groupby(df.index.normalize()):
        unique = pd.DatetimeIndex(group.to_numpy()).unique().sort_values()
        if len(unique) < minimum:
            continue
        if unique[0] > day + 2 * cadence:
            continue
        if unique[-1] < day + pd.Timedelta(days=1) - 2 * cadence:
            continue
        # A long outage cannot be hidden by a burst of duplicate-frequency data.
        if len(unique) > 1 and unique.to_series().diff().dropna().max() > 5 * cadence:
            continue
        complete += 1
    return complete


def build_exec_manifest(
    symbol: str,
    frames_by_tf: dict[str, pd.DataFrame],
    *,
    captured_at: str | None = None,
) -> dict:
    """构建执行数据轨 manifest（provenance + 每周期审计 + 内容 hash）。"""
    ts = captured_at or datetime.now(timezone.utc).isoformat()
    per_tf = {}
    for tf, df in frames_by_tf.items():
        per_tf[tf] = {
            "audit": audit_exec_frame(df, tf),
            "content_sha256": frame_content_hash(df),
        }
    return {
        "schema_version": EXEC_SCHEMA_VERSION,
        "source": EXEC_SOURCE,
        "symbol": symbol,
        "captured_at": ts,
        "timeframes": per_tf,
    }


def _atomic_write_parquet(path: Path, df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp)
    tmp.replace(path)


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def fetch_exec_ohlcv(
    symbol: str,
    timeframe: str,
    *,
    track: str = "trade_ohlcv",
    since=None,
    exchange=None,
    max_bars: int = 200_000,
) -> pd.DataFrame:
    """拉取执行数据轨 OHLCV（复用 crypto.fetch_ohlcv，永续符号自动补 :USDT）。"""
    if timeframe not in EXEC_TIMEFRAMES:
        raise ValueError(f"执行数据轨仅支持 {EXEC_TIMEFRAMES}，收到 {timeframe}")
    if track not in REQUIRED_EXEC_TRACKS:
        raise ValueError(f"unsupported execution track: {track}")
    api_sym = symbol if ":" in symbol else f"{symbol}:USDT"
    ex = exchange or make_exchange()
    frame = fetch_ohlcv(
        api_sym,
        timeframe=timeframe,
        since=since,
        exchange=ex,
        max_bars=max_bars,
        params=_TRACK_PRICE_PARAMS[track] or None,
    )
    # Keep only closed bars.  The generic fetcher historically removed the
    # final row only when more than one row was returned, which could persist a
    # single still-open incremental bar in a resident loop.
    if not frame.empty:
        now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
        frame = frame[(frame.index + _tf_delta(timeframe)) <= now_utc]
    return frame


def update_exec_track(
    symbol: str,
    *,
    timeframes: tuple[str, ...] = EXEC_TIMEFRAMES,
    root: Path | str = DATA_DIR,
    exchange_id: str = "okx",
    exchange=None,
    max_bars: int = 200_000,
    capture_forward: bool = True,
    write_manifest: bool = True,
) -> dict:
    """断点续连更新某标的的执行数据轨，落 F 盘并写 manifest，返回 manifest。

    每周期：读已有 parquet -> 从最后一根之后增量拉取 -> 合并去重 -> 原子写 -> 审计。
    """
    ex = exchange or make_exchange(exchange_id)
    folder = exec_dir(symbol, root=root, exchange_id=exchange_id)
    bad_timeframes = sorted(set(timeframes) - set(EXEC_TIMEFRAMES))
    if bad_timeframes:
        raise ValueError(f"unsupported execution timeframes: {bad_timeframes}")

    required_frames: dict[str, dict[str, pd.DataFrame]] = {
        track: {} for track in REQUIRED_EXEC_TRACKS
    }
    updated_files: list[str] = []
    for track in REQUIRED_EXEC_TRACKS:
        for tf in timeframes:
            path = folder / f"{track}_{tf}.parquet"
            # Read old trade-only files for migration, but never overwrite or
            # delete them; all new writes use the explicit multi-track name.
            legacy = folder / f"ohlcv_{tf}.parquet"
            read_path = path if path.exists() else (
                legacy if track == "trade_ohlcv" and legacy.exists() else path
            )
            old = pd.read_parquet(read_path) if read_path.exists() else None
            since = None
            if old is not None and not old.empty:
                since = (old.index[-1] + _tf_delta(tf)).to_pydatetime()
            new = fetch_exec_ohlcv(
                symbol, tf, track=track, since=since, exchange=ex, max_bars=max_bars,
            )
            merged = merge_exec_frames(old, new)
            changed = old is None or not merged.equals(old)
            if changed:
                _atomic_write_parquet(path, merged)
                updated_files.append(str(path))
            required_frames[track][tf] = merged

    # The manifest always describes the full frozen protocol, including tracks
    # not refreshed by this particular call.
    for track in REQUIRED_EXEC_TRACKS:
        for tf in EXEC_TIMEFRAMES:
            if tf in required_frames[track]:
                continue
            path = folder / f"{track}_{tf}.parquet"
            required_frames[track][tf] = (
                pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=_COLS)
            )

    from quantbox.data.execution_resident import (
        append_forward_snapshots,
        compact_closed_forward_wals,
        load_forward_frames,
    )

    snapshots = capture_forward_snapshots(symbol, exchange=ex) if capture_forward else {}
    if snapshots:
        append_forward_snapshots(folder, snapshots)
        compact_closed_forward_wals(folder)

    if not write_manifest:
        return {
            "symbol": symbol,
            "manifest_written": False,
            "required_updated_files": updated_files,
            "forward_snapshots_appended": bool(snapshots),
        }

    forward_frames, _ = load_forward_frames(folder)

    manifest = build_execution_manifest(
        symbol,
        trade_frames=required_frames["trade_ohlcv"],
        mark_frames=required_frames["mark"],
        index_frames=required_frames["index"],
        forward_frames=forward_frames,
    )
    _atomic_write_json(folder / "exec_manifest.json", manifest)
    manifest["required_updated_files"] = updated_files
    return manifest


# ===========================================================================
# R2.1-E：多轨 manifest + execution_data_hash + 数据充分性协议 + 只读审计
# ---------------------------------------------------------------------------
# "缺数据即不可部署"：把执行数据从"有采集器"升级为"缺 spread/mark/index/覆盖时
# 不能得到 10x/20x DEPLOYABLE"。required 轨缺失或前向天数不足 -> 最多 STRUCTURAL_ONLY。
# ===========================================================================

# 必需轨（历史可回填）：成交 OHLCV / mark / index，各 1m/5m。
REQUIRED_EXEC_TRACKS = ("trade_ohlcv", "mark", "index")
# 只能前向获得的轨（历史无法回填，缺失即 MISSING，禁止按 0 处理或伪造）。
FORWARD_ONLY_TRACKS = (
    "bid_ask_spread", "bbo", "depth_snapshot",
    "capture_latency", "open_interest", "funding", "aggressor_volume",
)

EXECUTION_DATA_PROTOCOL_VERSION = 2
# 进入 5x 候选执行质量评估前，须前向积累的最小完整自然日数。
MIN_COMPLETE_DAYS = 90
_BARS_PER_DAY_1M = 1440
_TRACK_PRICE_PARAMS = {
    "trade_ohlcv": {},
    "mark": {"price": "mark"},
    "index": {"price": "index"},
}

_FORWARD_COLUMNS = {
    "bid_ask_spread": ("bid", "ask", "spread", "spread_bps"),
    "bbo": ("bid", "bid_size", "ask", "ask_size"),
    "depth_snapshot": ("bid_depth_top5", "ask_depth_top5", "imbalance_top5"),
    "capture_latency": (
        "order_book_ms", "open_interest_ms", "funding_ms", "trades_ms", "error_count",
    ),
    "open_interest": ("open_interest", "open_interest_value"),
    "funding": ("funding_rate", "next_funding_ts"),
    "aggressor_volume": ("buy_volume", "sell_volume", "unknown_volume", "trade_count"),
}

_FORWARD_SOURCES = {
    "bid_ask_spread": "ccxt.fetch_order_book:best_bid_ask",
    "bbo": "ccxt.fetch_order_book:level_1",
    "depth_snapshot": "ccxt.fetch_order_book:top_5",
    "capture_latency": "local_monotonic_clock:public_calls",
    "open_interest": "ccxt.fetch_open_interest",
    "funding": "ccxt.fetch_funding_rate",
    "aggressor_volume": "MISSING:no_cursor_deduplicated_trade_collector",
}

# 轨状态
TRACK_OK = "OK"
TRACK_EMPTY = "EMPTY"
TRACK_MISSING = "MISSING"           # 该轨完全没有数据（前向轨未开始采集）
TRACK_STRUCTURAL_ONLY = "STRUCTURAL_ONLY"


def _finite(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _timed_public_call(exchange, name: str, *args, **kwargs) -> tuple[object | None, float, bool]:
    """Call one public market-data endpoint without exposing response payloads."""
    started = time.perf_counter()
    try:
        method = getattr(exchange, name)
        return method(*args, **kwargs), (time.perf_counter() - started) * 1000.0, False
    except Exception:  # noqa: BLE001 - outage is data and must be recorded fail-closed
        return None, (time.perf_counter() - started) * 1000.0, True


def capture_forward_snapshots(
    symbol: str,
    *,
    exchange,
    captured_at: datetime | pd.Timestamp | None = None,
) -> dict[str, pd.DataFrame]:
    """Capture one public, forward-only execution snapshot.

    This function never accesses account/private endpoints.  Missing or malformed
    public fields produce no row for that track, which keeps the deployment gate
    fail-closed instead of manufacturing zeros.
    """
    api_sym = symbol if ":" in symbol else f"{symbol}:USDT"
    ts = pd.Timestamp(captured_at or datetime.now(timezone.utc))
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    ts = ts.floor("ms")
    rows: dict[str, dict] = {}

    book, book_ms, book_error = _timed_public_call(
        exchange, "fetch_order_book", api_sym, limit=5,
    )
    if isinstance(book, dict):
        bids = book.get("bids") or []
        asks = book.get("asks") or []
        if bids and asks:
            bid = _finite(bids[0][0])
            ask = _finite(asks[0][0])
            bid_size = _finite(bids[0][1]) if len(bids[0]) > 1 else None
            ask_size = _finite(asks[0][1]) if len(asks[0]) > 1 else None
            if (
                bid and ask and ask >= bid
                and bid_size is not None and bid_size >= 0
                and ask_size is not None and ask_size >= 0
            ):
                mid = (bid + ask) / 2.0
                rows["bid_ask_spread"] = {
                    "bid": bid, "ask": ask, "spread": ask - bid,
                    "spread_bps": (ask - bid) / mid * 10_000.0,
                }
                rows["bbo"] = {
                    "bid": bid, "bid_size": bid_size,
                    "ask": ask, "ask_size": ask_size,
                }
                bid_depth = sum(v for level in bids[:5] if len(level) > 1
                                for v in [_finite(level[1])] if v is not None and v >= 0)
                ask_depth = sum(v for level in asks[:5] if len(level) > 1
                                for v in [_finite(level[1])] if v is not None and v >= 0)
                total_depth = bid_depth + ask_depth
                if total_depth > 0:
                    rows["depth_snapshot"] = {
                        "bid_depth_top5": bid_depth,
                        "ask_depth_top5": ask_depth,
                        "imbalance_top5": (bid_depth - ask_depth) / total_depth,
                    }

    oi, oi_ms, oi_error = _timed_public_call(exchange, "fetch_open_interest", api_sym)
    if isinstance(oi, dict):
        oi_amount = _finite(oi.get("openInterestAmount", oi.get("openInterest")))
        oi_value = _finite(oi.get("openInterestValue"))
        if oi_amount is not None and oi_amount >= 0:
            rows["open_interest"] = {
                "open_interest": oi_amount,
                "open_interest_value": oi_value,
            }

    funding, funding_ms, funding_error = _timed_public_call(exchange, "fetch_funding_rate", api_sym)
    if isinstance(funding, dict):
        rate = _finite(funding.get("fundingRate"))
        next_ts = _finite(funding.get("nextFundingTimestamp"))
        if rate is not None:
            rows["funding"] = {"funding_rate": rate, "next_funding_ts": next_ts}

    # Aggressor volume is deliberately not guessed from ticker volume.  It
    # remains MISSING until a cursor-based, deduplicated public-trade collector
    # is available.
    rows["capture_latency"] = {
        "order_book_ms": book_ms,
        "open_interest_ms": oi_ms,
        "funding_ms": funding_ms,
        "trades_ms": float("nan"),
        "error_count": int(book_error) + int(oi_error) + int(funding_error),
    }
    return {
        track: pd.DataFrame([row], index=pd.DatetimeIndex([ts]))
        for track, row in rows.items()
    }


def _track_entry(df: pd.DataFrame | None, tf: str, *, captured_at: str) -> dict:
    """单条（轨×周期）的 provenance + 审计 + 内容 hash + 起止 + 最后更新。"""
    if df is None or df.empty:
        return {
            "status": TRACK_EMPTY,
            "rows": 0,
            "content_sha256": frame_content_hash(df if df is not None else pd.DataFrame()),
            "start": None, "end": None, "last_update": captured_at,
            "complete_days": 0,
            "audit": {"passed": False, "rows": 0},
        }
    audit = audit_exec_frame(df, tf)
    return {
        "status": TRACK_OK if audit["passed"] else TRACK_STRUCTURAL_ONLY,
        "rows": int(len(df)),
        "content_sha256": frame_content_hash(df),
        "start": str(df.index[0]), "end": str(df.index[-1]),
        "last_update": str(df.index[-1]),
        "complete_days": count_complete_utc_days(df, tf),
        "audit": audit,
    }


def _forward_track_entry(track: str, df: pd.DataFrame | None, *, captured_at: str) -> dict:
    if df is None or df.empty:
        return {
            "status": TRACK_MISSING,
            "forward_only": True,
            "rows": 0,
            "content_sha256": dataframe_content_hash(df),
            "start": None,
            "end": None,
            "last_update": captured_at,
            "source": _FORWARD_SOURCES[track],
            "cadence_seconds": FORWARD_CADENCE_SECONDS,
            "complete_days": 0,
            "audit": {"passed": False, "rows": 0, "reason": "no snapshots"},
        }
    is_dt = isinstance(df.index, pd.DatetimeIndex)
    missing = [c for c in _FORWARD_COLUMNS[track] if c not in df.columns]
    # Some public fields are optional; the primary measurement remains strict.
    required_columns = {
        "open_interest": ("open_interest",),
        "funding": ("funding_rate",),
        "capture_latency": ("order_book_ms", "open_interest_ms", "funding_ms", "error_count"),
    }.get(track, _FORWARD_COLUMNS[track])
    missing_required = [c for c in required_columns if c not in df.columns]
    nonfinite = 0
    if not missing_required:
        for col in required_columns:
            values = pd.to_numeric(df[col], errors="coerce")
            nonfinite += int((~values.map(math.isfinite)).sum())
    duplicates = int(df.index.duplicated().sum()) if is_dt else len(df)
    monotonic = bool(is_dt and df.index.is_monotonic_increasing)
    tz_ok = bool(is_dt and df.index.tz is None)
    passed = bool(not missing_required and duplicates == 0 and monotonic and tz_ok and nonfinite == 0)
    complete_days = count_complete_forward_days(df)
    audit = {
        "passed": passed,
        "rows": int(len(df)),
        "missing_columns": missing,
        "missing_required_columns": missing_required,
        "duplicates": duplicates,
        "monotonic": monotonic,
        "timezone": "naive_utc" if tz_ok else "invalid",
        "nonfinite_required": nonfinite,
        "complete_days": complete_days,
    }
    return {
        "status": TRACK_OK if passed else TRACK_STRUCTURAL_ONLY,
        "forward_only": True,
        "rows": int(len(df)),
        "content_sha256": dataframe_content_hash(df),
        "start": str(df.index[0]),
        "end": str(df.index[-1]),
        "last_update": str(df.index[-1]),
        "source": _FORWARD_SOURCES[track],
        "cadence_seconds": FORWARD_CADENCE_SECONDS,
        "complete_days": complete_days,
        "audit": audit,
    }


def build_execution_manifest(
    symbol: str,
    *,
    trade_frames: dict[str, pd.DataFrame],
    mark_frames: dict[str, pd.DataFrame] | None = None,
    index_frames: dict[str, pd.DataFrame] | None = None,
    forward_frames: dict[str, pd.DataFrame] | None = None,
    forward_only_status: dict[str, str] | None = None,
    captured_at: str | None = None,
) -> dict:
    """多轨执行数据 manifest：required 轨(trade/mark/index × 1m/5m) + forward-only 轨。

    - 每条轨独立 provenance/UTC/schema/内容 hash/起止/空洞/最后更新。
    - forward-only 轨缺失时状态为 MISSING（**不按 0 处理、不伪造**）。
    - 附带独立 execution_data_hash（与信号数据指纹分离）。
    """
    ts = captured_at or datetime.now(timezone.utc).isoformat()
    mark_frames = mark_frames or {}
    index_frames = index_frames or {}
    forward_frames = forward_frames or {}

    required: dict[str, dict] = {}
    for track, frames in (("trade_ohlcv", trade_frames), ("mark", mark_frames), ("index", index_frames)):
        per_tf: dict[str, dict] = {}
        for tf in EXEC_TIMEFRAMES:
            per_tf[tf] = _track_entry(frames.get(tf), tf, captured_at=ts)
            selector = (_TRACK_PRICE_PARAMS[track] or {}).get("price", "trade")
            per_tf[tf]["source"] = f"ccxt.fetch_ohlcv:{selector}"
        required[track] = per_tf

    forward: dict[str, dict] = {}
    for track in FORWARD_ONLY_TRACKS:
        forward[track] = _forward_track_entry(
            track, forward_frames.get(track), captured_at=ts,
        )
        # Compatibility input from protocol v1 is intentionally unable to
        # claim OK: a status string has no content, coverage, or audit proof.
        legacy_status = (forward_only_status or {}).get(track)
        if legacy_status not in (None, TRACK_MISSING):
            forward[track]["status"] = TRACK_STRUCTURAL_ONLY
            forward[track]["audit"]["reason"] = "legacy status without content evidence"

    manifest = {
        "schema_version": EXEC_SCHEMA_VERSION,
        "protocol_version": EXECUTION_DATA_PROTOCOL_VERSION,
        "source": EXEC_SOURCE,
        "symbol": symbol,
        "captured_at": ts,
        "required_tracks": required,
        "forward_only_tracks": forward,
    }
    manifest["execution_data_hash"] = execution_data_hash(manifest)
    return manifest


def execution_data_hash(manifest: dict) -> str:
    """执行数据独立指纹：对所有轨的内容 hash + 状态做稳定 SHA256。

    与 crypto_strategy 信号数据指纹分离——执行数据变化不能因为不在旧指纹 glob 内就被
    当作"没变化"。未来报告必须同时写信号数据 hash 与本 execution_data_hash。
    """
    identity: dict[str, object] = {
        "schema_version": manifest.get("schema_version"),
        "protocol_version": manifest.get("protocol_version"),
        "source": manifest.get("source"),
        "symbol": manifest.get("symbol"),
        "required_tracks": {},
        "forward_only_tracks": {},
    }
    for track in REQUIRED_EXEC_TRACKS:
        per_tf = manifest.get("required_tracks", {}).get(track, {})
        identity["required_tracks"][track] = {}
        for tf in EXEC_TIMEFRAMES:
            e = per_tf.get(tf, {})
            identity["required_tracks"][track][tf] = {
                "status": e.get("status"),
                "source": e.get("source"),
                "content_sha256": e.get("content_sha256"),
                "rows": e.get("rows"),
                "start": e.get("start"),
                "end": e.get("end"),
                "complete_days": e.get("complete_days"),
                "audit_passed": (e.get("audit") or {}).get("passed"),
            }
    for track in FORWARD_ONLY_TRACKS:
        e = manifest.get("forward_only_tracks", {}).get(track, {})
        identity["forward_only_tracks"][track] = {
            "status": e.get("status"),
            "source": e.get("source"),
            "content_sha256": e.get("content_sha256"),
            "rows": e.get("rows"),
            "start": e.get("start"),
            "end": e.get("end"),
            "complete_days": e.get("complete_days"),
            "cadence_seconds": e.get("cadence_seconds"),
            "audit_passed": (e.get("audit") or {}).get("passed"),
        }
    blob = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def derive_data_sufficiency(manifest: dict, *, min_complete_days: int = MIN_COMPLETE_DAYS) -> dict:
    """由 manifest + 冻结协议自动推导数据充分性（生产入口不得靠改 min_bars 绕过）。

    充分（可进入 >STRUCTURAL 的执行质量评估）当且仅当：
      - 所有 required 轨（trade/mark/index × 1m/5m）审计通过；
      - 所有 required 轨均覆盖 >= min_complete_days 个完整 UTC 自然日；
      - spread 内容审计通过且同样覆盖足够完整自然日；
      - manifest 的协议版本与 execution_data_hash 未被篡改。
    否则给出 cap=STRUCTURAL_ONLY 及原因。
    """
    reasons: list[str] = []
    req = manifest.get("required_tracks", {})
    threshold = max(int(min_complete_days), MIN_COMPLETE_DAYS)

    protocol_ok = (
        manifest.get("schema_version") == EXEC_SCHEMA_VERSION
        and manifest.get("protocol_version") == EXECUTION_DATA_PROTOCOL_VERSION
    )
    if not protocol_ok:
        reasons.append(
            f"execution protocol mismatch: schema={manifest.get('schema_version')} "
            f"protocol={manifest.get('protocol_version')}"
        )

    recorded_hash = manifest.get("execution_data_hash")
    computed_hash = execution_data_hash(manifest)
    hash_matches = bool(recorded_hash and recorded_hash == computed_hash)
    if not hash_matches:
        reasons.append("execution_data_hash 缺失或与 manifest 内容不一致")

    required_ok = True
    required_days: list[int] = []
    for track in REQUIRED_EXEC_TRACKS:
        per_tf = req.get(track, {})
        for tf in EXEC_TIMEFRAMES:
            e = per_tf.get(tf, {})
            audit_passed = bool((e.get("audit") or {}).get("passed"))
            content_present = bool(e.get("content_sha256")) and int(e.get("rows") or 0) > 0
            if e.get("status") != TRACK_OK or not audit_passed or not content_present:
                required_ok = False
                reasons.append(
                    f"required 轨 {track}:{tf} 无有效内容证据 "
                    f"(status={e.get('status')}, audit={audit_passed})"
                )
            required_days.append(int(e.get("complete_days") or 0))

    complete_days = min(required_days, default=0)
    days_ok = complete_days >= threshold
    if not days_ok:
        reasons.append(f"required 多轨完整 UTC 覆盖 {complete_days} 天 < {threshold} 天")

    spread = manifest.get("forward_only_tracks", {}).get("bid_ask_spread", {})
    spread_status = spread.get("status", TRACK_MISSING)
    spread_audit = bool((spread.get("audit") or {}).get("passed"))
    spread_content = bool(spread.get("content_sha256")) and int(spread.get("rows") or 0) > 0
    spread_days = int(spread.get("complete_days") or 0)
    spread_ok = bool(
        spread_status == TRACK_OK
        and spread_audit
        and spread_content
        and spread_days >= threshold
    )
    if not spread_ok:
        reasons.append(
            f"spread 轨证据不足 (status={spread_status}, audit={spread_audit}, "
            f"complete_days={spread_days}/{threshold})"
        )

    sufficient = bool(protocol_ok and hash_matches and required_ok and days_ok and spread_ok)
    return {
        "sufficient": sufficient,
        "protocol_ok": protocol_ok,
        "hash_matches": hash_matches,
        "required_tracks_ok": required_ok,
        "complete_days": complete_days,
        "days_ok": days_ok,
        "spread_status": spread_status,
        "spread_complete_days": spread_days,
        "spread_ok": spread_ok,
        "deployability_cap": (None if sufficient else TRACK_STRUCTURAL_ONLY),
        "reasons": reasons,
        "execution_data_hash": recorded_hash,
        "computed_execution_data_hash": computed_hash,
    }


def read_execution_manifest(
    symbol: str, *, root: Path | str = DATA_DIR, exchange_id: str = "okx"
) -> dict | None:
    """只读加载已落盘的 exec_manifest.json（无则 None）。不联网、不写盘。"""
    p = exec_dir(symbol, root=root, exchange_id=exchange_id) / "exec_manifest.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def audit_execution_track_readonly(
    symbol: str, *, root: Path | str = DATA_DIR, exchange_id: str = "okx",
    min_complete_days: int = MIN_COMPLETE_DAYS,
) -> dict:
    """只读审计：读 manifest -> 推导充分性。无 manifest 时 fail-closed（不充分）。"""
    manifest = read_execution_manifest(symbol, root=root, exchange_id=exchange_id)
    if manifest is None:
        return {"symbol": symbol, "manifest_found": False, "sufficient": False,
                "reasons": ["无 exec_manifest.json（尚未采集）"]}
    # 兼容旧单轨 manifest：无 required_tracks 时视为缺 mark/index，多轨不充分。
    if "required_tracks" not in manifest:
        return {"symbol": symbol, "manifest_found": True, "sufficient": False,
                "legacy_single_track": True,
                "reasons": ["旧单轨 manifest（仅 trade OHLCV），缺 mark/index/forward 轨"]}

    folder = exec_dir(symbol, root=root, exchange_id=exchange_id)
    required_frames: dict[str, dict[str, pd.DataFrame]] = {
        track: {} for track in REQUIRED_EXEC_TRACKS
    }
    for track in REQUIRED_EXEC_TRACKS:
        for tf in EXEC_TIMEFRAMES:
            path = folder / f"{track}_{tf}.parquet"
            required_frames[track][tf] = (
                pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=_COLS)
            )
    from quantbox.data.execution_resident import WalCorruptionError, load_forward_frames

    try:
        forward_frames, storage_reports = load_forward_frames(folder)
    except WalCorruptionError as exc:
        return {
            "symbol": symbol,
            "manifest_found": True,
            "sufficient": False,
            "deployability_cap": TRACK_STRUCTURAL_ONLY,
            "storage_corrupt": True,
            "reasons": [f"forward WAL/partition corruption: {exc}"],
        }
    disk_manifest = build_execution_manifest(
        symbol,
        trade_frames=required_frames["trade_ohlcv"],
        mark_frames=required_frames["mark"],
        index_frames=required_frames["index"],
        forward_frames=forward_frames,
        captured_at=manifest.get("captured_at"),
    )
    disk_hash = disk_manifest["execution_data_hash"]
    disk_hash_matches = disk_hash == manifest.get("execution_data_hash")
    suf = derive_data_sufficiency(disk_manifest, min_complete_days=min_complete_days)
    if not disk_hash_matches:
        suf["sufficient"] = False
        suf["deployability_cap"] = TRACK_STRUCTURAL_ONLY
        suf["reasons"].insert(0, "落盘 parquet 内容与 exec_manifest.json 指纹不一致")
    suf.update({
        "symbol": symbol,
        "manifest_found": True,
        "manifest_disk_hash_matches": disk_hash_matches,
        "recorded_execution_data_hash": manifest.get("execution_data_hash"),
        "disk_execution_data_hash": disk_hash,
        "forward_storage_reports": storage_reports,
    })
    return suf
