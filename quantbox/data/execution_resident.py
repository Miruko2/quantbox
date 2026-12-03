"""Lossless resident storage for forward-only execution snapshots.

The hot path appends one JSON record per track and snapshot.  Closed UTC days
are compacted into immutable parquet partitions only after a read-back hash
check.  This avoids rewriting months of history every minute while preserving
the frozen 60-second sampling contract.
"""
from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from quantbox.data.execution_track import (
    EXEC_SCHEMA_VERSION,
    EXEC_TIMEFRAMES,
    FORWARD_ONLY_TRACKS,
    REQUIRED_EXEC_TRACKS,
    _COLS,
    _FORWARD_COLUMNS,
    _atomic_write_json,
    _atomic_write_parquet,
    build_execution_manifest,
    capture_forward_snapshots,
    dataframe_content_hash,
)

WAL_SCHEMA_VERSION = 1
RESIDENT_STATE_VERSION = 1
DEFAULT_MAX_PUBLIC_CALLS_PER_DAY = 8_500
FORWARD_CALLS_PER_CYCLE = 3
REQUIRED_REFRESH_CALL_RESERVATION = 12


class WalCorruptionError(RuntimeError):
    """A WAL contains corruption that cannot be isolated to a torn tail."""


class RequestBudgetExceeded(RuntimeError):
    """The frozen daily public-call budget is exhausted."""


def _utc_naive(value: datetime | pd.Timestamp | None = None) -> pd.Timestamp:
    ts = pd.Timestamp(value or datetime.now(timezone.utc))
    if ts.tzinfo is None:
        return ts
    return ts.tz_convert("UTC").tz_localize(None)


def _day_text(value: datetime | pd.Timestamp | date | str) -> str:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value.isoformat()
    return _utc_naive(pd.Timestamp(value)).date().isoformat()


def forward_track_dir(folder: Path | str, track: str) -> Path:
    if track not in FORWARD_ONLY_TRACKS:
        raise ValueError(f"unknown forward track: {track}")
    return Path(folder) / "forward" / track


def forward_wal_path(folder: Path | str, track: str, day: date | str) -> Path:
    return forward_track_dir(folder, track) / f"{_day_text(day)}.jsonl"


def forward_partition_path(folder: Path | str, track: str, day: date | str) -> Path:
    return forward_track_dir(folder, track) / f"{_day_text(day)}.parquet"


def _json_value(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, pd.Timestamp):
        ts = value
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        return ts.isoformat().replace("+00:00", "Z")
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    try:
        out = float(value)
    except (TypeError, ValueError):
        return str(value)
    return out if math.isfinite(out) else None


def _record(track: str, ts: pd.Timestamp, row: pd.Series) -> dict:
    return {
        "wal_schema_version": WAL_SCHEMA_VERSION,
        "execution_schema_version": EXEC_SCHEMA_VERSION,
        "track": track,
        "ts": ts.tz_localize("UTC").isoformat().replace("+00:00", "Z"),
        "values": {str(key): _json_value(value) for key, value in row.items()},
    }


def _parse_record(raw: bytes, *, expected_track: str, path: Path, line_no: int) -> dict:
    try:
        item = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WalCorruptionError(f"invalid WAL JSON {path.name}:{line_no}") from exc
    if item.get("wal_schema_version") != WAL_SCHEMA_VERSION:
        raise WalCorruptionError(f"WAL schema mismatch {path.name}:{line_no}")
    if item.get("execution_schema_version") != EXEC_SCHEMA_VERSION:
        raise WalCorruptionError(f"execution schema mismatch {path.name}:{line_no}")
    if item.get("track") != expected_track or not isinstance(item.get("values"), dict):
        raise WalCorruptionError(f"WAL track/payload mismatch {path.name}:{line_no}")
    try:
        ts = pd.Timestamp(item["ts"])
    except Exception as exc:  # noqa: BLE001
        raise WalCorruptionError(f"invalid WAL timestamp {path.name}:{line_no}") from exc
    if ts.tzinfo is None:
        raise WalCorruptionError(f"WAL timestamp is not UTC-aware {path.name}:{line_no}")
    item["_ts"] = ts.tz_convert("UTC").tz_localize(None)
    return item


def _read_wal_records(path: Path, track: str, *, allow_torn_tail: bool) -> tuple[list[dict], dict]:
    if not path.exists():
        return [], {"path": str(path), "rows": 0, "torn_tail": False}
    raw = path.read_bytes()
    physical = raw.splitlines(keepends=True)
    records: list[dict] = []
    torn_tail = False
    for idx, line in enumerate(physical, start=1):
        body = line.rstrip(b"\r\n")
        if not body:
            continue
        is_last = idx == len(physical)
        try:
            records.append(_parse_record(body, expected_track=track, path=path, line_no=idx))
        except WalCorruptionError:
            if allow_torn_tail and is_last and not raw.endswith((b"\n", b"\r")):
                torn_tail = True
                break
            raise
    return records, {"path": str(path), "rows": len(records), "torn_tail": torn_tail}


def recover_torn_wal_tail(path: Path, track: str) -> dict:
    """Quarantine a partial final line; interior corruption remains fatal."""
    records, report = _read_wal_records(path, track, allow_torn_tail=True)
    if not report["torn_tail"]:
        return report
    raw = path.read_bytes()
    last_newline = max(raw.rfind(b"\n"), raw.rfind(b"\r"))
    good = raw[: last_newline + 1] if last_newline >= 0 else b""
    bad = raw[last_newline + 1 :]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    quarantine = path.with_name(f"{path.name}.corrupt-{stamp}")
    quarantine.write_bytes(bad)
    tmp = path.with_suffix(path.suffix + ".recover.tmp")
    tmp.write_bytes(good)
    tmp.replace(path)
    report.update({"quarantined": str(quarantine), "quarantined_bytes": len(bad)})
    # Prove the retained prefix is still valid before accepting new appends.
    verified, _ = _read_wal_records(path, track, allow_torn_tail=False)
    if len(verified) != len(records):
        raise WalCorruptionError(f"WAL recovery row mismatch: {path}")
    return report


def _record_equal(left: dict, right: dict) -> bool:
    return json.dumps(left, sort_keys=True, separators=(",", ":"), allow_nan=False) == json.dumps(
        right, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )


def append_forward_snapshots(
    folder: Path | str,
    snapshots: dict[str, pd.DataFrame],
    *,
    fsync: bool = True,
) -> dict:
    """Append snapshots losslessly, skipping only byte-equivalent retries."""
    folder = Path(folder)
    result = {"appended": 0, "duplicates_skipped": 0, "tracks": {}}
    for track, frame in snapshots.items():
        if track not in FORWARD_ONLY_TRACKS:
            raise ValueError(f"unknown forward track: {track}")
        if frame is None or frame.empty:
            continue
        if not isinstance(frame.index, pd.DatetimeIndex):
            raise ValueError(f"{track} snapshot index must be DatetimeIndex")
        normalized = frame.copy()
        idx = normalized.index
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        normalized.index = idx
        normalized = normalized.sort_index()
        track_stats = {"appended": 0, "duplicates_skipped": 0, "recoveries": []}
        for ts, row in normalized.iterrows():
            ts = _utc_naive(ts)
            path = forward_wal_path(folder, track, ts.date())
            path.parent.mkdir(parents=True, exist_ok=True)
            recovery = recover_torn_wal_tail(path, track) if path.exists() else None
            if recovery and recovery.get("torn_tail"):
                track_stats["recoveries"].append(recovery)
            records, _ = _read_wal_records(path, track, allow_torn_tail=False)
            item = _record(track, ts, row)
            if records:
                last = records[-1]
                if ts < last["_ts"]:
                    raise WalCorruptionError(f"non-monotonic append for {track}: {ts} < {last['_ts']}")
                if ts == last["_ts"]:
                    comparable = dict(last)
                    comparable.pop("_ts", None)
                    if _record_equal(comparable, item):
                        result["duplicates_skipped"] += 1
                        track_stats["duplicates_skipped"] += 1
                        continue
                    raise WalCorruptionError(f"conflicting duplicate timestamp for {track}: {ts}")
            blob = json.dumps(
                item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8") + b"\n"
            with path.open("ab") as fh:
                fh.write(blob)
                fh.flush()
                if fsync:
                    os.fsync(fh.fileno())
            result["appended"] += 1
            track_stats["appended"] += 1
        result["tracks"][track] = track_stats
    return result


def read_forward_wal(path: Path, track: str, *, allow_torn_tail: bool = False) -> tuple[pd.DataFrame, dict]:
    records, report = _read_wal_records(path, track, allow_torn_tail=allow_torn_tail)
    if not records:
        return pd.DataFrame(columns=_FORWARD_COLUMNS[track]), report
    rows = [item["values"] for item in records]
    index = pd.DatetimeIndex([item["_ts"] for item in records])
    if index.duplicated().any():
        raise WalCorruptionError(f"duplicate timestamps inside WAL: {path}")
    frame = pd.DataFrame(rows, index=index)
    for column in _FORWARD_COLUMNS[track]:
        if column not in frame.columns:
            frame[column] = float("nan")
    frame = frame[list(_FORWARD_COLUMNS[track])]
    report["content_sha256"] = dataframe_content_hash(frame)
    return frame, report


def compact_closed_forward_wals(
    folder: Path | str,
    *,
    now: datetime | pd.Timestamp | None = None,
) -> list[dict]:
    """Compact ended UTC days and remove WAL only after verified atomic publish."""
    folder = Path(folder)
    current_day = _utc_naive(now).date()
    reports: list[dict] = []
    for track in FORWARD_ONLY_TRACKS:
        track_dir = forward_track_dir(folder, track)
        if not track_dir.exists():
            continue
        for wal in sorted(track_dir.glob("????-??-??.jsonl")):
            try:
                wal_day = date.fromisoformat(wal.stem)
            except ValueError:
                continue
            if wal_day >= current_day:
                continue
            recovery = recover_torn_wal_tail(wal, track)
            frame, wal_report = read_forward_wal(wal, track)
            target = forward_partition_path(folder, track, wal_day)
            old = pd.read_parquet(target) if target.exists() else None
            if old is not None:
                overlap = old.index.intersection(frame.index)
                if len(overlap) and dataframe_content_hash(old.loc[overlap]) != dataframe_content_hash(frame.loc[overlap]):
                    raise WalCorruptionError(f"conflicting parquet/WAL recovery overlap: {target}")
            combined = frame if old is None else pd.concat([old, frame])
            duplicates = int(combined.index.duplicated().sum())
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
            _atomic_write_parquet(target, combined)
            verified = pd.read_parquet(target)
            if len(verified) != len(combined) or dataframe_content_hash(verified) != dataframe_content_hash(combined):
                raise WalCorruptionError(f"parquet read-back mismatch: {target}")
            wal.unlink()
            reports.append({
                "track": track,
                "day": wal_day.isoformat(),
                "rows": int(len(verified)),
                "duplicates_during_recovery": duplicates,
                "content_sha256": dataframe_content_hash(verified),
                "parquet": str(target),
                "wal": wal_report,
                "recovery": recovery,
            })
    return reports


def load_forward_frames(
    folder: Path | str,
    *,
    allow_torn_tail: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, list[dict]]]:
    """Load immutable partitions plus the active WAL without modifying disk."""
    folder = Path(folder)
    frames: dict[str, pd.DataFrame] = {}
    reports: dict[str, list[dict]] = {}
    for track in FORWARD_ONLY_TRACKS:
        pieces: list[pd.DataFrame] = []
        track_reports: list[dict] = []
        legacy = folder / f"{track}.parquet"
        if legacy.exists():
            pieces.append(pd.read_parquet(legacy))
            track_reports.append({"kind": "legacy", "path": str(legacy)})
        track_dir = forward_track_dir(folder, track)
        if track_dir.exists():
            for path in sorted(track_dir.glob("*.jsonl.corrupt-*")):
                track_reports.append({
                    "kind": "quarantine",
                    "path": str(path),
                    "bytes": path.stat().st_size,
                })
            for path in sorted(track_dir.glob("????-??-??.parquet")):
                pieces.append(pd.read_parquet(path))
                track_reports.append({"kind": "partition", "path": str(path)})
            for path in sorted(track_dir.glob("????-??-??.jsonl")):
                frame, report = read_forward_wal(path, track, allow_torn_tail=allow_torn_tail)
                if report.get("torn_tail") and not allow_torn_tail:
                    raise WalCorruptionError(f"torn WAL tail: {path}")
                pieces.append(frame)
                track_reports.append({"kind": "wal", **report})
        if pieces:
            combined = pd.concat(pieces).sort_index()
            if combined.index.duplicated().any():
                raise WalCorruptionError(f"duplicate timestamps across {track} partitions")
            frames[track] = combined
        else:
            frames[track] = pd.DataFrame(columns=_FORWARD_COLUMNS[track])
        reports[track] = track_reports
    return frames, reports


def load_required_frames(folder: Path | str) -> dict[str, dict[str, pd.DataFrame]]:
    folder = Path(folder)
    result: dict[str, dict[str, pd.DataFrame]] = {track: {} for track in REQUIRED_EXEC_TRACKS}
    for track in REQUIRED_EXEC_TRACKS:
        for tf in EXEC_TIMEFRAMES:
            path = folder / f"{track}_{tf}.parquet"
            result[track][tf] = pd.read_parquet(path) if path.exists() else pd.DataFrame(columns=_COLS)
    return result


def refresh_execution_manifest(symbol: str, folder: Path | str) -> dict:
    required = load_required_frames(folder)
    forward, storage_reports = load_forward_frames(folder)
    manifest = build_execution_manifest(
        symbol,
        trade_frames=required["trade_ohlcv"],
        mark_frames=required["mark"],
        index_frames=required["index"],
        forward_frames=forward,
    )
    manifest["storage"] = {
        "mode": "daily_jsonl_wal_plus_parquet_v1",
        "forward_sources": storage_reports,
    }
    _atomic_write_json(Path(folder) / "exec_manifest.json", manifest)
    return manifest


def _state_path(folder: Path | str) -> Path:
    return Path(folder) / "resident_state.json"


def load_resident_state(folder: Path | str, *, now=None) -> dict:
    path = _state_path(folder)
    today = _day_text(_utc_naive(now))
    if path.exists():
        state = json.loads(path.read_text(encoding="utf-8"))
    else:
        state = {}
    if state.get("schema_version") != RESIDENT_STATE_VERSION or state.get("utc_day") != today:
        state = {
            "schema_version": RESIDENT_STATE_VERSION,
            "utc_day": today,
            "public_calls": 0,
            "last_snapshot_ts": None,
            "last_required_refresh_ts": None,
            "last_manifest_refresh_ts": None,
            "consecutive_endpoint_failures": 0,
        }
    return state


def save_resident_state(folder: Path | str, state: dict) -> None:
    _atomic_write_json(_state_path(folder), state)


def consume_public_call_budget(
    folder: Path | str,
    calls: int,
    *,
    limit: int = DEFAULT_MAX_PUBLIC_CALLS_PER_DAY,
    now=None,
) -> dict:
    if calls <= 0 or limit <= 0:
        raise ValueError("calls and limit must be positive")
    state = load_resident_state(folder, now=now)
    proposed = int(state["public_calls"]) + int(calls)
    if proposed > limit:
        raise RequestBudgetExceeded(
            f"daily public-call budget exhausted: {state['public_calls']}+{calls}>{limit}"
        )
    state["public_calls"] = proposed
    save_resident_state(folder, state)
    return state


def task_due(state: dict, key: str, interval_seconds: int, *, now=None) -> bool:
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")
    raw = state.get(key)
    if not raw:
        return True
    last = pd.Timestamp(raw)
    if last.tzinfo is None:
        raise ValueError(f"resident state {key} is not timezone-aware")
    current = pd.Timestamp(now or datetime.now(timezone.utc))
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    return (current - last.tz_convert("UTC")).total_seconds() >= interval_seconds


def collect_forward_cycle(
    symbol: str,
    *,
    folder: Path | str,
    exchange,
    now=None,
    max_public_calls_per_day: int = DEFAULT_MAX_PUBLIC_CALLS_PER_DAY,
) -> dict:
    """One bounded public snapshot cycle; no retries and no account endpoints."""
    current = pd.Timestamp(now or datetime.now(timezone.utc))
    consume_public_call_budget(
        folder, FORWARD_CALLS_PER_CYCLE, limit=max_public_calls_per_day, now=current,
    )
    snapshots = capture_forward_snapshots(symbol, exchange=exchange, captured_at=current)
    appended = append_forward_snapshots(folder, snapshots)
    compacted = compact_closed_forward_wals(folder, now=current)
    latency = snapshots.get("capture_latency")
    errors = int(latency.iloc[-1]["error_count"]) if latency is not None and not latency.empty else 3
    state = load_resident_state(folder, now=current)
    state["last_snapshot_ts"] = current.tz_convert("UTC").isoformat() if current.tzinfo else current.tz_localize("UTC").isoformat()
    state["consecutive_endpoint_failures"] = (
        int(state.get("consecutive_endpoint_failures", 0)) + 1 if errors == 3 else 0
    )
    save_resident_state(folder, state)
    return {
        "symbol": symbol,
        "captured_at": state["last_snapshot_ts"],
        "endpoint_errors": errors,
        "append": appended,
        "compacted": compacted,
        "public_calls_today": state["public_calls"],
        "public_call_limit": max_public_calls_per_day,
    }
