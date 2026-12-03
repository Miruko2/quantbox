"""Read-only crypto execution-data maturity summary for the dashboard.

This module intentionally performs only lightweight reads of exec_manifest.json
and resident_state.json.  The daily ``perp-data exec-audit`` remains the
authoritative full-disk rehash; a frequently refreshed web page must not reload
all Parquet/WAL data on a small VPS.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from quantbox.data.execution_resident import (
    DEFAULT_MAX_PUBLIC_CALLS_PER_DAY,
    FORWARD_CALLS_PER_CYCLE,
    RESIDENT_STATE_VERSION,
)
from quantbox.data.execution_track import (
    EXEC_TIMEFRAMES,
    FORWARD_ONLY_TRACKS,
    MIN_COMPLETE_DAYS,
    REQUIRED_EXEC_TRACKS,
    TRACK_STRUCTURAL_ONLY,
    derive_data_sufficiency,
    exec_dir,
)
from quantbox.paths import DATA_DIR


DEFAULT_SYMBOLS = ("BTC/USDT", "ETH/USDT")
COLLECTOR_STALE_SECONDS = 180


def _utc_now(value: datetime | None = None) -> datetime:
    current = value or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return current.astimezone(timezone.utc)


def _parse_timestamp(value: object) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def _read_json_object(path: Path) -> tuple[dict | None, str | None]:
    if not path.exists():
        return None, None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        # Do not expose absolute server paths through the dashboard API.
        return None, f"{type(exc).__name__}: cannot read {path.name}"
    if not isinstance(value, dict):
        return None, "root JSON value is not an object"
    return value, None


def _safe_int(value: object, default: int = 0) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError, OverflowError):
        return default


def _track_summary(track: str, timeframe: str | None, entry: dict | None) -> dict:
    item = entry if isinstance(entry, dict) else {}
    audit = item.get("audit") if isinstance(item.get("audit"), dict) else {}
    return {
        "track": track,
        "timeframe": timeframe,
        "status": item.get("status", "MISSING"),
        "rows": _safe_int(item.get("rows")),
        "complete_days": _safe_int(item.get("complete_days")),
        "last_update": item.get("last_update"),
        "source": item.get("source"),
        "audit_passed": bool(audit.get("passed")),
        "audit_reason": audit.get("reason"),
        "storage_mode": "forward_only" if item.get("forward_only") else "historical_backfill",
    }


def _collector_state(state: dict | None, error: str | None, *, now: datetime) -> dict:
    if error:
        return {
            "status": "ERROR",
            "state_found": True,
            "state_error": error,
            "last_snapshot_ts": None,
            "snapshot_age_seconds": None,
            "public_calls_today": 0,
            "public_call_limit": DEFAULT_MAX_PUBLIC_CALLS_PER_DAY,
            "public_calls_remaining": DEFAULT_MAX_PUBLIC_CALLS_PER_DAY,
            "consecutive_endpoint_failures": None,
            "last_required_refresh_ts": None,
            "last_manifest_refresh_ts": None,
        }
    if state is None:
        return {
            "status": "NOT_STARTED",
            "state_found": False,
            "state_error": None,
            "last_snapshot_ts": None,
            "snapshot_age_seconds": None,
            "public_calls_today": 0,
            "public_call_limit": DEFAULT_MAX_PUBLIC_CALLS_PER_DAY,
            "public_calls_remaining": DEFAULT_MAX_PUBLIC_CALLS_PER_DAY,
            "consecutive_endpoint_failures": 0,
            "last_required_refresh_ts": None,
            "last_manifest_refresh_ts": None,
        }

    validation_errors: list[str] = []
    if state.get("schema_version") != RESIDENT_STATE_VERSION:
        validation_errors.append(
            f"resident schema mismatch: {state.get('schema_version')}"
        )
    raw_calls = state.get("public_calls", 0)
    if isinstance(raw_calls, bool) or not isinstance(raw_calls, int) or raw_calls < 0:
        validation_errors.append("public_calls must be a non-negative integer")
        raw_calls = 0
    elif raw_calls > DEFAULT_MAX_PUBLIC_CALLS_PER_DAY:
        validation_errors.append("public_calls exceeds the frozen daily budget")
    raw_failures = state.get("consecutive_endpoint_failures", 0)
    if isinstance(raw_failures, bool) or not isinstance(raw_failures, int) or raw_failures < 0:
        validation_errors.append(
            "consecutive_endpoint_failures must be a non-negative integer"
        )
        raw_failures = 0
    state_day = str(state.get("utc_day") or "")
    today = now.date().isoformat()
    calls_today = raw_calls if state_day == today else 0

    raw_snapshot = state.get("last_snapshot_ts")
    last_snapshot = _parse_timestamp(raw_snapshot)
    age: float | None = None
    if validation_errors:
        status = "ERROR"
        state_error = "; ".join(validation_errors)
    elif raw_snapshot and last_snapshot is None:
        status = "ERROR"
        state_error = "last_snapshot_ts is not timezone-aware ISO-8601"
    elif last_snapshot is None:
        status = "NOT_STARTED"
        state_error = None
    else:
        age = (now - last_snapshot).total_seconds()
        if age < -5:
            status = "CLOCK_SKEW"
        elif age <= COLLECTOR_STALE_SECONDS:
            if calls_today + FORWARD_CALLS_PER_CYCLE > DEFAULT_MAX_PUBLIC_CALLS_PER_DAY:
                status = "BUDGET_EXHAUSTED"
            elif raw_failures > 0:
                status = "DEGRADED"
            else:
                status = "ONLINE"
        else:
            status = "STALE"
        state_error = None

    return {
        "status": status,
        "state_found": True,
        "state_error": state_error,
        "state_utc_day": state_day or None,
        "last_snapshot_ts": raw_snapshot,
        "snapshot_age_seconds": round(age, 3) if age is not None else None,
        "public_calls_today": calls_today,
        "public_call_limit": DEFAULT_MAX_PUBLIC_CALLS_PER_DAY,
        "public_calls_remaining": max(
            0, DEFAULT_MAX_PUBLIC_CALLS_PER_DAY - calls_today,
        ),
        "consecutive_endpoint_failures": raw_failures,
        "last_required_refresh_ts": state.get("last_required_refresh_ts"),
        "last_manifest_refresh_ts": state.get("last_manifest_refresh_ts"),
    }


def crypto_symbol_maturity(
    symbol: str,
    *,
    root: Path | str = DATA_DIR,
    exchange_id: str = "okx",
    now: datetime | None = None,
) -> dict:
    """Build one fail-closed symbol summary without network or filesystem writes."""
    current = _utc_now(now)
    folder = exec_dir(symbol, root=root, exchange_id=exchange_id)
    manifest, manifest_error = _read_json_object(folder / "exec_manifest.json")
    state, state_error = _read_json_object(folder / "resident_state.json")
    collector = _collector_state(state, state_error, now=current)

    required_rows: list[dict] = []
    forward_rows: list[dict] = []
    reasons: list[str] = []
    manifest_structure_error: str | None = None
    sufficiency = {
        "sufficient": False,
        "complete_days": 0,
        "spread_complete_days": 0,
        "deployability_cap": TRACK_STRUCTURAL_ONLY,
        "reasons": ["无 exec_manifest.json（尚未采集）"],
        "execution_data_hash": None,
        "hash_matches": False,
        "protocol_ok": False,
    }

    if manifest_error:
        reasons.append(f"manifest 损坏: {manifest_error}")
        sufficiency["reasons"] = list(reasons)
    elif manifest is not None:
        try:
            sufficiency = derive_data_sufficiency(manifest)
        except (AttributeError, TypeError, ValueError, KeyError, OverflowError) as exc:
            manifest_structure_error = f"{type(exc).__name__}: {exc}"
            reasons.append(f"manifest 结构不可审计: {manifest_structure_error}")
            sufficiency["reasons"] = list(reasons)
        required = manifest.get("required_tracks") if isinstance(manifest.get("required_tracks"), dict) else {}
        for track in REQUIRED_EXEC_TRACKS:
            per_tf = required.get(track) if isinstance(required.get(track), dict) else {}
            for timeframe in EXEC_TIMEFRAMES:
                required_rows.append(_track_summary(track, timeframe, per_tf.get(timeframe)))
        forward = manifest.get("forward_only_tracks") if isinstance(manifest.get("forward_only_tracks"), dict) else {}
        for track in FORWARD_ONLY_TRACKS:
            forward_rows.append(_track_summary(track, None, forward.get(track)))
        reasons.extend(str(reason) for reason in sufficiency.get("reasons") or [])
    else:
        reasons.extend(sufficiency["reasons"])

    if collector.get("state_error"):
        reasons.insert(0, f"resident state 损坏: {collector['state_error']}")
    elif collector["status"] == "STALE":
        reasons.insert(0, f"采集心跳超过 {COLLECTOR_STALE_SECONDS} 秒")
    elif collector["status"] == "CLOCK_SKEW":
        reasons.insert(0, "采集心跳来自未来，服务器时钟可能漂移")
    elif collector["status"] == "BUDGET_EXHAUSTED":
        reasons.insert(0, "当日公开请求预算不足以执行下一轮采集")
    elif collector["status"] == "DEGRADED":
        reasons.insert(0, "公开行情端点连续整轮失败，采集器处于降级状态")

    required_days = _safe_int(sufficiency.get("complete_days"))
    spread_days = _safe_int(sufficiency.get("spread_complete_days"))
    effective_days = min(required_days, spread_days)
    manifest_sufficient = bool(sufficiency.get("sufficient"))
    if (
        manifest_error
        or manifest_structure_error
        or collector["status"] == "ERROR"
    ):
        status = "ERROR"
    elif collector["status"] in (
        "STALE", "CLOCK_SKEW", "BUDGET_EXHAUSTED", "DEGRADED",
    ):
        status = collector["status"]
    elif manifest_sufficient and collector["status"] == "ONLINE":
        status = "MANIFEST_READY_PENDING_DEEP_AUDIT"
    elif collector["status"] == "ONLINE":
        status = "COLLECTING"
    else:
        status = "NOT_STARTED"

    return {
        "symbol": symbol,
        "status": status,
        "folder_found": folder.exists(),
        "manifest_found": manifest is not None,
        "manifest_error": manifest_error,
        "manifest_structure_error": manifest_structure_error,
        "manifest_captured_at": manifest.get("captured_at") if manifest else None,
        "execution_data_hash": sufficiency.get("execution_data_hash"),
        "manifest_hash_matches": bool(sufficiency.get("hash_matches")),
        "protocol_ok": bool(sufficiency.get("protocol_ok")),
        "collector": collector,
        "required_tracks": required_rows,
        "forward_tracks": forward_rows,
        "required_complete_days": required_days,
        "spread_complete_days": spread_days,
        "effective_complete_days": effective_days,
        "days_required": MIN_COMPLETE_DAYS,
        "days_remaining": max(0, MIN_COMPLETE_DAYS - effective_days),
        "manifest_sufficient_for_evaluation": manifest_sufficient,
        # The dashboard never performs the authoritative disk rehash, so it
        # must not lift the cap even when the manifest-only gate is mature.
        "deployability_cap": TRACK_STRUCTURAL_ONLY,
        "reasons": reasons,
        "deep_disk_audit": "NOT_PERSISTED_DAILY_EXEC_AUDIT",
        "leverage_gates": {
            "5x": "PENDING_DEEP_AUDIT" if manifest_sufficient else "LOCKED_DATA",
            "10x": "LOCKED_HIGH_RESOLUTION_VALIDATION",
            "20x": "LOCKED_HIGH_RESOLUTION_VALIDATION",
        },
    }


def crypto_maturity_summary(
    symbols: Iterable[str] = DEFAULT_SYMBOLS,
    *,
    root: Path | str = DATA_DIR,
    exchange_id: str = "okx",
    now: datetime | None = None,
) -> dict:
    """Aggregate the fixed public-data collection universe, fail-closed."""
    current = _utc_now(now)
    rows = [
        crypto_symbol_maturity(
            symbol, root=root, exchange_id=exchange_id, now=current,
        )
        for symbol in symbols
    ]
    online = sum(1 for row in rows if row["collector"]["status"] == "ONLINE")
    errors = sum(1 for row in rows if row["status"] == "ERROR")
    effective_days = min((row["effective_complete_days"] for row in rows), default=0)
    all_manifest_sufficient = bool(
        rows and all(row["manifest_sufficient_for_evaluation"] for row in rows)
    )
    if errors:
        status = "ERROR"
    elif all_manifest_sufficient and online == len(rows) and rows:
        status = "MANIFEST_READY_PENDING_DEEP_AUDIT"
    elif online == len(rows) and rows:
        status = "COLLECTING"
    elif any(row["collector"]["status"] == "BUDGET_EXHAUSTED" for row in rows):
        status = "BUDGET_EXHAUSTED"
    elif online:
        status = "DEGRADED"
    elif any(row["collector"]["status"] == "DEGRADED" for row in rows):
        status = "DEGRADED"
    elif any(row["collector"]["status"] in ("STALE", "CLOCK_SKEW") for row in rows):
        status = "STALE"
    else:
        status = "NOT_STARTED"
    return {
        "as_of": current.isoformat(),
        "status": status,
        "public_market_data_only": True,
        "account_access": False,
        "order_entry": False,
        "symbols_expected": len(rows),
        "symbols_online": online,
        "symbols": rows,
        "effective_complete_days": effective_days,
        "days_required": MIN_COMPLETE_DAYS,
        "days_remaining": max(0, MIN_COMPLETE_DAYS - effective_days),
        "all_manifest_sufficient_for_evaluation": all_manifest_sufficient,
        "all_data_sufficient_for_evaluation": False,
        "alpha_evaluation": "OUT_OF_SCOPE",
        "trade_permission": "NONE",
        "audit_scope": "lightweight_manifest_and_heartbeat",
        "note": (
            "数据满90日只允许进入5x执行质量评估，不证明alpha；"
            "10x/20x仍需更高分辨率独立验证，当前禁止交易。"
        ),
    }
