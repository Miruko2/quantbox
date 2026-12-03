"""Production A-share observation outcome tracking (S3.1).

This is the deterministic second stage of the daily A-share cycle.  It reads
already-published ``screen_*.json`` reports, materialises immutable pending or
matured T+5/T+20 outcome snapshots, and rebuilds the aggregate only when every
report succeeds.  It never changes the screener configuration, trains a model,
reads an account, or creates orders.

Tracking has its own status artifact.  A failure is visible and fail-closed but
must never invalidate the observation artifact that was published first.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from quantbox.core.cost_model import fee_model_from_config
from quantbox.core.models import Market
from quantbox.data import ashare
from quantbox.data.store import DataStore
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.research.track_record import (
    TrackRecord,
    aggregate_outcomes,
    compute_outcome_artifact,
    current_outcome_artifact_path,
)

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,
)

TRACKING_STATUS_NAME = "ashare_tracking_status.json"
TRACKING_STATUS_KIND = "ashare-tracking-status"
TRACKING_SCHEMA_VERSION = 1
def _atomic_write_json(path: Path, payload: dict) -> None:
    if path.is_symlink():
        raise RuntimeError(f"refusing to replace symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.is_symlink():
        raise RuntimeError(f"refusing to write through symlink: {tmp}")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _normalise_calendar(value: object) -> pd.DatetimeIndex:
    try:
        idx = pd.DatetimeIndex(value)
    except (TypeError, ValueError):
        return pd.DatetimeIndex([])
    return idx.dropna().normalize().sort_values().unique()


def _calendar_day_after(calendar: pd.DatetimeIndex, anchor: str, n: int) -> str | None:
    future = calendar[calendar > pd.Timestamp(anchor)]
    if len(future) < n:
        return None
    return future[n - 1].strftime("%Y-%m-%d")


def _report_symbols(report: dict) -> list[str]:
    symbols: list[str] = []
    tracks = report.get("tracks") or {}
    for track in tracks.values():
        if not isinstance(track, dict):
            continue
        for row in (track.get("rows") or [])[:10]:
            if isinstance(row, dict) and row.get("symbol"):
                symbols.append(str(row["symbol"]))
    if not symbols:
        for row in (report.get("picks") or [])[:10]:
            if isinstance(row, dict) and row.get("symbol"):
                symbols.append(str(row["symbol"]))
    return list(dict.fromkeys(symbols))


def _refresh_due_histories(
    tracker: TrackRecord,
    report: dict,
    calendar: pd.DatetimeIndex,
    evaluation_as_of: str,
    used: int,
) -> int:
    """Refresh only reports whose entry/T+5/T+20 price is now due.

    The screener refreshes its current candidate pool, but a stock selected 20
    sessions ago may no longer be in that pool.  Without this bounded refresh,
    a stale local parquet would be mislabelled as a suspension.  The shared
    ``fetch_budget`` is intentionally small; repeated timer attempts skip
    already-current files and continue the remaining reports.
    """
    signal_date = str(report.get("date") or "")
    if not signal_date:
        return used
    entry_day = _calendar_day_after(calendar, signal_date, 1)
    if entry_day is None:
        return used
    due_dates = [entry_day]
    for horizon in (5, 20):
        day = _calendar_day_after(calendar, entry_day, horizon)
        if day is not None:
            due_dates.append(day)
    due_dates = [day for day in due_dates if day <= evaluation_as_of]
    if not due_dates:
        return used

    for symbol in _report_symbols(report):
        cached = tracker.store.load(Market.ASHARE, symbol, "1d")
        cached_index = (
            pd.DatetimeIndex(cached.index).normalize()
            if cached is not None and not cached.empty
            else pd.DatetimeIndex([])
        )
        if all(pd.Timestamp(day) in cached_index for day in due_dates):
            continue
        if used >= tracker.fetch_budget:
            raise RuntimeError(
                f"history refresh budget exhausted ({tracker.fetch_budget}) before {symbol}"
            )
        tracker.store.update(
            Market.ASHARE,
            symbol,
            "1d",
            start=datetime.now() - timedelta(days=500),
        )
        used += 1
    return used


def run_ashare_tracking(
    *,
    evaluation_as_of: str,
    config_path: Path | str,
    reports_root: Path | str = REPORTS_DIR,
    data_root: Path | str = DATA_DIR,
    now: datetime | None = None,
    force: bool = False,
    fetch_index_fn: Callable[..., pd.DataFrame] | None = None,
    fetch_calendar_fn: Callable[[], pd.DatetimeIndex] | None = None,
    tracker: TrackRecord | None = None,
) -> dict:
    """Materialise the daily immutable tracking snapshot and status.

    ``evaluation_as_of`` is the latest confirmed closed A-share session, not
    the host's local date.  The index price frame is truncated to that date;
    the separate published trading calendar is used only to name future due
    sessions for pending records.
    """
    started = now or datetime.now(timezone.utc)
    if started.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    started_utc = started.astimezone(timezone.utc)
    run_id = uuid.uuid4().hex[:16]
    reports_root = Path(reports_root)
    status_path = reports_root / "automation" / TRACKING_STATUS_NAME

    def finish(
        status: str,
        *,
        stage: str,
        reason: str | None = None,
        counts: dict | None = None,
        errors: list[str] | None = None,
        aggregate: dict | None = None,
    ) -> dict:
        payload = {
            "schema_version": TRACKING_SCHEMA_VERSION,
            "kind": TRACKING_STATUS_KIND,
            "run_id": run_id,
            "evaluation_as_of": evaluation_as_of,
            "status": status,
            "stage": stage,
            "reason": reason,
            "started_at": started_utc.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "counts": counts or {"reports": 0, "created": 0, "reused": 0, "failed": 0},
            "errors": errors or [],
            "aggregate": aggregate,
            "public_market_data_only": True,
            "account_access": False,
            "order_entry": False,
        }
        _atomic_write_json(status_path, payload)
        return payload

    try:
        as_of_ts = pd.Timestamp(evaluation_as_of).normalize()
    except (TypeError, ValueError) as exc:
        return finish("failed", stage="validate_date", reason=f"invalid evaluation_as_of: {exc}")
    if as_of_ts.strftime("%Y-%m-%d") != evaluation_as_of:
        return finish("failed", stage="validate_date", reason="evaluation_as_of must be YYYY-MM-DD")

    try:
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        fees = fee_model_from_config(cfg["cost_model"])
    except Exception as exc:  # noqa: BLE001 - status must record config failure
        return finish("failed", stage="load_config", reason=f"{type(exc).__name__}: {exc}")

    files = sorted(reports_root.glob("screen_*.json"))
    if not files:
        return finish("skipped_no_reports", stage="discover_reports", reason="no screen reports")

    index_fetcher = fetch_index_fn or ashare.fetch_index_daily
    calendar_fetcher = fetch_calendar_fn or ashare.fetch_ashare_trade_dates
    try:
        idx_df = index_fetcher("sh000300", bars=400)
    except Exception as exc:  # noqa: BLE001
        return finish("failed", stage="fetch_index", reason=f"{type(exc).__name__}: {exc}")
    if idx_df is None or idx_df.empty:
        return finish("failed", stage="fetch_index", reason="CSI300 index returned empty")
    index_close = idx_df["close"] if "close" in idx_df.columns else idx_df.iloc[:, 0]
    index_close = index_close.copy()
    index_close.index = pd.to_datetime(index_close.index).normalize()
    index_close = index_close[~index_close.index.duplicated(keep="last")].sort_index()
    index_close = index_close[index_close.index <= as_of_ts]
    if index_close.empty or index_close.index[-1].strftime("%Y-%m-%d") != evaluation_as_of:
        latest = index_close.index[-1].strftime("%Y-%m-%d") if len(index_close) else "empty"
        return finish(
            "failed", stage="fetch_index",
            reason=f"CSI300 latest closed bar {latest} != evaluation_as_of {evaluation_as_of}",
        )

    try:
        calendar = _normalise_calendar(calendar_fetcher())
    except Exception as exc:  # noqa: BLE001
        return finish("failed", stage="fetch_calendar", reason=f"{type(exc).__name__}: {exc}")
    if len(calendar) == 0 or calendar[-1] <= as_of_ts:
        latest = calendar[-1].strftime("%Y-%m-%d") if len(calendar) else "empty"
        return finish(
            "failed", stage="fetch_calendar",
            reason=f"trade calendar lacks future sessions (latest={latest})",
        )

    tracker = tracker or TrackRecord(
        store=DataStore(root=data_root), verbose=False, fees=fees,
    )
    counts = {"reports": len(files), "created": 0, "reused": 0, "failed": 0}
    errors: list[str] = []
    refresh_used = 0
    for report_path in files:
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report_sha = hashlib.sha256(_canonical_bytes(report)).hexdigest()
            current_path = current_outcome_artifact_path(
                reports_root, report_sha, evaluation_as_of,
            )
            if force or current_path is None:
                refresh_used = _refresh_due_histories(
                    tracker, report, calendar, evaluation_as_of, refresh_used,
                )
            result = compute_outcome_artifact(
                tracker,
                report,
                report_sha,
                evaluation_as_of,
                index_close,
                reports_root,
                trading_calendar=calendar,
                force=force,
            )
            if result.get("idempotent_reuse"):
                counts["reused"] += 1
            else:
                counts["created"] += 1
        except Exception as exc:  # noqa: BLE001 - isolate each immutable report
            counts["failed"] += 1
            errors.append(f"{report_path.name}: {type(exc).__name__}: {exc}")

    if counts["failed"]:
        # Preserve the last-good aggregate.  Successfully written immutable
        # artifacts remain available for diagnosis and a later idempotent retry.
        state = "failed" if counts["created"] + counts["reused"] == 0 else "partial_failure"
        return finish(
            state,
            stage="materialize_outcomes",
            reason=f"{counts['failed']} report(s) failed; last-good aggregate preserved",
            counts=counts,
            errors=errors,
        )

    try:
        aggregate = aggregate_outcomes(reports_root, evaluation_as_of)
    except Exception as exc:  # noqa: BLE001
        return finish(
            "failed", stage="aggregate",
            reason=f"{type(exc).__name__}: {exc}", counts=counts,
        )

    aggregate_note = {
        "evaluation_as_of": aggregate.get("evaluation_as_of"),
        "n_outcomes": aggregate.get("n_outcomes"),
        "inconclusive_small_sample": aggregate.get("inconclusive_small_sample"),
        "track_record_sha256": hashlib.sha256(_canonical_bytes(aggregate)).hexdigest(),
        "history_refreshes": refresh_used,
    }
    return finish("ok", stage="complete", counts=counts, aggregate=aggregate_note)
