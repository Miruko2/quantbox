"""Read-only web projection for the latest immutable crypto radar report."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from quantbox.market.crypto_radar import CryptoRadarError, read_latest_report
from quantbox.paths import REPORTS_DIR


RADAR_STALE_MINUTES = 120


def _base(status: str) -> dict:
    return {
        "schema_version": 1,
        "status": status,
        "run_status": status,
        "generated_at": None,
        "signal_bar_close": None,
        "age_minutes": None,
        "config_sha256": None,
        "universe_sha256": None,
        "report_sha256": None,
        "universe": {"selected_count": 0, "candidate_count": 0, "liquid_count": 0},
        "coverage": {
            "selected_symbols": 0,
            "ohlcv_usable": 0,
            "ohlcv_failed_or_insufficient": 0,
            "funding_available": 0,
            "open_interest_available": 0,
            "complete_ratio": 0.0,
        },
        "request_budget": {"limit": 0, "used": 0, "remaining": 0, "failed_calls": 0},
        "rows": [],
        "warnings": [],
        "errors": [],
        "public_market_data_only": True,
        "account_access": False,
        "order_entry": False,
        "automatic_parameter_search": False,
        "semantics": {"label": "只读行情观察，不构成交易建议"},
    }


def crypto_radar_status(
    *,
    reports_root: Path | str = REPORTS_DIR,
    now: datetime | None = None,
) -> dict:
    """Return latest verified radar state; never reaches the network or writes files."""
    try:
        report = read_latest_report(reports_root=reports_root)
    except CryptoRadarError as exc:
        payload = _base("invalid")
        payload["errors"] = [str(exc)]
        return payload
    if report is None:
        return _base("absent")
    payload = {**_base(str(report.get("status") or "invalid")), **report}
    payload["run_status"] = str(report.get("status") or "invalid")
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    try:
        generated = datetime.fromisoformat(str(report["generated_at"]).replace("Z", "+00:00"))
        age = max((current - generated).total_seconds() / 60, 0.0)
        payload["age_minutes"] = round(age, 1)
        if age > RADAR_STALE_MINUTES and payload["status"] not in {"failed", "invalid"}:
            payload["status"] = "stale"
            payload["warnings"] = sorted(set(payload.get("warnings", [])) | {"latest_report_stale"})
    except (KeyError, TypeError, ValueError):
        payload["status"] = "invalid"
        payload["errors"] = sorted(set(payload.get("errors", [])) | {"invalid_generated_at"})
    return payload
