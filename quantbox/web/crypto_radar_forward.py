"""Read-only projection of immutable crypto radar forward outcomes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from quantbox.market.crypto_radar_forward import (
    CryptoRadarForwardError,
    load_forward_config,
    read_forward_summary,
)
from quantbox.paths import REPORTS_DIR


FORWARD_STALE_MINUTES = 120


def _base(status: str) -> dict:
    config, config_sha = load_forward_config()
    return {
        "schema_version": 1,
        "status": status,
        "run_status": status,
        "generated_at": None,
        "age_minutes": None,
        "forward_config_sha256": config_sha,
        "summary_sha256": None,
        "protocol_version": config["protocol_version"],
        "horizons_hours": config["horizons_hours"],
        "cost_model": config["cost_model"],
        "ledger": {
            "kind": "immutable_event_artifacts",
            "events": 0,
            "starting_events": 0,
            "watch_events": 0,
            "starting_episode_starts": 0,
            "signal_time_clusters": 0,
            "calendar_days": 0,
            "first_signal_close": None,
            "last_signal_close": None,
            "span_hours": 0.0,
        },
        "outcomes": {"artifacts": 0, "mature": 0, "missing_data": 0, "pending": 0},
        "maturity": {
            "status": "not_started",
            "gates": {
                "pipeline_health_48h": False,
                "preliminary": False,
                "formal": False,
                "preferred": False,
            },
            "requirements": config["maturity"],
            "calendar_days": 0,
            "starting_episode_starts": 0,
            "alpha_validated": False,
            "conclusion": None,
        },
        "per_horizon": {},
        "recent_events": [],
        "refresh": {},
        "reliability": {
            "status": "unknown",
            "artifact_count_consistent": False,
            "expected_outcomes": 0,
            "accounted_outcomes": 0,
            "overdue_pending": 0,
            "source_signal_age_hours": None,
            "max_source_lag_hours": 2.0,
            "permanent_missing": 0,
            "permanent_missing_actionable": 0,
            "permanent_missing_market_unavailable": 0,
            "market_unavailable_symbols": [],
            "market_unavailable_trusted": True,
            "refresh_failed_symbols": 0,
            "refresh_deferred_symbols": 0,
            "alerts": [],
        },
        "errors": [],
        "warnings": [],
        "semantics": config["semantics"],
        "observation_only": True,
        "automatic_parameter_search": False,
        "alpha_validated": False,
        "champion_promotion": False,
        "account_access": False,
        "order_entry": False,
    }


def crypto_radar_forward_status(
    *,
    reports_root: Path | str = REPORTS_DIR,
    now: datetime | None = None,
) -> dict:
    """Return a verified summary; never reaches the network or writes files."""
    try:
        summary = read_forward_summary(reports_root)
    except CryptoRadarForwardError as exc:
        payload = _base("invalid")
        payload["errors"] = [str(exc)]
        return payload
    if summary is None:
        return _base("absent")
    base = _base(str(summary.get("status") or "invalid"))
    payload = {**base, **summary}
    payload["run_status"] = str(summary.get("status") or "invalid")
    if summary.get("forward_config_sha256") != base["forward_config_sha256"]:
        payload["status"] = "invalid"
        payload["errors"] = sorted(
            set(payload.get("errors", [])) | {"forward_config_binding_mismatch"}
        )
        return payload
    if "reliability" not in summary:
        payload["reliability"] = base["reliability"]
        payload["warnings"] = sorted(
            set(payload.get("warnings", [])) | {"forward_reliability_absent"}
        )
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    try:
        generated = datetime.fromisoformat(str(summary["generated_at"]).replace("Z", "+00:00"))
        age = max((current - generated).total_seconds() / 60, 0.0)
        payload["age_minutes"] = round(age, 1)
        if age > FORWARD_STALE_MINUTES and payload["status"] not in {"invalid", "failed"}:
            payload["status"] = "stale"
            payload["warnings"] = sorted(set(payload.get("warnings", [])) | {"forward_summary_stale"})
    except (KeyError, TypeError, ValueError):
        payload["status"] = "invalid"
        payload["errors"] = sorted(set(payload.get("errors", [])) | {"invalid_generated_at"})
    return payload
