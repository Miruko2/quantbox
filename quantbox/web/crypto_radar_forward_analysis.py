"""Read-only projection of the pre-registered crypto radar analysis artifact."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from quantbox.market.crypto_radar_forward import (
    CryptoRadarForwardError,
    read_forward_summary,
)
from quantbox.market.crypto_radar_forward_analysis import (
    CryptoRadarForwardAnalysisError,
    load_analysis_protocol,
    read_forward_analysis,
)
from quantbox.paths import REPORTS_DIR


ANALYSIS_STALE_MINUTES = 120


def _base(status: str) -> dict:
    protocol, protocol_sha = load_analysis_protocol()
    requirements = protocol["readiness"]
    return {
        "schema_version": 1,
        "status": status,
        "run_status": status,
        "decision": protocol["decision"]["not_ready"],
        "generated_at": None,
        "age_minutes": None,
        "locked_at": protocol["locked_at"],
        "analysis_protocol_sha256": protocol_sha,
        "analysis_sha256": None,
        "source_forward_config_sha256": protocol["source_forward_config_sha256"],
        "source_forward_summary_sha256": None,
        "evidence_disclosure": protocol["evidence_disclosure"],
        "primary_protocol": protocol["primary"],
        "readiness": {
            "requirements": requirements,
            "calendar_days": 0,
            "starting_episode_starts": 0,
            "due_primary_outcomes": 0,
            "mature_primary_outcomes": 0,
            "missing_primary_outcomes": 0,
            "primary_signal_clusters": 0,
            "primary_outcome_coverage": None,
            "primary_missing_rate": None,
            "unmet_sample_gates": [
                "calendar_days", "starting_episode_starts",
                "mature_primary_outcomes", "primary_signal_clusters",
            ],
            "data_quality_blockers": [],
            "ready": False,
        },
        "primary_result": None,
        "secondary_protocol": protocol["secondary"],
        "secondary_results": {},
        "errors": [],
        "warnings": [],
        "observation_only": True,
        "automatic_parameter_search": False,
        "automatic_horizon_selection": False,
        "alpha_validated": False,
        "champion_promotion": False,
        "account_access": False,
        "order_entry": False,
    }


def crypto_radar_forward_analysis_status(
    *,
    reports_root: Path | str = REPORTS_DIR,
    now: datetime | None = None,
) -> dict:
    """Return the verified derived analysis; never writes or reaches the network."""
    try:
        analysis = read_forward_analysis(reports_root)
    except CryptoRadarForwardAnalysisError as exc:
        payload = _base("invalid")
        payload["errors"] = [str(exc)]
        return payload
    if analysis is None:
        return _base("absent")
    payload = {**_base(str(analysis.get("status") or "invalid")), **analysis}
    payload["run_status"] = str(analysis.get("status") or "invalid")
    payload.setdefault("errors", [])
    payload.setdefault("warnings", [])

    try:
        summary = read_forward_summary(reports_root)
    except CryptoRadarForwardError as exc:
        payload["status"] = "invalid"
        payload["errors"] = sorted(set(payload["errors"]) | {f"source summary invalid: {exc}"})
        return payload
    if summary is None:
        payload["status"] = "stale"
        payload["warnings"] = sorted(set(payload["warnings"]) | {"analysis_source_summary_absent"})
    elif analysis.get("source_forward_summary_sha256") != summary.get("summary_sha256"):
        payload["status"] = "stale"
        payload["warnings"] = sorted(set(payload["warnings"]) | {"analysis_source_summary_superseded"})

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    try:
        generated = datetime.fromisoformat(str(analysis["generated_at"]).replace("Z", "+00:00"))
        age = max((current - generated).total_seconds() / 60, 0.0)
        payload["age_minutes"] = round(age, 1)
        if age > ANALYSIS_STALE_MINUTES and payload["status"] != "invalid":
            payload["status"] = "stale"
            payload["warnings"] = sorted(set(payload["warnings"]) | {"forward_analysis_stale"})
    except (KeyError, TypeError, ValueError):
        payload["status"] = "invalid"
        payload["errors"] = sorted(set(payload["errors"]) | {"invalid_generated_at"})
    return payload
