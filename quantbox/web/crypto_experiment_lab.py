"""Read-only dashboard projection for the controlled Crypto experiment lab."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from quantbox.paths import REPORTS_DIR
from quantbox.research.crypto_experiment_lab import (
    CryptoExperimentLabError,
    lab_access_from_analysis,
    lab_registry_summary,
    load_experiment_lab_protocol,
)
from quantbox.research.crypto_synthetic_experiment_executor import (
    CryptoSyntheticExecutorError,
    execution_log_summary,
    load_synthetic_executor_protocol,
)
from quantbox.web.crypto_radar_forward_analysis import (
    crypto_radar_forward_analysis_status,
)


def _synthetic_executor_status(
    *, reports_root: Path | str, evaluated_at: datetime | None = None
) -> dict:
    """Project the bounded executor protocol without creating an artifact."""
    try:
        protocol, protocol_sha = load_synthetic_executor_protocol()
    except CryptoSyntheticExecutorError as exc:
        return {
            "status": "invalid",
            "executor_version": None,
            "executor_protocol_sha256": None,
            "allowed_modes": [],
            "resource_budget": {},
            "execution_logs": {
                "executions": 0, "succeeded": 0, "failed": 0,
                "invalid_artifacts": 1, "errors": [str(exc)],
            },
            "errors": [str(exc)],
            "real_market_data_consumption": False,
            "automatic_parameter_search": False,
            "champion_promotion": False,
            "okx_demo_enablement": False,
            "account_access": False,
            "order_entry": False,
        }
    logs = execution_log_summary(reports_root=reports_root, evaluated_at=evaluated_at)
    errors = list(logs["errors"])
    return {
        "status": "invalid" if errors else "ready_synthetic_only",
        "executor_version": protocol["executor_version"],
        "executor_protocol_sha256": protocol_sha,
        "allowed_modes": list(protocol["allowed_modes"]),
        "resource_budget": dict(protocol["resource_budget"]),
        "execution_logs": logs,
        "errors": errors,
        "real_market_data_consumption": False,
        "automatic_parameter_search": False,
        "champion_promotion": False,
        "okx_demo_enablement": False,
        "account_access": False,
        "order_entry": False,
    }


def crypto_experiment_lab_status(
    *,
    reports_root: Path | str = REPORTS_DIR,
    now: datetime | None = None,
    analysis: dict | None = None,
) -> dict:
    """Verify local governance artifacts; never writes, runs research or uses network."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    try:
        protocol, protocol_sha = load_experiment_lab_protocol()
    except CryptoExperimentLabError as exc:
        executor = _synthetic_executor_status(reports_root=reports_root, evaluated_at=current)
        return {
            "schema_version": 1,
            "status": "invalid",
            "lab_protocol_sha256": None,
            "real_data_experiments_allowed": False,
            "allowed_actions": [],
            "forbidden_actions": [
                "historical_forward_experiment", "parameter_grid",
                "champion_promotion", "okx_demo_enablement", "account_access", "order_entry",
            ],
            "blockers": ["lab_protocol_invalid"],
            "registry": {"specs": 0, "results": 0, "invalid_artifacts": 0, "errors": []},
            "executor": executor,
            "errors": [str(exc)],
            "champion_promotion": False,
            "okx_demo_enablement": False,
            "account_access": False,
            "order_entry": False,
        }
    verified_analysis = analysis or crypto_radar_forward_analysis_status(
        reports_root=reports_root, now=current
    )
    access = lab_access_from_analysis(verified_analysis, protocol=protocol)
    registry = lab_registry_summary(reports_root=reports_root, evaluated_at=current)
    executor = _synthetic_executor_status(reports_root=reports_root, evaluated_at=current)
    errors = list(registry["errors"])
    errors.extend(f"executor:{item}" for item in executor["errors"])
    status = access["status"]
    if errors:
        status = "invalid"
        access["real_data_experiments_allowed"] = False
        if registry["errors"]:
            access["allowed_actions"] = [
                action for action in access["allowed_actions"]
                if action != protocol["specification_contract"]["real_data_mode"]
            ]
            access["blockers"] = sorted(
                set(access["blockers"]) | {"registry_tamper_or_corruption"}
            )
        if executor["errors"]:
            access["allowed_actions"] = []
            access["blockers"] = sorted(
                set(access["blockers"]) | {"synthetic_executor_invalid"}
            )
    readiness = verified_analysis.get("readiness") or {}
    return {
        **access,
        "schema_version": 1,
        "status": status,
        "locked_at": protocol["locked_at"],
        "lab_version": protocol["lab_version"],
        "lab_protocol_sha256": protocol_sha,
        "source_analysis_protocol_sha256": protocol["source_analysis_protocol_sha256"],
        "source_analysis_status": verified_analysis.get("status"),
        "source_analysis_sha256": verified_analysis.get("analysis_sha256"),
        "source_forward_summary_sha256": verified_analysis.get("source_forward_summary_sha256"),
        "readiness": {
            "requirements": protocol["readiness_binding"],
            "calendar_days": readiness.get("calendar_days", 0),
            "starting_episode_starts": readiness.get("starting_episode_starts", 0),
            "mature_primary_outcomes": readiness.get("mature_primary_outcomes", 0),
            "primary_signal_clusters": readiness.get("primary_signal_clusters", 0),
            "data_quality_blockers": list(readiness.get("data_quality_blockers") or []),
        },
        "specification_contract": protocol["specification_contract"],
        "statistical_contract": protocol["statistical_contract"],
        "registry": registry,
        "executor": executor,
        "errors": errors,
    }
