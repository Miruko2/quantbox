"""Fail-closed structural skeleton for controlled Crypto radar experiments.

The lab deliberately separates experiment governance from experiment execution.
Before the frozen S5.2 evidence is mature, only schema validation, synthetic
fixtures and no-data dry-runs are eligible.  This module never searches a
parameter grid, promotes a champion, reads an account or places an order.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.market.crypto_radar_forward import _parse_z, _self_hash, _sha256_payload
from quantbox.market.crypto_radar_forward_analysis import load_analysis_protocol
from quantbox.paths import REPORTS_DIR


DEFAULT_LAB_PROTOCOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "production"
    / "configs"
    / "crypto_experiment_lab_v1.json"
)
LAB_VERSION = "crypto_controlled_experiment_lab_v1"
SPEC_KIND = "crypto_controlled_experiment_spec_v1"
RESULT_KIND = "crypto_controlled_experiment_result_v1"
LAB_ROOT_NAME = "crypto_experiment_lab"
EXPERIMENT_ID_RE = re.compile(r"^cxlab-v1-[0-9a-f]{64}$")
RESULT_ID_RE = re.compile(r"^cxresult-v1-[0-9a-f]{64}$")


class CryptoExperimentLabError(RuntimeError):
    """A protocol, eligibility or append-only artifact contract failed."""


def _utc(value: Any, name: str) -> datetime:
    try:
        parsed = _parse_z(value)
    except Exception as exc:  # noqa: BLE001 - normalize the public error type
        raise CryptoExperimentLabError(f"{name} must be a UTC timestamp") from exc
    if not str(value).endswith("Z"):
        raise CryptoExperimentLabError(f"{name} must use canonical Z notation")
    return parsed


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise CryptoExperimentLabError(f"{name} must be finite")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CryptoExperimentLabError(f"{name} must be finite") from exc
    if not math.isfinite(number):
        raise CryptoExperimentLabError(f"{name} must be finite")
    return number


def _full_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise CryptoExperimentLabError(f"{name} must be a lowercase full sha256")
    return value


def _exact_keys(payload: dict, expected: set[str], name: str) -> None:
    missing = sorted(expected - set(payload))
    extra = sorted(set(payload) - expected)
    if missing or extra:
        raise CryptoExperimentLabError(
            f"{name} fields mismatch: missing={missing}, unexpected={extra}"
        )


def _require_false_map(payload: dict, names: tuple[str, ...], name: str) -> None:
    if set(payload) != set(names) or any(payload.get(item) is not False for item in names):
        raise CryptoExperimentLabError(f"{name} contains forbidden authority")


def load_experiment_lab_protocol(
    path: Path | str = DEFAULT_LAB_PROTOCOL_PATH,
) -> tuple[dict, str]:
    try:
        protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoExperimentLabError(f"invalid experiment lab protocol: {exc}") from exc
    required = {
        "schema_version", "lab_version", "locked_at", "source_analysis_version",
        "source_analysis_protocol_sha256", "specification_contract",
        "statistical_contract", "readiness_binding", "artifact_contract", "semantics",
    }
    _exact_keys(protocol, required, "lab protocol")
    if protocol["schema_version"] != 1 or protocol["lab_version"] != LAB_VERSION:
        raise CryptoExperimentLabError("unexpected experiment lab protocol version")
    _utc(protocol["locked_at"], "locked_at")

    analysis_protocol, analysis_sha = load_analysis_protocol()
    if protocol["source_analysis_version"] != analysis_protocol["analysis_version"]:
        raise CryptoExperimentLabError("lab analysis version binding mismatch")
    if protocol["source_analysis_protocol_sha256"] != analysis_sha:
        raise CryptoExperimentLabError("lab analysis protocol binding mismatch")

    spec = protocol["specification_contract"]
    _exact_keys(
        spec,
        {
            "allowed_modes", "pre_maturity_allowed_modes", "real_data_mode",
            "real_data_source", "synthetic_data_source",
            "allowed_candidate_change_types", "max_changed_fields", "max_candidates",
            "require_holdout_unconsumed", "forbid_parameter_grid",
        },
        "specification_contract",
    )
    modes = [
        "schema_validation", "synthetic_fixture", "dry_run",
        "historical_forward_experiment",
    ]
    if spec.get("allowed_modes") != modes:
        raise CryptoExperimentLabError("lab modes are frozen")
    if spec.get("pre_maturity_allowed_modes") != modes[:3]:
        raise CryptoExperimentLabError("pre-maturity modes are frozen")
    if spec.get("real_data_mode") != modes[3]:
        raise CryptoExperimentLabError("real-data mode is frozen")
    if not isinstance(spec.get("allowed_candidate_change_types"), list) or not spec[
        "allowed_candidate_change_types"
    ]:
        raise CryptoExperimentLabError("candidate change types are required")
    if spec.get("max_changed_fields") != 1 or spec.get("max_candidates") != 1:
        raise CryptoExperimentLabError("S6 permits exactly one candidate and one changed field")
    if spec.get("require_holdout_unconsumed") is not True:
        raise CryptoExperimentLabError("holdout must remain unconsumed")
    if spec.get("forbid_parameter_grid") is not True:
        raise CryptoExperimentLabError("parameter grids must remain forbidden")

    stats = protocol["statistical_contract"]
    _exact_keys(
        stats,
        {
            "cost_model", "primary_endpoint", "guardrail", "benchmark",
            "independent_unit", "within_cluster_aggregation", "stop_conditions",
        },
        "statistical_contract",
    )
    expected_stats = {
        "primary_endpoint": "relative_btc_return_t24",
        "guardrail": "net_return_after_frozen_cost",
        "benchmark": "BTC_USDT_same_window",
        "independent_unit": "signal_close_cluster",
        "within_cluster_aggregation": "equal_weight_mean",
    }
    for field, expected in expected_stats.items():
        if stats.get(field) != expected:
            raise CryptoExperimentLabError(f"statistical_contract.{field} is frozen")
    costs = stats.get("cost_model") or {}
    if costs.get("name") != "crypto_radar_forward_v1_frozen_cost":
        raise CryptoExperimentLabError("cost model binding is frozen")
    if _finite(costs.get("round_trip_bps"), "round_trip_bps") != 20.0:
        raise CryptoExperimentLabError("round-trip cost is frozen to 20 bps")
    expected_stops = {
        "stop_on_protocol_mismatch", "stop_on_data_quality_failure",
        "stop_on_future_data", "stop_after_one_candidate",
    }
    if set(stats.get("stop_conditions") or {}) != expected_stops or any(
        value is not True for value in (stats.get("stop_conditions") or {}).values()
    ):
        raise CryptoExperimentLabError("all frozen stop conditions must be enabled")

    readiness = protocol["readiness_binding"]
    _exact_keys(
        readiness,
        {
            "require_verified_analysis", "allowed_analysis_statuses", "min_calendar_days",
            "min_starting_episode_starts", "min_mature_primary_outcomes",
            "min_primary_signal_clusters", "require_data_quality_clear",
        },
        "readiness_binding",
    )
    if readiness.get("allowed_analysis_statuses") != ["ready_pass", "ready_reject"]:
        raise CryptoExperimentLabError("ready analysis statuses are frozen")
    for field, expected in {
        "min_calendar_days": 30,
        "min_starting_episode_starts": 30,
        "min_mature_primary_outcomes": 30,
        "min_primary_signal_clusters": 20,
    }.items():
        if readiness.get(field) != expected:
            raise CryptoExperimentLabError(f"readiness_binding.{field} is frozen")
    if readiness.get("require_verified_analysis") is not True:
        raise CryptoExperimentLabError("verified S5.2 analysis is required")
    if readiness.get("require_data_quality_clear") is not True:
        raise CryptoExperimentLabError("data-quality blockers must be clear")

    artifacts = protocol["artifact_contract"]
    _exact_keys(
        artifacts,
        {
            "root_name", "spec_kind", "result_kind", "append_only",
            "idempotent_exact_replay", "tamper_evident_sha256",
        },
        "artifact_contract",
    )
    if artifacts.get("root_name") != LAB_ROOT_NAME:
        raise CryptoExperimentLabError("artifact root is frozen")
    if artifacts.get("spec_kind") != SPEC_KIND or artifacts.get("result_kind") != RESULT_KIND:
        raise CryptoExperimentLabError("artifact kinds are frozen")
    if any(artifacts.get(field) is not True for field in (
        "append_only", "idempotent_exact_replay", "tamper_evident_sha256",
    )):
        raise CryptoExperimentLabError("append-only artifact safeguards are required")

    semantics = protocol["semantics"]
    if semantics.get("structural_only_before_maturity") is not True:
        raise CryptoExperimentLabError("pre-maturity lab must remain structural-only")
    forbidden = (
        "automatic_parameter_search", "automatic_candidate_generation", "automatic_queue",
        "champion_promotion", "holdout_consumption", "okx_demo_enablement",
        "account_access", "order_entry",
    )
    _exact_keys(semantics, {"structural_only_before_maturity", *forbidden}, "lab semantics")
    if any(semantics.get(field) is not False for field in forbidden):
        raise CryptoExperimentLabError("lab protocol contains forbidden automation or authority")
    return protocol, _sha256_payload(protocol)


def _validate_hypothesis(value: Any) -> dict:
    if not isinstance(value, dict):
        raise CryptoExperimentLabError("hypothesis must be an object")
    _exact_keys(value, {"statement", "falsification_condition"}, "hypothesis")
    for field in ("statement", "falsification_condition"):
        text = value.get(field)
        if not isinstance(text, str) or not text.strip() or len(text) > 500:
            raise CryptoExperimentLabError(f"hypothesis.{field} must be 1..500 characters")
    return value


def validate_experiment_spec(
    spec: dict,
    *,
    protocol: dict | None = None,
    protocol_sha256: str | None = None,
    evaluated_at: datetime | None = None,
) -> dict:
    """Validate a complete immutable specification and return its canonical body."""
    if protocol is None or protocol_sha256 is None:
        protocol, protocol_sha256 = load_experiment_lab_protocol()
    expected = {
        "schema_version", "kind", "experiment_id", "spec_sha256",
        "lab_protocol_sha256", "created_at", "mode", "hypothesis", "data_window",
        "candidate_change", "statistical_contract", "evidence_binding",
        "stop_conditions", "semantics",
    }
    _exact_keys(spec, expected, "experiment spec")
    if spec.get("schema_version") != 1 or spec.get("kind") != SPEC_KIND:
        raise CryptoExperimentLabError("unexpected experiment spec version")
    if spec.get("lab_protocol_sha256") != protocol_sha256:
        raise CryptoExperimentLabError("experiment spec lab protocol binding mismatch")
    created = _utc(spec.get("created_at"), "created_at")
    current = evaluated_at or datetime.now(timezone.utc)
    current = current if current.tzinfo else current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    if created > current:
        raise CryptoExperimentLabError("experiment spec is future-dated")

    contract = protocol["specification_contract"]
    mode = spec.get("mode")
    if mode not in contract["allowed_modes"]:
        raise CryptoExperimentLabError("experiment mode is not allowed")
    _validate_hypothesis(spec.get("hypothesis"))

    window = spec.get("data_window")
    if not isinstance(window, dict):
        raise CryptoExperimentLabError("data_window must be an object")
    _exact_keys(
        window,
        {"source", "start_at", "end_at", "as_of", "holdout_consumed"},
        "data_window",
    )
    start = _utc(window.get("start_at"), "data_window.start_at")
    end = _utc(window.get("end_at"), "data_window.end_at")
    as_of = _utc(window.get("as_of"), "data_window.as_of")
    if not start < end <= as_of <= current:
        raise CryptoExperimentLabError("data window contains future or non-monotonic data")
    if window.get("holdout_consumed") is not False:
        raise CryptoExperimentLabError("holdout consumption is forbidden")
    if mode == contract["real_data_mode"]:
        expected_source = contract["real_data_source"]
    elif mode == "synthetic_fixture":
        expected_source = contract["synthetic_data_source"]
    else:
        expected_source = "none"
    if window.get("source") != expected_source:
        raise CryptoExperimentLabError(f"data_window.source must be {expected_source} for {mode}")

    candidate = spec.get("candidate_change")
    if not isinstance(candidate, dict):
        raise CryptoExperimentLabError("candidate_change must be an object")
    _exact_keys(candidate, {"type", "description", "changed_fields", "candidate_count"}, "candidate_change")
    if candidate.get("type") not in contract["allowed_candidate_change_types"]:
        raise CryptoExperimentLabError("candidate change type is not allowed")
    if not isinstance(candidate.get("description"), str) or not candidate["description"].strip():
        raise CryptoExperimentLabError("candidate change description is required")
    fields = candidate.get("changed_fields")
    if not isinstance(fields, list) or len(fields) != contract["max_changed_fields"]:
        raise CryptoExperimentLabError("exactly one changed field is required")
    if not isinstance(fields[0], str) or not fields[0].strip():
        raise CryptoExperimentLabError("changed field must be a non-empty path")
    if candidate.get("candidate_count") != contract["max_candidates"]:
        raise CryptoExperimentLabError("exactly one candidate is allowed")

    if spec.get("statistical_contract") != protocol["statistical_contract"]:
        raise CryptoExperimentLabError("experiment statistical contract is not frozen")
    if spec.get("stop_conditions") != protocol["statistical_contract"]["stop_conditions"]:
        raise CryptoExperimentLabError("experiment stop conditions are not frozen")

    evidence = spec.get("evidence_binding")
    if not isinstance(evidence, dict):
        raise CryptoExperimentLabError("evidence_binding must be an object")
    _exact_keys(
        evidence,
        {"analysis_protocol_sha256", "analysis_sha256", "source_forward_summary_sha256"},
        "evidence_binding",
    )
    if evidence.get("analysis_protocol_sha256") != protocol["source_analysis_protocol_sha256"]:
        raise CryptoExperimentLabError("experiment analysis protocol binding mismatch")
    if mode != contract["real_data_mode"]:
        if evidence.get("analysis_sha256") is not None or evidence.get("source_forward_summary_sha256") is not None:
            raise CryptoExperimentLabError("non-real modes cannot bind or consume real evidence")
    else:
        for field in ("analysis_sha256", "source_forward_summary_sha256"):
            _full_sha(evidence.get(field), f"real experiment {field}")

    _require_false_map(
        spec.get("semantics") if isinstance(spec.get("semantics"), dict) else {},
        (
            "automatic_parameter_search", "automatic_candidate_generation", "automatic_queue",
            "champion_promotion", "holdout_consumption", "okx_demo_enablement",
            "account_access", "order_entry",
        ),
        "experiment semantics",
    )

    body = dict(spec)
    body.pop("experiment_id", None)
    body.pop("spec_sha256", None)
    digest = _sha256_payload(body)
    expected_id = f"cxlab-v1-{digest}"
    if spec.get("experiment_id") != expected_id or spec.get("spec_sha256") != digest:
        raise CryptoExperimentLabError("experiment ID or spec hash mismatch")
    return body


def finalize_experiment_spec(
    draft: dict,
    *,
    protocol: dict | None = None,
    protocol_sha256: str | None = None,
    evaluated_at: datetime | None = None,
) -> dict:
    """Attach the canonical immutable ID/hash, then validate the full spec."""
    if protocol is None or protocol_sha256 is None:
        protocol, protocol_sha256 = load_experiment_lab_protocol()
    body = dict(draft)
    body.pop("experiment_id", None)
    body.pop("spec_sha256", None)
    digest = _sha256_payload(body)
    finalized = {**body, "experiment_id": f"cxlab-v1-{digest}", "spec_sha256": digest}
    validate_experiment_spec(
        finalized,
        protocol=protocol,
        protocol_sha256=protocol_sha256,
        evaluated_at=evaluated_at,
    )
    return finalized


def experiment_eligibility(
    spec: dict,
    analysis: dict,
    *,
    protocol: dict | None = None,
    protocol_sha256: str | None = None,
    evaluated_at: datetime | None = None,
) -> dict:
    """Return an explicit fail-closed gate; never executes the experiment."""
    if protocol is None or protocol_sha256 is None:
        protocol, protocol_sha256 = load_experiment_lab_protocol()
    validate_experiment_spec(
        spec,
        protocol=protocol,
        protocol_sha256=protocol_sha256,
        evaluated_at=evaluated_at,
    )
    mode = spec["mode"]
    pre_maturity = protocol["specification_contract"]["pre_maturity_allowed_modes"]
    if mode in pre_maturity:
        return {
            "allowed": True,
            "experiment_id": spec["experiment_id"],
            "mode": mode,
            "scope": "structural_or_synthetic_only",
            "blockers": [],
            "real_market_data_consumption": False,
            "champion_promotion": False,
            "account_access": False,
            "order_entry": False,
        }

    blockers: list[str] = []
    allowed_statuses = protocol["readiness_binding"]["allowed_analysis_statuses"]
    if analysis.get("status") not in allowed_statuses:
        blockers.append(f"analysis_status:{analysis.get('status') or 'absent'}")
    if analysis.get("analysis_protocol_sha256") != protocol["source_analysis_protocol_sha256"]:
        blockers.append("analysis_protocol_binding")
    readiness = analysis.get("readiness") or {}
    blockers.extend(str(item) for item in readiness.get("unmet_sample_gates") or [])
    blockers.extend(str(item) for item in readiness.get("data_quality_blockers") or [])
    if readiness.get("ready") is not True:
        blockers.append("analysis_readiness")
    evidence = spec["evidence_binding"]
    if evidence.get("analysis_sha256") != analysis.get("analysis_sha256"):
        blockers.append("analysis_artifact_binding")
    if evidence.get("source_forward_summary_sha256") != analysis.get("source_forward_summary_sha256"):
        blockers.append("forward_summary_binding")
    try:
        analysis_generated = _utc(analysis.get("generated_at"), "analysis.generated_at")
        window_as_of = _utc(spec["data_window"]["as_of"], "data_window.as_of")
        if window_as_of > analysis_generated:
            blockers.append("data_window_after_verified_analysis")
    except CryptoExperimentLabError:
        blockers.append("analysis_generated_at")
    blockers = sorted(set(blockers))
    return {
        "allowed": not blockers,
        "experiment_id": spec["experiment_id"],
        "analysis_sha256": analysis.get("analysis_sha256"),
        "source_forward_summary_sha256": analysis.get("source_forward_summary_sha256"),
        "mode": mode,
        "scope": "verified_historical_forward_only" if not blockers else "blocked",
        "blockers": blockers,
        "real_market_data_consumption": not blockers,
        "champion_promotion": False,
        "account_access": False,
        "order_entry": False,
    }


def lab_access_from_analysis(analysis: dict, *, protocol: dict | None = None) -> dict:
    """Project S5.2 maturity into lab permissions without creating a spec."""
    if protocol is None:
        protocol, _ = load_experiment_lab_protocol()
    readiness = analysis.get("readiness") or {}
    blockers: list[str] = []
    if analysis.get("status") not in protocol["readiness_binding"]["allowed_analysis_statuses"]:
        blockers.append(f"analysis_status:{analysis.get('status') or 'absent'}")
    if analysis.get("analysis_protocol_sha256") != protocol["source_analysis_protocol_sha256"]:
        blockers.append("analysis_protocol_binding")
    if not isinstance(analysis.get("analysis_sha256"), str) or len(analysis["analysis_sha256"]) != 64:
        blockers.append("analysis_artifact_missing")
    if not isinstance(analysis.get("source_forward_summary_sha256"), str) or len(
        analysis["source_forward_summary_sha256"]
    ) != 64:
        blockers.append("forward_summary_binding")
    blockers.extend(str(item) for item in readiness.get("unmet_sample_gates") or [])
    blockers.extend(str(item) for item in readiness.get("data_quality_blockers") or [])
    if readiness.get("ready") is not True:
        blockers.append("analysis_readiness")
    blockers = sorted(set(blockers))
    pre_maturity = list(protocol["specification_contract"]["pre_maturity_allowed_modes"])
    real_mode = protocol["specification_contract"]["real_data_mode"]
    return {
        "status": "ready_for_controlled_real_experiments" if not blockers else "locked_structural_only",
        "real_data_experiments_allowed": not blockers,
        "allowed_actions": pre_maturity + ([real_mode] if not blockers else []),
        "blockers": blockers,
        "forbidden_actions": [
            "parameter_grid", "automatic_candidate_generation", "automatic_queue",
            "champion_promotion", "holdout_consumption", "okx_demo_enablement",
            "account_access", "order_entry",
        ],
        "champion_promotion": False,
        "okx_demo_enablement": False,
        "account_access": False,
        "order_entry": False,
    }


def _lab_root(reports_root: Path | str) -> Path:
    return Path(reports_root) / "automation" / LAB_ROOT_NAME


def _within(root: Path, target: Path) -> Path:
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise CryptoExperimentLabError(f"artifact escapes lab root: {target}") from exc
    return resolved_target


def _append_only_json(root: Path, path: Path, payload: dict) -> bool:
    """Create once; exact replay is idempotent, every collision fails closed."""
    _within(root, path)
    if path.is_symlink():
        raise CryptoExperimentLabError(f"refusing lab artifact symlink: {path}")
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CryptoExperimentLabError(f"existing lab artifact is invalid: {path.name}") from exc
        if existing == payload:
            return False
        raise CryptoExperimentLabError(f"append-only artifact collision: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    _within(root, path)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
    except FileExistsError:
        return _append_only_json(root, path, payload)
    return True


def append_experiment_spec(
    spec: dict,
    *,
    reports_root: Path | str = REPORTS_DIR,
    evaluated_at: datetime | None = None,
    eligibility: dict | None = None,
) -> bool:
    protocol, protocol_sha = load_experiment_lab_protocol()
    validate_experiment_spec(
        spec,
        protocol=protocol,
        protocol_sha256=protocol_sha,
        evaluated_at=evaluated_at,
    )
    if not EXPERIMENT_ID_RE.fullmatch(spec["experiment_id"]):
        raise CryptoExperimentLabError("invalid experiment ID path")
    if (
        spec["mode"] == protocol["specification_contract"]["real_data_mode"]
        and (
            (eligibility or {}).get("allowed") is not True
            or (eligibility or {}).get("experiment_id") != spec["experiment_id"]
            or (eligibility or {}).get("analysis_sha256")
            != spec["evidence_binding"]["analysis_sha256"]
            or (eligibility or {}).get("source_forward_summary_sha256")
            != spec["evidence_binding"]["source_forward_summary_sha256"]
        )
    ):
        raise CryptoExperimentLabError("real experiment registration blocked by eligibility gate")
    root = _lab_root(reports_root)
    return _append_only_json(root, root / "specs" / f"{spec['experiment_id']}.json", spec)


def read_experiment_spec(
    experiment_id: str,
    *,
    reports_root: Path | str = REPORTS_DIR,
    evaluated_at: datetime | None = None,
) -> dict:
    if not EXPERIMENT_ID_RE.fullmatch(experiment_id):
        raise CryptoExperimentLabError("invalid experiment ID path")
    path = _lab_root(reports_root) / "specs" / f"{experiment_id}.json"
    if path.is_symlink():
        raise CryptoExperimentLabError("experiment spec artifact cannot be a symlink")
    try:
        spec = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoExperimentLabError(f"invalid experiment spec artifact: {exc}") from exc
    protocol, protocol_sha = load_experiment_lab_protocol()
    validate_experiment_spec(
        spec,
        protocol=protocol,
        protocol_sha256=protocol_sha,
        evaluated_at=evaluated_at,
    )
    return spec


def _reject_forbidden_result_keys(value: Any) -> None:
    forbidden = {
        "champion", "best_candidate", "parameter_grid", "orders", "account",
        "enable_demo", "promote", "deployment",
    }
    if isinstance(value, dict):
        present = forbidden & {str(key).lower() for key in value}
        if present:
            raise CryptoExperimentLabError(f"result contains forbidden fields: {sorted(present)}")
        for child in value.values():
            _reject_forbidden_result_keys(child)
    elif isinstance(value, list):
        for child in value:
            _reject_forbidden_result_keys(child)


def validate_experiment_result(
    result: dict,
    spec: dict,
    *,
    evaluated_at: datetime | None = None,
) -> dict:
    expected = {
        "schema_version", "kind", "result_id", "result_sha256", "experiment_id",
        "spec_sha256", "generated_at", "mode", "status", "input_fingerprint",
        "metrics", "conclusion", "semantics",
    }
    _exact_keys(result, expected, "experiment result")
    if result.get("schema_version") != 1 or result.get("kind") != RESULT_KIND:
        raise CryptoExperimentLabError("unexpected experiment result version")
    if result.get("experiment_id") != spec.get("experiment_id"):
        raise CryptoExperimentLabError("result experiment binding mismatch")
    if result.get("spec_sha256") != spec.get("spec_sha256"):
        raise CryptoExperimentLabError("result spec binding mismatch")
    if result.get("mode") != spec.get("mode"):
        raise CryptoExperimentLabError("result mode binding mismatch")
    generated = _utc(result.get("generated_at"), "result.generated_at")
    created = _utc(spec.get("created_at"), "created_at")
    if generated < created:
        raise CryptoExperimentLabError("result predates its immutable spec")
    if evaluated_at is not None:
        current = evaluated_at if evaluated_at.tzinfo else evaluated_at.replace(tzinfo=timezone.utc)
        if generated > current.astimezone(timezone.utc):
            raise CryptoExperimentLabError("result is future-dated")
    expected_status = {
        "synthetic_fixture": "synthetic_validated",
        "schema_validation": "dry_run_validated",
        "dry_run": "dry_run_validated",
        "historical_forward_experiment": "real_evaluated",
    }.get(result.get("mode"))
    if result.get("status") != expected_status:
        raise CryptoExperimentLabError("experiment result status does not match its mode")
    _full_sha(result.get("input_fingerprint"), "result input fingerprint")
    if not isinstance(result.get("metrics"), dict) or not isinstance(result.get("conclusion"), dict):
        raise CryptoExperimentLabError("result metrics and conclusion must be objects")
    _reject_forbidden_result_keys({"metrics": result["metrics"], "conclusion": result["conclusion"]})
    _require_false_map(
        result.get("semantics") if isinstance(result.get("semantics"), dict) else {},
        ("champion_promotion", "okx_demo_enablement", "account_access", "order_entry"),
        "result semantics",
    )
    body = dict(result)
    body.pop("result_id", None)
    body.pop("result_sha256", None)
    digest = _sha256_payload(body)
    if result.get("result_id") != f"cxresult-v1-{digest}" or result.get("result_sha256") != digest:
        raise CryptoExperimentLabError("result ID or hash mismatch")
    return body


def finalize_experiment_result(
    draft: dict,
    spec: dict,
    *,
    evaluated_at: datetime | None = None,
) -> dict:
    body = dict(draft)
    body.pop("result_id", None)
    body.pop("result_sha256", None)
    digest = _sha256_payload(body)
    result = {**body, "result_id": f"cxresult-v1-{digest}", "result_sha256": digest}
    validate_experiment_result(result, spec, evaluated_at=evaluated_at)
    return result


def append_experiment_result(
    result: dict,
    spec: dict,
    eligibility: dict,
    *,
    reports_root: Path | str = REPORTS_DIR,
    evaluated_at: datetime | None = None,
) -> bool:
    validate_experiment_result(result, spec, evaluated_at=evaluated_at)
    if result["mode"] == "historical_forward_experiment" and (
        eligibility.get("allowed") is not True
        or eligibility.get("experiment_id") != spec["experiment_id"]
        or eligibility.get("analysis_sha256") != spec["evidence_binding"]["analysis_sha256"]
        or eligibility.get("source_forward_summary_sha256")
        != spec["evidence_binding"]["source_forward_summary_sha256"]
    ):
        raise CryptoExperimentLabError("real experiment result blocked by eligibility gate")
    if result["mode"] != "historical_forward_experiment" and eligibility.get("real_market_data_consumption"):
        raise CryptoExperimentLabError("synthetic/dry result cannot consume real market data")
    registered = read_experiment_spec(
        spec["experiment_id"], reports_root=reports_root, evaluated_at=evaluated_at
    )
    if registered != spec:
        raise CryptoExperimentLabError("result spec is not the verified registered artifact")
    if not RESULT_ID_RE.fullmatch(result["result_id"]):
        raise CryptoExperimentLabError("invalid result ID path")
    root = _lab_root(reports_root)
    path = root / "results" / spec["experiment_id"] / f"{result['result_id']}.json"
    return _append_only_json(root, path, result)


def lab_registry_summary(
    *,
    reports_root: Path | str = REPORTS_DIR,
    evaluated_at: datetime | None = None,
) -> dict:
    """Read and verify all lab artifacts without creating directories or files."""
    root = _lab_root(reports_root)
    if not root.exists():
        return {"specs": 0, "results": 0, "invalid_artifacts": 0, "errors": []}
    specs: dict[str, dict] = {}
    errors: list[str] = []
    for path in sorted((root / "specs").glob("*.json")):
        try:
            spec = read_experiment_spec(
                path.stem, reports_root=reports_root, evaluated_at=evaluated_at
            )
            specs[spec["experiment_id"]] = spec
        except CryptoExperimentLabError as exc:
            errors.append(f"spec:{path.name}:{exc}")
    result_count = 0
    for path in sorted((root / "results").glob("*/*.json")):
        try:
            _within(root, path)
            if path.is_symlink():
                raise CryptoExperimentLabError("result artifact cannot be a symlink")
            experiment_id = path.parent.name
            spec = specs.get(experiment_id)
            if spec is None:
                raise CryptoExperimentLabError("result has no verified spec")
            result = json.loads(path.read_text(encoding="utf-8"))
            validate_experiment_result(result, spec, evaluated_at=evaluated_at)
            if path.stem != result["result_id"]:
                raise CryptoExperimentLabError("result filename binding mismatch")
            result_count += 1
        except (OSError, json.JSONDecodeError, CryptoExperimentLabError) as exc:
            errors.append(f"result:{path.name}:{exc}")
    return {
        "specs": len(specs),
        "results": result_count,
        "invalid_artifacts": len(errors),
        "errors": errors,
    }
