"""Bounded synthetic-only executor for the controlled Crypto experiment lab.

The executor is intentionally incapable of loading a path or a real forward
artifact.  It accepts one small in-memory JSON fixture, runs one deterministic
aggregation, and writes tamper-evident append-only research artifacts.  It has
no callback/plugin surface and no promotion, account, Demo or order authority.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from quantbox.market.crypto_radar_forward import _iso_z, _sha256_payload
from quantbox.paths import REPORTS_DIR
from quantbox.research.crypto_experiment_lab import (
    CryptoExperimentLabError,
    append_experiment_result,
    append_experiment_spec,
    experiment_eligibility,
    finalize_experiment_result,
    load_experiment_lab_protocol,
    read_experiment_spec,
    validate_experiment_result,
    validate_experiment_spec,
)


DEFAULT_EXECUTOR_PROTOCOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "production"
    / "configs"
    / "crypto_synthetic_experiment_executor_v1.json"
)
EXECUTOR_VERSION = "crypto_synthetic_experiment_executor_v1"
FIXTURE_KIND = "crypto_synthetic_fixture_v1"
EXECUTION_KIND = "crypto_synthetic_experiment_execution_v1"
EXECUTOR_ROOT_NAME = "crypto_synthetic_experiment_executor"
FIXTURE_ID_RE = re.compile(r"^cxfixture-v1-[0-9a-f]{64}$")
EXECUTION_ID_RE = re.compile(r"^cxexec-v1-[0-9a-f]{64}$")
EXPERIMENT_ID_RE = re.compile(r"^cxlab-v1-[0-9a-f]{64}$")
RESULT_ID_RE = re.compile(r"^cxresult-v1-[0-9a-f]{64}$")
ALLOWED_MODES = ["schema_validation", "synthetic_fixture", "dry_run"]
RESOURCE_BUDGET = {
    "max_fixture_rows": 256,
    "max_payload_bytes": 32768,
    "max_operations": 1024,
    "max_wall_time_ms": 500,
}
SEMANTIC_FLAGS = (
    "real_market_data_consumption",
    "automatic_parameter_search",
    "automatic_candidate_generation",
    "automatic_queue",
    "champion_promotion",
    "holdout_consumption",
    "okx_demo_enablement",
    "account_access",
    "order_entry",
)


class CryptoSyntheticExecutorError(RuntimeError):
    """A synthetic executor contract or bounded execution failed closed."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _exact_keys(payload: dict, expected: set[str], name: str) -> None:
    missing = sorted(expected - set(payload))
    extra = sorted(set(payload) - expected)
    if missing or extra:
        raise CryptoSyntheticExecutorError(
            "protocol_invalid",
            f"{name} fields mismatch: missing={missing}, unexpected={extra}",
        )


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CryptoSyntheticExecutorError("invalid_fixture", f"{name} must be finite")
    number = float(value)
    if not math.isfinite(number):
        raise CryptoSyntheticExecutorError("invalid_fixture", f"{name} must be finite")
    return number


def _full_sha(value: Any, name: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise CryptoSyntheticExecutorError("execution_log_invalid", f"{name} must be sha256")
    return value


def load_synthetic_executor_protocol(
    path: Path | str = DEFAULT_EXECUTOR_PROTOCOL_PATH,
) -> tuple[dict, str]:
    try:
        protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoSyntheticExecutorError(
            "protocol_invalid", f"invalid synthetic executor protocol: {exc}"
        ) from exc
    _exact_keys(
        protocol,
        {
            "schema_version", "executor_version", "locked_at", "source_lab_version",
            "source_lab_protocol_sha256", "allowed_modes", "fixture_contract",
            "resource_budget", "artifact_contract", "semantics",
        },
        "executor protocol",
    )
    if protocol.get("schema_version") != 1 or protocol.get("executor_version") != EXECUTOR_VERSION:
        raise CryptoSyntheticExecutorError("protocol_invalid", "unexpected executor version")
    locked_at = str(protocol.get("locked_at") or "")
    try:
        parsed = datetime.fromisoformat(locked_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CryptoSyntheticExecutorError(
            "protocol_invalid", "executor locked_at must be UTC"
        ) from exc
    if not locked_at.endswith("Z") or parsed.tzinfo is None:
        raise CryptoSyntheticExecutorError("protocol_invalid", "executor locked_at must use Z")

    lab_protocol, lab_sha = load_experiment_lab_protocol()
    if protocol.get("source_lab_version") != lab_protocol["lab_version"]:
        raise CryptoSyntheticExecutorError("protocol_invalid", "executor lab version mismatch")
    if protocol.get("source_lab_protocol_sha256") != lab_sha:
        raise CryptoSyntheticExecutorError("protocol_invalid", "executor lab protocol mismatch")
    if protocol.get("allowed_modes") != ALLOWED_MODES:
        raise CryptoSyntheticExecutorError("protocol_invalid", "executor modes are frozen")

    fixture = protocol.get("fixture_contract")
    if not isinstance(fixture, dict):
        raise CryptoSyntheticExecutorError("protocol_invalid", "fixture contract must be an object")
    _exact_keys(
        fixture,
        {
            "kind", "source", "row_fields", "synthetic_only",
            "real_market_data", "path_input_allowed",
        },
        "fixture contract",
    )
    if fixture != {
        "kind": FIXTURE_KIND,
        "source": "in_memory_json_object_only",
        "row_fields": ["cluster_id", "baseline_value", "candidate_value"],
        "synthetic_only": True,
        "real_market_data": False,
        "path_input_allowed": False,
    }:
        raise CryptoSyntheticExecutorError("protocol_invalid", "fixture contract is frozen")
    if protocol.get("resource_budget") != RESOURCE_BUDGET:
        raise CryptoSyntheticExecutorError("protocol_invalid", "executor resource budget is frozen")

    artifacts = protocol.get("artifact_contract")
    if not isinstance(artifacts, dict):
        raise CryptoSyntheticExecutorError("protocol_invalid", "artifact contract must be an object")
    _exact_keys(
        artifacts,
        {
            "root_name", "execution_kind", "append_only",
            "idempotent_exact_replay", "tamper_evident_sha256",
        },
        "artifact contract",
    )
    if artifacts.get("root_name") != EXECUTOR_ROOT_NAME or artifacts.get(
        "execution_kind"
    ) != EXECUTION_KIND:
        raise CryptoSyntheticExecutorError("protocol_invalid", "executor artifact kinds are frozen")
    if any(
        artifacts.get(field) is not True
        for field in ("append_only", "idempotent_exact_replay", "tamper_evident_sha256")
    ):
        raise CryptoSyntheticExecutorError("protocol_invalid", "append-only safeguards are required")

    semantics = protocol.get("semantics")
    if not isinstance(semantics, dict) or set(semantics) != set(SEMANTIC_FLAGS):
        raise CryptoSyntheticExecutorError("protocol_invalid", "executor semantics fields mismatch")
    if any(semantics.get(field) is not False for field in SEMANTIC_FLAGS):
        raise CryptoSyntheticExecutorError("protocol_invalid", "executor contains forbidden authority")
    return protocol, _sha256_payload(protocol)


def _fixture_payload_size(fixture: dict) -> int:
    try:
        return len(
            json.dumps(
                fixture,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode("utf-8")
        )
    except (TypeError, ValueError) as exc:
        raise CryptoSyntheticExecutorError(
            "invalid_fixture", "fixture must be a finite JSON object"
        ) from exc


def validate_synthetic_fixture(fixture: Any) -> dict:
    if isinstance(fixture, (str, bytes, os.PathLike)) or type(fixture) is not dict:
        raise CryptoSyntheticExecutorError(
            "fixture_input_type",
            "fixture must be an in-memory JSON object; paths and loaders are forbidden",
        )
    _exact_keys(
        fixture,
        {
            "schema_version", "kind", "fixture_id", "fixture_sha256",
            "synthetic_only", "real_market_data", "rows",
        },
        "synthetic fixture",
    )
    if fixture.get("schema_version") != 1 or fixture.get("kind") != FIXTURE_KIND:
        raise CryptoSyntheticExecutorError("invalid_fixture", "unexpected fixture version")
    if fixture.get("synthetic_only") is not True or fixture.get("real_market_data") is not False:
        raise CryptoSyntheticExecutorError("invalid_fixture", "fixture must be explicitly synthetic-only")
    rows = fixture.get("rows")
    if not isinstance(rows, list) or not rows:
        raise CryptoSyntheticExecutorError("invalid_fixture", "fixture rows must be non-empty")
    for index, row in enumerate(rows):
        if type(row) is not dict:
            raise CryptoSyntheticExecutorError("invalid_fixture", f"fixture row {index} must be an object")
        if set(row) != {"cluster_id", "baseline_value", "candidate_value"}:
            raise CryptoSyntheticExecutorError("invalid_fixture", f"fixture row {index} fields mismatch")
        cluster_id = row.get("cluster_id")
        if not isinstance(cluster_id, str) or not cluster_id.strip() or len(cluster_id) > 100:
            raise CryptoSyntheticExecutorError("invalid_fixture", f"fixture row {index} cluster_id invalid")
        _finite(row.get("baseline_value"), f"row {index} baseline_value")
        _finite(row.get("candidate_value"), f"row {index} candidate_value")
    body = dict(fixture)
    body.pop("fixture_id", None)
    body.pop("fixture_sha256", None)
    digest = _sha256_payload(body)
    if fixture.get("fixture_id") != f"cxfixture-v1-{digest}" or fixture.get(
        "fixture_sha256"
    ) != digest:
        raise CryptoSyntheticExecutorError("invalid_fixture", "fixture ID or hash mismatch")
    return body


def finalize_synthetic_fixture(draft: Any) -> dict:
    if isinstance(draft, (str, bytes, os.PathLike)) or type(draft) is not dict:
        raise CryptoSyntheticExecutorError(
            "fixture_input_type",
            "fixture must be an in-memory JSON object; paths and loaders are forbidden",
        )
    body = dict(draft)
    body.pop("fixture_id", None)
    body.pop("fixture_sha256", None)
    try:
        digest = _sha256_payload(body)
    except (TypeError, ValueError) as exc:
        raise CryptoSyntheticExecutorError(
            "invalid_fixture", "fixture must be a finite JSON object"
        ) from exc
    fixture = {
        **body,
        "fixture_id": f"cxfixture-v1-{digest}",
        "fixture_sha256": digest,
    }
    validate_synthetic_fixture(fixture)
    return fixture


def _executor_root(reports_root: Path | str) -> Path:
    return Path(reports_root) / "automation" / EXECUTOR_ROOT_NAME


def _within(root: Path, target: Path) -> Path:
    resolved_root = root.resolve()
    resolved_target = target.resolve()
    try:
        resolved_target.relative_to(resolved_root)
    except ValueError as exc:
        raise CryptoSyntheticExecutorError(
            "execution_log_invalid", f"execution artifact escapes root: {target}"
        ) from exc
    return resolved_target


def _append_only_json(root: Path, path: Path, payload: dict) -> bool:
    _within(root, path)
    if path.is_symlink():
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution log cannot be a symlink")
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CryptoSyntheticExecutorError(
                "execution_log_invalid", "existing execution log is invalid"
            ) from exc
        if existing == payload:
            return False
        raise CryptoSyntheticExecutorError("execution_log_collision", "append-only execution collision")
    path.parent.mkdir(parents=True, exist_ok=True)
    _within(root, path)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
    except FileExistsError:
        return _append_only_json(root, path, payload)
    return True


def validate_execution_log(
    execution: dict,
    *,
    protocol: dict | None = None,
    protocol_sha256: str | None = None,
) -> dict:
    if protocol is None or protocol_sha256 is None:
        protocol, protocol_sha256 = load_synthetic_executor_protocol()
    _exact_keys(
        execution,
        {
            "schema_version", "kind", "execution_id", "execution_sha256",
            "executor_protocol_sha256", "generated_at", "mode", "status", "error",
            "experiment_id", "spec_sha256", "fixture_id", "fixture_sha256",
            "result_id", "result_sha256", "resource_budget", "resource_usage", "semantics",
        },
        "execution log",
    )
    if execution.get("schema_version") != 1 or execution.get("kind") != EXECUTION_KIND:
        raise CryptoSyntheticExecutorError("execution_log_invalid", "unexpected execution log version")
    if execution.get("executor_protocol_sha256") != protocol_sha256:
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution protocol binding mismatch")
    generated_at = str(execution.get("generated_at") or "")
    try:
        generated = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise CryptoSyntheticExecutorError(
            "execution_log_invalid", "execution generated_at must be UTC"
        ) from exc
    if not generated_at.endswith("Z") or generated.tzinfo is None:
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution generated_at must use Z")
    if execution.get("mode") not in ALLOWED_MODES + ["historical_forward_experiment", "invalid"]:
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution mode is invalid")
    if execution.get("status") not in {"succeeded", "failed"}:
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution status is invalid")
    error = execution.get("error")
    if execution["status"] == "succeeded":
        if error is not None:
            raise CryptoSyntheticExecutorError("execution_log_invalid", "successful execution has error")
        for field in ("experiment_id", "spec_sha256", "result_id", "result_sha256"):
            if not isinstance(execution.get(field), str) or not execution[field]:
                raise CryptoSyntheticExecutorError("execution_log_invalid", f"successful {field} missing")
    else:
        if not isinstance(error, dict) or set(error) != {"code", "message"}:
            raise CryptoSyntheticExecutorError("execution_log_invalid", "failed execution error missing")
        if not all(isinstance(error.get(field), str) and error[field] for field in ("code", "message")):
            raise CryptoSyntheticExecutorError("execution_log_invalid", "failed execution error invalid")
    if execution.get("resource_budget") != RESOURCE_BUDGET:
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution budget binding mismatch")
    usage = execution.get("resource_usage")
    if not isinstance(usage, dict) or set(usage) != {
        "fixture_rows", "payload_bytes", "operations", "wall_time_ms"
    }:
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution usage fields mismatch")
    if any(
        isinstance(usage[field], bool)
        or not isinstance(usage[field], (int, float))
        or usage[field] < 0
        for field in usage
    ):
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution usage must be non-negative")
    semantics = execution.get("semantics")
    if semantics != protocol["semantics"]:
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution contains forbidden authority")
    for field in ("spec_sha256", "fixture_sha256", "result_sha256"):
        if execution.get(field) is not None:
            _full_sha(execution[field], field)
    if execution.get("fixture_id") is not None and not FIXTURE_ID_RE.fullmatch(execution["fixture_id"]):
        raise CryptoSyntheticExecutorError("execution_log_invalid", "fixture ID binding invalid")
    if execution.get("experiment_id") is not None and not EXPERIMENT_ID_RE.fullmatch(
        execution["experiment_id"]
    ):
        raise CryptoSyntheticExecutorError("execution_log_invalid", "experiment ID binding invalid")
    if execution.get("result_id") is not None and not RESULT_ID_RE.fullmatch(execution["result_id"]):
        raise CryptoSyntheticExecutorError("execution_log_invalid", "result ID binding invalid")
    if execution["status"] == "succeeded" and execution["mode"] == "synthetic_fixture":
        if execution.get("fixture_id") is None or execution.get("fixture_sha256") is None:
            raise CryptoSyntheticExecutorError(
                "execution_log_invalid", "synthetic execution fixture binding missing"
            )
    if execution["status"] == "succeeded" and execution["mode"] != "synthetic_fixture":
        if execution.get("fixture_id") is not None or execution.get("fixture_sha256") is not None:
            raise CryptoSyntheticExecutorError(
                "execution_log_invalid", "dry execution cannot bind fixture data"
            )
    body = dict(execution)
    body.pop("execution_id", None)
    body.pop("execution_sha256", None)
    digest = _sha256_payload(body)
    if execution.get("execution_id") != f"cxexec-v1-{digest}" or execution.get(
        "execution_sha256"
    ) != digest:
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution ID or hash mismatch")
    return body


def _finalize_execution_log(draft: dict, protocol: dict, protocol_sha256: str) -> dict:
    body = dict(draft)
    body.pop("execution_id", None)
    body.pop("execution_sha256", None)
    digest = _sha256_payload(body)
    execution = {
        **body,
        "execution_id": f"cxexec-v1-{digest}",
        "execution_sha256": digest,
    }
    validate_execution_log(
        execution, protocol=protocol, protocol_sha256=protocol_sha256
    )
    return execution


def append_execution_log(
    execution: dict,
    *,
    reports_root: Path | str = REPORTS_DIR,
    protocol: dict | None = None,
    protocol_sha256: str | None = None,
) -> bool:
    if protocol is None or protocol_sha256 is None:
        protocol, protocol_sha256 = load_synthetic_executor_protocol()
    validate_execution_log(execution, protocol=protocol, protocol_sha256=protocol_sha256)
    if not EXECUTION_ID_RE.fullmatch(execution["execution_id"]):
        raise CryptoSyntheticExecutorError("execution_log_invalid", "execution ID path invalid")
    root = _executor_root(reports_root)
    return _append_only_json(
        root, root / "executions" / f"{execution['execution_id']}.json", execution
    )


def _execution_draft(
    *,
    protocol: dict,
    protocol_sha256: str,
    generated_at: datetime,
    mode: str,
    status: str,
    error: CryptoSyntheticExecutorError | None,
    spec: dict | None,
    fixture: dict | None,
    result: dict | None,
    usage: dict,
) -> dict:
    experiment_id = spec.get("experiment_id") if isinstance(spec, dict) else None
    if not isinstance(experiment_id, str) or not EXPERIMENT_ID_RE.fullmatch(experiment_id):
        experiment_id = None
    spec_sha = spec.get("spec_sha256") if isinstance(spec, dict) else None
    if not isinstance(spec_sha, str) or re.fullmatch(r"[0-9a-f]{64}", spec_sha) is None:
        spec_sha = None
    return {
        "schema_version": 1,
        "kind": EXECUTION_KIND,
        "executor_protocol_sha256": protocol_sha256,
        "generated_at": _iso_z(generated_at),
        "mode": mode if mode in ALLOWED_MODES + ["historical_forward_experiment"] else "invalid",
        "status": status,
        "error": {"code": error.code, "message": str(error)} if error else None,
        "experiment_id": experiment_id,
        "spec_sha256": spec_sha,
        "fixture_id": fixture.get("fixture_id") if isinstance(fixture, dict) else None,
        "fixture_sha256": fixture.get("fixture_sha256") if isinstance(fixture, dict) else None,
        "result_id": result.get("result_id") if isinstance(result, dict) else None,
        "result_sha256": result.get("result_sha256") if isinstance(result, dict) else None,
        "resource_budget": dict(protocol["resource_budget"]),
        "resource_usage": usage,
        "semantics": dict(protocol["semantics"]),
    }


def execute_synthetic_experiment(
    spec: Any,
    fixture: Any = None,
    *,
    reports_root: Path | str = REPORTS_DIR,
    evaluated_at: datetime | None = None,
    monotonic: Callable[[], float] = time.monotonic,
) -> dict:
    """Run one bounded built-in synthetic aggregation and append its audit trail."""
    protocol, executor_sha = load_synthetic_executor_protocol()
    lab_protocol, lab_sha = load_experiment_lab_protocol()
    current = evaluated_at or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    started = monotonic()
    mode = spec.get("mode") if isinstance(spec, dict) else "invalid"
    validated_spec: dict | None = spec if isinstance(spec, dict) else None
    validated_fixture: dict | None = None
    result: dict | None = None
    usage = {
        "fixture_rows": 0,
        "payload_bytes": 0,
        "operations": 0,
        "wall_time_ms": 0.0,
    }

    def update_elapsed() -> None:
        usage["wall_time_ms"] = round(max((monotonic() - started) * 1000.0, 0.0), 3)
        if usage["wall_time_ms"] > protocol["resource_budget"]["max_wall_time_ms"]:
            raise CryptoSyntheticExecutorError("timeout", "synthetic execution exceeded wall-time budget")

    try:
        # This branch must remain before every fixture type/size/content access.
        if mode == lab_protocol["specification_contract"]["real_data_mode"]:
            raise CryptoSyntheticExecutorError(
                "forbidden_real_data_mode",
                "synthetic executor refuses historical forward experiments before fixture access",
            )
        if mode not in ALLOWED_MODES:
            raise CryptoSyntheticExecutorError("invalid_spec", "executor mode is not synthetic/dry")
        if not isinstance(spec, dict):
            raise CryptoSyntheticExecutorError("invalid_spec", "experiment spec must be an object")
        try:
            validate_experiment_spec(
                spec,
                protocol=lab_protocol,
                protocol_sha256=lab_sha,
                evaluated_at=current,
            )
        except CryptoExperimentLabError as exc:
            raise CryptoSyntheticExecutorError("invalid_spec", str(exc)) from exc

        rows: list[dict] = []
        if mode == "synthetic_fixture":
            if isinstance(fixture, (str, bytes, os.PathLike)) or type(fixture) is not dict:
                raise CryptoSyntheticExecutorError(
                    "fixture_input_type",
                    "fixture must be an in-memory JSON object; paths and loaders are forbidden",
                )
            raw_rows = fixture.get("rows")
            if not isinstance(raw_rows, list):
                raise CryptoSyntheticExecutorError("invalid_fixture", "fixture rows must be a list")
            usage["fixture_rows"] = len(raw_rows)
            if usage["fixture_rows"] > protocol["resource_budget"]["max_fixture_rows"]:
                raise CryptoSyntheticExecutorError("row_budget_exceeded", "fixture row budget exceeded")
            usage["payload_bytes"] = _fixture_payload_size(fixture)
            if usage["payload_bytes"] > protocol["resource_budget"]["max_payload_bytes"]:
                raise CryptoSyntheticExecutorError("payload_budget_exceeded", "fixture payload budget exceeded")
            validate_synthetic_fixture(fixture)
            validated_fixture = fixture
            rows = fixture["rows"]
        elif fixture is not None:
            raise CryptoSyntheticExecutorError(
                "fixture_input_type", "schema validation and dry-run do not accept fixture data"
            )
        update_elapsed()

        if mode == "synthetic_fixture":
            deltas: list[float] = []
            clusters: set[str] = set()
            positives = 0
            for row in rows:
                usage["operations"] += 5
                if usage["operations"] > protocol["resource_budget"]["max_operations"]:
                    raise CryptoSyntheticExecutorError(
                        "operation_budget_exceeded", "synthetic operation budget exceeded"
                    )
                delta = float(row["candidate_value"]) - float(row["baseline_value"])
                deltas.append(delta)
                clusters.add(str(row["cluster_id"]))
                positives += int(delta > 0)
                update_elapsed()
            metrics = {
                "synthetic_fixture_rows": len(rows),
                "synthetic_clusters": len(clusters),
                "mean_delta": sum(deltas) / len(deltas),
                "positive_delta_rate": positives / len(deltas),
                "executor_protocol_sha256": executor_sha,
            }
            conclusion = {
                "decision": "synthetic_contract_exercised",
                "alpha_claim": False,
                "real_market_data_consumed": False,
            }
            input_fingerprint = fixture["fixture_sha256"]
        else:
            metrics = {
                "contract_valid": True,
                "synthetic_fixture_rows": 0,
                "executor_protocol_sha256": executor_sha,
            }
            conclusion = {
                "decision": "dry_contract_exercised",
                "alpha_claim": False,
                "real_market_data_consumed": False,
            }
            input_fingerprint = _sha256_payload({
                "executor_protocol_sha256": executor_sha,
                "spec_sha256": spec["spec_sha256"],
                "mode": mode,
            })
        result = finalize_experiment_result(
            {
                "schema_version": 1,
                "kind": "crypto_controlled_experiment_result_v1",
                "experiment_id": spec["experiment_id"],
                "spec_sha256": spec["spec_sha256"],
                "generated_at": _iso_z(current),
                "mode": mode,
                "status": "synthetic_validated" if mode == "synthetic_fixture" else "dry_run_validated",
                "input_fingerprint": input_fingerprint,
                "metrics": metrics,
                "conclusion": conclusion,
                "semantics": {
                    "champion_promotion": False,
                    "okx_demo_enablement": False,
                    "account_access": False,
                    "order_entry": False,
                },
            },
            spec,
            evaluated_at=current,
        )
        gate = experiment_eligibility(
            spec,
            {},
            protocol=lab_protocol,
            protocol_sha256=lab_sha,
            evaluated_at=current,
        )
        try:
            spec_created = append_experiment_spec(
                spec, reports_root=reports_root, evaluated_at=current, eligibility=gate
            )
            result_created = append_experiment_result(
                result, spec, gate, reports_root=reports_root, evaluated_at=current
            )
        except CryptoExperimentLabError as exc:
            raise CryptoSyntheticExecutorError("artifact_write_failed", str(exc)) from exc
        update_elapsed()
        execution = _finalize_execution_log(
            _execution_draft(
                protocol=protocol,
                protocol_sha256=executor_sha,
                generated_at=current,
                mode=mode,
                status="succeeded",
                error=None,
                spec=spec,
                fixture=validated_fixture,
                result=result,
                usage=usage,
            ),
            protocol,
            executor_sha,
        )
        log_created = append_execution_log(
            execution,
            reports_root=reports_root,
            protocol=protocol,
            protocol_sha256=executor_sha,
        )
        return {
            "spec": spec,
            "result": result,
            "execution": execution,
            "created": {
                "spec": spec_created,
                "result": result_created,
                "execution": log_created,
            },
        }
    except CryptoSyntheticExecutorError as exc:
        try:
            usage["wall_time_ms"] = round(max((monotonic() - started) * 1000.0, 0.0), 3)
            failure = _finalize_execution_log(
                _execution_draft(
                    protocol=protocol,
                    protocol_sha256=executor_sha,
                    generated_at=current,
                    mode=str(mode),
                    status="failed",
                    error=exc,
                    spec=validated_spec,
                    fixture=validated_fixture,
                    result=None,
                    usage=usage,
                ),
                protocol,
                executor_sha,
            )
            append_execution_log(
                failure,
                reports_root=reports_root,
                protocol=protocol,
                protocol_sha256=executor_sha,
            )
        except CryptoSyntheticExecutorError as log_exc:
            raise CryptoSyntheticExecutorError(
                "failure_log_write_failed", f"{exc}; failure log: {log_exc}"
            ) from exc
        raise


def execution_log_summary(
    *,
    reports_root: Path | str = REPORTS_DIR,
    evaluated_at: datetime | None = None,
) -> dict:
    """Read and verify every execution log and its successful lab bindings."""
    try:
        protocol, protocol_sha = load_synthetic_executor_protocol()
    except CryptoSyntheticExecutorError as exc:
        return {
            "executions": 0,
            "succeeded": 0,
            "failed": 0,
            "invalid_artifacts": 1,
            "errors": [str(exc)],
        }
    root = _executor_root(reports_root)
    if not root.exists():
        return {
            "executions": 0,
            "succeeded": 0,
            "failed": 0,
            "invalid_artifacts": 0,
            "errors": [],
        }
    succeeded = 0
    failed = 0
    errors: list[str] = []
    for path in sorted((root / "executions").glob("*.json")):
        try:
            _within(root, path)
            if path.is_symlink():
                raise CryptoSyntheticExecutorError(
                    "execution_log_invalid", "execution log cannot be a symlink"
                )
            execution = json.loads(path.read_text(encoding="utf-8"))
            validate_execution_log(
                execution, protocol=protocol, protocol_sha256=protocol_sha
            )
            if path.stem != execution["execution_id"]:
                raise CryptoSyntheticExecutorError(
                    "execution_log_invalid", "execution filename binding mismatch"
                )
            if execution["status"] == "succeeded":
                spec = read_experiment_spec(
                    execution["experiment_id"],
                    reports_root=reports_root,
                    evaluated_at=evaluated_at,
                )
                if spec["spec_sha256"] != execution["spec_sha256"]:
                    raise CryptoSyntheticExecutorError(
                        "execution_log_invalid", "execution spec binding mismatch"
                    )
                result_path = (
                    Path(reports_root)
                    / "automation"
                    / "crypto_experiment_lab"
                    / "results"
                    / execution["experiment_id"]
                    / f"{execution['result_id']}.json"
                )
                if result_path.is_symlink():
                    raise CryptoSyntheticExecutorError(
                        "execution_log_invalid", "bound result cannot be a symlink"
                    )
                result = json.loads(result_path.read_text(encoding="utf-8"))
                validate_experiment_result(result, spec, evaluated_at=evaluated_at)
                if result["result_sha256"] != execution["result_sha256"]:
                    raise CryptoSyntheticExecutorError(
                        "execution_log_invalid", "execution result binding mismatch"
                    )
                succeeded += 1
            else:
                failed += 1
        except (OSError, json.JSONDecodeError, CryptoExperimentLabError, CryptoSyntheticExecutorError) as exc:
            errors.append(f"execution:{path.name}:{exc}")
    return {
        "executions": succeeded + failed,
        "succeeded": succeeded,
        "failed": failed,
        "invalid_artifacts": len(errors),
        "errors": errors,
    }
