"""One-shot formal runner for the only preregistered M3 look."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.paths import REPORTS_DIR
from quantbox.research.binance_metrics_m3 import (
    M3_FORMAL_SPEC,
    build_m3_basket_frame,
    load_m3_pit_panel,
)
from quantbox.research.binance_metrics_v3_join import (
    DEFAULT_JOIN_PATH,
    DEFAULT_OKX_ROOT,
)
from quantbox.research.candidate_spec_v2 import HISTORY_END, validate_candidate_spec
from quantbox.research.source_slice_binding import verify_okx_sources
from quantbox.research.v2_layer2_gates import run_layer2_gate_suite
from quantbox.research.v2_trial_ledger import GlobalTrialLedger, trial_id_for_spec

FORMAL_DIR = REPORTS_DIR / "binance_metrics_v3"
FORMAL_SPEC_PATH = FORMAL_DIR / "m3_executable_spec.json"
FORMAL_RESULT_PATH = FORMAL_DIR / "m3_formal_result.json"
FORMAL_FAILURE_PATH = FORMAL_DIR / "m3_formal_result.failed.json"
EXPECTED_N_BEFORE = 85
EXPECTED_N_AFTER = 86
EXPECTED_INPUT_AUDIT = {
    "symbols": 29,
    "daily_decisions_with_any_eligible_symbol": 1023,
    "daily_decisions_width_ge_min": 1022,
    "daily_decisions_skipped_narrow": 1,
    "low_cutoff_ties_skipped": 0,
    "high_cutoff_ties_skipped": 0,
    "independent_baskets": 1022,
    "basket_legs": 6132,
    "first_decision_ts": "2022-05-28 00:00:00",
    "last_decision_ts": "2025-09-04 00:00:00",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(doc, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    temp.replace(path)


def verify_frozen_inputs(*, allow_slice_binding: bool = False) -> dict[str, Any]:
    """Bind the authorized envelope, zero-return audit, and all performance sources.

    `allow_slice_binding` (T6, enabled by the user on 2026-09-28; off by default): when
    whole-file hashes drifted, accept the proved sandbox-slice binding instead, see
    `source_slice_binding.verify_okx_sources`.
    """
    if not FORMAL_SPEC_PATH.is_file():
        raise RuntimeError(f"M3 formal spec artifact missing: {FORMAL_SPEC_PATH}")
    spec_doc = json.loads(FORMAL_SPEC_PATH.read_text(encoding="utf-8"))
    if spec_doc.get("spec") != M3_FORMAL_SPEC:
        raise RuntimeError("M3 spec artifact differs from executable M3_FORMAL_SPEC")
    boundary = spec_doc.get("boundary_state") or {}
    trial_id = trial_id_for_spec(M3_FORMAL_SPEC)
    if boundary.get("trial_id_if_formally_run") != trial_id:
        raise RuntimeError("M3 trial ID differs from the authorized boundary artifact")
    if boundary.get("global_n") != EXPECTED_N_BEFORE:
        raise RuntimeError("M3 authorized boundary does not start at N=85")
    if boundary.get("expected_global_n_after_formal_run") != EXPECTED_N_AFTER:
        raise RuntimeError("M3 authorized boundary does not end at N=86")
    if not boundary.get("performance_evaluation_authorized"):
        raise RuntimeError("M3 formal performance evaluation has not been authorized")
    if spec_doc.get("status") != "formal_performance_authorized_pending_single_run":
        raise RuntimeError("M3 formal spec status is not pending a single authorized run")
    errors = validate_candidate_spec(M3_FORMAL_SPEC)
    if errors:
        raise RuntimeError(f"M3 formal spec failed closed validation: {errors}")

    provenance_path = DEFAULT_JOIN_PATH.with_suffix(".provenance.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    panel_hash = _sha256(DEFAULT_JOIN_PATH)
    if provenance.get("panel_sha256") != panel_hash:
        raise RuntimeError("M3 PIT panel hash differs from its frozen provenance")
    if not provenance.get("ready") or provenance.get("contains_performance_labels"):
        raise RuntimeError("M3 PIT provenance is not ready or contains performance labels")

    frozen_bindings = spec_doc.get("input_bindings") or {}
    if frozen_bindings.get("pit_panel_sha256") != panel_hash:
        raise RuntimeError("M3 spec binds a different PIT panel hash")
    provenance_hash = _sha256(provenance_path)
    if frozen_bindings.get("pit_provenance_sha256") != provenance_hash:
        raise RuntimeError("M3 spec binds a different PIT provenance hash")

    panel = load_m3_pit_panel(as_of=HISTORY_END, symbols=M3_FORMAL_SPEC["symbols"])
    audit = build_m3_basket_frame(panel, spec=M3_FORMAL_SPEC).audit
    for key, expected in EXPECTED_INPUT_AUDIT.items():
        if audit.get(key) != expected:
            raise RuntimeError(
                f"M3 zero-return audit drifted at {key}: {audit.get(key)!r} != {expected!r}"
            )
    if audit.get("future_prices_read") or audit.get("performance_labels_read"):
        raise RuntimeError("M3 input audit crossed the performance boundary")

    okx = verify_okx_sources(
        provenance=provenance,
        provenance_path=provenance_path,
        panel_sha256=panel_hash,
        symbols=M3_FORMAL_SPEC["symbols"],
        okx_root=DEFAULT_OKX_ROOT,
        allow_slice_binding=allow_slice_binding,
    )

    return {
        "formal_spec_sha256": _sha256(FORMAL_SPEC_PATH),
        "pit_panel_sha256": panel_hash,
        "pit_provenance_sha256": provenance_hash,
        "okx_source_hashes": okx["okx_source_hashes"],
        "okx_binding": {k: v for k, v in okx.items() if k != "okx_source_hashes"},
        "zero_return_input_audit": audit,
    }


def run_formal_m3() -> dict[str, Any]:
    """Execute the single M3 performance evaluation and require N=85 -> 86."""
    if FORMAL_RESULT_PATH.exists() or FORMAL_FAILURE_PATH.exists():
        raise RuntimeError("M3 formal artifact already exists; refusing a second look")

    input_bindings = verify_frozen_inputs(allow_slice_binding=True)
    ledger = GlobalTrialLedger.load()
    trial_id = trial_id_for_spec(M3_FORMAL_SPEC)
    if ledger.n_trials() != EXPECTED_N_BEFORE:
        raise RuntimeError(
            f"M3 expected global N={EXPECTED_N_BEFORE}, got {ledger.n_trials()}"
        )
    if any(entry["trial_id"] == trial_id for entry in ledger.entries):
        raise RuntimeError(f"M3 trial {trial_id} is already registered")

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        gate_suite = run_layer2_gate_suite(
            M3_FORMAL_SPEC,
            as_of=HISTORY_END,
            trial_ledger=ledger,
            code_commit="uncommitted-binance-metrics-v3-m3",
        )
    except Exception as exc:
        # Crossing the execution boundary always consumes the look, even on failure.
        after_error = GlobalTrialLedger.load()
        if not any(entry["trial_id"] == trial_id for entry in after_error.entries):
            after_error.record(
                M3_FORMAL_SPEC,
                source="manual",
                stats={"formal_evaluation_status": "execution_error"},
                blockers=[f"FORMAL_EXECUTION_ERROR({type(exc).__name__})"],
            )
        failed_ledger = GlobalTrialLedger.load()
        failure = {
            "kind": "binance_metrics_v3_m3_formal_failure",
            "schema_version": 1,
            "started_at": started_at,
            "failed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "trial_id": trial_id,
            "n_before": EXPECTED_N_BEFORE,
            "n_after": failed_ledger.n_trials(),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "input_bindings": input_bindings,
        }
        _atomic_json(FORMAL_FAILURE_PATH, failure)
        raise

    after = GlobalTrialLedger.load()
    if after.n_trials() != EXPECTED_N_AFTER:
        raise RuntimeError(
            f"M3 completed but ledger N is {after.n_trials()}, expected {EXPECTED_N_AFTER}"
        )
    if not any(entry["trial_id"] == trial_id for entry in after.entries):
        raise RuntimeError("M3 completed but its trial_id is absent from the ledger")

    result = {
        "kind": "binance_metrics_v3_m3_formal_result",
        "schema_version": 1,
        "started_at": started_at,
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "trial_id": trial_id,
        "global_trial_count": {
            "before": EXPECTED_N_BEFORE,
            "after": after.n_trials(),
            "current_trial_included_in_dsr": gate_suite[
                "gate_2_multiple_testing"
            ]["n_trials_global"],
        },
        "input_bindings": input_bindings,
        "gate_suite": gate_suite,
    }
    _atomic_json(FORMAL_RESULT_PATH, result)
    return result


if __name__ == "__main__":
    output = run_formal_m3()
    gate_suite = output["gate_suite"]
    print(json.dumps({
        "trial_id": output["trial_id"],
        "global_trial_count": output["global_trial_count"],
        "backtest_summary": gate_suite["backtest_summary"],
        "mechanism": gate_suite["gate_6_mechanism"],
        "shuffle": gate_suite["gate_7_shuffle"],
        "blockers": gate_suite["blockers"],
        "eligible_for_validation": gate_suite["eligible_for_validation"],
        "result_path": str(FORMAL_RESULT_PATH),
    }, indent=2, ensure_ascii=False))
