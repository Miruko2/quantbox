"""M2 唯一正式 look 的一次性执行入口。"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.paths import REPORTS_DIR
from quantbox.research.binance_metrics_m2 import M2_FORMAL_SPEC
from quantbox.research.binance_metrics_v3_join import (
    DEFAULT_JOIN_PATH,
    DEFAULT_OKX_ROOT,
)
from quantbox.research.candidate_spec_v2 import HISTORY_END, validate_candidate_spec
from quantbox.research.source_slice_binding import verify_okx_sources
from quantbox.research.v2_layer2_gates import run_layer2_gate_suite
from quantbox.research.v2_trial_ledger import GlobalTrialLedger, trial_id_for_spec

FORMAL_DIR = REPORTS_DIR / "binance_metrics_v3"
FORMAL_SPEC_PATH = FORMAL_DIR / "m2_executable_spec.json"
FORMAL_RESULT_PATH = FORMAL_DIR / "m2_formal_result.json"
FORMAL_FAILURE_PATH = FORMAL_DIR / "m2_formal_result.failed.json"
EXPECTED_N_BEFORE = 84
EXPECTED_N_AFTER = 85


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
    """在读收益前绑定规格、PIT 产物与本次实际会读取的 OKX 源。

    `allow_slice_binding`（T6，2026-09-28 用户启用；默认关闭）：整文件哈希不一致时
    改比已证明等价的沙盒切片，见 `source_slice_binding.verify_okx_sources`。
    """
    if not FORMAL_SPEC_PATH.is_file():
        raise RuntimeError(f"M2 formal spec artifact missing: {FORMAL_SPEC_PATH}")
    spec_doc = json.loads(FORMAL_SPEC_PATH.read_text(encoding="utf-8"))
    if spec_doc.get("spec") != M2_FORMAL_SPEC:
        raise RuntimeError("M2 spec artifact differs from executable M2_FORMAL_SPEC")
    boundary = spec_doc.get("boundary_state") or {}
    if not boundary.get("performance_evaluation_authorized"):
        raise RuntimeError("M2 formal performance evaluation has not been authorized")
    if spec_doc.get("status") != "formal_performance_authorized_pending_single_run":
        raise RuntimeError("M2 formal spec status is not pending a single authorized run")
    errors = validate_candidate_spec(M2_FORMAL_SPEC)
    if errors:
        raise RuntimeError(f"M2 formal spec failed closed validation: {errors}")

    provenance_path = DEFAULT_JOIN_PATH.with_suffix(".provenance.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    panel_hash = _sha256(DEFAULT_JOIN_PATH)
    if provenance.get("panel_sha256") != panel_hash:
        raise RuntimeError("M2 PIT panel hash differs from its frozen provenance")
    if not provenance.get("ready") or provenance.get("contains_performance_labels"):
        raise RuntimeError("M2 PIT provenance is not ready or contains performance labels")

    okx = verify_okx_sources(
        provenance=provenance,
        provenance_path=provenance_path,
        panel_sha256=panel_hash,
        symbols=M2_FORMAL_SPEC["symbols"],
        okx_root=DEFAULT_OKX_ROOT,
        allow_slice_binding=allow_slice_binding,
    )

    return {
        "formal_spec_sha256": _sha256(FORMAL_SPEC_PATH),
        "pit_panel_sha256": panel_hash,
        "pit_provenance_sha256": _sha256(provenance_path),
        "okx_source_hashes": okx["okx_source_hashes"],
        "okx_binding": {k: v for k, v in okx.items() if k != "okx_source_hashes"},
    }


def run_formal_m2() -> dict[str, Any]:
    """执行一次 M2 正式收益评估；预期真实账本 N=84 -> 85。"""
    if FORMAL_RESULT_PATH.exists() or FORMAL_FAILURE_PATH.exists():
        raise RuntimeError("M2 formal artifact already exists; refusing a second look")

    input_bindings = verify_frozen_inputs(allow_slice_binding=True)
    ledger = GlobalTrialLedger.load()
    trial_id = trial_id_for_spec(M2_FORMAL_SPEC)
    if ledger.n_trials() != EXPECTED_N_BEFORE:
        raise RuntimeError(
            f"M2 expected global N={EXPECTED_N_BEFORE}, got {ledger.n_trials()}"
        )
    if any(entry["trial_id"] == trial_id for entry in ledger.entries):
        raise RuntimeError(f"M2 trial {trial_id} is already registered")

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        gate_suite = run_layer2_gate_suite(
            M2_FORMAL_SPEC,
            as_of=HISTORY_END,
            trial_ledger=ledger,
            code_commit="uncommitted-binance-metrics-v3-m2",
        )
    except Exception as exc:
        # 一旦越过执行边界，即使工程异常也不能把这次正式读取当免费试跑。
        after_error = GlobalTrialLedger.load()
        if not any(entry["trial_id"] == trial_id for entry in after_error.entries):
            after_error.record(
                M2_FORMAL_SPEC,
                source="manual",
                stats={"formal_evaluation_status": "execution_error"},
                blockers=[f"FORMAL_EXECUTION_ERROR({type(exc).__name__})"],
            )
        failed_ledger = GlobalTrialLedger.load()
        failure = {
            "kind": "binance_metrics_v3_m2_formal_failure",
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
            f"M2 completed but ledger N is {after.n_trials()}, expected {EXPECTED_N_AFTER}"
        )
    if not any(entry["trial_id"] == trial_id for entry in after.entries):
        raise RuntimeError("M2 completed but its trial_id is absent from the ledger")

    result = {
        "kind": "binance_metrics_v3_m2_formal_result",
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
    output = run_formal_m2()
    gate_suite = output["gate_suite"]
    print(json.dumps({
        "trial_id": output["trial_id"],
        "global_trial_count": output["global_trial_count"],
        "backtest_summary": gate_suite["backtest_summary"],
        "mechanism": gate_suite["gate_6_mechanism"],
        "blockers": gate_suite["blockers"],
        "eligible_for_validation": gate_suite["eligible_for_validation"],
        "result_path": str(FORMAL_RESULT_PATH),
    }, indent=2, ensure_ascii=False))

