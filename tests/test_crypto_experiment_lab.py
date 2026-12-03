from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from quantbox.research.crypto_experiment_lab import (
    CryptoExperimentLabError,
    append_experiment_result,
    append_experiment_spec,
    experiment_eligibility,
    finalize_experiment_result,
    finalize_experiment_spec,
    lab_registry_summary,
    load_experiment_lab_protocol,
    read_experiment_spec,
)


NOW = datetime(2026, 7, 20, 12, tzinfo=timezone.utc)


def _semantics() -> dict:
    return {
        "automatic_parameter_search": False,
        "automatic_candidate_generation": False,
        "automatic_queue": False,
        "champion_promotion": False,
        "holdout_consumption": False,
        "okx_demo_enablement": False,
        "account_access": False,
        "order_entry": False,
    }


def _draft(mode: str = "synthetic_fixture") -> dict:
    protocol, protocol_sha = load_experiment_lab_protocol()
    real = mode == "historical_forward_experiment"
    if mode == "synthetic_fixture":
        source = "synthetic_fixture_v1"
    elif real:
        source = "verified_crypto_radar_forward_artifacts"
    else:
        source = "none"
    return {
        "schema_version": 1,
        "kind": "crypto_controlled_experiment_spec_v1",
        "lab_protocol_sha256": protocol_sha,
        "created_at": "2026-07-16T13:30:00Z",
        "mode": mode,
        "hypothesis": {
            "statement": "A single volatility-release guard changes the frozen primary endpoint.",
            "falsification_condition": "Reject the change when the frozen primary rule is not met.",
        },
        "data_window": {
            "source": source,
            "start_at": "2026-07-01T00:00:00Z",
            "end_at": "2026-07-18T00:00:00Z",
            "as_of": "2026-07-18T00:00:00Z",
            "holdout_consumed": False,
        },
        "candidate_change": {
            "type": "signal_rule_single_change",
            "description": "One explicitly named guard, no parameter grid.",
            "changed_fields": ["startup.volatility_release_min"],
            "candidate_count": 1,
        },
        "statistical_contract": protocol["statistical_contract"],
        "evidence_binding": {
            "analysis_protocol_sha256": protocol["source_analysis_protocol_sha256"],
            "analysis_sha256": "a" * 64 if real else None,
            "source_forward_summary_sha256": "b" * 64 if real else None,
        },
        "stop_conditions": protocol["statistical_contract"]["stop_conditions"],
        "semantics": _semantics(),
    }


def _analysis(status: str = "not_ready", *, ready: bool = False) -> dict:
    protocol, _ = load_experiment_lab_protocol()
    return {
        "status": status,
        "generated_at": "2026-07-19T00:00:00Z",
        "analysis_protocol_sha256": protocol["source_analysis_protocol_sha256"],
        "analysis_sha256": "a" * 64,
        "source_forward_summary_sha256": "b" * 64,
        "readiness": {
            "ready": ready,
            "unmet_sample_gates": [] if ready else ["calendar_days", "starting_episode_starts"],
            "data_quality_blockers": [],
        },
    }


def _result_draft(spec: dict) -> dict:
    return {
        "schema_version": 1,
        "kind": "crypto_controlled_experiment_result_v1",
        "experiment_id": spec["experiment_id"],
        "spec_sha256": spec["spec_sha256"],
        "generated_at": "2026-07-19T01:00:00Z",
        "mode": spec["mode"],
        "status": "synthetic_validated",
        "input_fingerprint": "f" * 64,
        "metrics": {"fixture_rows": 30, "contract_valid": True},
        "conclusion": {"decision": "structure_only"},
        "semantics": {
            "champion_promotion": False,
            "okx_demo_enablement": False,
            "account_access": False,
            "order_entry": False,
        },
    }


def test_lab_protocol_binds_s52_and_forbids_automation():
    protocol, digest = load_experiment_lab_protocol()
    assert len(digest) == 64
    assert protocol["source_analysis_protocol_sha256"]
    assert protocol["specification_contract"]["max_changed_fields"] == 1
    assert protocol["specification_contract"]["max_candidates"] == 1
    assert protocol["semantics"]["automatic_parameter_search"] is False
    assert protocol["semantics"]["champion_promotion"] is False
    assert protocol["semantics"]["account_access"] is False
    assert protocol["semantics"]["order_entry"] is False


def test_lab_protocol_hash_or_binding_tamper_fails_closed(tmp_path):
    protocol, _ = load_experiment_lab_protocol()
    protocol["source_analysis_protocol_sha256"] = "0" * 64
    path = tmp_path / "lab.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(CryptoExperimentLabError, match="analysis protocol binding mismatch"):
        load_experiment_lab_protocol(path)


def test_spec_hash_is_deterministic_and_parameter_grid_is_impossible():
    first = finalize_experiment_spec(_draft(), evaluated_at=NOW)
    second = finalize_experiment_spec(_draft(), evaluated_at=NOW)
    assert first == second
    assert first["experiment_id"] == f"cxlab-v1-{first['spec_sha256']}"
    bad = _draft()
    bad["candidate_change"]["changed_fields"] = ["a", "b"]
    with pytest.raises(CryptoExperimentLabError, match="exactly one changed field"):
        finalize_experiment_spec(bad, evaluated_at=NOW)
    bad = _draft()
    bad["candidate_change"]["parameter_grid"] = [1, 2, 3]
    with pytest.raises(CryptoExperimentLabError, match="unexpected"):
        finalize_experiment_spec(bad, evaluated_at=NOW)


def test_future_data_and_holdout_consumption_fail_closed():
    future = _draft()
    future["data_window"]["end_at"] = "2026-07-21T00:00:00Z"
    future["data_window"]["as_of"] = "2026-07-21T00:00:00Z"
    with pytest.raises(CryptoExperimentLabError, match="future or non-monotonic"):
        finalize_experiment_spec(future, evaluated_at=NOW)
    holdout = _draft()
    holdout["data_window"]["holdout_consumed"] = True
    with pytest.raises(CryptoExperimentLabError, match="holdout consumption"):
        finalize_experiment_spec(holdout, evaluated_at=NOW)


def test_pre_maturity_allows_only_structural_synthetic_and_dry_run():
    analysis = _analysis()
    for mode in ("schema_validation", "synthetic_fixture", "dry_run"):
        spec = finalize_experiment_spec(_draft(mode), evaluated_at=NOW)
        gate = experiment_eligibility(spec, analysis, evaluated_at=NOW)
        assert gate["allowed"] is True
        assert gate["real_market_data_consumption"] is False
    real = finalize_experiment_spec(_draft("historical_forward_experiment"), evaluated_at=NOW)
    gate = experiment_eligibility(real, analysis, evaluated_at=NOW)
    assert gate["allowed"] is False
    assert "calendar_days" in gate["blockers"]
    assert gate["champion_promotion"] is False
    assert gate["order_entry"] is False


@pytest.mark.parametrize("status", ["stale", "invalid", "data_quality_blocked"])
def test_stale_invalid_or_data_quality_analysis_blocks_real_run(status):
    real = finalize_experiment_spec(_draft("historical_forward_experiment"), evaluated_at=NOW)
    analysis = _analysis(status, ready=status == "data_quality_blocked")
    if status == "data_quality_blocked":
        analysis["readiness"]["data_quality_blockers"] = ["overdue_pending"]
    gate = experiment_eligibility(real, analysis, evaluated_at=NOW)
    assert gate["allowed"] is False
    assert gate["real_market_data_consumption"] is False


def test_ready_verified_analysis_can_open_only_the_real_research_gate():
    real = finalize_experiment_spec(_draft("historical_forward_experiment"), evaluated_at=NOW)
    gate = experiment_eligibility(real, _analysis("ready_reject", ready=True), evaluated_at=NOW)
    assert gate["allowed"] is True
    assert gate["scope"] == "verified_historical_forward_only"
    assert gate["champion_promotion"] is False
    assert gate["account_access"] is False


def test_real_candidate_cannot_be_registered_before_maturity(tmp_path):
    real = finalize_experiment_spec(_draft("historical_forward_experiment"), evaluated_at=NOW)
    blocked = experiment_eligibility(real, _analysis(), evaluated_at=NOW)
    with pytest.raises(CryptoExperimentLabError, match="registration blocked"):
        append_experiment_spec(
            real,
            reports_root=tmp_path,
            evaluated_at=NOW,
            eligibility=blocked,
        )
    assert not list(tmp_path.rglob("*.json"))


def test_append_only_spec_is_idempotent_and_tamper_evident(tmp_path):
    spec = finalize_experiment_spec(_draft(), evaluated_at=NOW)
    assert append_experiment_spec(spec, reports_root=tmp_path, evaluated_at=NOW) is True
    assert append_experiment_spec(spec, reports_root=tmp_path, evaluated_at=NOW) is False
    assert read_experiment_spec(spec["experiment_id"], reports_root=tmp_path, evaluated_at=NOW) == spec

    path = tmp_path / "automation" / "crypto_experiment_lab" / "specs" / f"{spec['experiment_id']}.json"
    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["hypothesis"]["statement"] = "changed after registration"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(CryptoExperimentLabError, match="ID or spec hash mismatch"):
        read_experiment_spec(spec["experiment_id"], reports_root=tmp_path, evaluated_at=NOW)
    with pytest.raises(CryptoExperimentLabError, match="append-only artifact collision"):
        append_experiment_spec(spec, reports_root=tmp_path, evaluated_at=NOW)


def test_duplicate_experiment_id_with_changed_body_is_rejected():
    spec = finalize_experiment_spec(_draft(), evaluated_at=NOW)
    forged = dict(spec)
    forged["hypothesis"] = dict(spec["hypothesis"])
    forged["hypothesis"]["statement"] = "different body under duplicate ID"
    with pytest.raises(CryptoExperimentLabError, match="ID or spec hash mismatch"):
        append_experiment_spec(forged, evaluated_at=NOW)


def test_result_artifacts_are_append_only_and_can_never_promote_or_trade(tmp_path):
    spec = finalize_experiment_spec(_draft(), evaluated_at=NOW)
    append_experiment_spec(spec, reports_root=tmp_path, evaluated_at=NOW)
    gate = experiment_eligibility(spec, _analysis(), evaluated_at=NOW)
    result = finalize_experiment_result(_result_draft(spec), spec, evaluated_at=NOW)
    assert append_experiment_result(
        result, spec, gate, reports_root=tmp_path, evaluated_at=NOW
    ) is True
    assert append_experiment_result(
        result, spec, gate, reports_root=tmp_path, evaluated_at=NOW
    ) is False
    summary = lab_registry_summary(reports_root=tmp_path, evaluated_at=NOW)
    assert summary == {"specs": 1, "results": 1, "invalid_artifacts": 0, "errors": []}

    forbidden = _result_draft(spec)
    forbidden["conclusion"]["champion"] = "candidate-x"
    with pytest.raises(CryptoExperimentLabError, match="forbidden fields"):
        finalize_experiment_result(forbidden, spec, evaluated_at=NOW)
    authority = _result_draft(spec)
    authority["semantics"]["order_entry"] = True
    with pytest.raises(CryptoExperimentLabError, match="forbidden authority"):
        finalize_experiment_result(authority, spec, evaluated_at=NOW)


def test_real_result_cannot_bypass_blocked_eligibility(tmp_path):
    spec = finalize_experiment_spec(_draft("historical_forward_experiment"), evaluated_at=NOW)
    draft = _result_draft(spec)
    draft["status"] = "real_evaluated"
    result = finalize_experiment_result(draft, spec, evaluated_at=NOW)
    gate = experiment_eligibility(spec, _analysis(), evaluated_at=NOW)
    with pytest.raises(CryptoExperimentLabError, match="blocked by eligibility gate"):
        append_experiment_result(
            result, spec, gate, reports_root=tmp_path, evaluated_at=NOW
        )
