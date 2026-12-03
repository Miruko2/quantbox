from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from quantbox.research.crypto_experiment_lab import (
    finalize_experiment_spec,
    lab_registry_summary,
    load_experiment_lab_protocol,
)
from quantbox.research.crypto_synthetic_experiment_executor import (
    CryptoSyntheticExecutorError,
    execute_synthetic_experiment,
    execution_log_summary,
    finalize_synthetic_fixture,
    load_synthetic_executor_protocol,
    validate_synthetic_fixture,
)


NOW = datetime(2026, 7, 20, 12, tzinfo=timezone.utc)
ZERO_CLOCK = lambda: 0.0  # noqa: E731 - deterministic append-only replay fixture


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


def _spec(mode: str = "synthetic_fixture") -> dict:
    protocol, protocol_sha = load_experiment_lab_protocol()
    real = mode == "historical_forward_experiment"
    source = (
        "verified_crypto_radar_forward_artifacts"
        if real
        else "synthetic_fixture_v1" if mode == "synthetic_fixture" else "none"
    )
    draft = {
        "schema_version": 1,
        "kind": "crypto_controlled_experiment_spec_v1",
        "lab_protocol_sha256": protocol_sha,
        "created_at": "2026-07-16T13:30:00Z",
        "mode": mode,
        "hypothesis": {
            "statement": "A synthetic single-field change exercises the frozen contract.",
            "falsification_condition": "Reject the fixture when its deterministic delta is not positive.",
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
            "description": "One synthetic contract field; no search or grid.",
            "changed_fields": ["synthetic.contract_flag"],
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
    return finalize_experiment_spec(draft, evaluated_at=NOW)


def _fixture(rows: list[dict] | None = None) -> dict:
    return finalize_synthetic_fixture({
        "schema_version": 1,
        "kind": "crypto_synthetic_fixture_v1",
        "synthetic_only": True,
        "real_market_data": False,
        "rows": rows or [
            {"cluster_id": "synth-1", "baseline_value": 0.1, "candidate_value": 0.2},
            {"cluster_id": "synth-2", "baseline_value": -0.1, "candidate_value": -0.2},
        ],
    })


def _failure_logs(root: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in root.glob(
            "automation/crypto_synthetic_experiment_executor/executions/*.json"
        )
    ]


def test_executor_protocol_is_frozen_and_binds_the_s6_lab(tmp_path):
    protocol, digest = load_synthetic_executor_protocol()
    _, lab_sha = load_experiment_lab_protocol()
    assert len(digest) == 64
    assert protocol["source_lab_protocol_sha256"] == lab_sha
    assert protocol["allowed_modes"] == ["schema_validation", "synthetic_fixture", "dry_run"]
    assert protocol["fixture_contract"]["path_input_allowed"] is False
    assert protocol["resource_budget"]["max_fixture_rows"] == 256
    assert all(value is False for value in protocol["semantics"].values())

    protocol["allowed_modes"].append("historical_forward_experiment")
    path = tmp_path / "executor.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(CryptoSyntheticExecutorError, match="modes are frozen"):
        load_synthetic_executor_protocol(path)


def test_fixture_hash_is_deterministic_and_path_inputs_are_impossible(tmp_path):
    first = _fixture()
    second = _fixture()
    assert first == second
    assert first["fixture_id"] == f"cxfixture-v1-{first['fixture_sha256']}"
    validate_synthetic_fixture(first)
    with pytest.raises(CryptoSyntheticExecutorError, match="paths and loaders are forbidden"):
        finalize_synthetic_fixture(tmp_path / "fixture.json")
    with pytest.raises(CryptoSyntheticExecutorError, match="finite"):
        _fixture([{"cluster_id": "synth", "baseline_value": float("nan"), "candidate_value": 1.0}])


def test_real_mode_is_refused_before_any_fixture_access(tmp_path):
    class ExplodesOnAccess:
        def __getattribute__(self, name):
            raise AssertionError(f"fixture was touched: {name}")

    with pytest.raises(CryptoSyntheticExecutorError) as caught:
        execute_synthetic_experiment(
            _spec("historical_forward_experiment"),
            ExplodesOnAccess(),
            reports_root=tmp_path,
            evaluated_at=NOW,
            monotonic=ZERO_CLOCK,
        )
    assert caught.value.code == "forbidden_real_data_mode"
    logs = _failure_logs(tmp_path)
    assert len(logs) == 1
    assert logs[0]["error"]["code"] == "forbidden_real_data_mode"
    assert logs[0]["fixture_id"] is None
    assert lab_registry_summary(reports_root=tmp_path, evaluated_at=NOW)["specs"] == 0


def test_synthetic_run_is_bounded_append_only_and_has_no_authority(tmp_path):
    spec = _spec()
    fixture = _fixture()
    first = execute_synthetic_experiment(
        spec,
        fixture,
        reports_root=tmp_path,
        evaluated_at=NOW,
        monotonic=ZERO_CLOCK,
    )
    assert first["created"] == {"spec": True, "result": True, "execution": True}
    assert first["result"]["metrics"]["synthetic_fixture_rows"] == 2
    assert first["result"]["metrics"]["synthetic_clusters"] == 2
    assert first["result"]["conclusion"]["alpha_claim"] is False
    assert all(value is False for value in first["execution"]["semantics"].values())
    assert first["execution"]["resource_usage"]["operations"] == 10

    replay = execute_synthetic_experiment(
        spec,
        fixture,
        reports_root=tmp_path,
        evaluated_at=NOW,
        monotonic=ZERO_CLOCK,
    )
    assert replay["created"] == {"spec": False, "result": False, "execution": False}
    assert replay["execution"] == first["execution"]
    assert lab_registry_summary(reports_root=tmp_path, evaluated_at=NOW) == {
        "specs": 1, "results": 1, "invalid_artifacts": 0, "errors": []
    }
    assert execution_log_summary(reports_root=tmp_path, evaluated_at=NOW) == {
        "executions": 1, "succeeded": 1, "failed": 0,
        "invalid_artifacts": 0, "errors": [],
    }


@pytest.mark.parametrize("mode", ["schema_validation", "dry_run"])
def test_schema_and_dry_modes_never_accept_or_consume_fixture_data(tmp_path, mode):
    run = execute_synthetic_experiment(
        _spec(mode),
        reports_root=tmp_path,
        evaluated_at=NOW,
        monotonic=ZERO_CLOCK,
    )
    assert run["result"]["metrics"]["synthetic_fixture_rows"] == 0
    assert run["result"]["conclusion"]["real_market_data_consumed"] is False
    with pytest.raises(CryptoSyntheticExecutorError) as caught:
        execute_synthetic_experiment(
            _spec(mode),
            _fixture(),
            reports_root=tmp_path / "reject",
            evaluated_at=NOW,
            monotonic=ZERO_CLOCK,
        )
    assert caught.value.code == "fixture_input_type"


def test_row_payload_operation_and_time_budgets_fail_closed(tmp_path):
    too_many_rows = [
        {"cluster_id": "s", "baseline_value": 0.0, "candidate_value": 1.0}
        for _ in range(257)
    ]
    cases = [
        ("rows", _fixture(too_many_rows), "row_budget_exceeded", ZERO_CLOCK),
        (
            "payload",
            _fixture([
                {"cluster_id": "x" * 100, "baseline_value": 0.0, "candidate_value": 1.0}
                for _ in range(220)
            ]),
            "payload_budget_exceeded",
            ZERO_CLOCK,
        ),
        (
            "operations",
            _fixture([
                {"cluster_id": "s", "baseline_value": 0.0, "candidate_value": 1.0}
                for _ in range(205)
            ]),
            "operation_budget_exceeded",
            ZERO_CLOCK,
        ),
    ]
    for name, fixture, code, clock in cases:
        root = tmp_path / name
        with pytest.raises(CryptoSyntheticExecutorError) as caught:
            execute_synthetic_experiment(
                _spec(), fixture, reports_root=root, evaluated_at=NOW, monotonic=clock
            )
        assert caught.value.code == code
        assert _failure_logs(root)[0]["error"]["code"] == code
        assert lab_registry_summary(reports_root=root, evaluated_at=NOW)["specs"] == 0

    ticks = iter([0.0, 0.0, 1.0, 1.0])
    with pytest.raises(CryptoSyntheticExecutorError) as caught:
        execute_synthetic_experiment(
            _spec(),
            _fixture(),
            reports_root=tmp_path / "timeout",
            evaluated_at=NOW,
            monotonic=lambda: next(ticks, 1.0),
        )
    assert caught.value.code == "timeout"
    assert _failure_logs(tmp_path / "timeout")[0]["error"]["code"] == "timeout"


def test_path_fixture_is_rejected_and_failure_log_tamper_is_visible(tmp_path):
    with pytest.raises(CryptoSyntheticExecutorError) as caught:
        execute_synthetic_experiment(
            _spec(),
            tmp_path / "forward-summary.json",
            reports_root=tmp_path,
            evaluated_at=NOW,
            monotonic=ZERO_CLOCK,
        )
    assert caught.value.code == "fixture_input_type"
    path = next(tmp_path.glob(
        "automation/crypto_synthetic_experiment_executor/executions/*.json"
    ))
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["error"]["message"] = "changed"
    path.write_text(json.dumps(payload), encoding="utf-8")
    summary = execution_log_summary(reports_root=tmp_path, evaluated_at=NOW)
    assert summary["invalid_artifacts"] == 1
    assert summary["executions"] == 0
