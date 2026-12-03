"""Validation channel v1 policy plumbing (2026-09-28): opt-in, and neutral for history.

Pins three things:
1. trial_id of every spec without the declaration is bit-identical to the old formula,
   while the declaration makes a new trial (no free re-run under a new policy);
2. the spec gate accepts only the one policy and refuses it on the closed M1/M2/M3 grounds;
3. gate 2 keeps blocking historical specs, and is disclosure-only (still computed and
   reported) for specs that declare the policy, both in discovery and in the zero-N
   pre-registration gate (which checks window reachability instead); wrapper standard
   v2 allows declared 2x/3x/5x for them and nobody else;
4. gate 6 (the mechanism interaction test) likewise keeps blocking historical specs and
   is disclosure-only for declared specs (user decision 2026-09-28): the same test, the
   same reported block, only the aggregation differs.
"""
from __future__ import annotations

import copy
import hashlib
import json

from quantbox.research.candidate_spec_v2 import (
    SIGNIFICANCE_POLICY_KEY,
    TRIAL_SPEC_OK,
    VALIDATION_CHANNEL_V1,
    validate_candidate_spec,
)
from quantbox.research.cost_model_v3 import declaration_for_snapshot
from quantbox.research.execution_wrapper_standard import (
    WRAPPER_STANDARD_V2_VERSION,
    WRAPPER_STANDARD_VERSION,
    wrapper_standard_compliance,
)
from quantbox.research.v2_layer2_gates import GATE_6_CHANNEL_ROLE
from quantbox.research.v2_trial_ledger import (
    _SPEC_SUBSTANTIVE_FIELDS,
    GlobalTrialLedger,
    mechanism_check_identity,
    trial_id_for_spec,
)


def _legacy_trial_id(spec: dict) -> str:
    """The pre-2026-09-28 formula, verbatim."""
    canonical = {k: spec.get(k) for k in _SPEC_SUBSTANTIVE_FIELDS}
    canonical["mechanism_check"] = mechanism_check_identity(spec)
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _policy_spec(**entry_overrides) -> dict:
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    spec["spec_id"] = "vc_policy_probe"
    spec[SIGNIFICANCE_POLICY_KEY] = VALIDATION_CHANNEL_V1
    # Channel specs must be costed with the measured snapshot (cost model v3).
    spec["cost_assumption"] = declaration_for_snapshot()
    spec["entry_rule"].update(entry_overrides)
    return spec


def _kind(blocker: str) -> str:
    return blocker.split("(", 1)[0]


def test_trial_id_is_unchanged_without_the_declaration_and_new_with_it():
    base = copy.deepcopy(TRIAL_SPEC_OK)
    assert trial_id_for_spec(base) == _legacy_trial_id(base)
    declared = {**base, SIGNIFICANCE_POLICY_KEY: VALIDATION_CHANNEL_V1}
    assert trial_id_for_spec(declared) != trial_id_for_spec(base)
    assert SIGNIFICANCE_POLICY_KEY not in _SPEC_SUBSTANTIVE_FIELDS


def test_real_ledger_trial_ids_still_come_from_the_legacy_formula():
    """No historical entry can carry the new key, so none of their ids can move."""
    ledger = GlobalTrialLedger.load()
    for entry in ledger.entries:
        assert SIGNIFICANCE_POLICY_KEY not in entry


def test_spec_gate_accepts_only_the_one_policy_and_not_on_closed_grounds():
    assert validate_candidate_spec(_policy_spec(leverage=3)) == []
    bad = _policy_spec()
    bad[SIGNIFICANCE_POLICY_KEY] = "validation_channel_v9"
    assert any("significance_policy" in e for e in validate_candidate_spec(bad))
    closed = copy.deepcopy(TRIAL_SPEC_OK)
    closed["hunting_ground"] = "oi_deleveraging_reversal"
    closed[SIGNIFICANCE_POLICY_KEY] = VALIDATION_CHANNEL_V1
    assert any("closed preregistered look" in e for e in validate_candidate_spec(closed))


def test_wrapper_standard_v2_only_for_declared_specs():
    for leverage in (2, 3, 5):
        res = wrapper_standard_compliance(_policy_spec(leverage=leverage, stop_fraction=0.5))
        assert res["standard_version"] == WRAPPER_STANDARD_V2_VERSION
        assert res["compliant"] is True and res["effective_leverage"] == float(leverage)
    omitted = _policy_spec(stop_fraction=0.5)
    omitted["entry_rule"].pop("leverage", None)
    assert any("LEVERAGE_NOT_DECLARED" in v for v in wrapper_standard_compliance(omitted)["violations"])
    four = wrapper_standard_compliance(_policy_spec(leverage=4, stop_fraction=0.5))
    assert any("OUTSIDE_V2_TIERS" in v for v in four["violations"])
    naked = _policy_spec(leverage=3)
    naked["entry_rule"].pop("stop_fraction", None)
    assert any("STOP_NOT_DECLARED" in v for v in wrapper_standard_compliance(naked)["violations"])
    # Without the declaration nothing changed: 3x is still off-standard under v1.
    legacy = copy.deepcopy(TRIAL_SPEC_OK)
    legacy["entry_rule"]["leverage"] = 3
    res = wrapper_standard_compliance(legacy)
    assert res["standard_version"] == WRAPPER_STANDARD_VERSION
    assert any("LEVERAGE_NOT_STANDARD" in v for v in res["violations"])


def test_prereg_gate_swaps_the_global_dsr_requirement_for_window_reachability():
    """Zero-N pre-registration follows the same policy as discovery.

    300 events over the fixture's 1279-day window: at N=87 the gate-2 requirement is
    above the plausibility ceiling, so the historical policy says "do not register".
    Under the channel that requirement is disclosed only, and the candidate is
    reachable (best case 70 events at SR 0.2 -> 299 days <= 360).  200 events are
    not (448 days), however good they might look in history.
    """
    from quantbox.research.prereg_feasibility import run_prereg_feasibility_gate

    def gate(spec, n_events):
        return run_prereg_feasibility_gate(
            spec_id="vc_prereg_probe", leverage=3.0, stop_fraction=0.5,
            n_events_expected=n_events, n_trials_if_registered=87,
            bar_counts={"BTC": 32_000, "SOL": 30_000}, hold_bars={"BTC": 24, "SOL": 24},
            shuffle_scope="per_symbol", spec=spec,
        )

    legacy = copy.deepcopy(TRIAL_SPEC_OK)
    legacy["entry_rule"].update(leverage=5, stop_fraction=0.5)
    old = gate(legacy, 300)
    assert old["gate_2_is_blocking"] is True and old["validation_channel"] is None
    assert any(b.startswith("PREREG_REQUIRED_SR_ABOVE_CEILING") for b in old["blockers"])

    new = gate(_policy_spec(leverage=3, stop_fraction=0.5), 300)
    assert new["gate_2_is_blocking"] is False
    assert new["minimum_detectable_edge"]["gate_2"]["blocker"], "still computed and disclosed"
    assert new["feasible"] is True and new["blockers"] == []
    assert new["validation_channel"]["best_case"]["days_needed"] == 299

    thin = gate(_policy_spec(leverage=3, stop_fraction=0.5), 200)
    assert thin["feasible"] is False
    assert thin["blockers"] == ["PREREG_VALIDATION_HORIZON_UNREACHABLE(needs_448d>360d_even_at_sr_0.2)"]


def test_gate_2_blocks_history_and_is_disclosure_only_under_the_channel(tmp_path):
    from quantbox.research.v2_layer2_gates import run_layer2_gate_suite

    ledger = GlobalTrialLedger(path=tmp_path / "ledger.json")
    base = run_layer2_gate_suite(copy.deepcopy(TRIAL_SPEC_OK), as_of="2026-07-12", trial_ledger=ledger)
    declared = run_layer2_gate_suite(
        _policy_spec(leverage=5, stop_fraction=0.5), as_of="2026-07-12", trial_ledger=ledger,
    )
    gate2_base = base["gate_2_multiple_testing"]
    gate2_new = declared["gate_2_multiple_testing"]
    assert gate2_base["is_blocking"] is True and gate2_new["is_blocking"] is False
    assert base["significance_policy"] is None
    assert declared["significance_policy"] == VALIDATION_CHANNEL_V1
    # The fixture fails gate 2, so both branches are really exercised: the same DSR is
    # computed and the same blocker text disclosed; only the aggregation differs.
    assert gate2_base["blocker"] and gate2_new["blocker"]
    assert gate2_base["blocker"] in base["blockers"]
    assert gate2_new["blocker"] not in declared["blockers"]
    assert gate2_new["dsr"] is not None
    assert declared["wrapper_standard_compliance"]["standard_version"] == WRAPPER_STANDARD_V2_VERSION
    assert base["wrapper_standard_compliance"]["standard_version"] == WRAPPER_STANDARD_VERSION
    assert base["cost_model"]["model"] == "frozen_tiers_v2.27"
    assert declared["cost_model"]["model"] == "measured_taker_v3"
    # Gate 6 is disclosure-only under the channel as well (user decision 2026-09-28).
    gate6_base = base["gate_6_mechanism"]
    gate6_new = declared["gate_6_mechanism"]
    assert gate6_base["is_blocking"] is True and gate6_base["role"] == "hard_gate"
    assert gate6_new["is_blocking"] is False and gate6_new["role"] == GATE_6_CHANNEL_ROLE
    if gate6_base["blocker"]:
        assert gate6_base["blocker"] in base["blockers"]
    if gate6_new["blocker"]:
        assert gate6_new["blocker"] not in declared["blockers"]
    # Every other gate still blocks.  The numbers inside differ (the declared spec is
    # costed with the measured snapshot), so compare blocker kinds, not text.
    others = {
        _kind(b) for b in base["blockers"]
        if b not in (gate2_base["blocker"], gate6_base["blocker"])
    }
    assert others and others <= {_kind(b) for b in declared["blockers"]}
    assert len(ledger.entries) == 2, "the declared spec is a new trial, recorded like any other"


def _passing_shuffle():
    from quantbox.research.v2_layer2_gates import ShuffleTestResult

    return ShuffleTestResult(
        n_permutations=200, block_hours=24, observed_avg_net=0.01, shuffled_mean=0.0,
        shuffled_p05=-0.01, shuffled_p50=0.0, shuffled_p95=0.01, perm_p_value=0.01,
        vanish_p_value=0.5, artifact_detected=False, distinctive=True,
        timing_on_carry=False, passed=True, blocker=None,
    )


def _without_role(block: dict) -> dict:
    return {k: v for k, v in block.items() if k not in ("is_blocking", "role")}


def test_gate_6_blocks_history_and_is_disclosure_only_under_the_channel():
    """Data-free: a failed mechanism test, aggregated for both kinds of spec."""
    from quantbox.research.v2_layer2_gates import MechanismTestResult, gates_to_audit_json

    failed = MechanismTestResult(
        check_method="edge_increases_in_entry_abs_z", n_events=120, bin_edges=[1.8, 2.4],
        bin_mean_nets=[0.004, 0.003, 0.002], top_bottom_contrast=-0.002,
        contrast_ci_low=-0.006, contrast_ci_high=0.002, spearman=-0.05,
        passed=False, blocker="MECHANISM_PREDICTION_NOT_CONFIRMED",
    )

    def audit(spec: dict, backtest_blockers: list[str]) -> dict:
        return gates_to_audit_json(
            spec, backtest_summary={}, backtest_blockers=list(backtest_blockers),
            shuffle=_passing_shuffle(), mechanism=failed, load_reports=[], code_commit="test",
        )

    legacy_spec = copy.deepcopy(TRIAL_SPEC_OK)
    declared_spec = _policy_spec(leverage=3, stop_fraction=0.5)

    legacy = audit(legacy_spec, [])
    assert legacy["blockers"] == ["MECHANISM_PREDICTION_NOT_CONFIRMED"]
    assert legacy["eligible_for_validation"] is False
    assert legacy["gate_6_mechanism"]["is_blocking"] is True
    assert legacy["gate_6_mechanism"]["role"] == "hard_gate"
    # Historical aggregation order is unchanged: backtest, gate 7, gate 6, ...
    assert audit(legacy_spec, ["edge_over_cost_below_3x(1.2)"])["blockers"] == [
        "edge_over_cost_below_3x(1.2)", "MECHANISM_PREDICTION_NOT_CONFIRMED",
    ]

    declared = audit(declared_spec, [])
    assert declared["blockers"] == [] and declared["eligible_for_validation"] is True
    assert declared["gate_6_mechanism"]["is_blocking"] is False
    assert declared["gate_6_mechanism"]["role"] == GATE_6_CHANNEL_ROLE
    assert audit(declared_spec, ["edge_over_cost_below_3x(1.2)"])["blockers"] == [
        "edge_over_cost_below_3x(1.2)",
    ]
    # Still computed and reported in full: only the aggregation differs.
    assert declared["gate_6_mechanism"]["passed"] is False
    assert declared["gate_6_mechanism"]["blocker"] == "MECHANISM_PREDICTION_NOT_CONFIRMED"
    assert _without_role(declared["gate_6_mechanism"]) == _without_role(legacy["gate_6_mechanism"])
