"""Measured taker cost model v3 (2026-09-28): frozen, reproducible, opt-in, bound to the channel.

Pins four things:
1. the committed snapshot is exactly the rebuild of its committed source under the rule
   (so nobody can hand-edit a coin's cost), and its sha256 is the one specs declare;
2. historical specs are costed bit-identically with the v2.27 tiers;
3. a declared spec is costed from the snapshot everywhere the shell prices a leg, and an
   explicit config cannot silently replace the declared basis;
4. the spec gate ties the model to the validation channel in both directions.
"""
from __future__ import annotations

import copy
import json

import pytest

from quantbox.research.candidate_spec_v2 import (
    AUDIT_PASSED_SYMBOLS,
    SIGNIFICANCE_POLICY_KEY,
    TRIAL_SPEC_OK,
    VALIDATION_CHANNEL_V1,
    validate_candidate_spec,
)
from quantbox.research.cost_model_v3 import (
    CURRENT_SNAPSHOT_ID,
    SNAPSHOT_DIR,
    CostModelV3Error,
    build_snapshot,
    canonical_sha256,
    declaration_for_snapshot,
    load_snapshot,
)
from quantbox.research.v2_execution_shell import (
    SLIPPAGE_TIER_BPS,
    SYMBOL_SLIPPAGE_TIER,
    BacktestConfig,
    ExecutionShellError,
    backtest_config_for_spec,
    describe_cost_model,
    resolve_backtest_config,
    round_trip_cost,
    slippage_bps_for,
)

# The value every v3 spec written against this snapshot declares.  Changing the snapshot
# file must fail here, not silently re-cost those specs.
SNAPSHOT_SHA256 = "898c49e55e61935fcafcde710c120542f7b44cb4f9a7c616c19e587a48309e7a"


def _source() -> dict:
    snapshot = load_snapshot(CURRENT_SNAPSHOT_ID)
    return json.loads((SNAPSHOT_DIR / snapshot["source"]["file"]).read_text(encoding="utf-8"))


def _channel_spec(**cost_overrides) -> dict:
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    spec["spec_id"] = "cost_v3_probe"
    spec[SIGNIFICANCE_POLICY_KEY] = VALIDATION_CHANNEL_V1
    spec["cost_assumption"] = {**declaration_for_snapshot(), **cost_overrides}
    return spec


def test_committed_snapshot_is_the_pure_rebuild_of_its_committed_source():
    snapshot = load_snapshot(CURRENT_SNAPSHOT_ID, expected_sha256=SNAPSHOT_SHA256)
    source = _source()
    assert snapshot["source"]["sha256"] == canonical_sha256(source)
    rebuilt = build_snapshot(
        source,
        snapshot_id=CURRENT_SNAPSHOT_ID,
        decided_at=snapshot["decided_at"],
        source_file=snapshot["source"]["file"],
    )
    assert rebuilt == snapshot
    assert set(snapshot["per_symbol"]) == set(AUDIT_PASSED_SYMBOLS)
    assert snapshot["source"]["diagnostic_stream_not_admission_evidence"] is True


def test_rule_reproduces_the_worked_examples():
    per = load_snapshot(CURRENT_SNAPSHOT_ID)["per_symbol"]
    # p90 branch: mean(0.00653, 0.00653) + 0.5 -> ceil 0.1 = 0.6 (v2.27 said 2.5).
    assert per["BTC"]["basis"] == "p90" and per["BTC"]["slippage_bps"] == 0.6
    assert per["SOL"]["slippage_bps"] == 1.1
    # Unfillable > 5%: fillable p99 + 0.5 = 4.06, but the v2.27 tier (5.0) binds.
    assert per["ARB"]["unfillable_share"] > 0.05 and per["ARB"]["slippage_bps"] == 5.0
    # Unfillable > 5% and the measured p99 (18.33 + 0.5) exceeds the thin tier (10).
    assert per["PARTI"]["slippage_bps"] == 18.9
    for symbol in ("ARB", "HYPE", "PARTI", "XLM"):
        assert per[symbol]["basis"].startswith("p99_or_v1_tier")
        assert per[symbol]["slippage_bps"] >= per[symbol]["v1_tier_bps"]
    # Two-sided: some coins got more expensive than their v2.27 tier.
    assert per["HMSTR"]["slippage_bps"] > per["HMSTR"]["v1_tier_bps"]
    assert per["KAITO"]["slippage_bps"] > per["KAITO"]["v1_tier_bps"]


def test_historical_specs_are_costed_bit_identically():
    legacy = copy.deepcopy(TRIAL_SPEC_OK)
    cfg = backtest_config_for_spec(legacy)
    assert cfg == BacktestConfig() and cfg.slippage_overrides == ()
    for symbol, tier in SYMBOL_SLIPPAGE_TIER.items():
        assert slippage_bps_for(symbol, cfg) == SLIPPAGE_TIER_BPS[tier]
    explicit = BacktestConfig(taker_bps=7.0)
    assert resolve_backtest_config(legacy, explicit) is explicit
    assert describe_cost_model(legacy)["model"] == "frozen_tiers_v2.27"


def test_declared_spec_is_costed_from_the_snapshot_and_cannot_be_overridden():
    spec = _channel_spec()
    cfg = backtest_config_for_spec(spec)
    per = load_snapshot(CURRENT_SNAPSHOT_ID)["per_symbol"]
    assert dict(cfg.slippage_overrides) == {s: r["slippage_bps"] for s, r in per.items()}
    assert round_trip_cost(5.0, cfg, "BTC") == pytest.approx(2 * (5.0 + 0.6) / 10_000 * 5.0)
    with pytest.raises(ExecutionShellError, match="not priced"):
        slippage_bps_for("LIT", cfg)
    assert resolve_backtest_config(spec, None) == cfg
    assert resolve_backtest_config(spec, backtest_config_for_spec(spec)) == cfg
    with pytest.raises(ExecutionShellError, match="silently change"):
        resolve_backtest_config(spec, BacktestConfig())
    assert describe_cost_model(spec) == {
        "model": "measured_taker_v3",
        "snapshot_id": CURRENT_SNAPSHOT_ID,
        "snapshot_sha256": SNAPSHOT_SHA256,
    }


def test_prereg_cost_floor_follows_the_declared_model():
    from quantbox.research.prereg_feasibility import run_prereg_feasibility_gate

    def floor(spec):
        doc = run_prereg_feasibility_gate(
            spec_id="cost_v3_floor", leverage=3.0, stop_fraction=0.5,
            n_events_expected=2000, n_trials_if_registered=87,
            bar_counts={"BTC": 32_000, "SOL": 30_000}, hold_bars={"BTC": 24, "SOL": 24},
            shuffle_scope="per_symbol", spec=spec,
        )
        return doc["minimum_detectable_edge"]["gate_1"]["cost_by_symbol"]

    spec = _channel_spec()
    spec["entry_rule"].update(leverage=3, stop_fraction=0.5)
    assert floor(spec) == {
        "BTC": round(2 * (5.0 + 0.6) / 10_000 * 3.0, 6),
        "SOL": round(2 * (5.0 + 1.1) / 10_000 * 3.0, 6),
    }
    legacy = copy.deepcopy(TRIAL_SPEC_OK)
    assert floor(legacy)["SOL"] == round(2 * (5.0 + 5.0) / 10_000 * 3.0, 6)


def test_spec_gate_binds_the_model_to_the_channel_both_ways():
    assert validate_candidate_spec(_channel_spec()) == []

    legacy_with_v3 = copy.deepcopy(TRIAL_SPEC_OK)
    legacy_with_v3["cost_assumption"] = declaration_for_snapshot()
    assert any("only for specs that declare" in e for e in validate_candidate_spec(legacy_with_v3))

    channel_with_tiers = copy.deepcopy(TRIAL_SPEC_OK)
    channel_with_tiers[SIGNIFICANCE_POLICY_KEY] = VALIDATION_CHANNEL_V1
    assert any("requires cost_assumption.model" in e for e in validate_candidate_spec(channel_with_tiers))

    cases = {
        "does not match the declared sha256": {"snapshot_sha256": "0" * 64},
        "needs exactly": {"slippage_bps": 1},
        "per_leg_notional_usdt": {"per_leg_notional_usdt": 500},
        "taker_bps": {"taker_bps": 2},
        "funding": {"funding": "ignored"},
        "unreadable": {"snapshot_id": "measured_taker_v3_19990101"},
    }
    for needle, override in cases.items():
        errors = validate_candidate_spec(_channel_spec(**override))
        assert any(needle in e for e in errors), (needle, errors)


def test_build_refuses_sources_it_cannot_honestly_price():
    source = _source()
    kwargs = {"snapshot_id": CURRENT_SNAPSHOT_ID, "decided_at": "2026-09-28", "source_file": "x"}

    wrong_stream = copy.deepcopy(source)
    wrong_stream["surface"]["stream"] = "microstructure_ws"
    with pytest.raises(CostModelV3Error, match="schema-2"):
        build_snapshot(wrong_stream, **kwargs)

    missing = copy.deepcopy(source)
    missing["surface"]["instruments"] = [
        i for i in missing["surface"]["instruments"] if i["inst_id"] != "SOL-USDT-SWAP"
    ]
    with pytest.raises(CostModelV3Error, match="does not price"):
        build_snapshot(missing, **kwargs)

    leaky = copy.deepcopy(source)
    leaky["surface"]["instruments"][0]["notionals"][0]["unfillable_buy"] += 1
    with pytest.raises(CostModelV3Error, match="accounting"):
        build_snapshot(leaky, **kwargs)

    trading = copy.deepcopy(source)
    trading["order_entry"] = True
    with pytest.raises(CostModelV3Error, match="observation-only"):
        build_snapshot(trading, **kwargs)
