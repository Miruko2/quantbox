"""Validation window runner (2026-09-28): the one authorized read past HISTORY_END.

Everything here runs on a synthetic corpus in a temp directory: five coins whose funding
has periodic crowded bursts, with (or without) a planted reversal after each burst.  No
test reads the real corpus beyond HISTORY_END, and the session guard in conftest keeps
the real validation ledger, anchor and artifact directory untouched.

Pins:
1. a planted edge that persists into the window is validated, one that stops at the
   sandbox boundary is rejected -- through the real shell, gates and ledger;
2. nothing is read or written before the window closes, without a refreshed corpus, or
   when the spec, audit, protocol or sandbox data drifted since the freeze;
3. the read is booked before any window return exists: a crash leaves a failed look that
   cannot be re-run, and a judged candidate cannot be judged again;
4. the shell refuses forward reads without a valid authorization, and only the runner
   mints one.
"""
from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import quantbox
from quantbox.research import v2_execution_shell as shell
from quantbox.research import v2_look_log
from quantbox.research import v2_validation_runner as runner
from quantbox.research.candidate_spec_v2 import (
    HISTORY_END,
    SIGNIFICANCE_POLICY_KEY,
    TRIAL_SPEC_OK,
    VALIDATION_CHANNEL_V1,
)
from quantbox.research.cost_model_v3 import declaration_for_snapshot
from quantbox.research.v2_layer2_gates import (
    GATE_6_CHANNEL_ROLE,
    MechanismTestResult,
    mechanism_to_audit_dict,
    run_mechanism_gate,
)
from quantbox.research.v2_trial_ledger import (
    GlobalTrialLedger,
    deflated_sharpe,
    trial_id_for_spec,
)
from quantbox.research.v2_validation_channel import (
    PROTOCOL_PATH,
    STATE_READ_FAILED,
    ValidationChannelError,
    ValidationLedger,
    load_validation_protocol,
    shortlist_candidate_from_discovery,
    verify_validation_ledger,
)
from quantbox.research.v2_validation_runner import (
    ValidationReadFailed,
    ValidationRunnerError,
    decide_verdict,
    preflight_validation_window,
    run_validation_window,
)

SYMBOLS = ["BTC", "ETH", "SOL", "XRP", "DOGE"]
SHORTLIST = "synthetic-2026-09"
FREEZE_AT = datetime(2026, 9, 30, 12, tzinfo=timezone.utc)
# The window starts at the first 00:00 UTC after the freeze and runs 90 days (2026-09-28).
WINDOW_START = "2026-10-01"
WINDOW_END = "2026-12-30"
AFTER_CLOSE = datetime(2026, 12, 31, 1, tzinfo=timezone.utc)
CORPUS_END = "2027-01-02"


# ----------------------------------------------------------------------------
# Synthetic world
# ----------------------------------------------------------------------------


def _write_corpus(root: Path, *, planted_until: str | None, end: str = CORPUS_END) -> None:
    """Funding bursts every 6 days per coin; optionally a 1.5% reversal after each."""
    idx = pd.date_range("2025-01-01", end, freq="h")
    fidx = idx[idx.hour % 8 == 0]
    cut = pd.Timestamp(planted_until) if planted_until else None
    for k, sym in enumerate(SYMBOLS):
        rng = np.random.default_rng(7 + k)
        rate = rng.normal(1e-4, 2e-5, len(fidx))
        drift = np.zeros(len(idx))
        sign = 1.0
        for b in range((k * 3) % 18 + 30, len(fidx) - 4, 18):
            rate[b:b + 2] = sign * 9e-4
            if cut is None or fidx[b] < cut:
                i0 = int(idx.searchsorted(fidx[b])) + 1
                drift[i0:i0 + 24] += -sign * 0.015 / 24
            sign = -sign
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.002, len(idx)) + drift))
        open_ = np.concatenate(([100.0], close[:-1]))
        wiggle = np.abs(rng.normal(0, 0.0005, len(idx)))
        ohlcv = pd.DataFrame({
            "open": open_,
            "high": np.maximum(open_, close) * (1 + wiggle),
            "low": np.minimum(open_, close) * (1 - wiggle),
            "close": close,
            "volume": np.full(len(idx), 1e6),
        }, index=idx)
        ohlcv.index.name = "dt"
        folder = root / f"{sym}-USDT-SWAP"
        folder.mkdir(parents=True, exist_ok=True)
        ohlcv.to_parquet(folder / "ohlcv_1h.parquet")
        pd.DataFrame({"rate": rate, "source": "synthetic"}, index=fidx).to_parquet(
            folder / "funding.parquet"
        )


def _channel_spec() -> dict:
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    spec["spec_id"] = "vr_synthetic_funding_001"
    spec["symbols"] = list(SYMBOLS)
    spec["entry_rule"].update(leverage=3, stop_fraction=0.5, k_periods=2)
    spec["backtest_window"] = {"start": "2025-01-01", "end": "2025-09-06"}
    spec[SIGNIFICANCE_POLICY_KEY] = VALIDATION_CHANNEL_V1
    spec["cost_assumption"] = declaration_for_snapshot()
    return spec


def _discovery_audit(spec: dict) -> dict:
    """The fields a layer-2 audit carries, computed by the same shell (history only)."""
    prepared = shell.prepare_backtest_inputs(spec, as_of=HISTORY_END)
    result, reports = shell.run_backtest(spec, as_of=HISTORY_END, prepared=prepared)
    mechanism = run_mechanism_gate(
        spec, result.per_event, prepared, backtest_config=shell.resolve_backtest_config(spec, None),
    )
    return {
        "kind": "v2_layer2_gate_suite",
        "schema_version": 1,
        "spec_id": spec["spec_id"],
        "hunting_ground": spec["hunting_ground"],
        "significance_policy": VALIDATION_CHANNEL_V1,
        "cost_model": shell.describe_cost_model(spec),
        "backtest_summary": {
            "n_events": result.n_events,
            "avg_gross_margin_ret": result.avg_gross_return,
            "avg_net_margin_ret": result.avg_net_return,
            "median_net_margin_ret": result.median_net_return,
            "positive_rate": result.positive_rate,
            "max_drawdown_on_margin": result.max_drawdown_on_margin,
            "liquidation_events": result.liquidation_events,
            "edge_over_cost_ratio": result.edge_over_cost_ratio,
        },
        "gate_2_multiple_testing": {
            "trial_id": trial_id_for_spec(spec),
            **deflated_sharpe([p["net_margin_ret"] for p in result.per_event], n_trials=87),
            "is_blocking": False,
        },
        "gate_6_mechanism": mechanism_to_audit_dict(
            spec, mechanism, is_blocking=False, role=GATE_6_CHANNEL_ROLE,
        ),
        "load_reports": [r.__dict__ for r in reports],
        "blockers": [],
        "eligible_for_validation": True,
    }


class World:
    """Synthetic corpus + frozen shortlist of one candidate, all under tmp_path."""

    def __init__(self, tmp_path: Path, monkeypatch, *, planted_until=None, corpus_end=CORPUS_END):
        self.root = tmp_path / "okx"
        _write_corpus(self.root, planted_until=planted_until, end=corpus_end)
        monkeypatch.setattr(shell, "PERP_OKX_DIR", self.root)
        self.monkeypatch = monkeypatch
        self.spec_path = tmp_path / "spec.json"
        self.audit_path = tmp_path / "audit.json"
        self.ledger_path = tmp_path / "validation_ledger.json"
        self.anchor_path = tmp_path / "anchor.json"
        self.artifact_dir = tmp_path / "artifacts"
        self.trials = GlobalTrialLedger(path=tmp_path / "trials.json")
        spec = _channel_spec()
        self.spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
        self.spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        self.audit_path.write_text(json.dumps(_discovery_audit(self.spec)), encoding="utf-8")
        self.audit = json.loads(self.audit_path.read_text(encoding="utf-8"))
        self.trials.record(self.spec, source="layer2", stats={}, blockers=[])
        self.trial_id = trial_id_for_spec(self.spec)
        candidate = shortlist_candidate_from_discovery(self.spec, self.audit, trial_ledger=self.trials)
        self.freeze = ValidationLedger.load(self.ledger_path).freeze_shortlist(
            shortlist_id=SHORTLIST, candidates=[candidate], frozen_at=FREEZE_AT, now=FREEZE_AT,
        )
        self.at(AFTER_CLOSE)

    def at(self, moment: datetime) -> None:
        self.monkeypatch.setattr(runner, "_utcnow", lambda: moment)

    def kwargs(self, **overrides) -> dict:
        return {
            "shortlist_id": SHORTLIST,
            "trial_id": self.trial_id,
            "spec_path": self.spec_path,
            "discovery_audit_path": self.audit_path,
            "ledger_path": self.ledger_path,
            "artifact_dir": self.artifact_dir,
            "trial_ledger": self.trials,
            **overrides,
        }

    def run(self, **overrides) -> dict:
        return run_validation_window(
            **self.kwargs(**overrides), anchor_path=self.anchor_path, code_commit="test-commit",
        )

    def kinds(self) -> list[str]:
        return [e["kind"] for e in ValidationLedger.load(self.ledger_path).entries]


# ----------------------------------------------------------------------------
# End to end
# ----------------------------------------------------------------------------


def test_a_persisting_edge_is_validated_once_and_only_once(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)
    member = world.freeze["candidates"][0]
    assert world.freeze["window_start"] == WINDOW_START
    assert member["window_end"] == WINDOW_END and member["n_trials_for_dsr"] == 1

    report = preflight_validation_window(**world.kwargs())
    assert report["ready"] is True, report["blockers"]
    assert report["reads_window_performance"] is False and report["writes"] is False
    assert report["discovery_reproduction"]["passed"] is True
    assert report["corpus_coverage"]["passed"] is True
    assert world.kinds() == ["shortlist_freeze"] and not world.anchor_path.exists()

    out = world.run()
    assert out["verdict"] == "validated", out["reasons"]
    assert world.kinds() == ["shortlist_freeze", "window_read", "verdict"]
    check = verify_validation_ledger(world.ledger_path, anchor_path=world.anchor_path)
    assert check["anchor_status"] == "current" and check["passed"] is True

    artifact_file = Path(out["artifact"])
    artifact = json.loads(artifact_file.read_text(encoding="utf-8"))
    from quantbox.research.v2_validation_channel import document_sha256

    assert document_sha256(artifact) == out["artifact_sha256"]
    verdict_entry = ValidationLedger.load(world.ledger_path).verdicts()[0]
    assert verdict_entry["summary"]["artifact_sha256"] == out["artifact_sha256"]
    assert verdict_entry["read_entry_hash"] == out["read_entry_hash"] == artifact["read_entry_hash"]
    assert artifact["eligible_for_promotion"] is False
    assert artifact["significance"]["n_trials"] == 1
    membership = artifact["membership"]
    assert membership["in_window"] == len(artifact["per_event"]) >= artifact["power_floor"]
    assert all(
        pd.Timestamp(WINDOW_START) < pd.Timestamp(e["entry_ts"]) <= pd.Timestamp(WINDOW_END)
        for e in artifact["per_event"]
    )
    # Gate 6 is in the verdict report twice, both disclosure only: the frozen discovery
    # block as audited, and the same test recomputed on the window events.
    assert artifact["discovery_gate_6_mechanism"] == world.audit["gate_6_mechanism"]
    window_gate6 = artifact["window_gate_6_mechanism"]
    assert window_gate6["is_blocking"] is False
    assert window_gate6["role"] == runner.WINDOW_GATE_6_ROLE
    assert window_gate6["check_method"] == world.spec["falsifiable_prediction"]["check_method"]
    assert window_gate6["n_events"] == len(artifact["per_event"])
    assert not any("MECHANISM" in r.upper() for r in artifact["reasons"])
    assert artifact["survival"]["blockers"] == [] and artifact["behaviour"]["passed"] is True

    with pytest.raises(ValidationRunnerError, match="CANDIDATE_JUDGED"):
        world.run()
    assert world.kinds() == ["shortlist_freeze", "window_read", "verdict"]


def test_an_edge_that_stops_at_the_boundary_is_rejected(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, planted_until=HISTORY_END)
    out = world.run()
    assert out["verdict"] == "rejected"
    assert any(r.startswith("DEFLATED_SHARPE_BELOW") for r in out["reasons"])
    assert any(r.startswith("MEAN_NET_NOT_POSITIVE") for r in out["reasons"])


def test_gate_6_on_the_window_is_disclosed_and_never_decides_the_verdict(tmp_path, monkeypatch):
    """A failed, or even an uncomputable, window mechanism test leaves the verdict alone."""

    def failing(spec, per_event, prepared, **_kwargs):
        return MechanismTestResult(
            check_method=spec["falsifiable_prediction"]["check_method"], n_events=len(per_event),
            bin_edges=[], bin_mean_nets=[], top_bottom_contrast=-0.01, contrast_ci_low=-0.02,
            contrast_ci_high=0.0, spearman=-0.1, passed=False,
            blocker="MECHANISM_PREDICTION_NOT_CONFIRMED",
        )

    def broken(*_args, **_kwargs):
        raise shell.ExecutionShellError("M2 daily block bootstrap sampled an empty strategy path")

    for name, stub in (("failing", failing), ("broken", broken)):
        root = tmp_path / name
        root.mkdir()
        world = World(root, monkeypatch)
        monkeypatch.setattr(runner, "run_mechanism_gate", stub)
        out = world.run()
        assert out["verdict"] == "validated", (name, out["reasons"])
        assert world.kinds() == ["shortlist_freeze", "window_read", "verdict"]
        artifact = json.loads(Path(out["artifact"]).read_text(encoding="utf-8"))
        gate6 = artifact["window_gate_6_mechanism"]
        assert gate6["is_blocking"] is False and gate6["role"] == runner.WINDOW_GATE_6_ROLE
        if name == "failing":
            assert gate6["passed"] is False
            assert gate6["blocker"] == "MECHANISM_PREDICTION_NOT_CONFIRMED"
        else:
            assert gate6["measurable"] is False and "empty strategy path" in gate6["reason"]


def test_the_runner_recounts_the_search_as_of_the_freeze(tmp_path, monkeypatch):
    """A shortlist that under-reported n_screened (and so planned a shorter window) is not read.

    The frozen candidate says 1 spec was screened; the look log shows a second spec whose
    returns were computed before the freeze.  Nothing is read or written.
    """
    world = World(tmp_path, monkeypatch)
    assert world.freeze["candidates"][0]["horizon"]["n_screened"] == 1
    # Two unregistered variants looked at before the freeze: the recount is >= 2 whatever
    # the wall clock says about the World's own ledger entry.
    for z in (2.5, 3.0):
        other = dict(world.spec, spec_id=f"vr_unregistered_z{z:g}")
        other["entry_rule"] = {**world.spec["entry_rule"], "z_threshold": z}
        v2_look_log.record_look(
            spec=other, trial_id=trial_id_for_spec(other), as_of=HISTORY_END,
            n_candidate_events=40, sample_unit="event", corpus_root=world.root,
            now=FREEZE_AT - timedelta(hours=1),
        )
    _assert_refused(world, "IDENTITY_MISMATCH(horizon_inputs)")


def test_discovery_reproduction_is_a_look_and_the_window_read_is_not(tmp_path, monkeypatch):
    """With the corpus counted as real: history backtests are logged, the window read is not."""
    monkeypatch.setattr(v2_look_log, "DATA_DIR", tmp_path)
    world = World(tmp_path, monkeypatch)
    looks = v2_look_log.read_looks()
    assert [e["caller"].split(":")[-1] for e in looks] == ["_discovery_audit"]
    out = world.run()
    assert out["verdict"] == "validated", out["reasons"]
    looks = v2_look_log.read_looks()
    assert [e["caller"] for e in looks][1:] == ["quantbox.research.v2_validation_runner:reproduce_discovery"]
    assert {e["scope"] for e in looks} == {v2_look_log.SCOPE_HISTORY}
    assert {e["as_of"] for e in looks} == {HISTORY_END}, "no look past the sandbox boundary"
    assert {e["trial_id"] for e in looks} == {world.trial_id}
    # The window read itself is the validation ledger's window_read entry.
    assert world.kinds() == ["shortlist_freeze", "window_read", "verdict"]


# ----------------------------------------------------------------------------
# Refusals before the read (nothing read, nothing written)
# ----------------------------------------------------------------------------


def _assert_refused(world: World, needle: str, **overrides) -> None:
    report = preflight_validation_window(**world.kwargs(**overrides))
    assert report["ready"] is False and any(needle in b for b in report["blockers"]), report["blockers"]
    with pytest.raises(ValidationRunnerError, match=re.escape(needle)):
        world.run(**overrides)
    assert world.kinds() == ["shortlist_freeze"]
    assert not world.anchor_path.exists() and not world.artifact_dir.exists()


def test_no_interim_look_before_the_window_closes(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)
    world.at(datetime(2026, 12, 30, 23, 59, tzinfo=timezone.utc))
    _assert_refused(world, "WINDOW_NOT_CLOSED")


def test_the_corpus_must_be_refreshed_through_window_end(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch, corpus_end="2026-12-20")
    _assert_refused(world, "CORPUS_NOT_READY(BTC:ohlcv_1h")


def test_spec_audit_and_protocol_drift_are_refused(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)
    tampered = dict(world.spec, created_at="2026-10-01T00:00:00+00:00")
    edited = tmp_path / "spec_edited.json"
    edited.write_text(json.dumps(tampered), encoding="utf-8")
    _assert_refused(world, "IDENTITY_MISMATCH(spec_sha256)", spec_path=edited)
    report = preflight_validation_window(**world.kwargs(spec_path=edited))
    assert report["identity"]["horizon_inputs"] is None, "not checked is not a second mismatch"
    assert report["blockers"] == ["IDENTITY_MISMATCH(spec_sha256)"]

    audit = dict(world.audit, eligible_for_validation="edited")
    edited_audit = tmp_path / "audit_edited.json"
    edited_audit.write_text(json.dumps(audit), encoding="utf-8")
    _assert_refused(world, "IDENTITY_MISMATCH(discovery_audit_sha256)", discovery_audit_path=edited_audit)

    protocol, _ = load_validation_protocol()
    protocol["validation"]["verdict_rule"]["note_added_after_freeze"] = True
    drifted = tmp_path / "protocol.json"
    drifted.write_text(json.dumps(protocol), encoding="utf-8")
    _assert_refused(world, "PROTOCOL_CHANGED_SINCE_FREEZE", protocol_path=drifted)
    assert Path(PROTOCOL_PATH).exists()


def test_sandbox_data_that_changed_after_the_freeze_is_refused(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)
    path = world.root / "BTC-USDT-SWAP" / "ohlcv_1h.parquet"
    frame = pd.read_parquet(path)
    inside = frame.index <= pd.Timestamp("2025-09-06")
    frame.loc[inside, "open"] *= 1 + np.random.default_rng(0).normal(0, 1e-3, int(inside.sum()))
    frame.to_parquet(path)
    _assert_refused(world, "DISCOVERY_NOT_REPRODUCED")


# ----------------------------------------------------------------------------
# The look is booked before the window is read
# ----------------------------------------------------------------------------


def test_a_failure_after_opening_is_booked_and_cannot_be_rerun(tmp_path, monkeypatch):
    world = World(tmp_path, monkeypatch)

    def boom(ctx, authorization):
        raise RuntimeError("engineering failure inside the window read")

    monkeypatch.setattr(runner, "_evaluate_window", boom)
    with pytest.raises(ValidationReadFailed, match="only a user ruling"):
        world.run()
    assert world.kinds() == ["shortlist_freeze", "window_read", "window_read_failure"]
    ledger = ValidationLedger.load(world.ledger_path)
    assert ledger.candidate_state(SHORTLIST, world.trial_id) == STATE_READ_FAILED
    failure = ledger.entries[-1]
    assert "engineering failure" in failure["error"]
    assert verify_validation_ledger(world.ledger_path, anchor_path=world.anchor_path)["anchor_status"] == "current"
    assert not world.artifact_dir.exists()

    monkeypatch.undo()
    world.monkeypatch.setattr(shell, "PERP_OKX_DIR", world.root)
    world.at(AFTER_CLOSE)
    with pytest.raises(ValidationRunnerError, match="CANDIDATE_READ_FAILED"):
        world.run()


# ----------------------------------------------------------------------------
# The shell's side of the authorization
# ----------------------------------------------------------------------------


def test_the_shell_refuses_forward_reads_without_a_valid_authorization(tmp_path, monkeypatch):
    _write_corpus(tmp_path, planted_until=None)
    monkeypatch.setattr(shell, "PERP_OKX_DIR", tmp_path)
    with pytest.raises(shell.ExecutionShellError, match="invades forward-only zone"):
        shell.load_symbol("BTC", "2026-10-10", require_funding=True)

    good = shell.ForwardReadAuthorization(SHORTLIST, "0" * 16, HISTORY_END, "2026-10-10", "a" * 64)
    data, _ = shell.load_symbol("BTC", "2026-10-10", require_funding=True, forward_read=good)
    assert data.ohlcv.index.max() == pd.Timestamp("2026-10-10")
    with pytest.raises(shell.ExecutionShellError, match="invades forward-only zone"):
        shell.load_symbol("BTC", "2026-10-11", require_funding=True, forward_read=good)

    malformed = (
        shell.ForwardReadAuthorization(SHORTLIST, "0" * 16, "2026-07-01", "2026-10-10", "a" * 64),
        shell.ForwardReadAuthorization(SHORTLIST, "0" * 16, HISTORY_END, HISTORY_END, "a" * 64),
        shell.ForwardReadAuthorization(SHORTLIST, "0" * 16, HISTORY_END, "2026-10-10", "not-a-hash"),
        shell.ForwardReadAuthorization(SHORTLIST, "0" * 16, HISTORY_END, "2026/10/10", "a" * 64),
    )
    for auth in malformed:
        with pytest.raises(shell.ExecutionShellError):
            shell.load_symbol("BTC", "2026-10-10", require_funding=True, forward_read=auth)

    legacy = _channel_spec()
    legacy.pop(SIGNIFICANCE_POLICY_KEY)
    legacy["cost_assumption"] = copy.deepcopy(TRIAL_SPEC_OK["cost_assumption"])
    with pytest.raises(shell.ExecutionShellError, match="only for specs that declare"):
        shell.prepare_validation_window_inputs(legacy, forward_read=good)
    # The historical entry point is untouched: it still cannot be pointed past the boundary.
    with pytest.raises(shell.ExecutionShellError, match="invades forward-only zone"):
        shell.prepare_backtest_inputs(_channel_spec(), as_of="2026-10-10")


def test_only_the_runner_mints_forward_read_authorizations():
    package = Path(quantbox.__file__).resolve().parent
    minted = {
        path.relative_to(package).as_posix(): path.read_text(encoding="utf-8").count(
            "ForwardReadAuthorization("
        )
        for path in package.rglob("*.py")
    }
    assert {k: v for k, v in minted.items() if v} == {"research/v2_validation_runner.py": 1}


# ----------------------------------------------------------------------------
# Verdict rule and CLI
# ----------------------------------------------------------------------------


def test_verdict_rule_decides_power_first_then_every_requirement():
    rule = load_validation_protocol()[0]["validation"]["verdict_rule"]
    ok = {"passed": True, "blocker": None}
    base = {
        "planned_min_events": 70, "significance": ok, "avg_net": 0.01, "liquidations": 0,
        "survival_blockers": [], "behaviour_passed": True, "behaviour_blocker": None, "rule": rule,
    }
    assert decide_verdict(n_events=34, **base)["verdict"] == "underpowered"   # < 50% of 70
    assert decide_verdict(n_events=35, **base)["verdict"] == "validated"
    thin = decide_verdict(n_events=19, **{**base, "planned_min_events": 20})
    assert thin["verdict"] == "underpowered" and thin["power_floor"] == 20
    bad = decide_verdict(
        n_events=80,
        **{**base, "significance": {"passed": False, "blocker": "DEFLATED_SHARPE_BELOW_0.95(0.4)"},
           "avg_net": -0.001, "liquidations": 1, "survival_blockers": ["FUNDING_PERSISTENCE_BREAKS_EDGE(1.2<3.0)"],
           "behaviour_passed": False, "behaviour_blocker": "BEHAVIOUR_MISMATCH(frequency(0.80))"},
    )
    assert bad["verdict"] == "rejected" and len(bad["reasons"]) == 5


def test_freeze_helper_reads_the_real_layer2_audit_contract(tmp_path, monkeypatch):
    """The helper must read what run_layer2_gate_suite really writes, not a test double."""
    from quantbox.research.v2_layer2_gates import run_layer2_gate_suite

    spec = copy.deepcopy(TRIAL_SPEC_OK)
    spec["spec_id"] = "vr_contract_probe"
    spec[SIGNIFICANCE_POLICY_KEY] = VALIDATION_CHANNEL_V1
    spec["cost_assumption"] = declaration_for_snapshot()
    spec["entry_rule"].update(leverage=3, stop_fraction=0.5)
    ledger = GlobalTrialLedger(path=tmp_path / "trials.json")
    audit = json.loads(json.dumps(
        run_layer2_gate_suite(spec, as_of=HISTORY_END, trial_ledger=ledger), default=str,
    ))
    assert audit["blockers"], "the real fixture fails discovery, as expected"
    gate6 = audit["gate_6_mechanism"]
    assert gate6["is_blocking"] is False and gate6["role"] == GATE_6_CHANNEL_ROLE
    assert gate6["blocker"] is None or gate6["blocker"] not in audit["blockers"]
    with pytest.raises(ValidationChannelError, match="did not pass gates 1, 3, 4, 5 and 7"):
        shortlist_candidate_from_discovery(spec, audit, trial_ledger=ledger)
    cleared = {**audit, "blockers": []}
    candidate = shortlist_candidate_from_discovery(spec, cleared, trial_ledger=ledger)
    assert candidate["discovery_per_event_sr"] == audit["gate_2_multiple_testing"]["observed_sr"]
    window_days = (pd.Timestamp("2025-08-31") - pd.Timestamp("2022-03-01")).days
    assert candidate["events_per_day"] == round(audit["backtest_summary"]["n_events"] / window_days, 6)
    with pytest.raises(ValidationChannelError, match="not in the global trial ledger"):
        shortlist_candidate_from_discovery(spec, cleared, trial_ledger=GlobalTrialLedger(path=tmp_path / "empty.json"))


def test_cli_preflight_status_and_dry_run_freeze_write_nothing(tmp_path, monkeypatch):
    from quantbox.cli import app
    from quantbox.research import v2_trial_ledger

    world = World(tmp_path, monkeypatch)
    monkeypatch.setattr(v2_trial_ledger, "DEFAULT_LEDGER_PATH", world.trials.path)
    cli = CliRunner()
    before = world.ledger_path.read_bytes()

    status = cli.invoke(app, [
        "v2-validation", "status", "--ledger", str(world.ledger_path), "--anchor", str(world.anchor_path),
    ])
    assert status.exit_code == 0, status.output
    assert json.loads(status.stdout)["shortlists"][0]["candidates"][0]["state"] == "frozen"

    preflight = cli.invoke(app, [
        "v2-validation", "run", SHORTLIST, world.trial_id, "--spec", str(world.spec_path),
        "--audit", str(world.audit_path), "--ledger", str(world.ledger_path),
    ])
    assert preflight.exit_code == 0, preflight.output
    assert json.loads(preflight.stdout)["ready"] is True

    world.at(datetime(2026, 10, 1, tzinfo=timezone.utc))
    early = cli.invoke(app, [
        "v2-validation", "run", SHORTLIST, world.trial_id, "--spec", str(world.spec_path),
        "--audit", str(world.audit_path), "--ledger", str(world.ledger_path), "--confirm",
    ])
    assert early.exit_code == 2 and "WINDOW_NOT_CLOSED" in early.output

    dry = cli.invoke(app, [
        "v2-validation", "freeze", "another-2026-09", "--candidate",
        f"{world.spec_path}={world.audit_path}", "--ledger", str(tmp_path / "other_ledger.json"),
    ])
    assert dry.exit_code == 0, dry.output
    plan = json.loads(dry.stdout)
    assert plan["dry_run"] is True and plan["candidates"][0]["horizon"]["horizon_days"] == 90
    assert plan["freeze_budget"]["remaining"] == 4
    start = pd.Timestamp(plan["window_start_if_frozen_now"])
    assert pd.Timestamp(plan["candidates"][0]["window_end_if_frozen_now"]) == start + pd.Timedelta(days=90)
    assert not (tmp_path / "other_ledger.json").exists()
    assert world.ledger_path.read_bytes() == before and not world.anchor_path.exists()
