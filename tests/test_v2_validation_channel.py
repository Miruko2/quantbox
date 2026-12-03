"""Validation channel v1 (2026-09-28): protocol binding, horizon math and the ledger."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.prereg_feasibility import required_per_event_sr
from quantbox.research.v2_validation_channel import (
    DISCOVERY_BLOCKING_GATES,
    DISCOVERY_DISCLOSURE_ONLY_GATES,
    SIGNIFICANCE_POLICY_KEY,
    STATE_FROZEN,
    STATE_JUDGED,
    STATE_READ_FAILED,
    STATE_READ_OPEN,
    VALIDATION_CHANNEL_V1,
    WINDOW_START_RULE,
    ValidationChannelError,
    ValidationLedger,
    freeze_budget,
    load_validation_protocol,
    minimum_events_for_sr,
    spec_uses_validation_channel,
    validation_horizon,
    validation_status,
    verify_validation_ledger,
    window_start_for_freeze,
    write_validation_anchor,
)

FREEZE_AT = datetime(2026, 9, 30, 12, 0, tzinfo=timezone.utc)
# Every window starts at the first 00:00 UTC after its freeze (2026-09-28 rule).
WINDOW_START = "2026-10-01"


def _candidate(trial_id: str, *, sr: float = 0.6, density: float = 2.0, screened: int = 3) -> dict:
    return {
        "trial_id": trial_id,
        "spec_id": f"spec_{trial_id}",
        "spec_sha256": "a" * 64,
        "discovery_audit_sha256": "b" * 64,
        "discovery_per_event_sr": sr,
        "events_per_day": density,
        "discovery_events": 400,
        "n_screened": screened,
    }


def test_protocol_is_bound_to_the_sandbox_boundary_and_the_code_declaration():
    protocol, digest = load_validation_protocol()
    assert len(digest) == 64
    # Windows start after their freeze (2026-09-28); there is no fixed first start any more.
    assert protocol["validation"]["window_start_rule"] == WINDOW_START_RULE
    assert protocol["validation"]["max_shortlists_per_365_days"] == 4
    assert "first_window_start" not in protocol["validation"]
    assert protocol["discovery"]["spec_declaration"] == {
        "field": SIGNIFICANCE_POLICY_KEY, "value": VALIDATION_CHANNEL_V1,
    }
    assert "gate_2" not in " ".join(protocol["discovery"]["blocking_gates"])
    assert "gate_6" not in " ".join(protocol["discovery"]["blocking_gates"])
    assert protocol["defaults"] == {
        "per_leg_notional_usdt": 1000,
        "taker_fee_bps_per_side": 5.0,
        "fee_source": protocol["defaults"]["fee_source"],
    }
    assert spec_uses_validation_channel({SIGNIFICANCE_POLICY_KEY: VALIDATION_CHANNEL_V1})
    assert not spec_uses_validation_channel({})


def test_protocol_gate_roles_are_the_code_roles(tmp_path):
    """Gates 2 and 6 disclose only (gate 6: user decision 2026-09-28); drift is refused."""
    protocol, _ = load_validation_protocol()
    discovery = protocol["discovery"]
    assert tuple(discovery["blocking_gates"]) == DISCOVERY_BLOCKING_GATES
    assert tuple(discovery["disclosure_only_gates"]) == DISCOVERY_DISCLOSURE_ONLY_GATES
    assert set(DISCOVERY_BLOCKING_GATES).isdisjoint(DISCOVERY_DISCLOSURE_ONLY_GATES)
    assert discovery["gate_6_decision"]["decided_at"] == "2026-09-28"
    for mutate in (
        lambda d: d["blocking_gates"].append("gate_6_mechanism"),
        lambda d: d["disclosure_only_gates"].remove("gate_6_mechanism"),
        lambda d: d.pop("disclosure_only_gates"),
    ):
        drifted = json.loads(json.dumps(protocol))
        mutate(drifted["discovery"])
        path = tmp_path / "protocol.json"
        path.write_text(json.dumps(drifted), encoding="utf-8")
        with pytest.raises(ValidationChannelError, match="gate roles drifted"):
            load_validation_protocol(path)


def test_history_end_moves_only_on_the_pre_declared_schedule(tmp_path, monkeypatch):
    """User decision 2026-09-28 ("1 好啊"): fixed advance dates replace "no advance before
    the first verdict", which together with an empty sandbox meant no advance ever."""
    import quantbox.research.v2_validation_channel as vc

    protocol, _ = load_validation_protocol()
    rule = protocol["discovery"]["history_end_schedule"]
    assert (rule["boundary_now"], rule["first_advance"], rule["interval_months"]) == (
        "2026-07-12", "2027-01-01", 6)
    assert HISTORY_END == rule["boundary_now"]
    assert not any("before the first validation verdict" in item
                   for item in protocol["does_not_authorize"])
    assert vc.history_end_advance_dates(protocol, through=date(2028, 7, 1)) == [
        date(2027, 1, 1), date(2027, 7, 1), date(2028, 1, 1), date(2028, 7, 1)]
    assert vc.next_history_end_advance(protocol, after=date(2026, 7, 12)) == date(2027, 1, 1)
    assert vc.next_history_end_advance(protocol, after=date(2027, 1, 1)) == date(2027, 7, 1)

    # Due only once the date has come, and never over an unjudged window that starts before it.
    status = vc.history_end_schedule_status
    assert status(protocol, shortlists=[], today=date(2026, 12, 31))["advance_due"] is False
    assert status(protocol, shortlists=[], today=date(2027, 1, 1))["advance_due"] is True
    open_window = [{"shortlist_id": "s1", "window_start": "2026-12-20",
                    "candidates": [{"trial_id": "a" * 16, "state": STATE_FROZEN}]}]
    blocked = status(protocol, shortlists=open_window, today=date(2027, 1, 2))
    assert blocked["advance_due"] is False and blocked["blocked_by"][0]["trial_id"] == "a" * 16
    judged = [{**open_window[0], "candidates": [{"trial_id": "a" * 16, "state": STATE_JUDGED}]}]
    assert status(protocol, shortlists=judged, today=date(2027, 1, 2))["advance_due"] is True
    later = [{**open_window[0], "window_start": "2027-01-02"}]
    assert status(protocol, shortlists=later, today=date(2027, 1, 2))["advance_due"] is True
    assert validation_status(tmp_path / "ledger.json", anchor_path=tmp_path / "anchor.json")[
        "history_end_schedule"]["next_scheduled_advance"] == "2027-01-01"

    # The loader refuses an unscheduled or premature boundary and accepts one that has arrived.
    monkeypatch.setattr(vc, "HISTORY_END", "2026-12-01")
    with pytest.raises(ValidationChannelError, match="neither the decided boundary"):
        load_validation_protocol()
    far = vc.next_history_end_advance(
        protocol, after=datetime.now(timezone.utc).date() + timedelta(days=400))
    monkeypatch.setattr(vc, "HISTORY_END", far.isoformat())
    with pytest.raises(ValidationChannelError, match="has not arrived"):
        load_validation_protocol()
    real_utc = vc._utc
    monkeypatch.setattr(vc, "_utc", lambda value=None: real_utc(
        value if value is not None else datetime(2027, 1, 1, 0, 5, tzinfo=timezone.utc)))
    monkeypatch.setattr(vc, "HISTORY_END", "2027-01-01")
    load_validation_protocol()

    for key, value in (("first_advance", "2027-01-15"), ("interval_months", 0),
                       ("first_advance", "2026-07-01")):
        drifted = json.loads(json.dumps(protocol))
        drifted["discovery"]["history_end_schedule"][key] = value
        path = tmp_path / "protocol.json"
        path.write_text(json.dumps(drifted), encoding="utf-8")
        with pytest.raises(ValidationChannelError, match="out of range"):
            load_validation_protocol(path)
    drifted = json.loads(json.dumps(protocol))
    drifted["discovery"].pop("history_end_schedule")
    path.write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(ValidationChannelError, match="incomplete"):
        load_validation_protocol(path)


def test_minimum_events_match_the_prereg_closed_form():
    # Hand-derived in the 2026-09-28 review: T_min 70 / 120 / 160 at SR 0.20.
    for n_trials, expected in ((1, 70), (2, 120), (3, 160)):
        t_min = minimum_events_for_sr(target_per_event_sr=0.20, n_trials=n_trials)
        assert t_min == expected
        assert required_per_event_sr(n_events=t_min, n_trials=n_trials)["required_per_event_sr"] <= 0.20
        assert required_per_event_sr(n_events=t_min - 1, n_trials=n_trials)["required_per_event_sr"] > 0.20


def _horizon(n: int, sr: float, per_day: float, *, events: int = 400, screened: int = 3):
    return validation_horizon(
        n_shortlist=n, discovery_per_event_sr=sr, events_per_day=per_day,
        discovery_events=events, n_screened=screened,
    )


def test_horizon_is_rounded_bounded_and_refuses_what_cannot_be_proven():
    fast = _horizon(2, 0.6, 2.0)
    assert fast["planning_per_event_sr"] == pytest.approx(0.2)  # ceiling, not the raw SR
    assert fast["min_events"] == 120 and fast["days_needed"] == 60
    assert fast["feasible"] is True and fast["horizon_days"] == 90  # minimum horizon
    medium = _horizon(2, 0.4, 0.5)
    assert medium["horizon_days"] == 240  # 120 events / 0.5 per day, rounded to 30-day steps
    # The best historical basket (g005: SR 0.0625 over 265 baskets, 0.31 a day) cannot be
    # proven inside a year: the rule says so before any window is spent on it.
    weak = _horizon(1, 0.0625, 0.31, events=265, screened=1)
    assert weak["feasible"] is False and weak["reason"].startswith("HORIZON_")
    negative = _horizon(1, -0.1, 1.0)
    assert negative["feasible"] is False and negative["reason"] == "NON_POSITIVE_DISCOVERY_SR"
    with pytest.raises(ValidationChannelError):
        _horizon(4, 0.3, 1.0)
    with pytest.raises(ValidationChannelError, match="n_screened >= n"):
        _horizon(3, 0.3, 1.0, screened=2)


def test_planning_deflates_by_what_the_search_finds_by_luck():
    """Selection-aware planning (item 3): discovery SR minus the DSR's SR0 of the search."""
    from quantbox.research.v2_trial_ledger import deflated_sharpe
    from quantbox.research.v2_validation_channel import selection_sr0

    one = _horizon(1, 0.15, 1.0, events=300, screened=1)
    assert one["selection_sr0"] == 0.0 and one["planning_per_event_sr"] == pytest.approx(0.15)
    many = _horizon(1, 0.15, 1.0, events=300, screened=20)
    sr0 = deflated_sharpe(np.random.default_rng(0).normal(0.0, 1.0, 300), n_trials=20)["sr0_threshold"]
    assert many["selection_sr0"] == pytest.approx(sr0, abs=1e-6)
    assert many["selection_sr0"] == pytest.approx(selection_sr0(20, 300), abs=1e-6)
    assert many["planning_per_event_sr"] == pytest.approx(0.15 - sr0, abs=1e-6)
    assert many["horizon_days"] is None or many["horizon_days"] > one["horizon_days"]
    # A strong candidate is still capped: planning never assumes more than the ceiling.
    assert _horizon(1, 0.9, 1.0, events=300, screened=20)["planning_per_event_sr"] == pytest.approx(0.2)
    protocol, _ = load_validation_protocol()
    assert "planning_sr_haircut" not in protocol["validation"]["horizon_rule"]


def _open(ledger: ValidationLedger, trial_id: str, at: datetime, **overrides) -> dict:
    member = ledger.member("s1-2026-09", trial_id)
    kwargs = {
        "shortlist_id": "s1-2026-09",
        "trial_id": trial_id,
        "spec_sha256": member["spec_sha256"],
        "discovery_audit_sha256": member["discovery_audit_sha256"],
        "protocol_sha256": ledger.shortlist("s1-2026-09")["protocol_sha256"],
        "code_commit": "test",
        "opened_at": at,
        "now": at,
        **overrides,
    }
    return ledger.open_window_read(**kwargs)


def _utc_dt(*args: int) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def test_freeze_then_read_then_verdict_and_every_guard(tmp_path):
    ledger = ValidationLedger.load(tmp_path / "ledger.json")
    entry = ledger.freeze_shortlist(
        shortlist_id="s1-2026-09",
        candidates=[_candidate("0123456789abcdef"), _candidate("fedcba9876543210", density=0.5, sr=0.4)],
        frozen_at=FREEZE_AT,
        now=FREEZE_AT,
    )
    assert entry["window_start"] == WINDOW_START and entry["n_validation"] == 2
    assert entry["window_start_rule"] == WINDOW_START_RULE
    ends = {c["trial_id"]: c["window_end"] for c in entry["candidates"]}
    # 90 and 240 days from the first UTC midnight after the freeze.
    assert ends == {"0123456789abcdef": "2026-12-30", "fedcba9876543210": "2027-05-29"}
    assert all(c["n_trials_for_dsr"] == 2 for c in entry["candidates"])
    assert ledger.candidate_state("s1-2026-09", "0123456789abcdef") == STATE_FROZEN

    with pytest.raises(ValidationChannelError, match="already consumed"):
        ledger.freeze_shortlist(
            shortlist_id="s2-2026-09", candidates=[_candidate("1111111111111111")],
            frozen_at=FREEZE_AT, now=FREEZE_AT,
        )
    # No interim look: the read itself is refused until the day after the window closes.
    with pytest.raises(ValidationChannelError, match="closes 2026-12-30"):
        _open(ledger, "0123456789abcdef", _utc_dt(2026, 12, 30, 12))
    with pytest.raises(ValidationChannelError, match="no recorded window read"):
        ledger.record_verdict(
            shortlist_id="s1-2026-09", trial_id="0123456789abcdef", verdict="validated",
            summary={}, computed_at=_utc_dt(2026, 12, 31, 1),
        )
    for bad, needle in (
        ({"spec_sha256": "c" * 64}, "spec differs"),
        ({"discovery_audit_sha256": "c" * 64}, "audit differs"),
        ({"protocol_sha256": "c" * 64}, "protocol changed"),
        ({"code_commit": " "}, "code_commit"),
        ({"now": _utc_dt(2026, 12, 1)}, "future"),
    ):
        with pytest.raises(ValidationChannelError, match=needle):
            _open(ledger, "0123456789abcdef", _utc_dt(2026, 12, 31, 1), **bad)

    read = _open(ledger, "0123456789abcdef", _utc_dt(2026, 12, 31, 1))
    assert ledger.candidate_state("s1-2026-09", "0123456789abcdef") == STATE_READ_OPEN
    with pytest.raises(ValidationChannelError, match="read exactly once"):
        _open(ledger, "0123456789abcdef", _utc_dt(2027, 1, 1))
    with pytest.raises(ValidationChannelError, match="different window read"):
        ledger.record_verdict(
            shortlist_id="s1-2026-09", trial_id="0123456789abcdef", verdict="rejected",
            summary={}, computed_at=_utc_dt(2026, 12, 31, 2), read_entry_hash="0" * 64,
        )
    with pytest.raises(ValidationChannelError, match="predate"):
        ledger.record_verdict(
            shortlist_id="s1-2026-09", trial_id="0123456789abcdef", verdict="rejected",
            summary={}, computed_at=_utc_dt(2026, 12, 31, 0, 30),
        )
    verdict = ledger.record_verdict(
        shortlist_id="s1-2026-09", trial_id="0123456789abcdef", verdict="rejected",
        summary={"dsr": 0.4}, computed_at=_utc_dt(2026, 12, 31, 2),
        read_entry_hash=read["entry_hash"],
    )
    assert verdict["read_entry_hash"] == read["entry_hash"]
    assert ledger.candidate_state("s1-2026-09", "0123456789abcdef") == STATE_JUDGED
    with pytest.raises(ValidationChannelError, match="already has its verdict"):
        ledger.record_verdict(
            shortlist_id="s1-2026-09", trial_id="0123456789abcdef", verdict="validated",
            summary={}, computed_at=_utc_dt(2027, 1, 1),
        )
    with pytest.raises(ValidationChannelError, match="not in shortlist"):
        ledger.record_verdict(
            shortlist_id="s1-2026-09", trial_id="1111111111111111", verdict="rejected",
            summary={}, computed_at=_utc_dt(2027, 1, 1),
        )

    # A read that failed after opening still counts: it can neither be judged nor re-read.
    _open(ledger, "fedcba9876543210", _utc_dt(2027, 5, 30))
    ledger.record_window_read_failure(
        shortlist_id="s1-2026-09", trial_id="fedcba9876543210", error="boom",
        failed_at=_utc_dt(2027, 5, 30, 1),
    )
    assert ledger.candidate_state("s1-2026-09", "fedcba9876543210") == STATE_READ_FAILED
    with pytest.raises(ValidationChannelError, match="only a user ruling"):
        ledger.record_verdict(
            shortlist_id="s1-2026-09", trial_id="fedcba9876543210", verdict="underpowered",
            summary={}, computed_at=_utc_dt(2027, 5, 31),
        )
    with pytest.raises(ValidationChannelError, match="read exactly once"):
        _open(ledger, "fedcba9876543210", _utc_dt(2027, 6, 1))

    reloaded = ValidationLedger.load(tmp_path / "ledger.json")
    assert [e["kind"] for e in reloaded.entries] == [
        "shortlist_freeze", "window_read", "verdict", "window_read", "window_read_failure",
    ]
    status = validation_status(tmp_path / "ledger.json", anchor_path=tmp_path / "anchor.json")
    states = {c["trial_id"]: c["state"] for c in status["shortlists"][0]["candidates"]}
    assert states == {"0123456789abcdef": STATE_JUDGED, "fedcba9876543210": STATE_READ_FAILED}
    assert status["verdicts"][0]["verdict"] == "rejected"


def test_replay_refuses_a_correctly_hashed_but_illegal_history(tmp_path):
    """Hashes alone do not make a history legal: a verdict needs a recorded read."""
    from quantbox.research.v2_validation_channel import (
        CHAIN_DOMAIN,
        LEDGER_KIND,
        _entry_hash,
        _genesis_hash,
    )

    good = ValidationLedger.load(tmp_path / "good.json")
    freeze = good.freeze_shortlist(
        shortlist_id="s1-2026-09", candidates=[_candidate("0123456789abcdef")],
        frozen_at=FREEZE_AT, now=FREEZE_AT,
    )
    body = {
        "kind": "verdict", "shortlist_id": "s1-2026-09", "trial_id": "0123456789abcdef",
        "read_entry_hash": None, "verdict": "validated", "summary": {}, "index": 1,
    }
    forged = {**body, "prev_hash": freeze["entry_hash"], "entry_hash": _entry_hash(body, freeze["entry_hash"])}
    doc = {
        "kind": LEDGER_KIND, "schema_version": 1, "chain_domain": CHAIN_DOMAIN,
        "entries": [freeze, forged], "tip": forged["entry_hash"],
    }
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValidationChannelError, match="verdict after frozen is not allowed"):
        ValidationLedger.load(path)
    assert _genesis_hash() == freeze["prev_hash"]


def test_a_stale_in_memory_ledger_cannot_append(tmp_path):
    """Two processes that loaded the same tip: the second append must not erase the first."""
    path = tmp_path / "ledger.json"
    first = ValidationLedger.load(path)
    first.freeze_shortlist(
        shortlist_id="s1-2026-09", candidates=[_candidate("0123456789abcdef")],
        frozen_at=FREEZE_AT, now=FREEZE_AT,
    )
    a, b = ValidationLedger.load(path), ValidationLedger.load(path)
    member = a.member("s1-2026-09", "0123456789abcdef")
    kwargs = {
        "shortlist_id": "s1-2026-09", "trial_id": "0123456789abcdef",
        "spec_sha256": member["spec_sha256"],
        "discovery_audit_sha256": member["discovery_audit_sha256"],
        "protocol_sha256": a.shortlist("s1-2026-09")["protocol_sha256"],
        "code_commit": "test", "opened_at": _utc_dt(2026, 12, 31), "now": _utc_dt(2026, 12, 31),
    }
    a.open_window_read(**kwargs)
    with pytest.raises(ValidationChannelError, match="changed on disk"):
        b.open_window_read(**kwargs)
    assert [e["kind"] for e in ValidationLedger.load(path).entries] == ["shortlist_freeze", "window_read"]


def test_freeze_refuses_oversized_infeasible_late_or_duplicate_shortlists(tmp_path):
    ledger = ValidationLedger.load(tmp_path / "ledger.json")
    with pytest.raises(ValidationChannelError, match="shortlist size"):
        ledger.freeze_shortlist(
            shortlist_id="big-one",
            candidates=[_candidate(f"{i:016x}") for i in range(4)],
            frozen_at=FREEZE_AT, now=FREEZE_AT,
        )
    with pytest.raises(ValidationChannelError, match="not testable"):
        ledger.freeze_shortlist(
            shortlist_id="weak-one", candidates=[_candidate("0000000000000001", sr=0.0625, density=0.31)],
            frozen_at=FREEZE_AT, now=FREEZE_AT,
        )
    # A backdated freeze would hand out a window that had already begun.
    with pytest.raises(ValidationChannelError, match="backdated"):
        ledger.freeze_shortlist(
            shortlist_id="late-one", candidates=[_candidate("0000000000000002")],
            frozen_at=FREEZE_AT - timedelta(days=1), now=FREEZE_AT,
        )
    with pytest.raises(ValidationChannelError, match="duplicate"):
        ledger.freeze_shortlist(
            shortlist_id="dupe-one",
            candidates=[_candidate("0000000000000003"), _candidate("0000000000000003")],
            frozen_at=FREEZE_AT, now=FREEZE_AT,
        )
    with pytest.raises(ValidationChannelError, match="future"):
        ledger.freeze_shortlist(
            shortlist_id="future-one", candidates=[_candidate("0000000000000004")],
            frozen_at=FREEZE_AT + timedelta(days=1), now=FREEZE_AT,
        )
    early = datetime(2026, 7, 1, 12, tzinfo=timezone.utc)
    with pytest.raises(ValidationChannelError, match="inside the searched"):
        ledger.freeze_shortlist(
            shortlist_id="early-one", candidates=[_candidate("0000000000000005")],
            frozen_at=early, now=early,
        )
    with pytest.raises(TypeError):
        ledger.freeze_shortlist(  # the caller no longer chooses where a window starts
            shortlist_id="chosen-one", candidates=[_candidate("0000000000000006")],
            window_start=HISTORY_END, frozen_at=FREEZE_AT, now=FREEZE_AT,
        )
    assert ledger.entries == [], "a refused freeze writes nothing"
    assert not (tmp_path / "ledger.json").exists()


def test_every_window_starts_after_its_freeze_and_at_most_four_per_year(tmp_path):
    """2026-09-28 rule: next UTC midnight after the freeze; <= 4 freezes in any 365 days."""
    assert window_start_for_freeze("2026-10-05T23:59:59Z").isoformat() == "2026-10-06"
    # Strictly after: a freeze at exactly midnight waits for the next one.
    assert window_start_for_freeze("2026-10-07T00:00:00Z").isoformat() == "2026-10-08"

    ledger = ValidationLedger.load(tmp_path / "ledger.json")
    t0 = FREEZE_AT
    for i in range(4):
        at = t0 + timedelta(days=30 * i)
        entry = ledger.freeze_shortlist(
            shortlist_id=f"q{i}-2026", candidates=[_candidate(f"{i + 1:016x}")],
            frozen_at=at, now=at,
        )
        assert entry["window_start"] == window_start_for_freeze(at).isoformat()
    fifth = t0 + timedelta(days=120)
    budget = freeze_budget(ledger.shortlists(), at=fifth)
    assert budget["used_in_last_365_days"] == 4 and budget["remaining"] == 0
    assert budget["next_freeze_allowed_from"] == "2027-09-30T12:00:00Z"
    with pytest.raises(ValidationChannelError, match="at most 4 shortlists .* 2027-09-30T12:00:00Z"):
        ledger.freeze_shortlist(
            shortlist_id="q4-2026", candidates=[_candidate("0000000000000009")],
            frozen_at=fifth, now=fifth,
        )
    # 365 days after the first freeze it leaves the budget and one more is allowed.
    later = t0 + timedelta(days=365)
    ledger.freeze_shortlist(
        shortlist_id="q5-2027", candidates=[_candidate("000000000000000a")],
        frozen_at=later, now=later,
    )
    assert len(ledger.shortlists()) == 5
    status = validation_status(tmp_path / "ledger.json", anchor_path=tmp_path / "anchor.json")
    assert status["freeze_budget"]["max_per_365_days"] == 4
    assert "next_window_start_if_frozen_now" in status


def test_a_hashed_freeze_that_starts_early_is_refused_on_load(tmp_path):
    """Hashes alone do not make a window legal: its start must follow from its freeze."""
    from quantbox.research.v2_validation_channel import CHAIN_DOMAIN, LEDGER_KIND, _entry_hash, _genesis_hash

    good = ValidationLedger.load(tmp_path / "good.json")
    freeze = good.freeze_shortlist(
        shortlist_id="s1-2026-09", candidates=[_candidate("0123456789abcdef")],
        frozen_at=FREEZE_AT, now=FREEZE_AT,
    )
    body = {k: v for k, v in freeze.items() if k not in ("prev_hash", "entry_hash")}
    body["window_start"] = "2026-07-13"  # a start the freeze could never have produced
    forged = {**body, "prev_hash": _genesis_hash(), "entry_hash": _entry_hash(body, _genesis_hash())}
    doc = {
        "kind": LEDGER_KIND, "schema_version": 1, "chain_domain": CHAIN_DOMAIN,
        "entries": [forged], "tip": forged["entry_hash"],
    }
    path = tmp_path / "forged.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValidationChannelError, match="not at the first UTC midnight after its freeze"):
        ValidationLedger.load(path)


def test_chain_and_anchor_expose_tampering(tmp_path):
    path = tmp_path / "ledger.json"
    anchor = tmp_path / "anchor.json"
    ledger = ValidationLedger.load(path)
    ledger.freeze_shortlist(
        shortlist_id="s1-2026-09", candidates=[_candidate("0123456789abcdef")],
        frozen_at=FREEZE_AT, now=FREEZE_AT,
    )
    write_validation_anchor(ledger, anchor_path=anchor)
    assert verify_validation_ledger(path, anchor_path=anchor)["anchor_status"] == "current"

    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["entries"][0]["candidates"][0]["window_end"] = "2026-10-01"  # quietly shorten a window
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValidationChannelError, match="chain broken"):
        ValidationLedger.load(path)

    # Even a fully re-hashed forgery disagrees with the committed anchor.
    forged = ValidationLedger(path=tmp_path / "forged.json")
    forged.freeze_shortlist(
        shortlist_id="s1-2026-09", candidates=[_candidate("0123456789abcdef", sr=0.9)],
        frozen_at=FREEZE_AT, now=FREEZE_AT,
    )
    report = verify_validation_ledger(tmp_path / "forged.json", anchor_path=anchor)
    assert report["anchor_status"] == "diverged" and report["passed"] is False
