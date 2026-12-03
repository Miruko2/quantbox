"""Validation channel v1: significance on data nobody has evaluated (zero N here).

Decided by the user on 2026-09-28 (protocol `protocols/validation_channel_v1.json`).
Discovery on the historical sandbox keeps screening candidates with gates 1, 3, 4, 5
and 7 (gates 2 and 6 are computed and disclosed only; gate 6 by the user's second
decision of the same day, after the pipeline calibration);
the significance test (DSR >= 0.95) moves to a forward window whose performance has
not been computed by anyone, with N equal to the size of a shortlist frozen before
that window is read.  The 86-trial global search no longer has to prove
significance by itself, which it cannot do for any plausible edge.

This module provides the zero-N pieces:

1. `load_validation_protocol` - the frozen parameters, bound by sha256.
2. `validation_horizon` - how long a window must be for a candidate to be testable,
   from the same normal-case closed form the pre-registration gate uses.
3. `ValidationLedger` - an append-only, hash-chained record with a committed anchor in
   the repository root.  Per candidate the only legal sequence is
   `shortlist_freeze -> window_read -> verdict` (or `-> window_read_failure`, which can
   only be settled by a user ruling): the read is recorded *before* any window
   performance is computed, so a crash can never turn a look into a free re-run.
4. `shortlist_candidate_from_discovery` - builds a freeze candidate mechanically from a
   discovery spec and its layer-2 audit, so no number is typed in by hand.

It does not read prices, returns or any window data, does not run backtests and does
not touch the global trial ledger.  The window runner (the one module allowed to read
data beyond HISTORY_END, under `ForwardReadAuthorization`) is `v2_validation_runner`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any

from quantbox.paths import REPORTS_DIR, ROOT
from quantbox.research.candidate_spec_v2 import (
    HISTORY_END,
    SIGNIFICANCE_POLICY_KEY,
    VALIDATION_CHANNEL_V1,
    spec_uses_validation_channel,
    validate_candidate_spec,
)
from quantbox.research.prereg_feasibility import (
    PreregFeasibilityConfig,
    required_per_event_sr,
)
from quantbox.research.v2_execution_shell import describe_cost_model
from quantbox.research.v2_trial_ledger import (
    GlobalTrialLedger,
    _expected_max_of_n_normals,
    trial_id_for_spec,
)

PROTOCOL_PATH = Path(__file__).resolve().parent / "protocols" / "validation_channel_v1.json"
PROTOCOL_ID = VALIDATION_CHANNEL_V1
# Discovery gate roles for specs that declare this protocol, named as the protocol file
# names them.  The layer-2 suite decides blocking from the spec's declaration
# (`v2_layer2_gates.gates_to_audit_json`); the loader refuses a protocol whose lists say
# anything else, so the protocol text and the aggregation cannot drift apart.
DISCOVERY_BLOCKING_GATES = (
    "gate_1_edge_over_cost",
    "gate_3_survival",
    "gate_4_orthogonality",
    "gate_5_min_independent_events",
    "gate_7_shuffle",
)
DISCOVERY_DISCLOSURE_ONLY_GATES = ("gate_2_global_dsr", "gate_6_mechanism")
# Window starts (2026-09-28): the first 00:00 UTC strictly after the freeze, so no part of
# a window has happened when its shortlist is frozen.  The protocol names the same token.
WINDOW_START_RULE = "next_utc_midnight_after_freeze"
FREEZE_BUDGET_DAYS = 365


def window_start_for_freeze(frozen_at: datetime | str) -> date:
    """The window start a shortlist frozen at `frozen_at` gets: the next UTC midnight."""
    return _utc(frozen_at).date() + timedelta(days=1)


# HISTORY_END schedule (2026-09-28, user "1 好啊"; discovery.history_end_schedule).
# The advance dates are fixed in the protocol before anyone knows what the data after the
# current boundary shows.  An advance is one commit that sets candidate_spec_v2.HISTORY_END
# to a scheduled date that has arrived; the protocol file itself is never edited for it
# (frozen shortlists bind its sha256), and the loader refuses any other value.
HISTORY_END_SCHEDULE_KEY = "history_end_schedule"


def _month_start_plus(day: date, months: int) -> date:
    index = day.year * 12 + (day.month - 1) + months
    return date(index // 12, index % 12 + 1, 1)


def _schedule_rule(protocol: dict[str, Any]) -> tuple[date, date, int]:
    rule = (protocol.get("discovery") or {}).get(HISTORY_END_SCHEDULE_KEY) or {}
    try:
        boundary = date.fromisoformat(rule["boundary_now"])
        first = date.fromisoformat(rule["first_advance"])
        months = int(rule["interval_months"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationChannelError(f"history_end_schedule is incomplete: {exc}") from exc
    if not (first > boundary and first.day == 1 and 1 <= months <= 12):
        raise ValidationChannelError("history_end_schedule dates or interval are out of range")
    return boundary, first, months


def history_end_advance_dates(protocol: dict[str, Any], *, through: date) -> list[date]:
    """Every scheduled advance date up to `through` (inclusive), oldest first."""
    _, day, months = _schedule_rule(protocol)
    out: list[date] = []
    while day <= through:
        out.append(day)
        day = _month_start_plus(day, months)
    return out


def next_history_end_advance(protocol: dict[str, Any], *, after: date) -> date:
    """The first scheduled advance date strictly after `after`."""
    _, day, months = _schedule_rule(protocol)
    while day <= after:
        day = _month_start_plus(day, months)
    return day


def history_end_schedule_status(
    protocol: dict[str, Any],
    *,
    shortlists: list[dict[str, Any]],
    today: date | None = None,
    history_end: str = HISTORY_END,
) -> dict[str, Any]:
    """Current boundary, the next scheduled date, and whether an advance is due or blocked.

    `shortlists` is `validation_status(...)["shortlists"]`: an advance on D is blocked by
    every candidate of a shortlist whose window starts before D and has no verdict yet.
    """
    boundary, _, _ = _schedule_rule(protocol)
    current = date.fromisoformat(history_end)
    day = today or _utc(None).date()
    upcoming = next_history_end_advance(protocol, after=current)
    blocked_by = [
        {"shortlist_id": s["shortlist_id"], "trial_id": c["trial_id"], "state": c["state"]}
        for s in shortlists
        if date.fromisoformat(s["window_start"]) < upcoming
        for c in s["candidates"]
        if c["state"] != STATE_JUDGED
    ]
    return {
        "history_end": history_end,
        "boundary_at_decision": boundary.isoformat(),
        "next_scheduled_advance": upcoming.isoformat(),
        "advance_due": day >= upcoming and not blocked_by,
        "blocked_by": blocked_by,
        "rule": (
            "on a scheduled date D (00:00 UTC) HISTORY_END becomes D, unless a window "
            "starting before D is still unjudged; never on another date"
        ),
    }

DEFAULT_LEDGER_PATH = REPORTS_DIR / "v2_validation_ledger.json"
DEFAULT_ANCHOR_PATH = ROOT / "V2_VALIDATION_ANCHOR.json"
LEDGER_KIND = "v2_validation_ledger"
ANCHOR_KIND = "v2_validation_ledger_anchor"
# Own domain separator: this chain must never be confused with the global ledger's.
CHAIN_DOMAIN = "v2_validation_ledger/chain/v1"
VERDICTS = frozenset({"validated", "rejected", "underpowered"})
ENTRY_KINDS = frozenset({"shortlist_freeze", "window_read", "window_read_failure", "verdict"})
# Candidate states.  The ledger accepts them only in this order:
# frozen -> read_open -> judged, or frozen -> read_open -> read_failed.
STATE_FROZEN = "frozen"
STATE_READ_OPEN = "read_open"
STATE_READ_FAILED = "read_failed"
STATE_JUDGED = "judged"
_TRANSITIONS = {
    "window_read": (STATE_FROZEN, STATE_READ_OPEN),
    "window_read_failure": (STATE_READ_OPEN, STATE_READ_FAILED),
    "verdict": (STATE_READ_OPEN, STATE_JUDGED),
}

_SHORTLIST_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
_TRIAL_ID_RE = re.compile(r"^[0-9a-f]{16}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ValidationChannelError(RuntimeError):
    """Protocol, horizon or ledger input is invalid.  Fail closed."""


# ----------------------------------------------------------------------------
# Protocol
# ----------------------------------------------------------------------------


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def document_sha256(doc: Any) -> str:
    """The sha256 the channel binds specs, audits and artifacts by: canonical JSON.

    Canonical (sorted keys, no whitespace) rather than file bytes, so re-indenting a file
    or a CRLF checkout does not change the identity of the document inside it.
    """
    return _sha256_text(_canonical(doc))


def load_validation_protocol(path: Path | str = PROTOCOL_PATH) -> tuple[dict[str, Any], str]:
    """Load the frozen protocol and return it with the sha256 of its canonical form."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationChannelError(f"validation protocol unreadable: {exc}") from exc
    if doc.get("kind") != "v2_validation_channel_protocol" or doc.get("protocol_id") != PROTOCOL_ID:
        raise ValidationChannelError("not the validation_channel_v1 protocol")
    validation = doc.get("validation") or {}
    rule = validation.get("horizon_rule") or {}
    try:
        numbers = {
            "shortlist_max_candidates": int(validation["shortlist_max_candidates"]),
            "dsr_threshold": float(validation["dsr_threshold"]),
            "planning_sr_ceiling": float(rule["planning_sr_ceiling"]),
            "min_horizon_days": int(rule["min_horizon_days"]),
            "horizon_step_days": int(rule["horizon_step_days"]),
            "max_horizon_days": int(rule["max_horizon_days"]),
            "max_shortlists_per_365_days": int(validation["max_shortlists_per_365_days"]),
        }
        date.fromisoformat(rule["screened_since"])
        if "planning_sr_haircut" in rule:
            raise ValueError("planning_sr_haircut was replaced by the selection SR0 deflation")
        # 2026-09-28: a window starts after its freeze; a fixed first start is gone.
        for retired in ("first_window_start", "first_epoch_end"):
            if retired in validation:
                raise ValueError(f"{retired} was replaced by window_start_rule")
        if validation["window_start_rule"] != WINDOW_START_RULE:
            raise ValueError(f"window_start_rule must be {WINDOW_START_RULE!r}")
        verdict_rule = validation["verdict_rule"]
        rule_numbers = {
            "min_window_events": int(verdict_rule["min_window_events"]),
            "min_fraction_of_planned_events": float(verdict_rule["min_fraction_of_planned_events"]),
            "corpus_max_missing_hour_fraction": float(verdict_rule["corpus_max_missing_hour_fraction"]),
            "corpus_funding_max_staleness_hours": float(verdict_rule["corpus_funding_max_staleness_hours"]),
            "behaviour_frequency_rel_tolerance": float(verdict_rule["behaviour_frequency_rel_tolerance"]),
            "behaviour_hold_rel_tolerance": float(verdict_rule["behaviour_hold_rel_tolerance"]),
        }
        if not isinstance(verdict_rule["validated_iff"], list) or not verdict_rule["validated_iff"]:
            raise ValueError("verdict_rule.validated_iff must list the requirements")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationChannelError(f"validation protocol is incomplete: {exc}") from exc
    # The DSR itself refuses fewer than 20 events, so the rule may not go below that.
    if not (
        rule_numbers["min_window_events"] >= 20
        and 0 < rule_numbers["min_fraction_of_planned_events"] <= 1
        and 0 <= rule_numbers["corpus_max_missing_hour_fraction"] <= 0.1
        and 0 < rule_numbers["corpus_funding_max_staleness_hours"] <= 24
        and 0 < rule_numbers["behaviour_frequency_rel_tolerance"] <= 1
        and 0 < rule_numbers["behaviour_hold_rel_tolerance"] <= 1
    ):
        raise ValidationChannelError("validation protocol verdict_rule numbers are out of range")
    if not (
        1 <= numbers["shortlist_max_candidates"] <= 10
        and 0 < numbers["dsr_threshold"] < 1
        and 0 < numbers["planning_sr_ceiling"] <= 1
        and 0 < numbers["min_horizon_days"] <= numbers["max_horizon_days"]
        and numbers["horizon_step_days"] > 0
        and 1 <= numbers["max_shortlists_per_365_days"] <= 12
    ):
        raise ValidationChannelError("validation protocol numbers are out of range")
    discovery = doc.get("discovery") or {}
    if discovery.get("spec_declaration") != {
        "field": SIGNIFICANCE_POLICY_KEY, "value": VALIDATION_CHANNEL_V1,
    }:
        raise ValidationChannelError("protocol spec declaration drifted from the code")
    if (
        tuple(discovery.get("blocking_gates") or ()) != DISCOVERY_BLOCKING_GATES
        or tuple(discovery.get("disclosure_only_gates") or ()) != DISCOVERY_DISCLOSURE_ONLY_GATES
    ):
        raise ValidationChannelError("protocol discovery gate roles drifted from the code")
    # HISTORY_END may only be the boundary decided with the schedule or a scheduled advance
    # date that has arrived (2026-09-28, discovery.history_end_schedule).
    boundary, _, _ = _schedule_rule(doc)
    current = date.fromisoformat(HISTORY_END)
    if current not in {boundary, *history_end_advance_dates(doc, through=current)}:
        raise ValidationChannelError(
            f"HISTORY_END {HISTORY_END} is neither the decided boundary nor a scheduled advance date"
        )
    if current > _utc(None).date():
        raise ValidationChannelError(
            f"HISTORY_END {HISTORY_END} is a scheduled advance date that has not arrived"
        )
    return doc, _sha256_text(_canonical(doc))


__all__ = [
    "DISCOVERY_BLOCKING_GATES",
    "DISCOVERY_DISCLOSURE_ONLY_GATES",
    "FREEZE_BUDGET_DAYS",
    "HISTORY_END_SCHEDULE_KEY",
    "WINDOW_START_RULE",
    "PROTOCOL_ID",
    "SIGNIFICANCE_POLICY_KEY",
    "STATE_FROZEN",
    "STATE_JUDGED",
    "STATE_READ_FAILED",
    "STATE_READ_OPEN",
    "VALIDATION_CHANNEL_V1",
    "ValidationChannelError",
    "ValidationLedger",
    "channel_era_screened",
    "discovery_as_of",
    "document_sha256",
    "freeze_budget",
    "history_end_advance_dates",
    "history_end_schedule_status",
    "horizon_for_planning_sr",
    "load_validation_protocol",
    "minimum_events_for_sr",
    "next_history_end_advance",
    "selection_sr0",
    "shortlist_candidate_from_discovery",
    "spec_uses_validation_channel",
    "validation_horizon",
    "validation_status",
    "verify_validation_ledger",
    "window_start_for_freeze",
    "write_validation_anchor",
]


# ----------------------------------------------------------------------------
# Horizon (power) calculator
# ----------------------------------------------------------------------------


def minimum_events_for_sr(
    *,
    target_per_event_sr: float,
    n_trials: int,
    max_events: int = 1_000_000,
    power: float = 0.5,
) -> int | None:
    """Smallest T >= 20 whose normal-case required per-event SR is <= the target.

    Same closed form as the pre-registration gate (`required_per_event_sr`), so the
    horizon and the gate cannot disagree about what a sample can prove.

    `power` (2026-09-28, pipeline calibration): at the default 0.5 this is exactly the
    rule above -- a candidate whose true SR equals the target passes about half the time.
    A higher power adds the sampling margin z_power * sqrt(1 + SR^2/2) / sqrt(T - 1), so
    the observed SR clears the requirement with that probability.
    """
    if target_per_event_sr <= 0:
        return None
    if not 0.0 < power < 1.0:
        raise ValidationChannelError(f"power {power} must be in (0, 1)")
    config = PreregFeasibilityConfig()
    z_power = 0.0 if power == 0.5 else NormalDist().inv_cdf(power)
    spread = math.sqrt(1.0 + target_per_event_sr ** 2 / 2.0)

    def ok(t: int) -> bool:
        req = required_per_event_sr(n_events=t, n_trials=n_trials, config=config)
        value = req.get("required_per_event_sr")
        if value is None:
            return False
        margin = z_power * spread / math.sqrt(t - 1) if z_power else 0.0
        return value + margin <= target_per_event_sr

    low = config.min_events_for_dsr
    if ok(low):
        return low
    if not ok(max_events):
        return None
    high = max_events
    while high - low > 1:
        mid = (low + high) // 2
        if ok(mid):
            high = mid
        else:
            low = mid
    return high


def selection_sr0(n_screened: float, discovery_events: int) -> float:
    """The best per-event SR a search of `n_screened` null candidates finds by luck.

    Exactly the DSR's SR0 (`E[max of N standard normals] / sqrt(T - 1)`), so the planning
    deflation and the significance bar are the same quantity; 0 for a single look.
    """
    if int(discovery_events) < 2:
        raise ValidationChannelError("discovery_events must be >= 2")
    return _expected_max_of_n_normals(n_screened) / math.sqrt(int(discovery_events) - 1)


def validation_horizon(
    *,
    n_shortlist: int,
    discovery_per_event_sr: float,
    events_per_day: float,
    discovery_events: int,
    n_screened: int,
    protocol: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """How many days of unseen data a candidate needs, under the frozen horizon rule.

    Planning SR (2026-09-28, overfitting review item 3): the discovery SR minus what the
    search is expected to find by luck (`selection_sr0` of the channel-era looks), capped
    at the ceiling.  It replaces the fixed 50% haircut, which the pipeline calibration
    found too conservative by ~0.07 SR at the design point (real edges became
    unplannable within 360 days) while offering no extra protection against noise.
    """
    if protocol is None:
        protocol, _ = load_validation_protocol()
    rule = protocol["validation"]["horizon_rule"]
    max_shortlist = int(protocol["validation"]["shortlist_max_candidates"])
    if not 1 <= int(n_shortlist) <= max_shortlist:
        raise ValidationChannelError(f"shortlist size {n_shortlist} outside 1..{max_shortlist}")
    if not math.isfinite(float(events_per_day)) or float(events_per_day) <= 0:
        raise ValidationChannelError("events_per_day must be a positive finite number")
    if not math.isfinite(float(discovery_per_event_sr)):
        raise ValidationChannelError("discovery_per_event_sr must be finite")
    for name, value in (("discovery_events", discovery_events), ("n_screened", n_screened)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValidationChannelError(f"{name} must be a positive integer")
    if int(n_screened) < int(n_shortlist):
        raise ValidationChannelError("every shortlisted candidate is a screened look (n_screened >= n)")
    ceiling = float(rule["planning_sr_ceiling"])
    deflation = selection_sr0(int(n_screened), int(discovery_events))
    planning_sr = min(ceiling, float(discovery_per_event_sr) - deflation)
    base = {
        "n_shortlist": int(n_shortlist),
        "discovery_per_event_sr": float(discovery_per_event_sr),
        "discovery_events": int(discovery_events),
        "n_screened": int(n_screened),
        "selection_sr0": round(deflation, 6),
        "planning_per_event_sr": round(planning_sr, 6),
        "events_per_day": float(events_per_day),
        "planning_rule": dict(rule),
    }
    return {**base, **horizon_for_planning_sr(
        n_shortlist=int(n_shortlist),
        planning_per_event_sr=planning_sr,
        events_per_day=float(events_per_day),
        rule=rule,
    )}


def horizon_for_planning_sr(
    *,
    n_shortlist: int,
    planning_per_event_sr: float,
    events_per_day: float,
    rule: dict[str, Any],
    power: float = 0.5,
) -> dict[str, Any]:
    """Window length for a given planning SR under the horizon rule's day bounds.

    Shared by `validation_horizon` (the frozen rule) and the pipeline calibration, which
    compares planning rules and power targets without re-implementing the arithmetic.
    """
    if planning_per_event_sr <= 0:
        return {"feasible": False, "min_events": None, "days_needed": None,
                "horizon_days": None, "reason": "NON_POSITIVE_DISCOVERY_SR"}
    min_events = minimum_events_for_sr(
        target_per_event_sr=planning_per_event_sr, n_trials=int(n_shortlist), power=power,
    )
    if min_events is None:
        return {"feasible": False, "min_events": None, "days_needed": None,
                "horizon_days": None, "reason": "REQUIRED_EVENTS_UNBOUNDED"}
    days_needed = math.ceil(min_events / float(events_per_day))
    step = int(rule["horizon_step_days"])
    horizon = max(int(rule["min_horizon_days"]), math.ceil(days_needed / step) * step)
    feasible = horizon <= int(rule["max_horizon_days"])
    return {
        "feasible": feasible,
        "min_events": int(min_events),
        "days_needed": int(days_needed),
        "horizon_days": int(horizon) if feasible else None,
        "reason": None if feasible else (
            f"HORIZON_{horizon}D_EXCEEDS_MAX_{int(rule['max_horizon_days'])}D"
        ),
    }


# ----------------------------------------------------------------------------
# Ledger
# ----------------------------------------------------------------------------


def _genesis_hash() -> str:
    return _sha256_text(CHAIN_DOMAIN)


def _entry_hash(body: dict[str, Any], prev_hash: str) -> str:
    return _sha256_text(f"{prev_hash}\n{_canonical(body)}")


def _utc(value: datetime | str | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValidationChannelError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _day_start(day: date) -> datetime:
    return datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc)


def _earliest_read(window_end: str) -> datetime:
    """A window may be read (and judged) from the day after it closes, 00:00 UTC."""
    return _day_start(date.fromisoformat(window_end)) + timedelta(days=1)


def freeze_budget(
    shortlists: list[dict[str, Any]],
    *,
    protocol: dict[str, Any] | None = None,
    at: datetime | str | None = None,
) -> dict[str, Any]:
    """Shortlist freezes in the 365 days up to `at`, against the protocol's cap.

    The cap bounds the program's false-validation budget: under the null each shortlist
    is validated with probability <= 0.05 (DSR >= 0.95 at N = shortlist size).
    """
    if protocol is None:
        protocol, _ = load_validation_protocol()
    cap = int(protocol["validation"]["max_shortlists_per_365_days"])
    moment = _utc(at)
    opened = moment - timedelta(days=FREEZE_BUDGET_DAYS)
    recent = sorted(
        stamp for stamp in (_utc(str(e["frozen_at"])) for e in shortlists) if stamp > opened
    )
    remaining = cap - len(recent)
    return {
        "max_per_365_days": cap,
        "used_in_last_365_days": len(recent),
        "remaining": max(remaining, 0),
        # The oldest counted freeze leaves the budget 365 days after it happened.
        "next_freeze_allowed_from": (
            None if remaining > 0
            else _iso(recent[len(recent) - cap] + timedelta(days=FREEZE_BUDGET_DAYS))
        ),
    }


def _replay_states(entries: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Walk the chain and return each candidate's state; refuse any illegal sequence."""
    states: dict[tuple[str, str], dict[str, Any]] = {}
    shortlist_ids: set[str] = set()
    for index, entry in enumerate(entries):
        kind = entry.get("kind")
        if kind not in ENTRY_KINDS:
            raise ValidationChannelError(f"validation ledger entry {index} has unknown kind {kind!r}")
        if kind == "shortlist_freeze":
            shortlist_id = entry.get("shortlist_id")
            if shortlist_id in shortlist_ids:
                raise ValidationChannelError(f"shortlist {shortlist_id!r} frozen twice (entry {index})")
            shortlist_ids.add(shortlist_id)
            # A correctly hashed entry must still obey the window-start rule: its window
            # begins at the first UTC midnight after its freeze, never earlier.
            try:
                expected_start = window_start_for_freeze(str(entry.get("frozen_at") or ""))
            except (ValueError, ValidationChannelError) as exc:
                raise ValidationChannelError(
                    f"shortlist {shortlist_id!r} has no usable frozen_at (entry {index})"
                ) from exc
            if entry.get("window_start") != expected_start.isoformat():
                raise ValidationChannelError(
                    f"shortlist {shortlist_id!r} starts {entry.get('window_start')}, not at the "
                    f"first UTC midnight after its freeze ({expected_start}) (entry {index})"
                )
            for candidate in entry.get("candidates") or []:
                states[(shortlist_id, candidate.get("trial_id"))] = {
                    "state": STATE_FROZEN, "read_entry_hash": None,
                }
            continue
        key = (entry.get("shortlist_id"), entry.get("trial_id"))
        current = states.get(key)
        if current is None:
            raise ValidationChannelError(
                f"validation ledger entry {index} ({kind}) is for a candidate that was never frozen"
            )
        required, target = _TRANSITIONS[kind]
        if current["state"] != required:
            raise ValidationChannelError(
                f"validation ledger entry {index}: {kind} after {current['state']} is not allowed"
            )
        if kind == "window_read":
            read_hash = entry.get("entry_hash")
        else:
            read_hash = current["read_entry_hash"]
            if entry.get("read_entry_hash") != read_hash:
                raise ValidationChannelError(
                    f"validation ledger entry {index}: {kind} does not name its window read"
                )
        states[key] = {"state": target, "read_entry_hash": read_hash}
    return states


@dataclass
class ValidationLedger:
    """Append-only, hash-chained record of shortlist freezes and verdicts."""

    path: Path = DEFAULT_LEDGER_PATH
    entries: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def load(cls, path: Path | str | None = None) -> "ValidationLedger":
        path = Path(path) if path is not None else DEFAULT_LEDGER_PATH
        if not path.exists():
            return cls(path=path, entries=[])
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationChannelError(f"validation ledger unreadable: {exc}") from exc
        if doc.get("kind") != LEDGER_KIND:
            raise ValidationChannelError(f"{path} is not a validation ledger")
        ledger = cls(path=path, entries=list(doc.get("entries") or []))
        ledger.verify_chain()
        if doc.get("tip") != ledger.tip():
            raise ValidationChannelError("validation ledger tip does not match its entries")
        return ledger

    # -- chain -----------------------------------------------------------------

    def tip(self) -> str:
        return self.entries[-1]["entry_hash"] if self.entries else _genesis_hash()

    def verify_chain(self) -> None:
        prev = _genesis_hash()
        for index, entry in enumerate(self.entries):
            body = {k: v for k, v in entry.items() if k not in {"prev_hash", "entry_hash"}}
            if entry.get("prev_hash") != prev or entry.get("entry_hash") != _entry_hash(body, prev):
                raise ValidationChannelError(f"validation ledger chain broken at entry {index}")
            if body.get("index") != index:
                raise ValidationChannelError(f"validation ledger index drift at entry {index}")
            prev = entry["entry_hash"]
        # A correctly hashed chain can still describe an illegal history (a verdict
        # without a recorded read, two reads of one window); replay refuses those too.
        _replay_states(self.entries)

    def _append(self, body: dict[str, Any]) -> dict[str, Any]:
        self.verify_chain()
        body = {**body, "index": len(self.entries)}
        prev = self.tip()
        # Optimistic concurrency: two processes that loaded the same tip must not both
        # append (the second write would silently drop the first process's entry --
        # a lost window_read is exactly a free re-run).
        if self.path.exists():
            try:
                on_disk_tip = json.loads(self.path.read_text(encoding="utf-8")).get("tip")
            except (OSError, json.JSONDecodeError) as exc:
                raise ValidationChannelError(f"validation ledger unreadable: {exc}") from exc
            if on_disk_tip != prev:
                raise ValidationChannelError(
                    "validation ledger changed on disk since it was loaded; reload it first"
                )
        elif self.entries:
            raise ValidationChannelError("validation ledger file disappeared since it was loaded")
        entry = {**body, "prev_hash": prev, "entry_hash": _entry_hash(body, prev)}
        _replay_states([*self.entries, entry])
        entries = [*self.entries, entry]
        doc = {
            "kind": LEDGER_KIND,
            "schema_version": 1,
            "chain_domain": CHAIN_DOMAIN,
            "protocol_id": PROTOCOL_ID,
            "entries": entries,
            "tip": entry["entry_hash"],
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        staging = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        try:
            staging.write_text(
                json.dumps(doc, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(staging, self.path)
        finally:
            staging.unlink(missing_ok=True)
        self.entries = entries
        return entry

    # -- queries -----------------------------------------------------------------

    def shortlists(self) -> list[dict[str, Any]]:
        return [e for e in self.entries if e.get("kind") == "shortlist_freeze"]

    def verdicts(self) -> list[dict[str, Any]]:
        return [e for e in self.entries if e.get("kind") == "verdict"]

    def shortlist(self, shortlist_id: str) -> dict[str, Any]:
        for entry in self.shortlists():
            if entry["shortlist_id"] == shortlist_id:
                return entry
        raise ValidationChannelError(f"unknown shortlist {shortlist_id!r}")

    def member(self, shortlist_id: str, trial_id: str) -> dict[str, Any]:
        shortlist = self.shortlist(shortlist_id)
        for candidate in shortlist["candidates"]:
            if candidate["trial_id"] == trial_id:
                return candidate
        raise ValidationChannelError(f"trial {trial_id} is not in shortlist {shortlist_id}")

    def candidate_state(self, shortlist_id: str, trial_id: str) -> str:
        self.member(shortlist_id, trial_id)
        return _replay_states(self.entries)[(shortlist_id, trial_id)]["state"]

    def window_read(self, shortlist_id: str, trial_id: str) -> dict[str, Any] | None:
        """The recorded window_read entry of a candidate, if its window was opened."""
        for entry in self.entries:
            if (
                entry.get("kind") == "window_read"
                and entry.get("shortlist_id") == shortlist_id
                and entry.get("trial_id") == trial_id
            ):
                return entry
        return None

    # -- writes ------------------------------------------------------------------

    def freeze_shortlist(
        self,
        *,
        shortlist_id: str,
        candidates: list[dict[str, Any]],
        frozen_at: datetime | str | None = None,
        protocol_path: Path | str = PROTOCOL_PATH,
        now: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Freeze up to N candidates for one window before its performance is read.

        Each candidate needs: trial_id, spec_id, spec_sha256, discovery_audit_sha256,
        discovery_per_event_sr, events_per_day.  The horizon (and so the window end)
        is computed here from the frozen rule, never supplied by the caller; so is the
        window start: the first 00:00 UTC after the freeze (`window_start_for_freeze`).
        At most `max_shortlists_per_365_days` freezes fall in any 365 days.
        """
        protocol, protocol_sha = load_validation_protocol(protocol_path)
        validation = protocol["validation"]
        frozen = _utc(frozen_at)
        current = _utc(now)
        if frozen > current + timedelta(minutes=5):
            raise ValidationChannelError("frozen_at cannot be in the future")
        # A backdated freeze would give a window that had already begun (2026-09-28 rule).
        if frozen < current - timedelta(minutes=5):
            raise ValidationChannelError(
                "frozen_at cannot be backdated: the window starts after the freeze"
            )
        start_day = window_start_for_freeze(frozen)
        if start_day < date.fromisoformat(HISTORY_END):
            raise ValidationChannelError(
                "a validation window cannot start inside the searched historical sandbox"
            )
        if not _SHORTLIST_ID_RE.fullmatch(str(shortlist_id or "")):
            raise ValidationChannelError("shortlist_id must be a short lowercase slug")
        if any(e["shortlist_id"] == shortlist_id for e in self.shortlists()):
            raise ValidationChannelError(f"shortlist {shortlist_id!r} already frozen")
        if any(e["window_start"] == start_day.isoformat() for e in self.shortlists()):
            raise ValidationChannelError(
                f"window starting {start_day.isoformat()} is already consumed by a frozen "
                "shortlist; each window serves exactly one shortlist (one freeze per UTC day)"
            )
        budget = freeze_budget(self.shortlists(), protocol=protocol, at=frozen)
        if budget["remaining"] <= 0:
            raise ValidationChannelError(
                f"at most {budget['max_per_365_days']} shortlists may be frozen in any "
                f"{FREEZE_BUDGET_DAYS} days (program error budget); the next freeze is "
                f"allowed from {budget['next_freeze_allowed_from']}"
            )
        n = len(candidates)
        if not 1 <= n <= int(validation["shortlist_max_candidates"]):
            raise ValidationChannelError(
                f"shortlist size {n} outside 1..{validation['shortlist_max_candidates']}"
            )
        seen: set[str] = set()
        frozen_candidates = []
        # One ledger state per shortlist: the search size must be the same for all members.
        screened = {raw.get("n_screened") for raw in candidates}
        if len(screened) != 1:
            raise ValidationChannelError(
                "candidates of one shortlist must share the same n_screened (one ledger state)"
            )
        for raw in candidates:
            trial_id = str(raw.get("trial_id") or "")
            if not _TRIAL_ID_RE.fullmatch(trial_id):
                raise ValidationChannelError(f"invalid trial_id {trial_id!r}")
            if trial_id in seen:
                raise ValidationChannelError(f"duplicate trial_id {trial_id}")
            seen.add(trial_id)
            for key in ("spec_sha256", "discovery_audit_sha256"):
                if not _SHA256_RE.fullmatch(str(raw.get(key) or "")):
                    raise ValidationChannelError(f"{key} must be a sha256 hex digest")
            horizon = validation_horizon(
                n_shortlist=n,
                discovery_per_event_sr=float(raw["discovery_per_event_sr"]),
                events_per_day=float(raw["events_per_day"]),
                discovery_events=raw.get("discovery_events"),
                n_screened=raw.get("n_screened"),
                protocol=protocol,
            )
            if not horizon["feasible"]:
                raise ValidationChannelError(
                    f"candidate {trial_id} is not testable within the protocol horizon: "
                    f"{horizon['reason']} (needs ~{horizon['days_needed']} days)"
                )
            end_day = start_day + timedelta(days=int(horizon["horizon_days"]))
            frozen_candidates.append({
                "trial_id": trial_id,
                "spec_id": str(raw.get("spec_id") or ""),
                "spec_sha256": raw["spec_sha256"],
                "discovery_audit_sha256": raw["discovery_audit_sha256"],
                "horizon": horizon,
                "window_end": end_day.isoformat(),
                "n_trials_for_dsr": n,
            })
        return self._append({
            "kind": "shortlist_freeze",
            "shortlist_id": shortlist_id,
            "protocol_id": PROTOCOL_ID,
            "protocol_sha256": protocol_sha,
            "frozen_at": _iso(frozen),
            "window_start": start_day.isoformat(),
            "window_start_rule": WINDOW_START_RULE,
            "n_validation": n,
            "candidates": frozen_candidates,
        })

    def open_window_read(
        self,
        *,
        shortlist_id: str,
        trial_id: str,
        spec_sha256: str,
        discovery_audit_sha256: str,
        protocol_sha256: str,
        code_commit: str,
        opened_at: datetime | str | None = None,
        now: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Record that a candidate's window is about to be read.  Once, after it closed.

        Written *before* any window performance is computed: from this entry on the look
        has happened, whatever the process does next.
        """
        shortlist = self.shortlist(shortlist_id)
        member = self.member(shortlist_id, trial_id)
        state = self.candidate_state(shortlist_id, trial_id)
        if state != STATE_FROZEN:
            raise ValidationChannelError(
                f"trial {trial_id} is {state}; each frozen window is read exactly once"
            )
        if spec_sha256 != member["spec_sha256"]:
            raise ValidationChannelError("spec differs from the one frozen in the shortlist")
        if discovery_audit_sha256 != member["discovery_audit_sha256"]:
            raise ValidationChannelError("discovery audit differs from the frozen one")
        if protocol_sha256 != shortlist["protocol_sha256"]:
            raise ValidationChannelError(
                "validation protocol changed since the shortlist was frozen"
            )
        if not isinstance(code_commit, str) or not code_commit.strip():
            raise ValidationChannelError("code_commit must name the code that reads the window")
        opened = _utc(opened_at)
        if opened > _utc(now) + timedelta(minutes=5):
            raise ValidationChannelError("opened_at cannot be in the future")
        earliest = _earliest_read(member["window_end"])
        if opened < earliest:
            raise ValidationChannelError(
                f"window of {trial_id} closes {member['window_end']}; it may only be read "
                f"from {_iso(earliest)} (closed UTC days only, no interim looks)"
            )
        return self._append({
            "kind": "window_read",
            "shortlist_id": shortlist_id,
            "trial_id": trial_id,
            "window_start": shortlist["window_start"],
            "window_end": member["window_end"],
            "opened_at": _iso(opened),
            "spec_sha256": spec_sha256,
            "discovery_audit_sha256": discovery_audit_sha256,
            "protocol_sha256": protocol_sha256,
            "code_commit": code_commit.strip(),
        })

    def record_window_read_failure(
        self,
        *,
        shortlist_id: str,
        trial_id: str,
        error: str,
        failed_at: datetime | str | None = None,
    ) -> dict[str, Any]:
        """The read was opened but no verdict could be computed.  The look still counts."""
        self.member(shortlist_id, trial_id)
        state = self.candidate_state(shortlist_id, trial_id)
        if state != STATE_READ_OPEN:
            raise ValidationChannelError(f"trial {trial_id} is {state}, not read_open")
        read = self.window_read(shortlist_id, trial_id)
        return self._append({
            "kind": "window_read_failure",
            "shortlist_id": shortlist_id,
            "trial_id": trial_id,
            "read_entry_hash": read["entry_hash"],
            "failed_at": _iso(_utc(failed_at)),
            "error": str(error)[:2000],
            "resolution": (
                "requires a user ruling; the window was opened, so re-running it would be "
                "a second look"
            ),
        })

    def record_verdict(
        self,
        *,
        shortlist_id: str,
        trial_id: str,
        verdict: str,
        summary: dict[str, Any],
        computed_at: datetime | str | None = None,
        read_entry_hash: str | None = None,
    ) -> dict[str, Any]:
        """Record the single verdict of one frozen candidate whose window was read."""
        if verdict not in VERDICTS:
            raise ValidationChannelError(f"verdict must be one of {sorted(VERDICTS)}")
        shortlist = self.shortlist(shortlist_id)
        member = self.member(shortlist_id, trial_id)
        state = self.candidate_state(shortlist_id, trial_id)
        if state == STATE_JUDGED:
            raise ValidationChannelError(f"trial {trial_id} already has its verdict")
        if state == STATE_FROZEN:
            raise ValidationChannelError(
                f"trial {trial_id} has no recorded window read; open the read before judging"
            )
        if state == STATE_READ_FAILED:
            raise ValidationChannelError(
                f"trial {trial_id}: its window read failed; only a user ruling can settle it"
            )
        read = self.window_read(shortlist_id, trial_id)
        if read_entry_hash is not None and read_entry_hash != read["entry_hash"]:
            raise ValidationChannelError("verdict names a different window read")
        computed = _utc(computed_at)
        earliest = _earliest_read(member["window_end"])
        if computed < earliest:
            raise ValidationChannelError(
                f"window of {trial_id} closes {member['window_end']}; a verdict is only "
                f"allowed from {_iso(earliest)} (closed UTC days only)"
            )
        if computed < _utc(read["opened_at"]):
            raise ValidationChannelError("a verdict cannot predate its window read")
        return self._append({
            "kind": "verdict",
            "shortlist_id": shortlist_id,
            "trial_id": trial_id,
            "read_entry_hash": read["entry_hash"],
            "window_start": shortlist["window_start"],
            "window_end": member["window_end"],
            "n_trials_for_dsr": member["n_trials_for_dsr"],
            "verdict": verdict,
            "computed_at": _iso(computed),
            "summary": dict(summary),
        })


# ----------------------------------------------------------------------------
# Anchor (committed to git; the ledger itself lives under gitignored reports/)
# ----------------------------------------------------------------------------


def write_validation_anchor(
    ledger: ValidationLedger,
    *,
    anchor_path: Path | str | None = None,
) -> dict[str, Any]:
    # Defaults resolve at call time (not at import) so the test-session guard can
    # redirect them; the same holds for every default path in this module.
    anchor_path = anchor_path if anchor_path is not None else DEFAULT_ANCHOR_PATH
    ledger.verify_chain()
    doc = {
        "kind": ANCHOR_KIND,
        "schema_version": 1,
        "chain_domain": CHAIN_DOMAIN,
        "n_entries": len(ledger.entries),
        "tip": ledger.tip(),
        "written_at": _iso(datetime.now(timezone.utc)),
    }
    path = Path(anchor_path)
    staging = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        staging.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)
    return doc


def verify_validation_ledger(
    ledger_path: Path | str | None = None,
    *,
    anchor_path: Path | str | None = None,
) -> dict[str, Any]:
    """Chain + anchor check.  An anchor that no longer matches is a failure."""
    ledger = ValidationLedger.load(ledger_path)
    anchor_file = Path(anchor_path if anchor_path is not None else DEFAULT_ANCHOR_PATH)
    anchor_status = "absent"
    if anchor_file.exists():
        try:
            anchor = json.loads(anchor_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValidationChannelError(f"validation anchor unreadable: {exc}") from exc
        n = int(anchor.get("n_entries", -1))
        if anchor.get("kind") != ANCHOR_KIND or not 0 <= n <= len(ledger.entries):
            anchor_status = "diverged"
        else:
            expected = ledger.entries[n - 1]["entry_hash"] if n else _genesis_hash()
            anchor_status = (
                "diverged" if anchor.get("tip") != expected
                else "current" if n == len(ledger.entries) else "behind"
            )
    return {
        "n_entries": len(ledger.entries),
        "tip": ledger.tip(),
        "anchor_status": anchor_status,
        "passed": anchor_status in {"absent", "current", "behind"},
    }


def validation_status(
    ledger_path: Path | str | None = None,
    *,
    anchor_path: Path | str | None = None,
) -> dict[str, Any]:
    """Chain + anchor check plus every candidate's state and earliest read time (read-only)."""
    report = verify_validation_ledger(ledger_path, anchor_path=anchor_path)
    ledger = ValidationLedger.load(ledger_path)
    states = _replay_states(ledger.entries)
    shortlists = []
    for entry in ledger.shortlists():
        shortlists.append({
            "shortlist_id": entry["shortlist_id"],
            "window_start": entry["window_start"],
            "frozen_at": entry["frozen_at"],
            "n_validation": entry["n_validation"],
            "protocol_sha256": entry["protocol_sha256"],
            "candidates": [
                {
                    "trial_id": c["trial_id"],
                    "spec_id": c["spec_id"],
                    "window_end": c["window_end"],
                    "horizon_days": c["horizon"]["horizon_days"],
                    "min_events": c["horizon"]["min_events"],
                    "earliest_read": _iso(_earliest_read(c["window_end"])),
                    "state": states[(entry["shortlist_id"], c["trial_id"])]["state"],
                }
                for c in entry["candidates"]
            ],
        })
    protocol, _ = load_validation_protocol()
    return {
        **report,
        "freeze_budget": freeze_budget(ledger.shortlists()),
        "next_window_start_if_frozen_now": window_start_for_freeze(_utc(None)).isoformat(),
        "history_end_schedule": history_end_schedule_status(protocol, shortlists=shortlists),
        "shortlists": shortlists,
        "verdicts": [
            {k: v.get(k) for k in ("shortlist_id", "trial_id", "verdict", "computed_at")}
            for v in ledger.verdicts()
        ],
    }


# ----------------------------------------------------------------------------
# Freeze helper: a candidate is built from its discovery artifacts, never typed in
# ----------------------------------------------------------------------------

DISCOVERY_AUDIT_KIND = "v2_layer2_gate_suite"


def discovery_as_of(audit: dict[str, Any]) -> str:
    """The as_of a layer-2 audit was computed at, from its load reports (YYYY-MM-DD)."""
    stamps = {
        str((report or {}).get("truncated_to") or "")
        for report in audit.get("load_reports") or []
    }
    if len(stamps) != 1 or not next(iter(stamps)):
        raise ValidationChannelError("discovery audit does not name a single as_of")
    day = next(iter(stamps))[:10]
    try:
        date.fromisoformat(day)
    except ValueError as exc:
        raise ValidationChannelError(f"discovery as_of {day!r} is not a date") from exc
    if day > HISTORY_END:
        raise ValidationChannelError("discovery audit was computed past the sandbox boundary")
    return day


def shortlist_candidate_from_discovery(
    spec: dict[str, Any],
    audit: dict[str, Any],
    *,
    trial_ledger: GlobalTrialLedger | None = None,
    look_log_path: Path | str | None = None,
) -> dict[str, Any]:
    """A `freeze_shortlist` candidate derived from a discovery spec and its layer-2 audit.

    Refuses anything the protocol does not let into a shortlist: a spec that fails the
    spec gate or does not declare the channel, an audit that is not this spec's layer-2
    audit, discovery blockers (gates 1, 3, 4, 5 and 7 must pass; gates 2 and 6 are
    disclosure only, so their results never appear in `blockers` for a channel spec), a
    non-compliant execution wrapper, and a discovery look missing from the global trial
    ledger.  SR and event rate are read from the audit, so the horizon cannot be tuned;
    n_screened is counted from the ledger and the look log (`channel_era_screened`).
    """
    from quantbox.research.execution_wrapper_standard import wrapper_standard_compliance

    errors = validate_candidate_spec(spec)
    if errors:
        raise ValidationChannelError("discovery spec fails the spec gate: " + "; ".join(errors))
    if not spec_uses_validation_channel(spec):
        raise ValidationChannelError(f"spec does not declare {VALIDATION_CHANNEL_V1}")
    wrapper = wrapper_standard_compliance(spec)
    if not wrapper["compliant"]:
        raise ValidationChannelError(f"execution wrapper not compliant: {wrapper['violations']}")
    if audit.get("kind") != DISCOVERY_AUDIT_KIND:
        raise ValidationChannelError("discovery audit is not a layer-2 gate-suite audit")
    if audit.get("spec_id") != spec["spec_id"] or audit.get("hunting_ground") != spec["hunting_ground"]:
        raise ValidationChannelError("discovery audit belongs to a different spec")
    if audit.get("significance_policy") != VALIDATION_CHANNEL_V1:
        raise ValidationChannelError("discovery audit was not run under the validation channel")
    trial_id = trial_id_for_spec(spec)
    gate2 = audit.get("gate_2_multiple_testing") or {}
    if gate2.get("trial_id") != trial_id:
        raise ValidationChannelError("discovery audit names a different trial_id")
    if audit.get("cost_model") != describe_cost_model(spec):
        raise ValidationChannelError("discovery audit used a different cost model")
    if audit.get("blockers") != []:
        raise ValidationChannelError(
            f"discovery did not pass gates 1, 3, 4, 5 and 7: {audit.get('blockers')}"
        )
    sr = gate2.get("observed_sr")
    if isinstance(sr, bool) or not isinstance(sr, (int, float)) or not math.isfinite(float(sr)):
        raise ValidationChannelError("discovery audit has no per-event SR")
    n_events = (audit.get("backtest_summary") or {}).get("n_events")
    if isinstance(n_events, bool) or not isinstance(n_events, int) or n_events <= 0:
        raise ValidationChannelError("discovery audit has no event count")
    discovery_as_of(audit)
    ledger = trial_ledger if trial_ledger is not None else GlobalTrialLedger.load()
    if not any(entry.get("trial_id") == trial_id for entry in ledger.entries):
        raise ValidationChannelError(
            f"trial {trial_id} is not in the global trial ledger; its discovery look was "
            "never counted"
        )
    window = spec["backtest_window"]
    days = (date.fromisoformat(window["end"]) - date.fromisoformat(window["start"])).days
    return {
        "trial_id": trial_id,
        "spec_id": spec["spec_id"],
        "spec_sha256": document_sha256(spec),
        "discovery_audit_sha256": document_sha256(audit),
        "discovery_per_event_sr": float(sr),
        "events_per_day": round(n_events / max(days, 1), 6),
        "discovery_events": int(n_events),
        "n_screened": channel_era_screened(ledger, look_log_path=look_log_path),
    }


def channel_era_screened(
    ledger: GlobalTrialLedger,
    *,
    protocol: dict[str, Any] | None = None,
    look_log_path: Path | str | None = None,
    until: datetime | str | None = None,
) -> int:
    """Specs whose returns were first computed on the real corpus in the channel era.

    A trial_id counts once, at the earliest moment either record shows it: its global
    trial-ledger entry (`recorded_at`) or a history-scope look-log entry (every real-corpus
    backtest, registered or not; `v2_look_log`).  It counts only if that moment is on or
    after `screened_since`, so re-running a pre-channel trial adds nothing.  `until`
    (inclusive) restricts the count to what had been recorded by then, e.g. a freeze.
    At least 1.
    """
    from quantbox.research.v2_look_log import SCOPE_HISTORY, LookLogError, read_looks

    if protocol is None:
        protocol, _ = load_validation_protocol()
    since = datetime.combine(
        date.fromisoformat(protocol["validation"]["horizon_rule"]["screened_since"]),
        datetime.min.time(), tzinfo=timezone.utc,
    )
    first_seen: dict[str, datetime] = {}

    def _see(trial_id: Any, stamp: Any, what: str) -> None:
        try:
            moment = _utc(str(stamp or ""))
        except (ValueError, ValidationChannelError) as exc:
            raise ValidationChannelError(
                f"{what} for trial {trial_id} has no usable timestamp: {exc}"
            ) from exc
        key = str(trial_id)
        if key not in first_seen or moment < first_seen[key]:
            first_seen[key] = moment

    for entry in ledger.entries:
        _see(entry.get("trial_id"), entry.get("recorded_at"), "ledger entry")
    try:
        looks = read_looks(look_log_path)
    except LookLogError as exc:
        raise ValidationChannelError(f"look log not intact, cannot count the search: {exc}") from exc
    for look in looks:
        if look.get("scope") == SCOPE_HISTORY:
            _see(look.get("trial_id"), look.get("recorded_at"), "look-log entry")
    limit = _utc(until) if until is not None else None
    count = sum(
        1 for moment in first_seen.values()
        if moment >= since and (limit is None or moment <= limit)
    )
    return max(1, count)
