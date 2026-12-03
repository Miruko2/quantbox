"""Validation window runner (validation channel v1): the one authorized read past HISTORY_END.

Decided by the user on 2026-09-28 (protocol `protocols/validation_channel_v1.json`,
`validation.verdict_rule`).  For one candidate of a frozen shortlist, after its window
has closed, it evaluates the *frozen* spec on the unseen window and records the single
verdict.  Everything that can be checked without window performance is checked first,
and the look is written to the validation ledger before any window return exists:

  phase 0  ledger, shortlist, candidate state, protocol sha, spec / audit sha, trial id,
           horizon inputs re-derived from the audit (n_screened recounted from the trial
           ledger and the look log as of the freeze), window closed, artifact slot free;
  phase 1  the discovery look is reproduced at its own as_of (history only, zero N);
  phase 2  the window corpus is covered, from timestamps only;
  -------  `open_window_read` (ledger + anchor), then a `ForwardReadAuthorization`;
  phase 3  window events (continuous run, entries in the window), deflated Sharpe with
           N = shortlist size, discovery survival gates, behaviour reconciliation; gate 6
           (the declared mechanism) is recomputed on the window events and disclosed,
           never judged;
  phase 4  verdict, immutable artifact, ledger verdict, anchor.

A failure in phase 3/4 is appended as `window_read_failure`: the window was opened, so
re-running would be a second look; only a user ruling can settle it.  `preflight`
runs phases 0-2 and writes nothing.

Nothing here touches the global trial ledger: discovery looks were counted when they
ran; validation looks are counted in the validation ledger.
"""
from __future__ import annotations

import json
import math
import os
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.paths import REPORTS_DIR
from quantbox.research import v2_execution_shell as shell
from quantbox.research import v2_validation_channel as channel
from quantbox.research.v2_layer2_gates import mechanism_to_audit_dict, run_mechanism_gate
from quantbox.research.v2_layer3_consistency import (
    ConsistencyConfig,
    check_behaviour_reconciliation,
)
from quantbox.research.v2_survival_gates import (
    run_basket_survival_gates,
    run_survival_gates,
)
from quantbox.research.v2_trial_ledger import (
    GlobalTrialLedger,
    deflated_sharpe,
    trial_id_for_spec,
)

PREFLIGHT_KIND = "v2_validation_window_preflight"
ARTIFACT_KIND = "v2_validation_window_verdict"
DEFAULT_ARTIFACT_DIR = REPORTS_DIR / "v2_validation"
# Pipeline calibration (2026-09-28): the verdict core may also run on a synthetic corpus
# written by `pipeline_calibration`, never on the real one.  The corpus root must hold
# this sentinel and must not lie inside the real data tree.
SYNTHETIC_CORPUS_SENTINEL = "SYNTHETIC_CALIBRATION_CORPUS.json"
SYNTHETIC_CORPUS_KIND = "v2_synthetic_calibration_corpus"
REPRODUCED_SUMMARY_KEYS = (
    "n_events",
    "avg_gross_margin_ret",
    "avg_net_margin_ret",
    "median_net_margin_ret",
    "liquidation_events",
    "edge_over_cost_ratio",
)
WINDOW_GATE_6_ROLE = (
    "disclosure_only: the declared mechanism interaction test on the window events; "
    "reported, never part of the verdict (protocol verdict_rule.disclosed_not_judged)"
)


class ValidationRunnerError(RuntimeError):
    """A precondition failed.  Nothing of the window was read and nothing was written."""


class ValidationReadFailed(ValidationRunnerError):
    """The window read was opened but no verdict was recorded; the look still counts."""


def _utcnow() -> datetime:
    """The runner's only clock.  Tests replace it; no caller can pass a time in."""
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _load_json(path: Path | str, what: str) -> dict[str, Any]:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationRunnerError(f"{what} unreadable: {exc}") from exc
    if not isinstance(doc, dict):
        raise ValidationRunnerError(f"{what} is not a JSON object")
    return doc


def _jsonable(doc: Any) -> Any:
    """Plain JSON types only, so the artifact's sha is the sha of what is on disk."""

    def default(obj: Any) -> Any:
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (pd.Timestamp, datetime, date)):
            return obj.isoformat()
        raise TypeError(f"not JSON serialisable: {type(obj).__name__}")

    return json.loads(json.dumps(doc, default=default))


def artifact_path(shortlist_id: str, trial_id: str, artifact_dir: Path | str | None = None) -> Path:
    root = Path(artifact_dir) if artifact_dir is not None else DEFAULT_ARTIFACT_DIR
    return root / shortlist_id / f"{trial_id}.json"


# ----------------------------------------------------------------------------
# Phase 1 and 2 helpers (no window performance)
# ----------------------------------------------------------------------------


def reproduce_discovery(
    spec: dict[str, Any], audit: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Re-run the frozen spec at its discovery as_of; history only, zero N."""
    as_of = channel.discovery_as_of(audit)
    prepared = shell.prepare_backtest_inputs(spec, as_of=as_of)
    result, _ = shell.run_backtest(spec, as_of=as_of, prepared=prepared)
    reproduced = {
        "n_events": result.n_events,
        "avg_gross_margin_ret": result.avg_gross_return,
        "avg_net_margin_ret": result.avg_net_return,
        "median_net_margin_ret": result.median_net_return,
        "liquidation_events": result.liquidation_events,
        "edge_over_cost_ratio": result.edge_over_cost_ratio,
    }
    frozen = audit.get("backtest_summary") or {}
    mismatched = [k for k in REPRODUCED_SUMMARY_KEYS if frozen.get(k) != reproduced[k]]
    report = _jsonable({
        "as_of": as_of,
        "reproduced": reproduced,
        "frozen": {k: frozen.get(k) for k in REPRODUCED_SUMMARY_KEYS},
        "mismatched": mismatched,
        "passed": not mismatched,
    })
    return report, result.per_event


def _index_only(path: Path) -> pd.DatetimeIndex:
    """Timestamps of a parquet file without loading a single value column."""
    index = pd.read_parquet(path, columns=[]).index
    if not isinstance(index, pd.DatetimeIndex):
        raise ValidationRunnerError(f"{path} has no DatetimeIndex")
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index


def window_corpus_coverage(
    spec: dict[str, Any],
    *,
    window_start: str,
    window_end: str,
    rule: dict[str, Any],
) -> dict[str, Any]:
    """Is the corpus refreshed through window_end?  Reads timestamps only."""
    needs = shell.spec_data_requirements(spec)
    lo, hi = pd.Timestamp(window_start), pd.Timestamp(window_end)
    expected = pd.date_range(lo + pd.Timedelta(hours=1), hi, freq="h")
    allowed_missing = float(rule["corpus_max_missing_hour_fraction"]) * len(expected)
    staleness = pd.Timedelta(hours=float(rule["corpus_funding_max_staleness_hours"]))
    per_symbol: dict[str, Any] = {}
    blockers: list[str] = []
    for symbol in spec["symbols"]:
        row: dict[str, Any] = {}
        try:
            folder = shell._sym_dir(symbol)
            for dataset, needed in (("ohlcv_1h", True), ("basis_1h", needs["basis"])):
                if not needed:
                    continue
                index = _index_only(folder / f"{dataset}.parquet")
                present = index[(index > lo) & (index <= hi)].unique()
                missing = len(expected.difference(present))
                last = index.max() if len(index) else None
                ready = last is not None and last >= hi and missing <= allowed_missing
                row[dataset] = {
                    "last_bar": str(last),
                    "window_bars": int(len(present)),
                    "expected_bars": int(len(expected)),
                    "missing_bars": int(missing),
                    "ready": bool(ready),
                }
                if not ready:
                    blockers.append(
                        f"CORPUS_NOT_READY({symbol}:{dataset}:last={last},missing={missing})"
                    )
            if needs["funding"]:
                index = _index_only(folder / "funding.parquet")
                last = index.max() if len(index) else None
                ready = last is not None and last >= hi - staleness
                row["funding"] = {
                    "last_settlement": str(last),
                    "window_settlements": int(((index > lo) & (index <= hi)).sum()),
                    "ready": bool(ready),
                }
                if not ready:
                    blockers.append(f"CORPUS_NOT_READY({symbol}:funding:last={last})")
        except (OSError, ValueError, shell.ExecutionShellError, ValidationRunnerError) as exc:
            row["error"] = str(exc)
            blockers.append(f"CORPUS_UNREADABLE({symbol})")
        per_symbol[symbol] = row
    return {
        "reads": "timestamps only",
        "window": [window_start, window_end],
        "per_symbol": per_symbol,
        "blockers": blockers,
        "passed": not blockers,
    }


# ----------------------------------------------------------------------------
# Verdict (pure)
# ----------------------------------------------------------------------------


def decide_verdict(
    *,
    n_events: int,
    planned_min_events: int,
    significance: dict[str, Any],
    avg_net: float | None,
    liquidations: int,
    survival_blockers: list[str],
    behaviour_passed: bool,
    behaviour_blocker: str | None,
    rule: dict[str, Any],
) -> dict[str, Any]:
    """The protocol's verdict_rule: underpowered first, else validated iff all hold."""
    power_floor = max(
        int(rule["min_window_events"]),
        math.ceil(float(rule["min_fraction_of_planned_events"]) * int(planned_min_events)),
    )
    if n_events < power_floor:
        return {
            "verdict": "underpowered",
            "reasons": [f"WINDOW_EVENTS_BELOW_POWER({n_events}<{power_floor})"],
            "power_floor": power_floor,
        }
    reasons: list[str] = []
    if not significance.get("passed"):
        reasons.append(str(significance.get("blocker") or "DSR_NOT_PASSED"))
    if avg_net is None or not avg_net > 0:
        reasons.append(f"MEAN_NET_NOT_POSITIVE({avg_net})")
    if liquidations:
        reasons.append(f"WINDOW_LIQUIDATIONS({liquidations})")
    reasons.extend(str(b) for b in survival_blockers)
    if not behaviour_passed:
        reasons.append(str(behaviour_blocker or "BEHAVIOUR_MISMATCH"))
    return {
        "verdict": "rejected" if reasons else "validated",
        "reasons": reasons,
        "power_floor": power_floor,
    }


# ----------------------------------------------------------------------------
# Phases 0-2: everything that needs no window performance
# ----------------------------------------------------------------------------


def _context(
    *,
    shortlist_id: str,
    trial_id: str,
    spec_path: Path | str,
    discovery_audit_path: Path | str,
    ledger_path: Path | str | None,
    protocol_path: Path | str | None,
    artifact_dir: Path | str | None,
    trial_ledger: GlobalTrialLedger | None,
) -> dict[str, Any]:
    now = _utcnow()
    protocol, protocol_sha = channel.load_validation_protocol(
        protocol_path if protocol_path is not None else channel.PROTOCOL_PATH
    )
    rule = protocol["validation"]["verdict_rule"]
    ledger = channel.ValidationLedger.load(ledger_path)
    shortlist = ledger.shortlist(shortlist_id)
    member = ledger.member(shortlist_id, trial_id)
    state = ledger.candidate_state(shortlist_id, trial_id)
    spec = _load_json(spec_path, "spec")
    audit = _load_json(discovery_audit_path, "discovery audit")
    window_start, window_end = shortlist["window_start"], member["window_end"]
    earliest = datetime.combine(
        date.fromisoformat(window_end) + timedelta(days=1), datetime.min.time(),
        tzinfo=timezone.utc,
    )
    target = artifact_path(shortlist_id, trial_id, artifact_dir)

    blockers: list[str] = []
    if state != channel.STATE_FROZEN:
        blockers.append(f"CANDIDATE_{state.upper()}(each frozen window is read once)")
    if protocol_sha != shortlist["protocol_sha256"]:
        blockers.append("PROTOCOL_CHANGED_SINCE_FREEZE")
    if now < earliest:
        blockers.append(f"WINDOW_NOT_CLOSED(read allowed from {_iso(earliest)})")
    if target.exists():
        blockers.append(f"ARTIFACT_EXISTS({target})")
    # None = not checked (an earlier identity check already failed), never reported as a
    # mismatch of its own.
    identity: dict[str, bool | None] = {
        "spec_sha256": channel.document_sha256(spec) == member["spec_sha256"],
        "discovery_audit_sha256": channel.document_sha256(audit) == member["discovery_audit_sha256"],
        "trial_id": trial_id_for_spec(spec) == trial_id,
        "horizon_inputs": None,
    }
    derivation_error = None
    if identity["spec_sha256"] and identity["discovery_audit_sha256"] and identity["trial_id"]:
        try:
            derived = channel.shortlist_candidate_from_discovery(
                spec, audit, trial_ledger=trial_ledger
            )
        except channel.ValidationChannelError as exc:
            derivation_error = str(exc)
        else:
            horizon = member["horizon"]
            # n_screened was frozen with the shortlist.  Recount what the trial ledger and
            # the look log held at the freeze: a shortlist that under-reported its search
            # (and so planned a shorter window) cannot be read.  Records only grow, so the
            # count at the freeze is a fixed fact, whatever was looked at since.
            trials = trial_ledger if trial_ledger is not None else GlobalTrialLedger.load()
            try:
                screened_at_freeze = channel.channel_era_screened(
                    trials, until=shortlist["frozen_at"],
                )
            except channel.ValidationChannelError as exc:
                derivation_error = str(exc)
                screened_at_freeze = None
            identity["horizon_inputs"] = (
                derived["discovery_per_event_sr"] == horizon["discovery_per_event_sr"]
                and derived["events_per_day"] == horizon["events_per_day"]
                and derived["discovery_events"] == horizon["discovery_events"]
                and screened_at_freeze is not None
                and horizon["n_screened"] >= screened_at_freeze
            )
    for key, ok in identity.items():
        if ok is False:
            blockers.append(f"IDENTITY_MISMATCH({key})")
    if derivation_error:
        blockers.append(f"DISCOVERY_NOT_ADMISSIBLE({derivation_error})")

    reproduction = None
    discovery_per_event: list[dict[str, Any]] = []
    coverage = None
    if all(ok is True for ok in identity.values()):
        reproduction, discovery_per_event = reproduce_discovery(spec, audit)
        if not reproduction["passed"]:
            blockers.append(f"DISCOVERY_NOT_REPRODUCED({','.join(reproduction['mismatched'])})")
        coverage = window_corpus_coverage(
            spec, window_start=window_start, window_end=window_end, rule=rule,
        )
        blockers.extend(coverage["blockers"])

    report = {
        "kind": PREFLIGHT_KIND,
        "schema_version": 1,
        "shortlist_id": shortlist_id,
        "trial_id": trial_id,
        "spec_id": spec.get("spec_id"),
        "state": state,
        "checked_at": _iso(now),
        "window": {
            "start": window_start,
            "end": window_end,
            "earliest_read": _iso(earliest),
            "n_trials_for_dsr": member["n_trials_for_dsr"],
        },
        "protocol_sha256": protocol_sha,
        "identity": identity,
        "discovery_reproduction": reproduction,
        "corpus_coverage": coverage,
        "reads_window_performance": False,
        "writes": False,
        "blockers": blockers,
        "ready": not blockers,
    }
    return {
        "now": now,
        "report": report,
        "protocol": protocol,
        "protocol_sha": protocol_sha,
        "rule": rule,
        "ledger": ledger,
        "shortlist": shortlist,
        "member": member,
        "spec": spec,
        "audit": audit,
        "discovery_per_event": discovery_per_event,
        "artifact": target,
    }


def preflight_validation_window(
    *,
    shortlist_id: str,
    trial_id: str,
    spec_path: Path | str,
    discovery_audit_path: Path | str,
    ledger_path: Path | str | None = None,
    protocol_path: Path | str | None = None,
    artifact_dir: Path | str | None = None,
    trial_ledger: GlobalTrialLedger | None = None,
) -> dict[str, Any]:
    """Phases 0-2 only: reads no window performance and writes nothing."""
    return _context(
        shortlist_id=shortlist_id,
        trial_id=trial_id,
        spec_path=spec_path,
        discovery_audit_path=discovery_audit_path,
        ledger_path=ledger_path,
        protocol_path=protocol_path,
        artifact_dir=artifact_dir,
        trial_ledger=trial_ledger,
    )["report"]


# ----------------------------------------------------------------------------
# Phases 3-4: the one look
# ----------------------------------------------------------------------------


def _authorize(
    *,
    shortlist_id: str,
    trial_id: str,
    window_start: str,
    window_end: str,
    read_entry_hash: str,
) -> shell.ForwardReadAuthorization:
    """The package's only construction site of a forward-read authorization."""
    return shell.ForwardReadAuthorization(
        shortlist_id=shortlist_id,
        trial_id=trial_id,
        window_start=window_start,
        window_end=window_end,
        read_entry_hash=read_entry_hash,
    )


def _require_synthetic_corpus() -> Path:
    """Refuse unless the shell reads a sentinel-marked corpus outside the real data tree."""
    from quantbox.paths import DATA_DIR

    root = Path(shell.PERP_OKX_DIR).resolve()
    if root == Path(DATA_DIR).resolve() or root.is_relative_to(Path(DATA_DIR).resolve()):
        raise ValidationRunnerError(
            f"synthetic evaluation refused: {root} is inside the real data tree"
        )
    sentinel = root / SYNTHETIC_CORPUS_SENTINEL
    try:
        doc = json.loads(sentinel.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationRunnerError(
            f"synthetic evaluation refused: no calibration sentinel in {root} ({exc})"
        ) from exc
    if doc.get("kind") != SYNTHETIC_CORPUS_KIND:
        raise ValidationRunnerError(f"synthetic evaluation refused: bad sentinel in {root}")
    return root


def evaluate_synthetic_window(
    *,
    spec: dict[str, Any],
    discovery_per_event: list[dict[str, Any]],
    n_shortlist: int,
    planned_min_events: int,
    window_start: str,
    window_end: str,
    protocol_path: Path | str | None = None,
) -> dict[str, Any]:
    """Pipeline calibration only: the verdict core on a synthetic corpus (zero N).

    Exactly the code a real verdict runs (`_evaluate_window`), minus the ledger, the
    clock and the artifact: those guard *when and how often* a real window is read and
    are tested separately; here the question is what the verdict would be.
    """
    root = _require_synthetic_corpus()
    protocol, _ = channel.load_validation_protocol(
        protocol_path if protocol_path is not None else channel.PROTOCOL_PATH
    )
    digest = channel.document_sha256(
        {"synthetic_corpus": str(root), "spec_id": spec.get("spec_id"), "window_end": window_end}
    )
    authorization = _authorize(
        shortlist_id="synthetic-calibration",
        trial_id=trial_id_for_spec(spec),
        window_start=window_start,
        window_end=window_end,
        read_entry_hash=digest,
    )
    ctx = {
        "spec": spec,
        "member": {
            "n_trials_for_dsr": int(n_shortlist),
            "horizon": {"min_events": int(planned_min_events)},
        },
        "rule": protocol["validation"]["verdict_rule"],
        "discovery_per_event": discovery_per_event,
    }
    evaluation = _evaluate_window(ctx, authorization)
    significance = evaluation["significance"]
    summary = evaluation["window_summary"] or {}
    # Everything `decide_verdict` needs is returned, so a caller can re-judge the same
    # window under another planned event count without reading the window again.
    return {
        "verdict": evaluation["decision"]["verdict"],
        "reasons": evaluation["decision"]["reasons"],
        "power_floor": evaluation["decision"]["power_floor"],
        "n_window_events": len(evaluation["per_event"]),
        "observed_sr": significance.get("observed_sr"),
        "dsr": significance.get("dsr"),
        "significance_passed": bool(significance.get("passed")),
        "significance_blocker": significance.get("blocker"),
        "avg_net_margin_ret": summary.get("avg_net_margin_ret"),
        "liquidation_events": summary.get("liquidation_events"),
        "survival_blockers": list((evaluation["survival"] or {}).get("blockers") or []),
        "behaviour_passed": evaluation["behaviour"]["passed"],
        "behaviour_blocker": evaluation["behaviour"]["blocker"],
        "open_at_window_end": evaluation["membership"]["open_at_window_end"],
        # Disclosure only (not an input of `decide_verdict`).
        "gate_6_window_passed": (evaluation["window_gate_6_mechanism"] or {}).get("passed"),
        "gate_6_window_blocker": (evaluation["window_gate_6_mechanism"] or {}).get("blocker"),
    }


def _survival(
    spec: dict[str, Any],
    prepared: shell.PreparedBacktest,
    per_event: list[dict[str, Any]],
    authorization: shell.ForwardReadAuthorization,
) -> dict[str, Any]:
    """The discovery survival gates, dispatched and fed exactly as layer 2 does."""
    config = shell.resolve_backtest_config(spec, None)
    end = authorization.window_end
    if prepared.baskets:
        stop = spec["entry_rule"].get("stop_fraction")
        return run_basket_survival_gates(
            prepared.baskets,
            prepared.symbol_data,
            leverage=prepared.leverage,
            backtest_config=config,
            stop_fraction=float(stop) if stop is not None else None,
            wick_symbol_data={
                sym: shell.load_symbol(
                    sym, end, require_funding=True, require_basis=True,
                    forward_read=authorization,
                )[0]
                for sym in spec["symbols"]
            },
            per_event=per_event,
        )
    return run_survival_gates(
        prepared.events,
        prepared.symbol_data,
        leverage=prepared.leverage,
        backtest_config=config,
        stop_fraction=float(spec["entry_rule"].get("stop_fraction", 1.0)),
        wick_symbol_data={
            sym: shell.load_symbol(
                sym, end,
                require_funding="funding" in spec["entry_rule"].get("data_inputs", []),
                forward_read=authorization,
            )[0]
            for sym in spec["symbols"]
        },
    )


def _window_mechanism(
    spec: dict[str, Any],
    prepared: shell.PreparedBacktest,
    per_event: list[dict[str, Any]],
) -> dict[str, Any]:
    """Gate 6 recomputed on the window events.  Disclosure only: never a verdict reason."""
    try:
        result = run_mechanism_gate(
            spec,
            per_event,
            prepared,
            backtest_config=shell.resolve_backtest_config(spec, None),
        )
    except shell.ExecutionShellError as exc:
        # A disclosure that cannot be computed must not turn a verdict into a failed read.
        return {
            "measurable": False,
            "reason": str(exc),
            "is_blocking": False,
            "role": WINDOW_GATE_6_ROLE,
        }
    return mechanism_to_audit_dict(spec, result, is_blocking=False, role=WINDOW_GATE_6_ROLE)


def _evaluate_window(ctx: dict[str, Any], authorization: shell.ForwardReadAuthorization) -> dict[str, Any]:
    spec, member, rule = ctx["spec"], ctx["member"], ctx["rule"]
    prepared, membership = shell.prepare_validation_window_inputs(
        spec, forward_read=authorization
    )
    result = None
    if prepared.baskets or prepared.events:
        result, _ = shell.run_backtest(spec, as_of=authorization.window_end, prepared=prepared)
    per_event = result.per_event if result is not None else []
    n_events = len(per_event)
    significance = deflated_sharpe(
        [p["net_margin_ret"] for p in per_event],
        n_trials=int(member["n_trials_for_dsr"]),
    )
    survival = _survival(spec, prepared, per_event, authorization) if n_events else None
    mechanism = _window_mechanism(spec, prepared, per_event) if n_events else None
    window = spec["backtest_window"]
    discovery_days = max(
        (date.fromisoformat(window["end"]) - date.fromisoformat(window["start"])).days, 1
    )
    window_days = max(
        (date.fromisoformat(authorization.window_end)
         - date.fromisoformat(authorization.window_start)).days, 1
    )
    behaviour = check_behaviour_reconciliation(
        ctx["discovery_per_event"],
        per_event,
        backtest_days=discovery_days,
        forward_days=window_days,
        config=ConsistencyConfig(
            frequency_rel_tolerance=float(rule["behaviour_frequency_rel_tolerance"]),
            hold_rel_tolerance=float(rule["behaviour_hold_rel_tolerance"]),
        ),
    )
    decision = decide_verdict(
        n_events=n_events,
        planned_min_events=int(member["horizon"]["min_events"]),
        significance=significance,
        avg_net=result.avg_net_return if result is not None else None,
        liquidations=result.liquidation_events if result is not None else 0,
        survival_blockers=list((survival or {}).get("blockers") or []),
        behaviour_passed=behaviour.passed,
        behaviour_blocker=behaviour.blocker,
        rule=rule,
    )
    summary = None
    if result is not None:
        summary = {
            "n_events": result.n_events,
            "avg_gross_margin_ret": result.avg_gross_return,
            "avg_net_margin_ret": result.avg_net_return,
            "median_net_margin_ret": result.median_net_return,
            "positive_rate": result.positive_rate,
            "max_drawdown_on_margin": result.max_drawdown_on_margin,
            "liquidation_events": result.liquidation_events,
            "edge_over_cost_ratio": result.edge_over_cost_ratio,
            "exit_reasons": dict(Counter(p["exit_reason"] for p in per_event)),
            "disclosed_not_judged": list(result.blockers),
        }
    return {
        "membership": membership,
        "window_summary": summary,
        "significance": significance,
        "survival": survival,
        "window_gate_6_mechanism": mechanism,
        "behaviour": {
            "passed": behaviour.passed,
            "blocker": behaviour.blocker,
            "detail": behaviour.detail,
        },
        "decision": decision,
        "per_event": per_event,
    }


def run_validation_window(
    *,
    shortlist_id: str,
    trial_id: str,
    spec_path: Path | str,
    discovery_audit_path: Path | str,
    code_commit: str,
    ledger_path: Path | str | None = None,
    anchor_path: Path | str | None = None,
    protocol_path: Path | str | None = None,
    artifact_dir: Path | str | None = None,
    trial_ledger: GlobalTrialLedger | None = None,
) -> dict[str, Any]:
    """Read one closed validation window of a frozen candidate and record its verdict."""
    ctx = _context(
        shortlist_id=shortlist_id,
        trial_id=trial_id,
        spec_path=spec_path,
        discovery_audit_path=discovery_audit_path,
        ledger_path=ledger_path,
        protocol_path=protocol_path,
        artifact_dir=artifact_dir,
        trial_ledger=trial_ledger,
    )
    report = ctx["report"]
    if not report["ready"]:
        raise ValidationRunnerError(
            "validation window not ready; nothing was read: " + "; ".join(report["blockers"])
        )
    ledger = ctx["ledger"]
    member, shortlist = ctx["member"], ctx["shortlist"]

    # -- the look starts here: recorded before any window performance exists --------
    read = ledger.open_window_read(
        shortlist_id=shortlist_id,
        trial_id=trial_id,
        spec_sha256=member["spec_sha256"],
        discovery_audit_sha256=member["discovery_audit_sha256"],
        protocol_sha256=ctx["protocol_sha"],
        code_commit=code_commit,
        opened_at=ctx["now"],
        now=_utcnow(),
    )
    channel.write_validation_anchor(ledger, anchor_path=anchor_path)
    authorization = _authorize(
        shortlist_id=shortlist_id,
        trial_id=trial_id,
        window_start=shortlist["window_start"],
        window_end=member["window_end"],
        read_entry_hash=read["entry_hash"],
    )
    try:
        evaluation = _evaluate_window(ctx, authorization)
        computed_at = _utcnow()
        artifact = _jsonable({
            "kind": ARTIFACT_KIND,
            "schema_version": 1,
            "protocol_id": channel.PROTOCOL_ID,
            "protocol_sha256": ctx["protocol_sha"],
            "shortlist_id": shortlist_id,
            "trial_id": trial_id,
            "spec_id": ctx["spec"].get("spec_id"),
            "spec_sha256": member["spec_sha256"],
            "discovery_audit_sha256": member["discovery_audit_sha256"],
            "read_entry_hash": read["entry_hash"],
            "code_commit": code_commit,
            "computed_at": _iso(computed_at),
            "window": report["window"],
            "preflight": {
                "identity": report["identity"],
                "discovery_reproduction": report["discovery_reproduction"],
                "corpus_coverage": report["corpus_coverage"],
            },
            # The frozen audit's gate-6 block (bound by discovery_audit_sha256), next to
            # the same test on the window: both disclosed, neither judged.
            "discovery_gate_6_mechanism": ctx["audit"].get("gate_6_mechanism"),
            **{k: v for k, v in evaluation.items() if k != "decision"},
            "verdict": evaluation["decision"]["verdict"],
            "reasons": evaluation["decision"]["reasons"],
            "power_floor": evaluation["decision"]["power_floor"],
            "eligible_for_promotion": False,
            "does_not_authorize": ctx["protocol"]["validation"][
                "a_validated_verdict_does_not_authorize"
            ],
        })
        artifact_sha = channel.document_sha256(artifact)
        target: Path = ctx["artifact"]
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        try:
            staging.write_text(
                json.dumps(artifact, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            if target.exists():
                raise ValidationRunnerError(f"artifact appeared during the run: {target}")
            os.replace(staging, target)
        finally:
            staging.unlink(missing_ok=True)
        significance = evaluation["significance"]
        summary = evaluation["window_summary"] or {}
        verdict_entry = ledger.record_verdict(
            shortlist_id=shortlist_id,
            trial_id=trial_id,
            verdict=artifact["verdict"],
            summary={
                "artifact": str(target),
                "artifact_sha256": artifact_sha,
                "n_window_events": len(evaluation["per_event"]),
                "power_floor": artifact["power_floor"],
                "observed_sr": significance.get("observed_sr"),
                "dsr": significance.get("dsr"),
                "avg_net_margin_ret": summary.get("avg_net_margin_ret"),
                "liquidation_events": summary.get("liquidation_events"),
                "reasons": artifact["reasons"],
            },
            computed_at=computed_at,
            read_entry_hash=read["entry_hash"],
        )
    except Exception as exc:
        failure = ledger.record_window_read_failure(
            shortlist_id=shortlist_id,
            trial_id=trial_id,
            error=f"{type(exc).__name__}: {exc}",
            failed_at=_utcnow(),
        )
        channel.write_validation_anchor(ledger, anchor_path=anchor_path)
        raise ValidationReadFailed(
            f"window read {read['entry_hash'][:12]} failed after opening; recorded as "
            f"{failure['entry_hash'][:12]}; only a user ruling can settle it"
        ) from exc
    channel.write_validation_anchor(ledger, anchor_path=anchor_path)
    return {
        "verdict": artifact["verdict"],
        "reasons": artifact["reasons"],
        "artifact": str(target),
        "artifact_sha256": artifact_sha,
        "verdict_entry_hash": verdict_entry["entry_hash"],
        "read_entry_hash": read["entry_hash"],
        "n_window_events": len(evaluation["per_event"]),
        "significance": evaluation["significance"],
    }
