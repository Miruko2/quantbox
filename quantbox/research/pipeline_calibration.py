"""Full-pipeline calibration (zero N): how often does the pipeline validate noise, and how
often does it confirm an edge that is really there?

Why (2026-09-28 overfitting review, user "开始吧"): the gate-suite calibrations
(`gate_suite_calibration`, `gate_suite_power`) ask whether *one* candidate passes gates
1/2/3/7.  The error that reaches a verdict is made by the whole pipeline: a batch of
correlated variants is searched, the best survivors are selected, a window is planned
from their (selected, hence inflated) discovery SR, and the verdict is taken on data that
was not searched.  This module runs that pipeline end to end on synthetic markets whose
truth is known, through the real code paths:

  world       parquet corpus with real symbol names and dates: fat-tailed alt-like prices
              (the `NullUniverseConfig` tail model at real-corpus frequencies), a common
              market factor, persistent funding with one-settlement crowding spikes, the
              registered 2025-09-07..2026-05-18 funding gap mirrored, and optionally a
              planted reversal after each spike, proportional to the spike;
  discovery   `run_layer2_gate_suite` (real gates 1-7; gates 2 and 6 disclosure-only under
              the channel -- gate 6 since the user's 2026-09-28 decision, artifacts of
              schema 1 were produced while it still blocked; gate 4 against a synthetic
              unrelated reference family);
  selection   survivors by discovery per-event SR, the largest feasible shortlist <= 3;
  validation  `v2_validation_runner.evaluate_synthetic_window`, the real verdict core.

Two modes per world: `natural` shortlists only discovery survivors (the real pipeline);
`stress` shortlists the top 3 by discovery SR regardless of discovery blockers and uses
fixed horizons, which measures the validation stage's own error rate given selection.
Planning rules are compared on the same worlds: the draft fixed 50% haircut, the SR0
deflation by the raw number screened (the protocol rule since the 2026-09-28 calibration)
and by the effective number screened, at 50% and 80% power.

Zero N: synthetic data only (a sentinel-checked corpus in a temp directory), a throw-away
trial ledger per world, no real returns; the only write under `reports/` is the artifact.
Limit: it measures the mechanical pipeline; researcher degrees of freedom that never
reach the ledger (ideas looked at and dropped) cannot be simulated, which is why the
verdict is taken on unseen data in the first place.
"""
from __future__ import annotations

import copy
import json
import math
import os
import shutil
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.paths import REPORTS_DIR
from quantbox.research import v2_execution_shell as shell
from quantbox.research import v2_validation_channel as channel
from quantbox.research import v2_validation_runner as runner
from quantbox.research.candidate_spec_v2 import (
    FUNDING_GAP_INTERVALS,
    HISTORY_END,
    SIGNIFICANCE_POLICY_KEY,
    TRIAL_SPEC_OK,
    VALIDATION_CHANNEL_V1,
)
from quantbox.research.cost_model_v3 import declaration_for_snapshot
from quantbox.research.effective_trials import effective_number_of_trials
from quantbox.research.gate_suite_calibration import NullUniverseConfig
from quantbox.research.v2_orthogonality import (
    ReferenceFamily,
    ReferenceSeries,
    candidate_exposure,
)
from quantbox.research.v2_trial_ledger import GlobalTrialLedger, deflated_sharpe

CALIBRATION_KIND = "v2_pipeline_calibration"
# 2: gate 6 disclosure-only under the channel; artifacts record the discovery gate roles
# and the gate-6 disclosure of every candidate and window.
SCHEMA_VERSION = 2
DEFAULT_OUTPUT_DIR = REPORTS_DIR / "v2_pipeline_calibration"
DISCOVERY_START = "2024-01-01"
# Funding-consuming windows may not overlap the registered gap that starts 2025-09-07;
# the real programme's discovery windows end on this day too.
DISCOVERY_END = "2025-09-06"
WORLD_END = "2027-08-01"      # room for a 360-day window from HISTORY_END
# Real-corpus tail frequencies (NEXT_AI_HANDOFF_20260902 T5): the gate calibrations use
# higher, deliberately conservative ones; here the question is statistical error control.
REAL_LARGE_WICK_PROB = 1.0 / 30_000.0
REAL_LARGE_GAP_PROB = 1.0 / 870_000.0
GRID_K = (2, 3, 4, 6)
GRID_Z = (1.5, 2.0, 2.5, 3.0)
GRID_HOLD = (24, 48, 72)
PLANNING_RULES = ("fixed_half", "deflated_raw", "deflated_eff")
# The 2026-09-28 draft rule (planning SR = 0.5 x discovery SR), kept here only as the
# comparison baseline; the protocol replaced it with the "deflated_raw" rule.
DRAFT_FIXED_HAIRCUT = 0.5
SCENARIOS = ("null", "planted", "decaying")


class CalibrationError(RuntimeError):
    """The calibration cannot run as configured."""


# ----------------------------------------------------------------------------
# Synthetic world
# ----------------------------------------------------------------------------


@dataclass(frozen=True)
class WorldConfig:
    symbols: tuple[str, ...] = ("SOL", "XRP", "DOGE", "LINK", "AVAX")
    start: str = DISCOVERY_START
    end: str = WORLD_END
    market_share: float = 0.5            # variance share of the common factor
    funding_mean: float = 1.0e-4
    funding_ar: float = 0.8
    funding_innovation: float = 3.0e-5
    # One-settlement spikes: nothing about a spike persists after it is observed, so the
    # contrarian collects no funding carry and the null world has no edge at all.
    spike_prob: float = 1.0 / 12.0       # per settlement and coin (about every 4 days)
    spike_min: float = 4.0e-4
    spike_max: float = 1.2e-3
    edge: float = 0.0                    # planted reversal (underlying), mean over spikes
    edge_hours: int = 24
    # The reversal grows with the spike as (size/mean)^convexity, normalised so its mean
    # over spikes is `edge`.  The declared mechanism (gate 6: edge increases in entry |z|)
    # is then true of the planted edge; with a linear dependence the per-event noise
    # swamps the tercile contrast and gate 6, while it still blocked channel specs, blocked
    # every planted edge (probed).  Kept since gate 6 became disclosure-only, so the runs
    # before and after that decision share the same worlds.
    edge_convexity: float = 3.0
    edge_until: str | None = None        # None = persists; a date = edge only before it
    large_wick_prob: float = REAL_LARGE_WICK_PROB
    large_gap_prob: float = REAL_LARGE_GAP_PROB
    mirror_funding_gap: bool = True


def _mirrored_gap(cfg: WorldConfig) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    if not cfg.mirror_funding_gap:
        return None
    after, before = (pd.Timestamp(v) for v in FUNDING_GAP_INTERVALS[-1])
    if before <= pd.Timestamp(cfg.start) or after >= pd.Timestamp(cfg.end):
        return None
    return after, before


def write_world(root: Path, cfg: WorldConfig, seed: int) -> dict[str, Any]:
    """Write one synthetic corpus under `root` (shell layout) plus the sentinel."""
    rng = np.random.default_rng(seed)
    tails = NullUniverseConfig()
    sigma = tails.hourly_sigma
    idx = pd.date_range(cfg.start, cfg.end, freq="h")
    n = len(idx)
    fidx = idx[idx.hour % 8 == 0]
    nf = len(fidx)
    market = rng.normal(0.0, sigma, n)
    spike_ref = (cfg.spike_min + cfg.spike_max) / 2.0
    # E[(U/ref)^c] for U uniform on [min, max]: keeps the mean planted reversal = edge.
    lo_r, hi_r, c = cfg.spike_min / spike_ref, cfg.spike_max / spike_ref, cfg.edge_convexity
    convex_mean = (hi_r ** (c + 1) - lo_r ** (c + 1)) / ((c + 1) * (hi_r - lo_r))
    edge_cut = pd.Timestamp(cfg.edge_until) if cfg.edge_until else None
    gap = _mirrored_gap(cfg)
    spikes_total = 0
    root.mkdir(parents=True, exist_ok=True)
    for symbol in cfg.symbols:
        step = (
            math.sqrt(cfg.market_share) * market
            + math.sqrt(1.0 - cfg.market_share) * rng.normal(0.0, sigma, n)
        )
        jumps = rng.random(n) < tails.jump_prob_per_bar
        jump_size = rng.uniform(tails.jump_sigma_multiple_low, tails.jump_sigma_multiple_high, n) * sigma
        step = step + jumps * jump_size * rng.choice([-1.0, 1.0], n)

        base = np.empty(nf)
        base[0] = cfg.funding_mean
        eps = rng.normal(0.0, cfg.funding_innovation, nf)
        for t in range(1, nf):
            base[t] = cfg.funding_mean + cfg.funding_ar * (base[t - 1] - cfg.funding_mean) + eps[t]
        is_spike = rng.random(nf) < cfg.spike_prob
        sign = rng.choice([-1.0, 1.0], nf)
        size = rng.uniform(cfg.spike_min, cfg.spike_max, nf)
        rate = base + is_spike * sign * size
        spikes_total += int(is_spike.sum())
        if cfg.edge:
            for t in np.flatnonzero(is_spike):
                ts = fidx[t]
                if edge_cut is not None and ts >= edge_cut:
                    continue
                i0 = int(idx.searchsorted(ts)) + 1
                i1 = min(n, i0 + cfg.edge_hours)
                scale = (size[t] / spike_ref) ** c / convex_mean
                step[i0:i1] += -sign[t] * cfg.edge * scale / cfg.edge_hours

        gaps = rng.normal(0.0, tails.gap_sigma, n)
        big = rng.random(n) < cfg.large_gap_prob
        gaps = gaps + big * rng.uniform(tails.large_gap_low, tails.large_gap_high, n) * rng.choice([-1.0, 1.0], n)
        gaps[0] = 0.0
        close = 100.0 * np.cumprod((1.0 + gaps) * (1.0 + step))
        prev_close = np.concatenate(([100.0], close[:-1]))
        open_ = prev_close * (1.0 + gaps)
        extra = np.abs(rng.normal(0.0, sigma * tails.intrabar_wick_sigma_multiple, n))
        big_wick = rng.random(n) < cfg.large_wick_prob
        wick = big_wick * rng.uniform(tails.large_wick_low, tails.large_wick_high, n)
        wick_down = wick * (rng.random(n) < 0.5)
        wick_up = wick - wick_down
        ohlcv = pd.DataFrame({
            "open": open_,
            "high": np.maximum(open_, close) * (1.0 + extra + wick_up),
            "low": np.minimum(open_, close) * (1.0 - extra - wick_down),
            "close": close,
            "volume": np.full(n, 1.0e6),
        }, index=idx)
        ohlcv.index.name = "dt"
        funding = pd.DataFrame({"rate": rate, "source": "synthetic"}, index=fidx)
        folder = root / f"{symbol}-USDT-SWAP"
        folder.mkdir(parents=True, exist_ok=True)
        if gap is not None:
            funding = funding[(funding.index <= gap[0]) | (funding.index >= gap[1])]
            (folder / "funding_known_gaps.json").write_text(json.dumps({
                "gaps": [{"after": str(gap[0]), "before": str(gap[1])}],
                "source": "mirrors candidate_spec_v2.FUNDING_GAP_INTERVALS",
            }), encoding="utf-8")
        ohlcv.to_parquet(folder / "ohlcv_1h.parquet")
        funding.to_parquet(folder / "funding.parquet")
    meta = {
        "kind": runner.SYNTHETIC_CORPUS_KIND,
        "seed": int(seed),
        "config": asdict(cfg),
        "bars": int(n),
        "spikes": spikes_total,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (root / runner.SYNTHETIC_CORPUS_SENTINEL).write_text(json.dumps(meta), encoding="utf-8")
    return meta


def synthetic_reference(symbols: tuple[str, ...], seed: int) -> ReferenceSeries:
    """Gate 4 reference for a genuinely new mechanism: independent random daily positions."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(DISCOVERY_START, DISCOVERY_END, freq="D")
    values = rng.choice([-1.0, 0.0, 1.0], size=(len(days), len(symbols)), p=[0.2, 0.6, 0.2])
    family = ReferenceFamily(
        family_id="synthetic-unrelated-reference-v0",
        look_id="synthetic",
        verdict="SYNTHETIC_UNRELATED",
        mechanism_tag="synthetic_unrelated",
        alpha_data_inputs=("ohlcv_1h",),
        rebuild_level="synthetic",
        rebuild_note="independent random daily positions: the null model of a new mechanism",
        evidence_file="",
    )
    return ReferenceSeries(
        family=family,
        as_of=HISTORY_END,
        n_signals=int((values != 0).sum()),
        exposure=pd.DataFrame(values, index=days, columns=list(symbols)),
        first_signal=str(days[0].date()),
        last_signal=str(days[-1].date()),
    )


# ----------------------------------------------------------------------------
# Candidates, planning rules
# ----------------------------------------------------------------------------


def candidate_grid() -> list[tuple[int, float, int]]:
    return [(k, z, h) for k in GRID_K for z in GRID_Z for h in GRID_HOLD]


def candidate_spec(k: int, z: float, hold: int, *, symbols: tuple[str, ...]) -> dict[str, Any]:
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    spec["spec_id"] = f"calib_funding_k{k}_z{z:g}_h{hold}"
    spec["symbols"] = list(symbols)
    spec["entry_rule"] = {
        **spec["entry_rule"],
        "k_periods": int(k),
        "z_threshold": float(z),
        "z_neutral": 0.5,
        "max_hold_hours": int(hold),
        "leverage": 3,
        "stop_fraction": 0.5,
    }
    spec["backtest_window"] = {"start": DISCOVERY_START, "end": DISCOVERY_END}
    spec[SIGNIFICANCE_POLICY_KEY] = VALIDATION_CHANNEL_V1
    spec["cost_assumption"] = declaration_for_snapshot()
    return spec


def selection_deflation(n_screened: float, discovery_events: int) -> float:
    """Expected best per-event SR among `n_screened` null candidates (the DSR's SR0).

    The protocol's own function, so the "deflated_raw" rule here is the frozen rule.
    """
    return channel.selection_sr0(n_screened, discovery_events)


def planning_sr(
    rule: str,
    *,
    sr: float,
    n_screened: int,
    n_effective: float,
    discovery_events: int,
    ceiling: float = 0.2,
    haircut: float = DRAFT_FIXED_HAIRCUT,
) -> float:
    if rule == "fixed_half":
        return min(ceiling, haircut * sr)
    if rule == "deflated_raw":
        return min(ceiling, sr - selection_deflation(n_screened, discovery_events))
    if rule == "deflated_eff":
        return min(ceiling, sr - selection_deflation(n_effective, discovery_events))
    raise CalibrationError(f"unknown planning rule {rule!r}")


@dataclass(frozen=True)
class RunConfig:
    scenario: str = "null"
    edge: float = 0.0
    n_candidates: int = 8
    discovery: str = "full"            # full = real layer-2 suite; backtest = SR only
    shortlist_max: int = 3
    stress_horizons: tuple[int, ...] = (90, 180)
    planning_rules: tuple[str, ...] = PLANNING_RULES
    powers: tuple[float, ...] = (0.5, 0.8)
    world: WorldConfig = field(default_factory=WorldConfig)
    # Fixed grid variants instead of a seeded random draw (tests, targeted reruns).
    candidates_override: tuple[tuple[int, float, int], ...] = ()

    def __post_init__(self) -> None:
        if self.scenario not in SCENARIOS:
            raise CalibrationError(f"scenario must be one of {SCENARIOS}")
        if self.discovery not in {"full", "backtest"}:
            raise CalibrationError("discovery must be 'full' or 'backtest'")
        if not 1 <= self.n_candidates <= len(candidate_grid()):
            raise CalibrationError(f"n_candidates outside 1..{len(candidate_grid())}")
        if self.candidates_override and (
            len(self.candidates_override) != self.n_candidates
            or any(tuple(c) not in candidate_grid() for c in self.candidates_override)
        ):
            raise CalibrationError("candidates_override must list n_candidates grid variants")
        if (self.scenario == "null") != (self.edge == 0.0):
            raise CalibrationError("the null scenario has no edge; the others need one")
        unknown = set(self.planning_rules) - set(PLANNING_RULES)
        if unknown:
            raise CalibrationError(f"unknown planning rules {sorted(unknown)}")


def world_config_for(run: RunConfig) -> WorldConfig:
    return replace(
        run.world,
        edge=float(run.edge),
        edge_until=HISTORY_END if run.scenario == "decaying" else None,
    )


# ----------------------------------------------------------------------------
# One world
# ----------------------------------------------------------------------------


def _discover(spec: dict[str, Any], *, full: bool, ledger: GlobalTrialLedger, reference: ReferenceSeries) -> dict[str, Any]:
    from quantbox.research.v2_layer2_gates import run_layer2_gate_suite

    prepared = shell.prepare_backtest_inputs(spec, as_of=HISTORY_END)
    result, _ = shell.run_backtest(spec, as_of=HISTORY_END, prepared=prepared)
    significance = deflated_sharpe([p["net_margin_ret"] for p in result.per_event], n_trials=1)
    days = (pd.Timestamp(DISCOVERY_END) - pd.Timestamp(DISCOVERY_START)).days
    row: dict[str, Any] = {
        "n_events": result.n_events,
        "events_per_day": round(result.n_events / days, 6),
        "sr": significance.get("observed_sr"),
        "avg_net": result.avg_net_return,
        "edge_over_cost": result.edge_over_cost_ratio,
        "per_event": result.per_event,
        "blockers": None,
    }
    if full:
        audit = run_layer2_gate_suite(
            spec,
            as_of=HISTORY_END,
            trial_ledger=ledger,
            orthogonality_references=(reference,),
            code_commit="pipeline-calibration",
        )
        row["blockers"] = list(audit["blockers"])
        row["suite_sr_matches"] = audit["gate_2_multiple_testing"].get("observed_sr") == row["sr"]
        gate6 = audit["gate_6_mechanism"]
        row["gate_6_passed"] = bool(gate6["passed"])
        row["gate_6_blocker"] = gate6["blocker"]
        row["gate_6_is_blocking"] = bool(gate6["is_blocking"])
    return row


def _evaluate(
    cache: dict[tuple, dict[str, Any]],
    candidate: dict[str, Any],
    spec: dict[str, Any],
    *,
    k: int,
    window_end: str,
) -> dict[str, Any]:
    key = (candidate["idx"], window_end, k)
    if key not in cache:
        try:
            cache[key] = runner.evaluate_synthetic_window(
                spec=spec,
                discovery_per_event=candidate["per_event"],
                n_shortlist=k,
                planned_min_events=0,
                window_start=HISTORY_END,
                window_end=window_end,
            )
        except Exception as exc:  # noqa: BLE001 - a failure is a result (a real one would be a booked failed read)
            cache[key] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
    return cache[key]


def _verdict(evaluation: dict[str, Any], planned_min_events: int, rule: dict[str, Any]) -> dict[str, Any]:
    if "error" in evaluation:
        return {"verdict": "error", "reasons": [evaluation["error"]]}
    decision = runner.decide_verdict(
        n_events=evaluation["n_window_events"],
        planned_min_events=planned_min_events,
        significance={"passed": evaluation["significance_passed"], "blocker": evaluation["significance_blocker"]},
        avg_net=evaluation["avg_net_margin_ret"],
        liquidations=evaluation["liquidation_events"] or 0,
        survival_blockers=evaluation["survival_blockers"],
        behaviour_passed=evaluation["behaviour_passed"],
        behaviour_blocker=evaluation["behaviour_blocker"],
        rule=rule,
    )
    return {"verdict": decision["verdict"], "reasons": decision["reasons"]}


def _member_row(candidate: dict[str, Any], evaluation: dict[str, Any], verdict: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        "idx": candidate["idx"],
        "discovery_sr": candidate["sr"],
        **extra,
        "verdict": verdict["verdict"],
        "reasons": verdict["reasons"],
        "window_sr": evaluation.get("observed_sr"),
        "window_dsr": evaluation.get("dsr"),
        "n_window_events": evaluation.get("n_window_events"),
        "window_gate_6_passed": evaluation.get("gate_6_window_passed"),
    }


def run_world(seed: int, run: RunConfig) -> dict[str, Any]:
    """Build one synthetic world, run the pipeline on it, and return compact results."""
    started = time.perf_counter()
    protocol, _ = channel.load_validation_protocol()
    horizon_rule = protocol["validation"]["horizon_rule"]
    verdict_rule = protocol["validation"]["verdict_rule"]
    ceiling = float(horizon_rule["planning_sr_ceiling"])
    haircut = DRAFT_FIXED_HAIRCUT
    world = world_config_for(run)
    tmp = Path(tempfile.mkdtemp(prefix="qb_pipecal_"))
    previous_root = shell.PERP_OKX_DIR
    try:
        root = tmp / "okx"
        meta = write_world(root, world, seed)
        shell.PERP_OKX_DIR = root
        ledger = GlobalTrialLedger(path=tmp / "trials.json")
        reference = synthetic_reference(world.symbols, seed + 1)
        rng = np.random.default_rng(seed + 7919)
        grid = candidate_grid()
        if run.candidates_override:
            picks = sorted(grid.index(tuple(c)) for c in run.candidates_override)
        else:
            picks = sorted(rng.choice(len(grid), size=run.n_candidates, replace=False).tolist())
        candidates: list[dict[str, Any]] = []
        specs: dict[int, dict[str, Any]] = {}
        for idx in picks:
            k, z, hold = grid[idx]
            spec = candidate_spec(k, z, hold, symbols=world.symbols)
            specs[idx] = spec
            row = {"idx": idx, "k_periods": k, "z_threshold": z, "max_hold_hours": hold}
            try:
                row.update(_discover(spec, full=run.discovery == "full", ledger=ledger, reference=reference))
                row["valid"] = row["sr"] is not None
            except Exception as exc:  # noqa: BLE001
                row.update({"valid": False, "error": f"{type(exc).__name__}: {str(exc)[:200]}", "per_event": []})
            candidates.append(row)
        valid = [c for c in candidates if c["valid"]]
        m_eff = effective_number_of_trials(
            {str(c["idx"]): candidate_exposure(c["per_event"]) for c in valid}
        ) if valid else {"participation_ratio": 0.0, "n_clusters": 0}
        n_eff = float(m_eff["participation_ratio"])
        cache: dict[tuple, dict[str, Any]] = {}

        def planned(pool: list[dict[str, Any]]) -> dict[str, Any]:
            """Largest feasible shortlist (<= max) per planning rule and power target."""
            ranked_pool = sorted(pool, key=lambda c: -float(c["sr"]))
            out: dict[str, Any] = {}
            for rule_name in run.planning_rules:
                for power in run.powers:
                    chosen: list[tuple[dict[str, Any], float, dict[str, Any]]] = []
                    for k in range(min(run.shortlist_max, len(ranked_pool)), 0, -1):
                        feasible = []
                        for c in ranked_pool:
                            p = planning_sr(
                                rule_name, sr=float(c["sr"]), n_screened=len(valid), n_effective=n_eff,
                                discovery_events=c["n_events"], ceiling=ceiling, haircut=haircut,
                            )
                            h = channel.horizon_for_planning_sr(
                                n_shortlist=k, planning_per_event_sr=p,
                                events_per_day=c["events_per_day"], rule=horizon_rule, power=power,
                            )
                            if h["feasible"]:
                                feasible.append((c, p, h))
                        if len(feasible) >= k:
                            chosen = feasible[:k]
                            break
                    members = []
                    for c, p, h in chosen:
                        window_end = (
                            pd.Timestamp(HISTORY_END) + pd.Timedelta(days=h["horizon_days"])
                        ).date().isoformat()
                        evaluation = _evaluate(cache, c, specs[c["idx"]], k=len(chosen), window_end=window_end)
                        members.append(_member_row(
                            c, evaluation, _verdict(evaluation, h["min_events"], verdict_rule),
                            planning_sr=round(p, 6), horizon_days=h["horizon_days"],
                            min_events=h["min_events"],
                        ))
                    out[f"{rule_name}@{power:g}"] = {"k": len(chosen), "members": members}
            return out

        natural: dict[str, Any] = {}
        if run.discovery == "full":
            natural = planned([c for c in valid if not c["blockers"]])
        # Stress: selection by discovery SR only, discovery blockers ignored -- isolates the
        # validation stage (its error rate and its power given the plan).
        stress_planned = planned(valid)
        stress_fixed: dict[str, Any] = {}
        top = sorted(valid, key=lambda c: -float(c["sr"]))[: run.shortlist_max]
        for days in run.stress_horizons:
            window_end = (pd.Timestamp(HISTORY_END) + pd.Timedelta(days=int(days))).date().isoformat()
            members = []
            for c in top:
                evaluation = _evaluate(cache, c, specs[c["idx"]], k=len(top), window_end=window_end)
                members.append(_member_row(
                    c, evaluation, _verdict(evaluation, 0, verdict_rule), horizon_days=int(days),
                ))
            stress_fixed[f"{int(days)}d"] = {"k": len(top), "members": members}

        return {
            "seed": int(seed),
            "spikes": meta["spikes"],
            "elapsed_s": round(time.perf_counter() - started, 1),
            "window_evaluations": len(cache),
            "m_eff": {"participation_ratio": m_eff["participation_ratio"], "n_clusters": m_eff["n_clusters"]},
            "candidates": [
                {key: value for key, value in c.items() if key != "per_event"} for c in candidates
            ],
            "natural": natural,
            "stress_planned": stress_planned,
            "stress_fixed": stress_fixed,
        }
    finally:
        shell.PERP_OKX_DIR = previous_root
        shutil.rmtree(tmp, ignore_errors=True)


def _run_world_task(args: tuple[int, RunConfig]) -> dict[str, Any]:
    import warnings

    warnings.simplefilter("ignore")
    seed, run = args
    return run_world(seed, run)


# ----------------------------------------------------------------------------
# Aggregation
# ----------------------------------------------------------------------------


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> list[float] | None:
    if trials <= 0:
        return None
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def _rate(successes: int, trials: int) -> dict[str, Any]:
    return {
        "successes": successes,
        "trials": trials,
        "rate": round(successes / trials, 4) if trials else None,
        "ci95": wilson_interval(successes, trials),
    }


def _mean(values: list[float]) -> float | None:
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return round(float(np.mean(values)), 4) if values else None


def _block_summary(worlds: list[dict[str, Any]], section: str, key: str) -> dict[str, Any]:
    blocks = [w[section][key] for w in worlds if key in w.get(section, {})]
    members = [m for b in blocks for m in b["members"]]
    counts: dict[str, int] = {}
    for m in members:
        counts[m["verdict"]] = counts.get(m["verdict"], 0) + 1
    shortlisted = [b for b in blocks if b["k"] > 0]
    any_validated = sum(1 for b in blocks if any(m["verdict"] == "validated" for m in b["members"]))
    validated = [m for m in members if m["verdict"] == "validated"]
    return {
        "worlds": len(blocks),
        "worlds_with_shortlist": _rate(len(shortlisted), len(blocks)),
        "mean_shortlist_size": _mean([b["k"] for b in blocks]),
        "members": len(members),
        "verdicts": counts,
        "member_validated": _rate(counts.get("validated", 0), len(members)),
        "world_any_validated": _rate(any_validated, len(blocks)),
        # Disclosure: how often the declared mechanism also held on the window of a
        # validated member (gate 6 never enters the verdict).
        "validated_window_gate_6_confirmed": _rate(
            sum(1 for m in validated if m.get("window_gate_6_passed") is True), len(validated),
        ),
        "mean_horizon_days": _mean([m.get("horizon_days") for m in members]),
        "mean_discovery_sr": _mean([m["discovery_sr"] for m in members]),
        "mean_window_sr": _mean([m["window_sr"] for m in members]),
        "mean_planning_sr": _mean([m.get("planning_sr") for m in members]),
        "mean_window_minus_planning_sr": _mean([
            m["window_sr"] - m["planning_sr"] for m in members
            if m.get("planning_sr") is not None and m.get("window_sr") is not None
        ]),
        "mean_discovery_minus_window_sr": _mean([
            m["discovery_sr"] - m["window_sr"] for m in members if m.get("window_sr") is not None
        ]),
    }


def summarize(worlds: list[dict[str, Any]], run: RunConfig) -> dict[str, Any]:
    candidates = [c for w in worlds for c in w["candidates"]]
    valid = [c for c in candidates if c.get("valid")]
    summary: dict[str, Any] = {
        "worlds": len(worlds),
        "candidates": len(candidates),
        "invalid_candidates": len(candidates) - len(valid),
        "mean_discovery_sr": _mean([c["sr"] for c in valid]),
        "mean_best_discovery_sr": _mean([
            max((c["sr"] for c in w["candidates"] if c.get("valid")), default=None) for w in worlds
        ]),
        "mean_events_per_day": _mean([c["events_per_day"] for c in valid]),
        "m_eff_participation_ratio": _mean([w["m_eff"]["participation_ratio"] for w in worlds]),
        "m_eff_clusters": _mean([w["m_eff"]["n_clusters"] for w in worlds]),
        "mean_world_seconds": _mean([w["elapsed_s"] for w in worlds]),
    }
    if run.discovery == "full":
        passed = [c for c in valid if c.get("blockers") == []]
        blocker_kinds: dict[str, int] = {}
        for c in valid:
            for b in c.get("blockers") or []:
                kind = str(b).split("(", 1)[0]
                blocker_kinds[kind] = blocker_kinds.get(kind, 0) + 1
        summary["discovery"] = {
            "candidate_passed": _rate(len(passed), len(valid)),
            "world_any_survivor": _rate(
                sum(1 for w in worlds if any(c.get("valid") and c.get("blockers") == [] for c in w["candidates"])),
                len(worlds),
            ),
            "blocker_kinds": dict(sorted(blocker_kinds.items(), key=lambda kv: -kv[1])),
            # Gate 6 as disclosed (it blocks only when gate_6_is_blocking): how often the
            # declared mechanism was not confirmed, overall and among discovery survivors.
            "gate_6_not_confirmed": _rate(
                sum(1 for c in valid if c.get("gate_6_passed") is False), len(valid),
            ),
            "survivors_gate_6_not_confirmed": _rate(
                sum(1 for c in passed if c.get("gate_6_passed") is False), len(passed),
            ),
            "gate_6_blocking": sorted({bool(c.get("gate_6_is_blocking")) for c in valid}),
        }
        summary["natural"] = {
            key: _block_summary(worlds, "natural", key)
            for key in sorted({k for w in worlds for k in w["natural"]})
        }
    for section in ("stress_planned", "stress_fixed"):
        summary[section] = {
            key: _block_summary(worlds, section, key)
            for key in sorted({k for w in worlds for k in w[section]})
        }
    return summary


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------


def run_calibration(
    run: RunConfig,
    *,
    worlds: int,
    seed0: int = 20260928,
    workers: int = 1,
    progress: bool = False,
) -> dict[str, Any]:
    if worlds < 1:
        raise CalibrationError("need at least one world")
    seeds = [seed0 + 1009 * i for i in range(worlds)]
    started = time.perf_counter()
    results: list[dict[str, Any]] = []
    if workers <= 1:
        for i, seed in enumerate(seeds, 1):
            results.append(_run_world_task((seed, run)))
            if progress:
                print(f"world {i}/{worlds} done ({results[-1]['elapsed_s']}s)", file=sys.stderr, flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_world_task, (seed, run)) for seed in seeds]
            for i, future in enumerate(as_completed(futures), 1):
                results.append(future.result())
                if progress:
                    print(f"world {i}/{worlds} done ({results[-1]['elapsed_s']}s)", file=sys.stderr, flush=True)
    results.sort(key=lambda w: w["seed"])
    protocol, protocol_sha = channel.load_validation_protocol()
    return {
        "kind": CALIBRATION_KIND,
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "zero_n": "synthetic corpora only; no real return, ledger or forward-zone read",
        "protocol_sha256": protocol_sha,
        "discovery_gate_roles": {
            "blocking": list(protocol["discovery"]["blocking_gates"]),
            "disclosure_only": list(protocol["discovery"]["disclosure_only_gates"]),
        },
        "config": asdict(run),
        "seeds": {"seed0": seed0, "worlds": worlds, "step": 1009},
        "wall_seconds": round(time.perf_counter() - started, 1),
        "summary": summarize(results, run),
        "worlds": results,
    }


def write_calibration(doc: dict[str, Any], *, output_dir: Path | str | None = None) -> Path:
    out = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    cfg = doc["config"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out / f"{cfg['scenario']}_edge{cfg['edge']:g}_{cfg['discovery']}_{stamp}.json"
    staging = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staging.write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(staging, path)
    return path
