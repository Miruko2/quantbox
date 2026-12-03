"""Effective number of trials from positions (zero returns): how many independent bets.

Why (2026-09-28 overfitting review, user "开始吧"): the global ledger counts every spec
that entered the execution shell once.  Parameter variants of one mechanism hold nearly
the same coins in the same direction at the same times; counting each as an independent
trial overstates N (and so the DSR bar), while ideas that were looked at and never run
are not counted at all.  This module measures the first half, from positions only:

- exposure: the gate-4 projection (`v2_orthogonality.daily_exposure_matrix`), signed
  hours held per (UTC day, coin) / 24;
- similarity: Pearson correlation of two trials' exposure over the cells where either is
  active -- the statistic gate 4 uses against rejected families;
- effective N: the participation ratio M^2 / sum_ij rho_ij^2 (= (sum lambda)^2 / sum
  lambda^2 of the correlation matrix; squared, so a mirror image counts as the same bet),
  plus an average-linkage clustering at |rho| >= 0.5 (the gate-4 overlap threshold) for a
  count a person can read.

Zero returns: spans come from the template signal generators without stop execution,
funding settlement or PnL.  The generators fill entry/exit price fields as a side effect;
those are discarded and no return, PnL or gate result is computed.  Exposure similarity
is a proxy for return correlation (same coins, same times, same direction), not a
measurement of it.  It is disclosure: nothing here changes the global ledger or gate 2.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.paths import REPORTS_DIR
from quantbox.research import v2_execution_shell as shell
from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.v2_orthogonality import daily_exposure_matrix

CLUSTER_THRESHOLD = 0.5   # |rho| at which two trials count as the same bet (gate-4 value)
SPAN_TEMPLATES = frozenset({
    "funding_extreme_reversion",
    "cross_sectional_structure",
    "cross_sectional_abnormal_vol",
})

Span = tuple[str, pd.Timestamp, pd.Timestamp, int]


class EffectiveTrialsError(RuntimeError):
    """Exposure for a trial cannot be reconstructed from the signal layer."""


# ----------------------------------------------------------------------------
# Similarity and effective N
# ----------------------------------------------------------------------------


def exposure_correlation(exposures: Mapping[str, pd.DataFrame]) -> tuple[list[str], np.ndarray]:
    """Pairwise gate-4 correlation (active cells of either trial, zeros elsewhere)."""
    ids = list(exposures)
    frames = [exposures[i] for i in ids]
    nonempty = [f for f in frames if f is not None and not f.empty]
    n = len(ids)
    corr = np.eye(n)
    if len(nonempty) < 2:
        return ids, corr
    dates = pd.DatetimeIndex(sorted(set().union(*(f.index for f in nonempty))))
    cols = sorted(set().union(*(f.columns for f in nonempty)))
    matrix = np.zeros((n, len(dates) * len(cols)))
    for row, frame in enumerate(frames):
        if frame is not None and not frame.empty:
            matrix[row] = frame.reindex(index=dates, columns=cols).fillna(0.0).to_numpy().ravel()
    active = matrix != 0.0
    for i in range(n):
        for j in range(i + 1, n):
            mask = active[i] | active[j]
            a, b = matrix[i, mask], matrix[j, mask]
            if len(a) < 3 or a.std() == 0.0 or b.std() == 0.0:
                rho = 0.0
            else:
                rho = float(np.corrcoef(a, b)[0, 1])
                rho = 0.0 if not math.isfinite(rho) else rho
            corr[i, j] = corr[j, i] = rho
    return ids, corr


def participation_ratio(corr: np.ndarray) -> float:
    """M^2 / sum_ij rho_ij^2: M for independent trials, 1 for identical ones."""
    m = corr.shape[0]
    if m == 0:
        return 0.0
    return float(m * m / float(np.sum(corr * corr)))


def average_linkage_clusters(corr: np.ndarray, *, threshold: float = CLUSTER_THRESHOLD) -> list[list[int]]:
    """Merge the closest clusters while their mean |rho| is >= threshold."""
    clusters: list[list[int]] = [[i] for i in range(corr.shape[0])]
    strength = np.abs(corr)
    while len(clusters) > 1:
        best, pair = -1.0, None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                value = float(strength[np.ix_(clusters[a], clusters[b])].mean())
                if value > best:
                    best, pair = value, (a, b)
        if pair is None or best < threshold:
            break
        a, b = pair
        clusters[a] = sorted(clusters[a] + clusters[b])
        del clusters[b]
    return sorted(clusters, key=lambda c: (c[0], len(c)))


def effective_number_of_trials(
    exposures: Mapping[str, pd.DataFrame],
    *,
    threshold: float = CLUSTER_THRESHOLD,
) -> dict[str, Any]:
    ids, corr = exposure_correlation(exposures)
    clusters = average_linkage_clusters(corr, threshold=threshold)
    offdiag = corr[~np.eye(len(ids), dtype=bool)] if len(ids) > 1 else np.array([])
    return {
        "n_trials": len(ids),
        "participation_ratio": round(participation_ratio(corr), 4),
        "n_clusters": len(clusters),
        "clusters": [[ids[i] for i in cluster] for cluster in clusters],
        "cluster_threshold_abs_rho": threshold,
        "mean_abs_offdiag_rho": round(float(np.abs(offdiag).mean()), 4) if len(offdiag) else None,
        "method": (
            "gate-4 exposure correlation (signed daily holding share per coin, active cells "
            "of either trial); participation ratio M^2/sum(rho^2); average linkage at |rho|"
        ),
    }


# ----------------------------------------------------------------------------
# Signal-layer spans (no stops, no settlement, no returns)
# ----------------------------------------------------------------------------


def signal_spans(spec: dict[str, Any], *, as_of: str = HISTORY_END) -> list[Span]:
    """The positions a spec's template takes in its own window, from signals only."""
    ground = spec.get("hunting_ground")
    if ground not in SPAN_TEMPLATES:
        raise EffectiveTrialsError(f"no signal-layer span builder for {ground!r}")
    needs = shell.spec_data_requirements(spec)
    window = spec["backtest_window"]
    lo, hi = pd.Timestamp(window["start"]), pd.Timestamp(window["end"])
    symbol_data: dict[str, shell.SymbolData] = {}
    for symbol in spec["symbols"]:
        data, _ = shell.load_symbol(
            symbol, as_of, require_funding=needs["funding"], require_basis=needs["basis"],
        )
        data.ohlcv = data.ohlcv[(data.ohlcv.index >= lo) & (data.ohlcv.index <= hi)]
        if needs["funding"]:
            data.funding = data.funding[(data.funding.index >= lo) & (data.funding.index <= hi)]
        if needs["basis"] and data.basis is not None:
            data.basis = data.basis[(data.basis.index >= lo) & (data.basis.index <= hi)]
        symbol_data[symbol] = data
    entry = spec["entry_rule"]
    spans: list[Span] = []
    if ground == "funding_extreme_reversion":
        for symbol, data in symbol_data.items():
            events = shell.generate_funding_reversion_signals(
                data,
                k_periods=int(entry.get("k_periods", 6)),
                z_threshold=float(entry.get("z_threshold", 2.0)),
                z_neutral=float(entry.get("z_neutral", 0.5)),
                max_hold_hours=int(entry.get("max_hold_hours", 72)),
                leverage=float(entry.get("leverage", 5.0)),
            )
            spans.extend((symbol, e.entry_ts, e.exit_ts, e.direction) for e in events)
        return spans
    generator = (
        shell.generate_basis_dispersion_signals
        if ground == "cross_sectional_structure"
        else shell.generate_abnormal_vol_signals
    )
    baskets = generator(
        symbol_data,
        rebalance_hours=int(entry.get("rebalance_hours", 24)),
        basket_size=int(entry.get("basket_size", 2)),
        entry_dispersion_pct=float(entry.get("entry_dispersion_pct", 0.0) or 0.0),
    )
    for basket in baskets:
        spans.extend((leg.symbol, basket.entry_ts, basket.exit_ts, leg.direction) for leg in basket.legs)
    return spans


def signal_exposure(spec: dict[str, Any], *, as_of: str = HISTORY_END) -> pd.DataFrame:
    return daily_exposure_matrix(signal_spans(spec, as_of=as_of))


# ----------------------------------------------------------------------------
# The real ledger (disclosure only)
# ----------------------------------------------------------------------------


def _spec_index(reports_root: Path) -> tuple[dict[str, dict], dict[str, dict]]:
    """Spec documents on disk, by trial id and by spec id (the ledger stores neither)."""
    from quantbox.research.v2_trial_ledger import trial_id_for_spec

    by_trial: dict[str, dict] = {}
    by_spec_id: dict[str, dict] = {}
    for path in sorted(Path(reports_root).rglob("*.json")):
        if "spec" not in path.as_posix():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        spec = doc.get("spec") if isinstance(doc, dict) and isinstance(doc.get("spec"), dict) else doc
        if not isinstance(spec, dict) or "hunting_ground" not in spec or "spec_id" not in spec:
            continue
        record = {"spec": spec, "path": path.as_posix()}
        by_spec_id.setdefault(str(spec["spec_id"]), record)
        try:
            by_trial.setdefault(trial_id_for_spec(spec), record)
        except Exception:  # noqa: BLE001 - a malformed spec file is simply not matched
            continue
    return by_trial, by_spec_id


def ledger_effective_trials(
    *,
    ledger_path: Path | str | None = None,
    reports_root: Path | str = REPORTS_DIR,
    as_of: str = HISTORY_END,
) -> dict[str, Any]:
    """Effective N of the global ledger: seed as counted, v2 entries clustered by exposure.

    The seed (pre-v2 looks) has no reproducible specs, so it is counted exactly as the
    ledger counts it.  v2 entries whose spec is found on disk and whose template has a
    signal-layer span builder get an exposure; every other entry is its own cluster.
    """
    from quantbox.research.prereg_feasibility import required_per_event_sr
    from quantbox.research.v2_trial_ledger import SEED_TRIAL_COUNT, GlobalTrialLedger

    ledger = GlobalTrialLedger.load(ledger_path)
    by_trial, by_spec_id = _spec_index(Path(reports_root))
    exposures: dict[str, pd.DataFrame] = {}
    entries: list[dict[str, Any]] = []
    for entry in ledger.entries:
        trial_id = entry["trial_id"]
        record = by_trial.get(trial_id)
        matched = "trial_id" if record else None
        if record is None and entry.get("spec_id") in by_spec_id:
            record, matched = by_spec_id[entry["spec_id"]], "spec_id"
        row = {
            "trial_id": trial_id,
            "spec_id": entry.get("spec_id"),
            "matched_by": matched,
            "hunting_ground": record["spec"].get("hunting_ground") if record else None,
            "spec_path": record["path"] if record else None,
            "exposure": None,
        }
        if record is not None:
            try:
                frame = signal_exposure(record["spec"], as_of=as_of)
            except (EffectiveTrialsError, shell.ExecutionShellError, KeyError, ValueError) as exc:
                row["exposure"] = f"singleton: {type(exc).__name__}: {str(exc)[:160]}"
            else:
                if frame.empty:
                    row["exposure"] = "singleton: no positions in its window"
                else:
                    exposures[trial_id] = frame
                    row["exposure"] = f"{int((frame != 0).to_numpy().sum())} active cells"
        else:
            row["exposure"] = "singleton: spec not found on disk"
        entries.append(row)
    measured = effective_number_of_trials(exposures) if exposures else {
        "n_trials": 0, "participation_ratio": 0.0, "n_clusters": 0, "clusters": [],
    }
    singletons = len(ledger.entries) - measured["n_trials"]
    v2_clusters = measured["n_clusters"] + singletons
    v2_ratio = measured["participation_ratio"] + singletons
    raw_n = ledger.n_trials()
    eff_clusters = SEED_TRIAL_COUNT + v2_clusters
    eff_ratio = SEED_TRIAL_COUNT + v2_ratio

    def bar(n: float, t: int) -> float | None:
        value = required_per_event_sr(n_events=t, n_trials=max(1, int(math.ceil(n))))
        return value.get("required_per_event_sr")

    return {
        "kind": "v2_effective_trials",
        "schema_version": 1,
        "as_of": as_of,
        "reads": "signal inputs only (funding, basis, prices for volatility); no return, PnL or gate result",
        "raw": {"seed": SEED_TRIAL_COUNT, "v2_entries": len(ledger.entries), "n_trials": raw_n},
        "v2_measured": measured,
        "v2_singletons": singletons,
        "effective": {
            "by_clusters": eff_clusters,
            "by_participation_ratio": round(eff_ratio, 2),
            "seed_counted_as": "as recorded (no reproducible specs)",
        },
        "dsr_bar_per_event_sr": {
            f"T={t}": {
                "raw": bar(raw_n + 1, t),
                "effective_clusters": bar(eff_clusters + 1, t),
            }
            for t in (300, 1000)
        },
        "entries": entries,
        "disclosure_only": (
            "does not change the global ledger, gate 2 or any verdict; historical-policy specs "
            "keep N from the ledger"
        ),
    }
