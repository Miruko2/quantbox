"""Effective number of trials from positions (2026-09-28): zero returns, disclosure only."""
from __future__ import annotations

import copy
import json

import numpy as np
import pandas as pd
import pytest

from quantbox.research import v2_execution_shell as shell
from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.effective_trials import (
    average_linkage_clusters,
    effective_number_of_trials,
    exposure_correlation,
    ledger_effective_trials,
    participation_ratio,
    signal_spans,
)
from quantbox.research.pipeline_calibration import WorldConfig, candidate_spec, write_world
from quantbox.research.v2_trial_ledger import SEED_TRIAL_COUNT, GlobalTrialLedger

DAYS = pd.date_range("2024-01-01", periods=200, freq="D")


def _exposure(seed: int, *, flip: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = rng.choice([-1.0, 0.0, 1.0], size=(len(DAYS), 3), p=[0.25, 0.5, 0.25])
    return pd.DataFrame(-values if flip else values, index=DAYS, columns=["SOL", "XRP", "DOGE"])


def test_identical_mirrored_and_independent_trials():
    same = {"a": _exposure(1), "b": _exposure(1), "c": _exposure(1, flip=True)}
    result = effective_number_of_trials(same)
    assert result["participation_ratio"] == 1.0 and result["n_clusters"] == 1

    independent = {str(i): _exposure(100 + i) for i in range(6)}
    result = effective_number_of_trials(independent)
    assert 5.0 < result["participation_ratio"] <= 6.0 and result["n_clusters"] == 6

    mixed = {"a": _exposure(1), "b": _exposure(1), "c": _exposure(7)}
    ids, corr = exposure_correlation(mixed)
    assert ids == ["a", "b", "c"] and corr[0, 1] == pytest.approx(1.0) and abs(corr[0, 2]) < 0.2
    assert average_linkage_clusters(corr) == [[0, 1], [2]]
    # Two clusters of sizes 2 and 1: the participation ratio is 9/5 = 1.8, not 2 -- it
    # weights uneven clusters by size, which is why the cluster count is reported as well.
    assert participation_ratio(corr) == pytest.approx(1.8, abs=0.01)


def test_signal_spans_are_the_shell_positions_without_stops(tmp_path, monkeypatch):
    world = WorldConfig(symbols=("SOL", "XRP", "DOGE"))
    write_world(tmp_path, world, 3)
    monkeypatch.setattr(shell, "PERP_OKX_DIR", tmp_path)
    spec = candidate_spec(3, 2.0, 48, symbols=world.symbols)
    spec["entry_rule"].pop("stop_fraction")          # no stop: the shell keeps signal exits
    spans = signal_spans(spec, as_of=HISTORY_END)
    prepared = shell._prepare_inputs(
        spec, as_of=HISTORY_END, window=spec["backtest_window"], forward_read=None,
    )
    assert spans == [(e.symbol, e.entry_ts, e.exit_ts, e.direction) for e in prepared.events]
    assert len(spans) > 100


def test_ledger_disclosure_counts_the_seed_as_recorded(tmp_path, monkeypatch):
    world = WorldConfig(symbols=("SOL", "XRP", "DOGE"))
    write_world(tmp_path / "okx", world, 4)
    monkeypatch.setattr(shell, "PERP_OKX_DIR", tmp_path / "okx")
    base = candidate_spec(3, 2.0, 48, symbols=world.symbols)
    twin = copy.deepcopy(base)
    twin["spec_id"] = "twin_with_other_stop"
    twin["entry_rule"]["leverage"] = 2                # same positions, different wrapper
    other = candidate_spec(6, 3.0, 72, symbols=world.symbols)
    reports = tmp_path / "reports" / "specs"
    reports.mkdir(parents=True)
    ledger = GlobalTrialLedger(path=tmp_path / "trials.json")
    for spec in (base, twin, other):
        (reports / f"{spec['spec_id']}.json").write_text(json.dumps(spec), encoding="utf-8")
        ledger.record(spec, source="layer2", stats={}, blockers=[])
    doc = ledger_effective_trials(
        ledger_path=tmp_path / "trials.json", reports_root=tmp_path / "reports", as_of=HISTORY_END,
    )
    assert doc["raw"] == {"seed": SEED_TRIAL_COUNT, "v2_entries": 3, "n_trials": SEED_TRIAL_COUNT + 3}
    assert doc["v2_measured"]["n_trials"] == 3 and doc["v2_singletons"] == 0
    assert doc["v2_measured"]["n_clusters"] == 2, doc["v2_measured"]["clusters"]
    assert doc["effective"]["by_clusters"] == SEED_TRIAL_COUNT + 2
    assert all(e["matched_by"] == "trial_id" for e in doc["entries"])
    assert "no return" in doc["reads"]
