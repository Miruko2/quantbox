"""Full-pipeline calibration (2026-09-28): synthetic worlds through the real pipeline, zero N.

Pins:
1. worlds are deterministic, sentinel-marked, mirror the registered funding gap, and the
   planted reversal is the only difference between a null world and a planted one;
2. the verdict core refuses to run on an unmarked corpus or anywhere in the real data tree;
3. one world runs end to end through the real discovery suite and the real verdict core:
   a strong planted edge is validated, a null world is not;
4. the planning rules and the power target do what the protocol arithmetic says.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.paths import DATA_DIR
from quantbox.research import v2_execution_shell as shell
from quantbox.research import v2_validation_runner as runner
from quantbox.research.candidate_spec_v2 import FUNDING_GAP_INTERVALS, HISTORY_END
from quantbox.research.pipeline_calibration import (
    CalibrationError,
    RunConfig,
    WorldConfig,
    candidate_spec,
    planning_sr,
    run_world,
    selection_deflation,
    summarize,
    wilson_interval,
    write_world,
)
from quantbox.research.v2_trial_ledger import deflated_sharpe
from quantbox.research.v2_validation_channel import minimum_events_for_sr

SMALL = WorldConfig(symbols=("SOL", "XRP", "DOGE"))


def _read(root: Path, symbol: str, name: str) -> pd.DataFrame:
    return pd.read_parquet(root / f"{symbol}-USDT-SWAP" / f"{name}.parquet")


def test_worlds_are_deterministic_marked_and_mirror_the_funding_gap(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_world(a, SMALL, 11)
    write_world(b, SMALL, 11)
    for symbol in SMALL.symbols:
        pd.testing.assert_frame_equal(_read(a, symbol, "ohlcv_1h"), _read(b, symbol, "ohlcv_1h"))
        pd.testing.assert_frame_equal(_read(a, symbol, "funding"), _read(b, symbol, "funding"))
    sentinel = json.loads((a / runner.SYNTHETIC_CORPUS_SENTINEL).read_text(encoding="utf-8"))
    assert sentinel["kind"] == runner.SYNTHETIC_CORPUS_KIND and sentinel["seed"] == 11

    after, before = (pd.Timestamp(v) for v in FUNDING_GAP_INTERVALS[-1])
    funding = _read(a, "SOL", "funding")
    assert not ((funding.index > after) & (funding.index < before)).any()
    assert funding.index.min() < after and funding.index.max() > before
    gaps = json.loads((a / "SOL-USDT-SWAP" / "funding_known_gaps.json").read_text(encoding="utf-8"))
    assert gaps["gaps"] == [{"after": str(after), "before": str(before)}]
    ohlcv = _read(a, "SOL", "ohlcv_1h")
    assert ohlcv.index.max() == pd.Timestamp(SMALL.end) and (ohlcv["low"] > 0).all()
    assert (ohlcv["high"] >= ohlcv[["open", "close"]].max(axis=1)).all()


def test_the_planted_reversal_is_the_only_difference_from_the_null(tmp_path):
    null, planted = tmp_path / "null", tmp_path / "planted"
    write_world(null, SMALL, 5)
    write_world(planted, replace(SMALL, edge=0.02), 5)
    for symbol in SMALL.symbols:
        pd.testing.assert_frame_equal(_read(null, symbol, "funding"), _read(planted, symbol, "funding"))
        c0 = _read(null, symbol, "ohlcv_1h")["close"]
        c1 = _read(planted, symbol, "ohlcv_1h")["close"]
        drift = (c1 / c1.shift(1)) / (c0 / c0.shift(1)) - 1.0
        rates = _read(null, symbol, "funding")["rate"]
        # A small spike can land on an opposite baseline wobble (sd ~5e-5): use half the
        # minimum spike, still 4 baseline sd away from the mean.
        spikes = rates[(rates - SMALL.funding_mean).abs() > SMALL.spike_min * 0.5]
        moved = drift[drift.abs() > 1e-12]
        # Inside the mirrored data gap the market still reacts to spikes nobody can see
        # (as in the real corpus); those hours are not checkable against the file.
        after, before = (pd.Timestamp(v) for v in FUNDING_GAP_INTERVALS[-1])
        moved = moved[(moved.index <= after) | (moved.index > before + pd.Timedelta(hours=SMALL.edge_hours))]
        assert len(moved) > 0
        # Every moved hour lies within edge_hours after a spike and leans against it.
        for ts, value in moved.iloc[:: max(1, len(moved) // 200)].items():
            prior = spikes[(spikes.index < ts) & (spikes.index >= ts - pd.Timedelta(hours=SMALL.edge_hours))]
            assert len(prior) >= 1
            assert np.sign(value) == -np.sign(prior.iloc[-1] - SMALL.funding_mean) or len(prior) > 1


def test_the_verdict_core_refuses_unmarked_or_real_corpora(tmp_path, monkeypatch):
    kwargs = {
        "spec": candidate_spec(2, 2.0, 24, symbols=SMALL.symbols),
        "discovery_per_event": [],
        "n_shortlist": 1,
        "planned_min_events": 0,
        "window_start": HISTORY_END,
        "window_end": "2026-10-10",
    }
    monkeypatch.setattr(shell, "PERP_OKX_DIR", tmp_path)
    with pytest.raises(runner.ValidationRunnerError, match="no calibration sentinel"):
        runner.evaluate_synthetic_window(**kwargs)
    fake_real = Path(DATA_DIR) / "crypto_perp" / "okx"
    monkeypatch.setattr(shell, "PERP_OKX_DIR", fake_real)
    with pytest.raises(runner.ValidationRunnerError, match="inside the real data tree"):
        runner.evaluate_synthetic_window(**kwargs)


def _small_run(**overrides) -> RunConfig:
    base = {
        "n_candidates": 2,
        "discovery": "full",
        "stress_horizons": (90,),
        "planning_rules": ("fixed_half", "deflated_raw"),
        "powers": (0.5,),
        "world": SMALL,
        "candidates_override": ((2, 2.0, 24), (4, 1.5, 24)),
    }
    return RunConfig(**{**base, **overrides})


def test_one_world_end_to_end_through_the_real_pipeline():
    planted = run_world(20260928, _small_run(scenario="planted", edge=0.05))
    assert [c["valid"] for c in planted["candidates"]] == [True, True]
    assert all(c["suite_sr_matches"] for c in planted["candidates"])
    survivors = [c for c in planted["candidates"] if c["blockers"] == []]
    assert survivors, [c["blockers"] for c in planted["candidates"]]
    natural = planted["natural"]["fixed_half@0.5"]
    assert natural["k"] >= 1
    assert any(m["verdict"] == "validated" for m in natural["members"])
    assert natural["members"][0]["horizon_days"] >= 90
    assert shell.PERP_OKX_DIR == shell.DATA_DIR / "crypto_perp" / "okx", "the real root is restored"

    null = run_world(20260928, _small_run(scenario="null", edge=0.0, discovery="backtest"))
    assert null["natural"] == {}
    fixed = null["stress_fixed"]["90d"]
    assert fixed["k"] == 2
    assert all(m["verdict"] != "validated" for m in fixed["members"])

    summary = summarize([planted], _small_run(scenario="planted", edge=0.05))
    assert summary["worlds"] == 1 and summary["discovery"]["candidate_passed"]["trials"] == 2
    assert summary["natural"]["fixed_half@0.5"]["world_any_validated"]["successes"] == 1

    # Gate 6 is disclosure-only for the channel specs the calibration screens: reported
    # per candidate and per window, never among the discovery blockers.
    for c in planted["candidates"]:
        assert c["gate_6_is_blocking"] is False and isinstance(c["gate_6_passed"], bool)
        assert c["gate_6_blocker"] is None or c["gate_6_blocker"] not in c["blockers"]
    assert summary["discovery"]["gate_6_blocking"] == [False]
    assert summary["discovery"]["gate_6_not_confirmed"]["trials"] == 2
    assert all("window_gate_6_passed" in m for m in natural["members"])
    confirmed = summary["natural"]["fixed_half@0.5"]["validated_window_gate_6_confirmed"]
    assert confirmed["trials"] == sum(m["verdict"] == "validated" for m in natural["members"])


def test_planning_rules_and_the_power_target():
    assert planning_sr("fixed_half", sr=0.3, n_screened=8, n_effective=3.0, discovery_events=300) == 0.15
    assert planning_sr("fixed_half", sr=0.6, n_screened=8, n_effective=3.0, discovery_events=300) == 0.2
    # One candidate screened: no selection, nothing to deflate.
    assert planning_sr("deflated_raw", sr=0.15, n_screened=1, n_effective=1.0, discovery_events=300) == 0.15
    raw = planning_sr("deflated_raw", sr=0.15, n_screened=8, n_effective=3.0, discovery_events=300)
    eff = planning_sr("deflated_eff", sr=0.15, n_screened=8, n_effective=3.0, discovery_events=300)
    assert raw < eff < 0.15
    # The deflation is the DSR's own SR0 for the same (N, T).
    rng = np.random.default_rng(0)
    sr0 = deflated_sharpe(rng.normal(0.01, 1.0, 300), n_trials=8)["sr0_threshold"]
    assert selection_deflation(8, 300) == pytest.approx(sr0, abs=1e-6)
    with pytest.raises(CalibrationError):
        planning_sr("free_lunch", sr=0.3, n_screened=1, n_effective=1.0, discovery_events=300)

    for n, legacy in ((1, 70), (2, 120), (3, 160)):
        assert minimum_events_for_sr(target_per_event_sr=0.2, n_trials=n) == legacy
        assert minimum_events_for_sr(target_per_event_sr=0.2, n_trials=n, power=0.5) == legacy
        # 80% power needs roughly 1.8-2.2x the events of the coin-flip (50%) plan.
        assert minimum_events_for_sr(target_per_event_sr=0.2, n_trials=n, power=0.8) > 1.7 * legacy


def test_run_config_and_wilson_guards():
    with pytest.raises(CalibrationError, match="no edge"):
        RunConfig(scenario="null", edge=0.01)
    with pytest.raises(CalibrationError, match="need one"):
        RunConfig(scenario="planted", edge=0.0)
    with pytest.raises(CalibrationError, match="candidates_override"):
        RunConfig(n_candidates=2, candidates_override=((2, 2.0, 24),))
    assert wilson_interval(0, 0) is None
    low, high = wilson_interval(0, 200)
    assert low == 0.0 and 0.0 < high < 0.02
    low, high = wilson_interval(50, 100)
    assert low < 0.5 < high
