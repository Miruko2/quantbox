from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from quantbox.research.binance_metrics_m1 import (
    M1_FORMAL_SPEC,
    build_m1_signal_frame,
    expanding_prior_percentile,
)
from quantbox.research.candidate_spec_v2 import validate_candidate_spec
from quantbox.research.v2_execution_shell import (
    SymbolData,
    m1_signal_rows_to_events,
)


def _synthetic_panel(n_symbols: int = 8) -> tuple[pd.DataFrame, list[str], pd.DatetimeIndex]:
    decisions = pd.date_range("2022-01-01", periods=800, freq="1h")
    symbols = [f"S{i}" for i in range(n_symbols)]
    parts = []
    for symbol in symbols:
        close = 100.0 + 0.05 * np.sin(np.arange(len(decisions)) / 12.0)
        close[760:] += 20.0
        oi = np.full(len(decisions), 1_000.0)
        oi[760:] = 900.0
        rows = pd.DataFrame({
            "sum_open_interest_value": oi,
            "closed_close": close,
            "entry_bar_open_ts": decisions + pd.Timedelta(hours=1),
            "oi_1h_structure_ok": True,
            "m1_join_ready": True,
            "ccy": symbol,
        }, index=decisions)
        rows.index.name = "decision_ts"
        parts.append(rows.set_index("ccy", append=True))
    return pd.concat(parts).sort_index(), symbols, decisions


def _synthetic_spec(symbols: list[str], decisions: pd.DatetimeIndex) -> dict:
    spec = copy.deepcopy(M1_FORMAL_SPEC)
    spec["symbols"] = symbols
    spec["backtest_window"] = {
        "start": str(decisions[750]),
        "end": str(decisions[790]),
    }
    return spec


def test_expanding_prior_percentile_excludes_current_and_future():
    early = pd.Series([1.0, 2.0, 100.0])
    late = pd.Series([1.0, 2.0, 100.0, -999.0, 999.0])
    got_early = expanding_prior_percentile(early, min_prior=2)
    got_late = expanding_prior_percentile(late, min_prior=2)
    assert got_early.equals(got_late.iloc[:3])
    assert got_early.iloc[:2].isna().all()
    assert got_early.iloc[2] == 1.0


def test_m1_signal_build_is_pit_only_width_gated_and_non_overlapping():
    panel, symbols, decisions = _synthetic_panel()
    built = build_m1_signal_frame(
        panel, spec=_synthetic_spec(symbols, decisions),
    )
    signals = built.signals
    assert len(signals) == len(symbols)
    assert set(signals.index.get_level_values("ccy")) == set(symbols)
    assert (signals["direction"] == -1).all()
    assert (signals["cross_section_width"] == len(symbols)).all()
    assert (signals["abs_r24_prior_pct"] >= 0.90).all()
    assert (signals["oi24"] < 0.0).all()
    assert (
        pd.to_datetime(signals["exit_bar_open_ts"])
        - pd.to_datetime(signals["entry_bar_open_ts"])
        == pd.Timedelta(hours=24)
    ).all()
    assert built.audit["future_prices_read"] is False
    assert built.audit["raw_trigger_rows_before_same_symbol_cooldown"] > len(signals)


def test_m1_formal_spec_is_closed_and_parameter_changes_are_rejected():
    assert validate_candidate_spec(copy.deepcopy(M1_FORMAL_SPEC)) == []
    changed = copy.deepcopy(M1_FORMAL_SPEC)
    changed["exit_rule"]["fixed_hold_hours"] = 8
    errors = validate_candidate_spec(changed)
    assert any("fixed_hold_hours must be 24" in error for error in errors)


def test_m1_event_mapping_uses_next_open_fixed_exit_and_actual_path_liquidation():
    index = pd.date_range("2022-03-01", periods=30, freq="1h")
    ohlcv = pd.DataFrame({
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.0,
        "volume": 1.0,
    }, index=index)
    ohlcv.loc[index[5], "high"] = 125.0
    funding = pd.DataFrame(
        {"rate": [0.001, 0.001, 0.001]},
        index=[index[8], index[16], index[24]],
    )
    data = SymbolData("SYN", ohlcv, funding, [])
    rows = pd.DataFrame({
        "entry_bar_open_ts": [index[0]],
        "exit_bar_open_ts": [index[24]],
        "direction": [-1],
        "oi_contraction_prior_pct": [0.95],
    }, index=[index[0] - pd.Timedelta(hours=1)])
    events = m1_signal_rows_to_events("SYN", rows, data, leverage=5.0)
    assert len(events) == 1
    event = events[0]
    assert event.entry_ts == index[0]
    assert event.exit_ts == index[5]
    assert event.exit_reason == "wick_liquidation"
    assert event.exit_price == 119.6
    assert event.funding_paid == 0.0

