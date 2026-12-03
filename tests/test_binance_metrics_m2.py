from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from quantbox.research.binance_metrics_m2 import (
    M2_FORMAL_SPEC,
    build_m2_signal_frame,
)
from quantbox.research.candidate_spec_v2 import validate_candidate_spec
from quantbox.research.v2_execution_shell import (
    LoadReport,
    SymbolData,
    m2_signal_rows_to_events,
    prepare_backtest_inputs,
)
from quantbox.research.v2_layer2_gates import mechanism_interaction_test


def _synthetic_panel(n_symbols: int = 8) -> tuple[pd.DataFrame, list[str], pd.DatetimeIndex]:
    decisions = pd.date_range("2022-01-01", periods=800, freq="1h")
    symbols = [f"S{i}" for i in range(n_symbols)]
    parts = []
    for i, symbol in enumerate(symbols):
        close = 100.0 + 0.05 * np.sin(np.arange(len(decisions)) / 12.0)
        close[760:] += 20.0
        ratio = 1.0 + 0.01 * np.sin(np.arange(len(decisions)) / 9.0)
        ratio[758:] = 1.5
        oi = np.full(len(decisions), 1_000.0)
        oi[760:] = 1_100.0 if i < n_symbols // 2 else 900.0
        rows = pd.DataFrame({
            "sum_open_interest_value": oi,
            "sum_taker_long_short_vol_ratio": ratio,
            "closed_close": close,
            "entry_bar_open_ts": decisions + pd.Timedelta(hours=1),
            "oi_1h_structure_ok": True,
            "m2_join_ready": True,
            "ccy": symbol,
        }, index=decisions)
        rows.index.name = "decision_ts"
        parts.append(rows.set_index("ccy", append=True))
    return pd.concat(parts).sort_index(), symbols, decisions


def _synthetic_spec(symbols: list[str], decisions: pd.DatetimeIndex) -> dict:
    spec = copy.deepcopy(M2_FORMAL_SPEC)
    spec["symbols"] = symbols
    spec["backtest_window"] = {
        "start": str(decisions[750]),
        "end": str(decisions[790]),
    }
    return spec


def test_m2_build_separates_oi_filter_and_enforces_8h_cooldown():
    panel, symbols, decisions = _synthetic_panel()
    built = build_m2_signal_frame(
        panel, spec=_synthetic_spec(symbols, decisions),
    )
    primary = built.signals
    without_oi = built.without_oi_growth_signals
    assert set(primary.index.get_level_values("ccy")) == set(symbols[:4])
    assert set(without_oi.index.get_level_values("ccy")) == set(symbols)
    assert (primary["oi24"] > 0.0).all()
    assert (primary["r24"] * primary["flow3"] > 0.0).all()
    assert (primary["abs_flow_prior_pct"] >= 0.90).all()
    assert (primary["direction"] == 1).all()
    for ccy in symbols:
        times = without_oi.xs(ccy, level="ccy").index
        if len(times) > 1:
            assert (times.to_series().diff().dropna() >= pd.Timedelta(hours=8)).all()
    assert (
        pd.to_datetime(primary["exit_bar_open_ts"])
        - pd.to_datetime(primary["entry_bar_open_ts"])
        == pd.Timedelta(hours=8)
    ).all()
    assert built.audit["future_prices_read"] is False
    assert (
        built.audit["without_oi_independent_events_after_cooldown"]
        > built.audit["primary_independent_events_after_cooldown"]
    )


def test_m2_earlier_signals_do_not_change_when_later_ratio_changes():
    panel, symbols, decisions = _synthetic_panel()
    spec = _synthetic_spec(symbols, decisions)
    early = build_m2_signal_frame(panel, spec=spec).without_oi_growth_signals
    changed = panel.copy()
    future = changed.index.get_level_values("decision_ts") > decisions[785]
    changed.loc[future, "sum_taker_long_short_vol_ratio"] = 99.0
    late = build_m2_signal_frame(changed, spec=spec).without_oi_growth_signals
    cutoff = decisions[780]
    assert early.loc[:cutoff].equals(late.loc[:cutoff])


def test_m2_formal_spec_is_closed_and_hold_change_is_rejected():
    assert validate_candidate_spec(copy.deepcopy(M2_FORMAL_SPEC)) == []
    changed = copy.deepcopy(M2_FORMAL_SPEC)
    changed["entry_rule"]["flow_mean_hours"] = 6
    errors = validate_candidate_spec(changed)
    assert any("flow_mean_hours" in error and "M2 value" in error for error in errors)


def test_m2_event_mapping_uses_fixed_8h_exit_and_funding_settlement():
    index = pd.date_range("2022-03-01", periods=12, freq="1h")
    ohlcv = pd.DataFrame({
        "open": np.linspace(100.0, 104.0, len(index)),
        "high": np.linspace(101.0, 105.0, len(index)),
        "low": np.linspace(99.0, 103.0, len(index)),
        "close": np.linspace(100.0, 104.0, len(index)),
        "volume": 1.0,
    }, index=index)
    funding = pd.DataFrame({"rate": [0.001]}, index=[index[8]])
    data = SymbolData("SYN", ohlcv, funding, [])
    rows = pd.DataFrame({
        "entry_bar_open_ts": [index[0]],
        "exit_bar_open_ts": [index[8]],
        "direction": [1],
    }, index=[index[0] - pd.Timedelta(hours=1)])
    event = m2_signal_rows_to_events("SYN", rows, data, leverage=5.0)[0]
    assert event.entry_ts == index[0]
    assert event.exit_ts == index[8]
    assert event.exit_reason == "fixed_8h"
    assert event.funding_paid == -0.001


def test_m2_formal_spec_reaches_primary_and_counterfactual_execution_paths(
    monkeypatch,
):
    symbols = M2_FORMAL_SPEC["symbols"]
    decisions = pd.date_range("2022-01-01", periods=2_200, freq="1h")
    parts = []
    for i, symbol in enumerate(symbols):
        close = np.full(len(decisions), 100.0)
        close[1_500:] = 120.0
        ratio = 1.0 + 0.005 * np.sin(np.arange(len(decisions)) / 11.0)
        ratio[1_498:] = 1.5
        oi = np.full(len(decisions), 1_000.0)
        oi[1_500:] = 1_100.0 if i < 15 else 900.0
        rows = pd.DataFrame({
            "sum_open_interest_value": oi,
            "sum_taker_long_short_vol_ratio": ratio,
            "closed_close": close,
            "entry_bar_open_ts": decisions + pd.Timedelta(hours=1),
            "oi_1h_structure_ok": True,
            "m2_join_ready": True,
            "ccy": symbol,
        }, index=decisions)
        rows.index.name = "decision_ts"
        parts.append(rows.set_index("ccy", append=True))
    panel = pd.concat(parts).sort_index()

    ohlcv_index = pd.date_range("2022-02-27", "2022-04-15", freq="1h")
    ohlcv = pd.DataFrame({
        "open": np.linspace(100.0, 110.0, len(ohlcv_index)),
        "high": np.linspace(101.0, 111.0, len(ohlcv_index)),
        "low": np.linspace(99.0, 109.0, len(ohlcv_index)),
        "close": np.linspace(100.1, 110.1, len(ohlcv_index)),
        "volume": 1.0,
    }, index=ohlcv_index)
    funding_index = pd.date_range("2022-02-27", "2022-04-15", freq="8h")
    funding = pd.DataFrame({"rate": 0.0001}, index=funding_index)

    def fake_load_symbol(symbol, as_of, *, require_funding, require_basis=False):
        assert symbol in symbols
        assert require_funding is True
        assert require_basis is False
        data = SymbolData(symbol, ohlcv.copy(), funding.copy(), [])
        report = LoadReport(
            symbol=symbol,
            ohlcv_rows=len(ohlcv),
            funding_rows=len(funding),
            truncated_to=as_of,
            funding_gap_hours_in_window=0.0,
        )
        return data, report

    monkeypatch.setattr(
        "quantbox.research.v2_execution_shell.load_m2_pit_panel",
        lambda **_kwargs: panel,
    )
    monkeypatch.setattr(
        "quantbox.research.v2_execution_shell.load_symbol", fake_load_symbol,
    )
    prepared = prepare_backtest_inputs(M2_FORMAL_SPEC, as_of="2026-07-12")
    assert len(prepared.events) > 0
    assert len(prepared.mechanism_events) > len(prepared.events)
    assert {event.exit_reason for event in prepared.events} == {"fixed_8h"}
    assert prepared.preparation_audit["future_prices_read"] is False
    assert prepared.preparation_audit[
        "without_oi_independent_events_after_cooldown"
    ] > prepared.preparation_audit["primary_independent_events_after_cooldown"]


def test_m2_mechanism_gate_requires_oi_filter_to_add_significant_edge():
    dates = pd.date_range("2022-01-01", periods=80, freq="1D")
    primary = [
        {"net_margin_ret": 0.03, "entry_ts": str(date)}
        for date in dates[:60]
    ]
    without_oi = [
        {"net_margin_ret": value, "entry_ts": str(date)}
        for date, value in zip(dates, np.linspace(-0.01, 0.01, 80), strict=True)
    ]
    passed = mechanism_interaction_test(
        primary,
        check_method="edge_weakens_without_oi_growth",
        counterfactual_per_event=without_oi,
    )
    assert passed.passed is True
    assert passed.top_bottom_contrast > 0.0
    assert passed.audit_details["comparison"] == (
        "primary_minus_without_oi_growth_filter"
    )

    failed = mechanism_interaction_test(
        [
            {"net_margin_ret": 0.001, "entry_ts": str(date)}
            for date in dates[:60]
        ],
        check_method="edge_weakens_without_oi_growth",
        counterfactual_per_event=[
            {"net_margin_ret": 0.002, "entry_ts": str(date)}
            for date in dates
        ],
    )
    assert failed.passed is False
    assert failed.blocker == "M2_OI_GROWTH_FILTER_NOT_CONFIRMED"
