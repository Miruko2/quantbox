from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from quantbox.research.binance_metrics_m3 import (
    M3_FORMAL_SPEC,
    M3_REQUIRED_PANEL_COLUMNS,
    build_m3_basket_frame,
)
from quantbox.research.candidate_spec_v2 import validate_candidate_spec
from quantbox.research.v2_execution_shell import (
    LoadReport,
    SymbolData,
    m3_signal_rows_to_baskets,
    prepare_backtest_inputs,
)


def _synthetic_panel(
    n_symbols: int = 8,
    *,
    start: str = "2022-01-01",
    periods: int = 24 * 8,
) -> tuple[pd.DataFrame, list[str], pd.DatetimeIndex]:
    decisions = pd.date_range(start, periods=periods, freq="1h")
    symbols = [f"S{i}" for i in range(n_symbols)]
    parts = []
    for i, symbol in enumerate(symbols):
        tilt = 0.1 * i + 0.005 * np.sin(np.arange(periods) / 24.0)
        rows = pd.DataFrame({
            "count_toptrader_long_short_ratio": 1.0,
            "sum_toptrader_long_short_ratio": np.exp(tilt),
            "entry_bar_open_ts": decisions + pd.Timedelta(hours=1),
            "m3_join_ready": True,
            "ccy": symbol,
        }, index=decisions)
        rows.index.name = "decision_ts"
        parts.append(rows.set_index("ccy", append=True))
    return pd.concat(parts).sort_index(), symbols, decisions


def _synthetic_spec(symbols: list[str], decisions: pd.DatetimeIndex) -> dict:
    spec = copy.deepcopy(M3_FORMAL_SPEC)
    spec["symbols"] = symbols
    spec["backtest_window"] = {
        "start": str(decisions[0]),
        "end": str(decisions[-1]),
    }
    return spec


def test_m3_builds_daily_top3_bottom3_equal_weight_baskets_without_prices():
    panel, symbols, decisions = _synthetic_panel()
    built = build_m3_basket_frame(
        panel, spec=_synthetic_spec(symbols, decisions),
    )
    legs = built.basket_legs
    first = legs.xs(legs.index.get_level_values("decision_ts").min())
    assert set(first[first["direction"] == 1].index) == set(symbols[-3:])
    assert set(first[first["direction"] == -1].index) == set(symbols[:3])
    assert len(first) == 6
    assert first["leg_weight"].eq(1 / 6).all()
    assert first["direction"].sum() == 0
    assert (
        pd.to_datetime(legs["exit_bar_open_ts"])
        - pd.to_datetime(legs["entry_bar_open_ts"])
        == pd.Timedelta(hours=24)
    ).all()
    assert set(M3_REQUIRED_PANEL_COLUMNS) == set(panel.columns)
    assert built.audit["entry_or_exit_price_values_read"] is False
    assert built.audit["performance_labels_read"] is False


def test_m3_skips_a_basket_when_the_selection_cutoff_is_tied():
    panel, symbols, decisions = _synthetic_panel()
    tied_ts = decisions[24]
    # Tie the third and fourth low ranks; ticker names must not break the tie.
    value = panel.loc[(tied_ts, symbols[2]), "sum_toptrader_long_short_ratio"]
    panel.loc[(tied_ts, symbols[3]), "sum_toptrader_long_short_ratio"] = value
    built = build_m3_basket_frame(
        panel, spec=_synthetic_spec(symbols, decisions),
    )
    assert built.audit["low_cutoff_ties_skipped"] == 1
    assert tied_ts not in built.basket_legs.index.get_level_values("decision_ts")


def test_m3_only_uses_utc_midnight_and_future_changes_do_not_rewrite_history():
    panel, symbols, decisions = _synthetic_panel()
    spec = _synthetic_spec(symbols, decisions)
    before = build_m3_basket_frame(panel, spec=spec).basket_legs
    assert set(before.index.get_level_values("decision_ts").hour) == {0}

    changed = panel.copy()
    future_mask = changed.index.get_level_values("decision_ts") > decisions[24 * 6]
    changed.loc[future_mask, "sum_toptrader_long_short_ratio"] *= 100.0
    after = build_m3_basket_frame(changed, spec=spec).basket_legs
    cutoff = decisions[24 * 5]
    assert before.loc[:cutoff].equals(after.loc[:cutoff])


def test_m3_formal_spec_is_closed_against_phase_size_horizon_and_stop_changes():
    assert validate_candidate_spec(copy.deepcopy(M3_FORMAL_SPEC)) == []
    mutations = {
        "decision_hour_utc": 8,
        "basket_size": 2,
        "rebalance_hours": 48,
    }
    for key, value in mutations.items():
        changed = copy.deepcopy(M3_FORMAL_SPEC)
        changed["entry_rule"][key] = value
        errors = validate_candidate_spec(changed)
        assert any(key in error and "M3 value" in error for error in errors)

    changed = copy.deepcopy(M3_FORMAL_SPEC)
    changed["exit_rule"]["fixed_hold_hours"] = 48
    assert any("fixed_hold_hours" in e for e in validate_candidate_spec(changed))
    changed = copy.deepcopy(M3_FORMAL_SPEC)
    changed["entry_rule"]["stop_fraction"] = 0.5
    assert any("forbids" in e for e in validate_candidate_spec(changed))


def test_m3_event_mapping_uses_frozen_bars_and_tilt_spread_strength():
    panel, symbols, decisions = _synthetic_panel()
    legs = build_m3_basket_frame(
        panel, spec=_synthetic_spec(symbols, decisions),
    ).basket_legs
    first_ts = legs.index.get_level_values("decision_ts").min()
    first = legs.loc[[first_ts]]
    index = pd.date_range(first_ts, periods=30, freq="1h")
    symbol_data = {}
    for symbol in symbols:
        ohlcv = pd.DataFrame({
            "open": np.linspace(100.0, 101.0, len(index)),
            "high": np.linspace(101.0, 102.0, len(index)),
            "low": np.linspace(99.0, 100.0, len(index)),
            "close": np.linspace(100.0, 101.0, len(index)),
            "volume": 1.0,
        }, index=index)
        symbol_data[symbol] = SymbolData(symbol, ohlcv, pd.DataFrame(), [])
    baskets = m3_signal_rows_to_baskets(first, symbol_data)
    assert len(baskets) == 1
    assert len(baskets[0].legs) == 6
    assert baskets[0].exit_ts - baskets[0].entry_ts == pd.Timedelta(hours=24)
    assert baskets[0].signal_strength == first["basket_tilt_spread"].iloc[0]


def test_m3_formal_spec_reaches_the_basket_execution_path(monkeypatch):
    symbols = M3_FORMAL_SPEC["symbols"]
    panel, _, _ = _synthetic_panel(
        len(symbols), start="2022-02-27", periods=24 * 10,
    )
    remap = {f"S{i}": symbol for i, symbol in enumerate(symbols)}
    panel = panel.rename(index=remap, level="ccy")
    ohlcv_index = pd.date_range("2022-02-27", "2022-03-12", freq="1h")
    ohlcv = pd.DataFrame({
        "open": np.linspace(100.0, 102.0, len(ohlcv_index)),
        "high": np.linspace(100.5, 102.5, len(ohlcv_index)),
        "low": np.linspace(99.5, 101.5, len(ohlcv_index)),
        "close": np.linspace(100.0, 102.0, len(ohlcv_index)),
        "volume": 1.0,
    }, index=ohlcv_index)
    funding_index = pd.date_range("2022-02-27", "2022-03-12", freq="8h")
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
        "quantbox.research.v2_execution_shell.load_m3_pit_panel",
        lambda **_kwargs: panel,
    )
    monkeypatch.setattr(
        "quantbox.research.v2_execution_shell.load_symbol", fake_load_symbol,
    )
    prepared = prepare_backtest_inputs(M3_FORMAL_SPEC, as_of="2026-07-12")
    assert prepared.events == []
    assert len(prepared.baskets) > 0
    assert all(len(basket.legs) == 6 for basket in prepared.baskets)
    assert prepared.preparation_audit["future_prices_read"] is False
    assert prepared.preparation_audit["parameter_or_horizon_scan"] is False
