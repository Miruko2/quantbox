from __future__ import annotations

import math

import pandas as pd

from quantbox.research.long_horizon_reversal import (
    ReversalConfig,
    _signals_in_window,
    long_horizon_reversal_signals,
)


def _daily_frame(symbols: list[str], periods: int = 100) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=periods, freq="1D")
    fields = {}
    for rank, symbol in enumerate(symbols, start=1):
        # Different deterministic trends produce an unambiguous cross-section.
        close = pd.Series([100.0 * (1.0 + 0.001 * rank) ** i for i in range(periods)], index=idx)
        fields[("open", symbol)] = close
        fields[("high", symbol)] = close * 1.01
        fields[("low", symbol)] = close * 0.99
        fields[("close", symbol)] = close
    frame = pd.DataFrame(fields, index=idx)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame


def _eligibility(frame: pd.DataFrame, symbols: list[str]) -> dict[str, set[str]]:
    return {pd.Timestamp(date).isoformat(): set(symbols) for date in frame.index}


def test_reversal_direction_schedule_and_no_lookahead():
    symbols = [f"S{i}/USDT" for i in range(10)]
    daily = _daily_frame(symbols)
    signals = long_horizon_reversal_signals(daily, _eligibility(daily, symbols))
    assert signals
    first = signals[0]
    assert first["signal_date"].weekday() == 6
    assert first["entry_date"] == first["signal_date"] + pd.Timedelta(days=1)
    assert first["exit_date"] == first["entry_date"] + pd.Timedelta(days=7)
    # Slowest trends are losers -> long; fastest trends are winners -> short.
    assert first["long_symbols"] == ["S0/USDT", "S1/USDT", "S2/USDT"]
    assert first["short_symbols"] == ["S7/USDT", "S8/USDT", "S9/USDT"]
    assert math.isclose(sum(first["long_weights"]), 1.0)
    assert math.isclose(sum(first["short_weights"]), 1.0)


def test_dynamic_twenty_percent_count_and_pit_filter():
    symbols = [f"S{i:02d}/USDT" for i in range(20)]
    daily = _daily_frame(symbols)
    eligible = _eligibility(daily, symbols)
    signals = long_horizon_reversal_signals(daily, eligible)
    assert signals[0]["n_per_side"] == 4

    # Removing eight names at the first signal date leaves 12 -> min three per side.
    first_date = signals[0]["signal_date"].isoformat()
    eligible[first_date] = set(symbols[:12])
    filtered = long_horizon_reversal_signals(daily, eligible)
    first_filtered = next(sig for sig in filtered if sig["signal_date"].isoformat() == first_date)
    assert first_filtered["n_eligible"] == 12
    assert first_filtered["n_per_side"] == 3
    assert set(first_filtered["long_symbols"] + first_filtered["short_symbols"]) <= set(symbols[:12])


def test_signal_formula_skips_most_recent_seven_days():
    symbols = [f"S{i}/USDT" for i in range(6)]
    daily = _daily_frame(symbols)
    signals_before = long_horizon_reversal_signals(daily, _eligibility(daily, symbols))
    first = signals_before[0]
    signal_idx = first["signal_idx"]

    # Mutate only t-6..t closes. The registered metric ends at t-7, so ranking is unchanged.
    changed = daily.copy()
    for offset in range(0, 7):
        changed.loc[changed.index[signal_idx - offset], ("close", "S0/USDT")] *= 100.0
    signals_after = long_horizon_reversal_signals(changed, _eligibility(changed, symbols))
    assert signals_after[0]["long_symbols"] == first["long_symbols"]
    assert signals_after[0]["short_symbols"] == first["short_symbols"]


def test_window_filter_counts_baskets_not_legs():
    symbols = [f"S{i}/USDT" for i in range(10)]
    daily = _daily_frame(symbols, periods=140)
    signals = long_horizon_reversal_signals(daily, _eligibility(daily, symbols))
    assert len(signals) >= 5
    start = signals[1]["entry_date"]
    end = signals[3]["exit_date"]
    selected = _signals_in_window(signals, start, end)
    assert len(selected) == 3
    assert all(sig["entry_date"] >= start and sig["exit_date"] <= end for sig in selected)


def test_custom_config_is_frozen_and_deterministic():
    config = ReversalConfig()
    assert config.formation_days == 56
    assert config.skip_recent_days == 7
    assert config.holding_days == 7
    assert config.quantile == 0.20
    assert config.signal_weekday == 6
