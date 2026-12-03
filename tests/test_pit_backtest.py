"""PIT 快照接入选股回测测试(P0-A) —— 消除幸存者偏差。

选股回测的股票池默认是"今天还活着"的股票(历史 ST/退市/小市值不可回溯 = 幸存者偏差)。
P0-A 让信号日 t 用"日期<=t 的最近一张 PIT 快照"的 passed_risk_filter 集合做池子。
本套确定性、无联网, 只验证 PIT 选取的因果性与过滤生效。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantbox.data.store import DataStore
from quantbox.data.sync_manifest import write_dataset_sidecar
from quantbox.research.screen_backtest import (
    MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION,
    SCORED_CROSS_SECTION_MIN_WIDTH_MULTIPLE,
    SCORED_CROSS_SECTION_REFERENCE_TOP_N,
    STRICT_REPLAY_SCORED_SYMBOL_BLOCKER,
    STRICT_REPLAY_SCORED_SYMBOL_POLICY_ID,
    ScreenBacktest,
)
from quantbox.screener.ashare_screener import MIN_TECHNICAL_HISTORY_BARS


def _stock(n=220, start_price=10.0, drift=0.001, seed=0):
    idx = pd.bdate_range("2025-01-01", periods=n)
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.01, n)
    close = start_price * np.exp(np.cumsum(rets))
    df = pd.DataFrame(
        {
            "open": close * 0.99,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": 2_000_000.0,
            "amount": close * 2_000_000.0 * 100,  # 远超 min_amount(1e8)
        },
        index=idx,
    )
    return df, idx


# ----------------------------------------------------------------------------
# 因果选取: 只用日期 <= t 的最近一张快照(无前视)
# ----------------------------------------------------------------------------
def test_pit_set_for_is_causal():
    d1, d2 = pd.Timestamp("2025-06-01"), pd.Timestamp("2025-06-10")
    snaps = [(d1, frozenset({"a", "b"})), (d2, frozenset({"a"}))]
    # t 早于第一张快照 → None(退回全池)
    assert ScreenBacktest._pit_set_for(snaps, pd.Timestamp("2025-05-01")) is None
    # t == 快照日 → 用该快照(同日收盘已知, 因果)
    assert ScreenBacktest._pit_set_for(snaps, d1) == frozenset({"a", "b"})
    # 两张之间 → 用较早那张(不偷看未来的 d2)
    assert ScreenBacktest._pit_set_for(snaps, pd.Timestamp("2025-06-05")) == frozenset({"a", "b"})
    # t >= d2 且未超过10自然日 → 用最近的 d2
    assert ScreenBacktest._pit_set_for(snaps, d2) == frozenset({"a"})
    assert ScreenBacktest._pit_set_for(snaps, pd.Timestamp("2025-06-20")) == frozenset({"a"})
    # 超过最大陈旧期 → 不让一张旧快照无限代表后续股票池
    assert ScreenBacktest._pit_set_for(snaps, pd.Timestamp("2025-07-01")) is None
    # 对拍时可显式关闭陈旧保护
    assert ScreenBacktest._pit_set_for(snaps, pd.Timestamp("2025-07-01"), max_age_days=0) == frozenset({"a"})


# ----------------------------------------------------------------------------
# 快照加载: 只取 passed_risk_filter=True 的股票, 按日期升序
# ----------------------------------------------------------------------------
def test_load_pit_snapshots(tmp_path):
    pit = tmp_path / "pit"
    pit.mkdir()
    pd.DataFrame(
        {"symbol": ["600000", "600001", "600002"], "passed_risk_filter": [True, False, True]}
    ).to_parquet(pit / "spot_20250610.parquet")
    pd.DataFrame(
        {"symbol": ["600000", "600001"], "passed_risk_filter": [True, True]}
    ).to_parquet(pit / "spot_20250601.parquet")

    sb = ScreenBacktest(store=DataStore(root=tmp_path), verbose=False)
    snaps = sb._load_pit_snapshots()
    assert [d.date().isoformat() for d, _ in snaps] == ["2025-06-01", "2025-06-10"]  # 升序
    assert snaps[0][1] == frozenset({"600000", "600001"})
    assert snaps[1][1] == frozenset({"600000", "600002"})  # 剔除 passed=False 的 600001


def test_load_pit_snapshots_none_when_empty(tmp_path):
    sb = ScreenBacktest(store=DataStore(root=tmp_path), verbose=False)
    assert sb._load_pit_snapshots() == []  # 无 pit 目录 → 空(全程退回全池)


def test_load_universe_keeps_valid_short_history_for_honest_classification(tmp_path):
    folder = tmp_path / "ashare"
    folder.mkdir()
    short, _idx = _stock(n=20)
    short.to_parquet(folder / "600000_1d.parquet")

    sb = ScreenBacktest(store=DataStore(root=tmp_path), verbose=False)
    universe = sb._load_universe()

    assert len(universe["600000"]) == 20
    assert "600000" not in sb._universe_load_issues


def test_strict_price_coverage_separates_missing_file_from_ipo_age():
    day = pd.Timestamp("2026-07-13")

    def _ending(n: int, end: str):
        frame, _ = _stock(n=n)
        frame.index = pd.bdate_range(end=end, periods=n)
        return frame

    universe = {
        "600000": _ending(MIN_TECHNICAL_HISTORY_BARS, "2026-07-13"),
        "600001": _ending(MIN_TECHNICAL_HISTORY_BARS - 1, "2026-07-13"),
        "600002": _ending(20, "2026-08-10"),
        "600003": _ending(MIN_TECHNICAL_HISTORY_BARS, "2026-06-01"),
    }
    sb = ScreenBacktest(store=DataStore(), verbose=False)
    row = sb._strict_price_coverage_row(
        day,
        frozenset({"600000", "600001", "600002", "600003", "600004"}),
        universe,
        complete_forward_horizon=False,
    )

    assert row["price_histories"] == 4
    assert row["coverage"] == 0.8
    assert row["missing_price_histories"] == 1
    assert row["missing_price_files"] == 1
    assert row["eligible_for_scoring"] == 1
    assert row["structural_exclusions"] == 3
    assert row["min_scoring_bars"] == MIN_TECHNICAL_HISTORY_BARS
    assert row["excluded_symbols"] == {
        "insufficient_lookback": ["600001"],
        "not_listed_as_of": ["600002"],
        "stale_as_of": ["600003"],
        "missing_price_file": ["600004"],
    }


def _write_sidecar(path, dataset: str, date: str, rows: int):
    return write_dataset_sidecar(path, {
        "dataset": dataset,
        "schema_version": 1,
        "date": date,
        "row_count": rows,
        "min_timestamp": f"{date[:4]}-{date[4:6]}-{date[6:]}T00:00:00",
        "max_timestamp": f"{date[:4]}-{date[4:6]}-{date[6:]}T23:59:59",
        "closed": True,
        "audit_passed": True,
        "metadata": {},
    })


def test_strict_replay_accepts_only_audited_pit_event_pairs(tmp_path):
    pit = tmp_path / "pit"
    events = tmp_path / "events" / "daily"
    pit.mkdir(parents=True)
    events.mkdir(parents=True)

    good_pit = pit / "spot_20260713.parquet"
    pd.DataFrame({
        "symbol": ["600000", "600001"],
        "passed_risk_filter": [True, False],
    }).to_parquet(good_pit)
    _write_sidecar(good_pit, "ashare_pit", "20260713", 2)
    good_events = events / "20260713.parquet"
    pd.DataFrame({
        "key": ["buyback"], "symbol": ["600000"],
        "date": pd.to_datetime(["2026-07-10"]),
        "known_at": pd.to_datetime(["2026-07-10"]),
    }).to_parquet(good_events)
    _write_sidecar(good_events, "ashare_events", "20260713", 1)

    # 有 PIT 但无 sidecar / event 的日期必须拒绝，不能退回当前股票池。
    pd.DataFrame({
        "symbol": ["600002"], "passed_risk_filter": [True],
    }).to_parquet(pit / "spot_20260710.parquet")

    sb = ScreenBacktest(
        store=DataStore(root=tmp_path), verbose=False, strict_pit_replay=True,
    )
    snaps, event_frames = sb._load_strict_replay_inputs()

    assert [str(d.date()) for d, _ in snaps] == ["2026-07-13"]
    assert snaps[0][1] == frozenset({"600000"})
    assert list(event_frames) == [pd.Timestamp("2026-07-13")]
    assert "weight" in event_frames[pd.Timestamp("2026-07-13")].columns
    audit = sb._strict_replay_audit
    assert audit["accepted_dates"] == ["20260713"]
    rejected = next(r for r in audit["dates"] if r["date"] == "20260710")
    assert rejected["status"] == "rejected"
    assert "pit:audit_sidecar_missing_or_symlink" in rejected["reasons"]
    assert audit["fallback_to_current_universe"] is False


def test_strict_replay_rejects_tampered_sidecar_identity(tmp_path):
    pit = tmp_path / "pit"
    pit.mkdir()
    path = pit / "spot_20260713.parquet"
    pd.DataFrame({
        "symbol": ["600000"], "passed_risk_filter": [True],
    }).to_parquet(path)
    _write_sidecar(path, "ashare_pit", "20260712", 1)

    sb = ScreenBacktest(
        store=DataStore(root=tmp_path), verbose=False,
        with_events=False, strict_pit_replay=True,
    )
    snaps, _events = sb._load_strict_replay_inputs()

    assert snaps == []
    assert sb._strict_replay_audit["status"] == "blocked"
    assert "pit:audit_sidecar_date_mismatch" in sb._strict_replay_audit["dates"][0]["reasons"]


def test_strict_signal_days_require_complete_forward_horizon():
    calendar = pd.bdate_range("2026-07-13", "2026-07-20")
    snapshots = {pd.Timestamp("2026-07-13"), pd.Timestamp("2026-07-16")}

    # 7/13 -> 7/20 has exactly five future trading sessions and is eligible.
    assert ScreenBacktest._strict_signal_days(calendar, snapshots, 5) == [
        pd.Timestamp("2026-07-13"),
    ]

    # Cutting the calendar at 7/17 leaves only four future sessions.  It must
    # produce no signal date instead of publishing a truncated T+5 result.
    truncated = calendar[calendar <= pd.Timestamp("2026-07-17")]
    assert ScreenBacktest._strict_signal_days(truncated, snapshots, 5) == []


def test_strict_scored_symbol_gate_is_frozen_and_auditable():
    day_below = pd.Timestamp("2026-07-13")
    day_at_gate = pd.Timestamp("2026-07-16")
    scored_by_day = {
        day_below: pd.DataFrame(index=range(MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION - 1)),
        day_at_gate: pd.DataFrame(index=range(MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION)),
    }

    gate = ScreenBacktest._strict_scored_symbol_gate(
        [day_below, day_at_gate], scored_by_day,
    )

    assert MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION == 30
    assert MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION == (
        SCORED_CROSS_SECTION_REFERENCE_TOP_N
        * SCORED_CROSS_SECTION_MIN_WIDTH_MULTIPLE
    )
    assert gate == {
        "policy_id": STRICT_REPLAY_SCORED_SYMBOL_POLICY_ID,
        "minimum_scored_symbols": 30,
        "reference_top_n": 10,
        "minimum_candidate_width_multiple": 3,
        "basis": (
            "minimum_scored_symbols = reference_top_n * "
            "minimum_candidate_width_multiple"
        ),
        "purpose": "data_quality_fail_closed_not_alpha_parameter",
        "parameter_tunable": False,
        "applicable": True,
        "passed": False,
        "blocker": STRICT_REPLAY_SCORED_SYMBOL_BLOCKER,
        "observed_by_date": {"2026-07-13": 29, "2026-07-16": 30},
        "failed_dates": ["2026-07-13"],
    }
    assert STRICT_REPLAY_SCORED_SYMBOL_BLOCKER == (
        "fewer_than_30_scored_symbols_on_signal_date"
    )

    passing = ScreenBacktest._strict_scored_symbol_gate(
        [day_at_gate], scored_by_day,
    )
    assert passing["passed"] is True
    assert passing["failed_dates"] == []
    assert passing["blocker"] is None

    empty = ScreenBacktest._strict_scored_symbol_gate([], {})
    assert empty["applicable"] is False
    assert empty["passed"] is False
    assert empty["blocker"] is None


# ----------------------------------------------------------------------------
# _score_date: pit_set 生效, 只对池内股票打分
# ----------------------------------------------------------------------------
def test_score_date_pit_restricts_universe():
    dfa, idx = _stock(seed=1)
    dfb, _ = _stock(seed=2)
    dfc, _ = _stock(seed=3)
    universe = {"600000": dfa, "600001": dfb, "600002": dfc}
    t = idx[200]
    idx_close = pd.Series(np.linspace(3000, 3200, 80), index=idx[121:201])
    sb = ScreenBacktest(store=DataStore(), verbose=False)

    # 全池(pit_set=None): 三只都被打分
    full = sb._score_date(universe, t, idx_close, pd.Series(dtype=float), pit_set=None)
    assert set(full.index) == {"600000", "600001", "600002"}

    # PIT 池只含两只: 600001 被排除
    restricted = sb._score_date(
        universe, t, idx_close, pd.Series(dtype=float), pit_set=frozenset({"600000", "600002"})
    )
    assert "600001" not in restricted.index
    assert set(restricted.index) == {"600000", "600002"}


def test_backtest_scoring_uses_same_120_bar_contract_as_daily_screener():
    enough, idx = _stock(n=MIN_TECHNICAL_HISTORY_BARS)
    short, short_idx = _stock(n=MIN_TECHNICAL_HISTORY_BARS - 1)
    index_close = pd.Series(np.linspace(3000, 3200, 80), index=idx[-80:])
    sb = ScreenBacktest(store=DataStore(), verbose=False)

    scored = sb._score_date(
        {"600000": enough}, idx[-1], index_close,
        pd.Series(dtype=float), pit_set=frozenset({"600000"}),
    )
    rejected = sb._score_date(
        {"600001": short}, short_idx[-1],
        pd.Series(np.linspace(3000, 3200, 80), index=short_idx[-80:]),
        pd.Series(dtype=float), pit_set=frozenset({"600001"}),
    )

    assert list(scored.index) == ["600000"]
    assert rejected.empty
