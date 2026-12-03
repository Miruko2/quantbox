"""窗口覆盖 fail-closed + 横截面宽度诊断。

背景：`prepare()` 里非 as_of 路径的沪深300 bar 数长期硬编码为 600(≈2.4 年)。
`fetch_index_daily` 的 `bars` 只是客户端尾部截取(源返回全史)，因此 600 不是数据
限制而是代码限制：`--months 48` 会**静默**只跑 2024-01-29 起的 30 个月——请求窗口
与实际窗口不一致却不报错、不留痕。本套锁住修好后的行为：

1. 短窗口(months<=~28)仍取 DEFAULT_INDEX_BARS，逐 bar 结果与历史完全一致；
2. 长窗口按请求放大 bar 数；
3. 指数历史真的不够时 fail-closed，而不是返回更短的窗口；
4. `index_window_coverage` 把请求窗口与实际窗口一并记录下来；
5. as_of 冻结路径继续使用 AS_OF_INDEX_BARS，不受本次改动影响；
6. `_factor_analytics` 不再静默跳过截面过窄的信号日，宽度分布显式报出。
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantbox.data.store import DataStore
from quantbox.research.screen_backtest import (
    AS_OF_INDEX_BARS,
    DEFAULT_INDEX_BARS,
    INDEX_BARS_MARGIN,
    INDEX_COVERAGE_TOLERANCE_DAYS,
    MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION,
    TRADING_DAYS_PER_YEAR,
    ScreenBacktest,
)


def _index_frame(start: str, end: str) -> pd.DataFrame:
    idx = pd.bdate_range(start, end)
    return pd.DataFrame(
        {
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": np.arange(len(idx), dtype=float) + 1000.0,
            "volume": 1.0,
        },
        index=idx,
    )


def _write_minimal_universe(root, start: str = "2024-01-01", end: str = "2026-07-31"):
    """一只票即可：本套只验证窗口/覆盖逻辑，不验证打分。"""
    folder = root / "ashare"
    folder.mkdir(parents=True, exist_ok=True)
    idx = pd.bdate_range(start, end)
    close = np.linspace(10.0, 20.0, len(idx))
    pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 2_000_000.0,
        },
        index=idx,
    ).to_parquet(folder / "600000_1d.parquet")


def _bt(tmp_path, **kw) -> ScreenBacktest:
    defaults = dict(
        store=DataStore(root=tmp_path),
        verbose=False,
        pit_aware=False,
        with_events=False,
    )
    defaults.update(kw)
    return ScreenBacktest(**defaults)


# ==================== 1-3. bar 数推算 ====================


class TestRequiredIndexBars:
    def test_short_window_keeps_legacy_default(self, tmp_path):
        """months<=~28 必须仍取 600，否则既有窗口的逐 bar 结果会变。"""
        for months in (1, 6, 12, 24):
            assert _bt(tmp_path, months=months)._required_index_bars() == (
                DEFAULT_INDEX_BARS
            ), f"months={months} 不应改变既有 bar 数"

    def test_long_window_scales_beyond_default(self, tmp_path):
        bars = _bt(tmp_path, months=48)._required_index_bars()
        assert bars > DEFAULT_INDEX_BARS
        expected = int(48 * 30.5 / 365.0 * TRADING_DAYS_PER_YEAR) + INDEX_BARS_MARGIN
        assert bars == expected

    def test_longer_window_requests_more_bars_monotonically(self, tmp_path):
        seq = [_bt(tmp_path, months=m)._required_index_bars() for m in (24, 48, 96, 200)]
        assert seq == sorted(seq)
        assert len(set(seq)) > 1

    def test_start_date_drives_the_span_when_given(self, tmp_path):
        """显式 start_date 时按 start_date→今天推算，不再看 months。"""
        long_start = _bt(
            tmp_path, months=1, start_date=pd.Timestamp("2010-01-04")
        )._required_index_bars()
        assert long_start > DEFAULT_INDEX_BARS
        # months=1 若仍主导，就会退回 600 —— 断言它没有。
        assert long_start > _bt(tmp_path, months=1)._required_index_bars()

    def test_future_start_date_does_not_go_negative(self, tmp_path):
        bars = _bt(
            tmp_path, months=1, start_date=pd.Timestamp("2099-01-01")
        )._required_index_bars()
        assert bars == DEFAULT_INDEX_BARS


# ==================== 4-5. fail-closed 与覆盖记录 ====================


class TestIndexWindowCoverage:
    def test_fails_closed_when_index_history_shorter_than_request(self, tmp_path):
        """核心回归：请求 4 年、指数只有 ~1.5 年 → 报错，不得静默缩窗。"""
        _write_minimal_universe(tmp_path)
        idx = _index_frame("2025-01-01", "2026-07-24")
        bt = _bt(tmp_path, months=48)
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=idx):
            with pytest.raises(RuntimeError, match="指数历史不足以覆盖请求窗口"):
                bt.prepare()

    def test_failure_message_names_both_dates(self, tmp_path):
        """错误信息必须同时给出请求 start 与指数首根 bar，便于直接判断差多少。"""
        _write_minimal_universe(tmp_path)
        idx = _index_frame("2025-01-01", "2026-07-24")
        bt = _bt(tmp_path, months=48)
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=idx):
            with pytest.raises(RuntimeError) as exc:
                bt.prepare()
        msg = str(exc.value)
        assert "2025-01-01" in msg
        assert "fail-closed" in msg

    def test_covered_window_reports_coverage(self, tmp_path):
        _write_minimal_universe(tmp_path)
        idx = _index_frame("2023-01-02", "2026-07-24")
        bt = _bt(tmp_path, months=12)
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=idx):
            prep = bt.prepare()
        cov = prep["index_window_coverage"]
        assert cov["requested_months"] == 12
        assert cov["index_first_bar"] == "2023-01-02"
        assert cov["trading_days"] == len(prep["calendar"])
        assert cov["window_start"] == str(prep["calendar"][0].date())
        assert cov["window_end"] == str(prep["calendar"][-1].date())
        # 请求 start 必须晚于指数首根 bar，否则这条用例没有验证到"已覆盖"分支。
        assert cov["requested_start"] > cov["index_first_bar"]

    def test_small_shortfall_within_tolerance_is_allowed(self, tmp_path):
        """start 由 months*30.5 近似推算，边界差几天不应把正常窗口打死。"""
        _write_minimal_universe(tmp_path)
        idx = _index_frame("2025-01-06", "2026-01-02")
        bt = _bt(tmp_path, months=12)
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=idx):
            prep = bt.prepare()
        cov = prep["index_window_coverage"]
        shortfall = (
            pd.Timestamp(cov["index_first_bar"]) - pd.Timestamp(cov["requested_start"])
        ).days
        assert 0 < shortfall <= INDEX_COVERAGE_TOLERANCE_DAYS

    def test_as_of_path_unchanged_and_uses_as_of_bars(self, tmp_path):
        """冻结的 as_of 路径必须继续用 AS_OF_INDEX_BARS，不被本次改动波及。"""
        _write_minimal_universe(tmp_path)
        idx = _index_frame("2023-01-02", "2026-08-31")
        bt = _bt(
            tmp_path,
            months=2,
            start_date=pd.Timestamp("2026-06-01"),
            as_of=pd.Timestamp("2026-07-15"),
        )
        seen: list[int] = []

        def _spy(symbol="sh000300", bars=300):
            seen.append(bars)
            return idx

        with patch("quantbox.data.ashare.fetch_index_daily", side_effect=_spy):
            bt.prepare()
        assert seen == [AS_OF_INDEX_BARS]

    def test_long_window_requests_the_scaled_bar_count(self, tmp_path):
        _write_minimal_universe(tmp_path)
        idx = _index_frame("2018-01-02", "2026-07-24")
        bt = _bt(tmp_path, months=48)
        seen: list[int] = []

        def _spy(symbol="sh000300", bars=300):
            seen.append(bars)
            return idx

        with patch("quantbox.data.ashare.fetch_index_daily", side_effect=_spy):
            prep = bt.prepare()
        assert seen == [bt._required_index_bars()]
        assert seen[0] > DEFAULT_INDEX_BARS
        # 48 个月真的落在窗口里(旧行为会缩到 ~30 个月)。
        span_days = (
            pd.Timestamp(prep["index_window_coverage"]["window_end"])
            - pd.Timestamp(prep["index_window_coverage"]["window_start"])
        ).days
        assert span_days > 3 * 365


# ==================== 6. 横截面宽度诊断 ====================


def _scored(symbols: list[str]) -> pd.DataFrame:
    n = len(symbols)
    return pd.DataFrame(
        {
            "tech": np.linspace(0, 1, n),
            "event": np.linspace(1, 0, n),
            "combined": np.linspace(0, 2, n),
        },
        index=symbols,
    )


class TestCrossSectionDiagnostic:
    def _fixture(self, n_wide: int):
        calendar = pd.DatetimeIndex(pd.bdate_range("2025-01-01", periods=40))
        symbols = [f"{600000 + i}" for i in range(n_wide)]
        close = np.linspace(10.0, 12.0, len(calendar))
        universe = {
            s: pd.DataFrame(
                {
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close * (1.0 + 0.001 * i),
                    "volume": 1e6,
                },
                index=calendar,
            )
            for i, s in enumerate(symbols)
        }
        return calendar, symbols, universe

    def test_reports_width_and_counts_used_periods(self, tmp_path):
        wide = MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION + 10
        calendar, symbols, universe = self._fixture(wide)
        signal_days = [calendar[0], calendar[5], calendar[10]]
        scored_by_day = {t: _scored(symbols) for t in signal_days}
        bt = _bt(tmp_path, rebalance_days=5)
        out = bt._factor_analytics(universe, calendar, signal_days, scored_by_day)
        cs = out["cross_section"]
        assert cs["periods_used"] == 3
        assert cs["periods_skipped_thin"] == 0
        assert cs["width_min"] == wide
        assert cs["width_max"] == wide
        assert cs["min_required"] == MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION

    def test_thin_periods_are_named_not_silently_dropped(self, tmp_path):
        """旧行为：截面不足 30 只直接 continue，外部完全看不到。"""
        wide = MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION + 10
        calendar, symbols, universe = self._fixture(wide)
        thin_day, wide_day = calendar[0], calendar[5]
        signal_days = [thin_day, wide_day]
        scored_by_day = {
            thin_day: _scored(symbols[: MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION - 1]),
            wide_day: _scored(symbols),
        }
        bt = _bt(tmp_path, rebalance_days=5)
        out = bt._factor_analytics(universe, calendar, signal_days, scored_by_day)
        cs = out["cross_section"]
        assert cs["periods_used"] == 1
        assert cs["periods_skipped_thin"] == 1
        assert str(thin_day.date()) in cs["skipped_dates"]
        assert str(wide_day.date()) not in cs["skipped_dates"]

    def test_empty_input_does_not_crash(self, tmp_path):
        calendar, _symbols, universe = self._fixture(5)
        bt = _bt(tmp_path, rebalance_days=5)
        out = bt._factor_analytics(universe, calendar, [], {})
        cs = out["cross_section"]
        assert cs["periods_used"] == 0
        assert cs["width_median"] == 0

    def test_ic_period_count_matches_used_periods(self, tmp_path):
        """IC 的 n 必须等于实际使用的期数，不能把跳过的期算进去。"""
        wide = MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION + 10
        calendar, symbols, universe = self._fixture(wide)
        signal_days = [calendar[0], calendar[5], calendar[10]]
        scored_by_day = {
            calendar[0]: _scored(symbols[:3]),  # 过窄 → 跳过
            calendar[5]: _scored(symbols),
            calendar[10]: _scored(symbols),
        }
        bt = _bt(tmp_path, rebalance_days=5)
        out = bt._factor_analytics(universe, calendar, signal_days, scored_by_day)
        assert out["cross_section"]["periods_used"] == 2
        assert out["ic"]["combined"]["n"] == 2
