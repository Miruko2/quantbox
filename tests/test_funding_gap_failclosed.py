"""U3-C1 (5.13.2 点3) 回测数据质量闸对 unexpected funding 空洞 fail-closed。

核心断言：回测规避的空洞集合不再只来自手工 funding_known_gaps.json，而是**从实际
funding 序列检测**出的所有 >24h 结算空洞与手工登记空洞的并集。即使某空洞未登记
(unexpected)，持仓区间与之重叠时仍会被拒绝，不会静默按 0 funding 计费。
"""

from __future__ import annotations

import pandas as pd
import pytest

from quantbox.data.perpetual import dataset_dir
from quantbox.research.swing_backtest import (
    detect_funding_gaps,
    interval_overlaps_known_funding_gap,
    load_swing_data,
    _merge_gap_intervals,
)


def _funding_series_with_gap() -> pd.DataFrame:
    """构造 8h 结算序列，中间挖掉一段 >24h 的空洞。"""
    before = pd.date_range("2025-09-01 00:00", "2025-09-07 16:00", freq="8h")
    after = pd.date_range("2026-04-07 08:00", "2026-04-10 08:00", freq="8h")
    idx = before.append(after)
    return pd.DataFrame({"rate": [0.0001] * len(idx)}, index=idx)


def test_detect_funding_gaps_finds_gap_over_24h():
    funding = _funding_series_with_gap()
    gaps = detect_funding_gaps(funding)
    assert len(gaps) == 1
    gap = gaps[0]
    assert pd.Timestamp(gap["after"]) == pd.Timestamp("2025-09-07 16:00")
    assert pd.Timestamp(gap["before"]) == pd.Timestamp("2026-04-07 08:00")
    assert gap["hours"] > 24
    assert gap["source"] == "detected_from_series"


def test_detect_funding_gaps_ignores_normal_settlement_intervals():
    idx = pd.date_range("2025-01-01 00:00", "2025-01-10 00:00", freq="8h")
    funding = pd.DataFrame({"rate": [0.0001] * len(idx)}, index=idx)
    assert detect_funding_gaps(funding) == []


def test_detect_funding_gaps_empty_or_single_row():
    assert detect_funding_gaps(pd.DataFrame({"rate": []})) == []
    one = pd.DataFrame({"rate": [0.0]}, index=[pd.Timestamp("2025-01-01")])
    assert detect_funding_gaps(one) == []


def test_interval_overlapping_detected_gap_is_rejected():
    funding = _funding_series_with_gap()
    gaps = detect_funding_gaps(funding)
    # 持仓区间完全落在空洞内 -> 必须拒绝
    assert interval_overlaps_known_funding_gap(
        pd.Timestamp("2025-12-01"), pd.Timestamp("2025-12-06"), gaps
    )
    # 持仓区间在空洞之前 -> 放行
    assert not interval_overlaps_known_funding_gap(
        pd.Timestamp("2025-09-02"), pd.Timestamp("2025-09-05"), gaps
    )
    # 持仓区间跨入空洞边沿 -> 拒绝
    assert interval_overlaps_known_funding_gap(
        pd.Timestamp("2025-09-06"), pd.Timestamp("2025-10-01"), gaps
    )


def test_merge_gap_intervals_dedupes_identical_edges():
    a = [{"after": "2025-09-07 16:00:00", "before": "2026-04-07 08:00:00", "hours": 5080.0}]
    b = [{"after": "2025-09-07 16:00:00", "before": "2026-04-07 08:00:00", "hours": 5080.0,
          "source": "detected_from_series"}]
    merged = _merge_gap_intervals(a, b)
    assert len(merged) == 1


def test_merge_gap_intervals_keeps_distinct_gaps():
    a = [{"after": "2022-02-24 08:00:00", "before": "2022-02-26 00:00:00", "hours": 40.0}]
    b = [{"after": "2025-09-07 16:00:00", "before": "2026-04-07 08:00:00", "hours": 5080.0}]
    merged = _merge_gap_intervals(a, b)
    assert len(merged) == 2


def test_load_swing_data_failcloses_on_unregistered_gap(tmp_path):
    """端到端：数据集里没有 funding_known_gaps.json，但 funding 序列有 5080h 空洞。
    load_swing_data 必须仍返回该检测到的空洞，使回测 fail-closed。"""
    folder = dataset_dir(tmp_path, "okx", "TEST-USDT-SWAP")
    folder.mkdir(parents=True, exist_ok=True)
    funding = _funding_series_with_gap()
    # OHLCV 连续 1h（K线不挖洞，只 funding 有洞）
    ohlcv_idx = pd.date_range("2025-09-01 00:00", "2026-04-10 08:00", freq="1h")
    ohlcv = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
        index=ohlcv_idx,
    )
    ohlcv.to_parquet(folder / "ohlcv_1h.parquet")
    funding.to_parquet(folder / "funding.parquet")
    assert not (folder / "funding_known_gaps.json").exists()

    _, _, gaps = load_swing_data("TEST/USDT", root=tmp_path)
    assert gaps, "未登记的 funding 空洞必须被检测出来"
    assert interval_overlaps_known_funding_gap(
        pd.Timestamp("2025-12-01"), pd.Timestamp("2025-12-05"), gaps
    )


def test_load_swing_data_unions_registered_and_detected(tmp_path):
    """手工登记的小空洞 + 序列检测的大空洞，二者都要在返回集合里。"""
    import json
    folder = dataset_dir(tmp_path, "okx", "TEST2-USDT-SWAP")
    folder.mkdir(parents=True, exist_ok=True)
    funding = _funding_series_with_gap()
    ohlcv_idx = pd.date_range("2025-09-01 00:00", "2026-04-10 08:00", freq="1h")
    ohlcv = pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
        index=ohlcv_idx,
    )
    ohlcv.to_parquet(folder / "ohlcv_1h.parquet")
    funding.to_parquet(folder / "funding.parquet")
    # 手工登记一个 funding 序列里不存在的历史空洞（模拟已核验的旧空洞）
    manual = {"gaps": [{"after": "2025-08-01 00:00:00", "before": "2025-08-05 00:00:00",
                        "hours": 96.0, "reason": "manual_test"}]}
    (folder / "funding_known_gaps.json").write_text(json.dumps(manual), encoding="utf-8")

    _, _, gaps = load_swing_data("TEST2/USDT", root=tmp_path)
    afters = {str(pd.Timestamp(g["after"])) for g in gaps}
    assert str(pd.Timestamp("2025-08-01 00:00:00")) in afters  # 手工登记
    assert str(pd.Timestamp("2025-09-07 16:00:00")) in afters  # 序列检测
