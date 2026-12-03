"""执行质量审计 + 杠杆可部署性测试（R2-5，5.14.6）。"""
from __future__ import annotations

import pytest

from quantbox.risk.execution_quality import (
    COARSE_RESEARCH_ONLY,
    DEPLOYABLE,
    REJECT_STOP_BEHIND_LIQ,
    STRUCTURAL_ONLY,
    adverse_excursions,
    assess_execution_quality,
    count_gap_through,
    leverage_deployability,
    percentile,
    production_leverage_deployability,
)


def test_percentile_basic():
    xs = [0.0, 0.1, 0.2, 0.3, 0.4]
    assert percentile(xs, 0.0) == pytest.approx(0.0)
    assert percentile(xs, 1.0) == pytest.approx(0.4)
    assert percentile(xs, 0.5) == pytest.approx(0.2)
    assert percentile([], 0.5) == 0.0


def test_adverse_excursions_long_short():
    highs = [102, 103]
    lows = [98, 97]
    assert adverse_excursions(highs, lows, side=1, entry_price=100) == pytest.approx([0.02, 0.03])
    assert adverse_excursions(highs, lows, side=-1, entry_price=100) == pytest.approx([0.02, 0.03])


def test_count_gap_through():
    opens = [99, 97, 96, 100]
    # 多头，止损距离 3% -> 阈值 97；<=97 的有 97 和 96 -> 2
    assert count_gap_through(opens, side=1, entry_price=100, level_distance=0.03) == 2
    opens_s = [101, 103, 104]
    assert count_gap_through(opens_s, side=-1, entry_price=100, level_distance=0.03) == 2


def _report(**over):
    base = dict(
        symbol="BTC/USDT",
        opens=[100.0] * 100, highs=[100.5] * 100, lows=[99.5] * 100,
        side=1, entry_price=100.0,
        natural_stop_distance=0.015, real_liq_distance=0.03,
        stressed_slippage=0.002, fees=0.0005, spreads=None, min_bars=50,
    )
    base.update(over)
    return assess_execution_quality(**base)


def test_report_fields_and_sufficiency():
    r = _report()  # 100 bars >= min_bars 50 -> 充足
    assert r.data_sufficient is True
    assert r.n_bars == 100
    # 全部 low=99.5 -> 逆向偏移 0.5%
    assert r.adv_p999 == pytest.approx(0.005)
    assert r.worst_case_exit_distance == pytest.approx(0.005 + 0.002 + 0.0005)
    assert r.gap_through_stop == 0
    assert r.gap_through_liq == 0


def test_deployability_coarse_and_deployable():
    r = _report()  # worst-case ~0.0075 < liq 0.03, 无跳空, 数据充足
    assert leverage_deployability(r, 5) == COARSE_RESEARCH_ONLY
    assert leverage_deployability(r, 10) == DEPLOYABLE
    assert leverage_deployability(r, 20) == DEPLOYABLE


def test_deployability_structural_when_data_insufficient():
    r = _report(opens=[100.0] * 10, highs=[100.5] * 10, lows=[99.5] * 10, min_bars=50)
    assert r.data_sufficient is False
    assert leverage_deployability(r, 5) == COARSE_RESEARCH_ONLY
    assert leverage_deployability(r, 10) == STRUCTURAL_ONLY
    assert leverage_deployability(r, 20) == STRUCTURAL_ONLY


def test_deployability_reject_when_worst_case_exceeds_liq():
    # 大幅逆向偏移使压力最坏退出 >= 真实强平距离
    r = _report(lows=[95.0] * 100)  # 逆向 5% -> worst-case ~5.25% > liq 3%
    assert r.worst_case_exit_distance >= r.real_liq_distance
    assert leverage_deployability(r, 5) == REJECT_STOP_BEHIND_LIQ
    assert leverage_deployability(r, 20) == REJECT_STOP_BEHIND_LIQ


def test_deployability_reject_on_gap_through_liq():
    # 某 bar open 跳空穿强平价 -> gap_through_liq>0 -> REJECT
    opens = [100.0] * 99 + [96.0]  # 96 <= entry*(1-0.03)=97
    r = _report(opens=opens)
    assert r.gap_through_liq == 1
    assert leverage_deployability(r, 20) == REJECT_STOP_BEHIND_LIQ


def test_20x_structural_when_gap_through_stop_but_not_liq():
    # open 跳空穿止损(1.5%)但未穿强平(3%)：20x 降为 STRUCTURAL_ONLY（非 REJECT）
    opens = [100.0] * 99 + [98.0]  # 98 <= 98.5(止损) 但 > 97(强平)
    r = _report(opens=opens)
    assert r.gap_through_stop == 1 and r.gap_through_liq == 0
    assert leverage_deployability(r, 20) == STRUCTURAL_ONLY
    assert leverage_deployability(r, 10) == DEPLOYABLE  # 10x 不要求 0 跳空穿止损


def test_stop_to_liq_coverage():
    # 逆向偏移全为 2%，落在 [1.5%,3%) 之间 -> 覆盖率 1.0
    r = _report(lows=[98.0] * 100)
    assert r.stop_to_liq_coverage == pytest.approx(1.0)
    assert r.worst_case_exit_distance < r.real_liq_distance


def test_spreads_percentiles():
    r = _report(spreads=[0.0001, 0.0002, 0.0005, 0.001])
    assert r.spread_p50 > 0
    assert r.spread_p999 == pytest.approx(0.001, abs=1e-4)


def test_spread_missing_flag():
    assert _report(spreads=None).spread_missing is True
    assert _report(spreads=[0.0001] * 4).spread_missing is False


# ---------------------------------------------------------------------------
# R2.1-E：生产可部署性——数据充分性 cap + 20x 仅 BTC/ETH + spread 缺失
# ---------------------------------------------------------------------------

_SUFFICIENT = {"sufficient": True, "spread_ok": True}
_INSUFFICIENT = {"sufficient": False, "spread_ok": True}


def test_production_deployable_btc_20x_when_sufficient():
    r = _report(symbol="BTC/USDT", spreads=[0.0001] * 100)
    assert production_leverage_deployability(r, 20, sufficiency=_SUFFICIENT) == DEPLOYABLE


def test_production_insufficient_caps_to_structural():
    r = _report(symbol="BTC/USDT", spreads=[0.0001] * 100)
    assert production_leverage_deployability(r, 10, sufficiency=_INSUFFICIENT) == STRUCTURAL_ONLY
    assert production_leverage_deployability(r, 20, sufficiency=_INSUFFICIENT) == STRUCTURAL_ONLY


def test_production_20x_only_btc_eth():
    r = _report(symbol="SOL/USDT", spreads=[0.0001] * 100)
    assert production_leverage_deployability(r, 20, sufficiency=_SUFFICIENT) == STRUCTURAL_ONLY
    # 10x 不受 20x-only 限制
    assert production_leverage_deployability(r, 10, sufficiency=_SUFFICIENT) == DEPLOYABLE


def test_production_spread_missing_caps_high_leverage():
    r = _report(symbol="BTC/USDT", spreads=None)  # spread_missing True
    assert production_leverage_deployability(r, 20, sufficiency=_SUFFICIENT) == STRUCTURAL_ONLY


def test_production_reject_stays_reject():
    r = _report(symbol="BTC/USDT", spreads=[0.0001] * 100, lows=[95.0] * 100)
    assert production_leverage_deployability(r, 20, sufficiency=_SUFFICIENT) == REJECT_STOP_BEHIND_LIQ


def test_production_5x_unaffected_by_20x_rule():
    r = _report(symbol="SOL/USDT", spreads=[0.0001] * 100)
    assert production_leverage_deployability(r, 5, sufficiency=_SUFFICIENT) == COARSE_RESEARCH_ONLY
