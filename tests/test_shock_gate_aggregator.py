# -*- coding: utf-8 -*-
"""放大冲击门换聚合子（v2.29）：存在性 -> 压力情景 edge/cost。

旧口径把最有信息量的量扔掉了：M1 的压力死亡率 6.16%、M2 的 0.30%，相差 20 倍，
却拿到完全一样的 blocker。新口径不引入任何新阈值（沿用门 1 冻结的 >=3），
把计数换成经济量，并保留区分度。

合法性与 MAE 降级同一标准：对历史判决中性（有测试读真实制品钉住）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.research.v2_execution_shell import (
    BacktestConfig,
    SignalEvent,
    SymbolData,
)
from quantbox.research.v2_survival_gates import (
    SHOCK_GATE_VERSION,
    STRESS_LOSS_PER_DEATH_MARGIN,
    SurvivalConfig,
    run_survival_gates,
    stress_adjusted_edge_test,
)

START = pd.Timestamp("2022-01-01")
COST = 0.01        # 5x + normal 滑点档的单事件往返成本（保证金口径），单测输入用
BTC_COST = 0.0075  # BTC 是 deep 档（2.5bps）：2*(5+2.5)/1e4*5


# --- 判定量本身 ---


def test_zero_deaths_makes_the_gate_non_binding():
    """零死亡 -> 本门不咬。

    压力没拖累任何东西时 `adjusted == actual`，判据会退化成门 1 自己那一条；
    再判一次只会产出一个误导的 blocker（读者看到 AMPLIFIED_SHOCK 却发现
    deaths=0/50）。edge 水平由门 1 把关，这里不是漏口。
    """
    res = stress_adjusted_edge_test(
        dead_events=0, n_events=500,
        actual_avg_gross_margin=0.001,   # 极弱 edge，门 1 会拦
        avg_event_cost_margin=COST,
    )
    assert res.binding is False
    assert res.passed is True
    assert res.blocker is None
    assert res.death_rate == 0.0
    assert res.would_block_under_existence_aggregator is False


def test_a_single_death_no_longer_kills_a_strong_strategy():
    """核心改动：`p=1/10000` 且毛收益 4% 的策略应当通过，旧口径会拒。"""
    res = stress_adjusted_edge_test(
        dead_events=1, n_events=10_000,
        actual_avg_gross_margin=0.04, avg_event_cost_margin=COST,
    )
    assert res.binding is True
    assert res.would_block_under_existence_aggregator is True, "旧口径会拒"
    assert res.passed is True, "新口径应当放行"
    assert res.stress_drag_margin == pytest.approx(0.0001)
    assert res.stress_adjusted_edge_over_cost == pytest.approx(3.99, abs=0.01)


def test_a_high_death_rate_still_kills():
    """守卫：换聚合子不是放水。死亡率高到吃掉 edge 就必须判死。"""
    res = stress_adjusted_edge_test(
        dead_events=300, n_events=10_000,   # 3%
        actual_avg_gross_margin=0.04, avg_event_cost_margin=COST,
    )
    assert res.stress_drag_margin == pytest.approx(0.03)
    assert res.stress_adjusted_edge_over_cost == pytest.approx(1.0, abs=0.01)
    assert res.passed is False
    assert "AMPLIFIED_SHOCK_STRESS_EDGE_BELOW_3.0x" in res.blocker
    assert "deaths=300/10000" in res.blocker


def test_death_rate_is_now_discriminating():
    """同样的毛收益、相差 20 倍的死亡率必须给出不同判定（旧口径给同一个）。"""
    m1_like = stress_adjusted_edge_test(
        dead_events=151, n_events=2451,
        actual_avg_gross_margin=0.043495, avg_event_cost_margin=COST,
    )
    low_rate = stress_adjusted_edge_test(
        dead_events=7, n_events=2451,
        actual_avg_gross_margin=0.043495, avg_event_cost_margin=COST,
    )
    assert m1_like.would_block_under_existence_aggregator is True
    assert low_rate.would_block_under_existence_aggregator is True
    assert m1_like.passed is False
    assert low_rate.passed is True
    assert low_rate.death_rate < m1_like.death_rate


def test_loss_per_death_is_a_frozen_constant_not_a_knob():
    """每次死亡记 1.0（5x 强平即保证金全损），不是可调参数。"""
    assert STRESS_LOSS_PER_DEATH_MARGIN == 1.0
    assert not hasattr(SurvivalConfig(), "stress_loss_per_death_margin")
    res = stress_adjusted_edge_test(
        dead_events=10, n_events=1000,
        actual_avg_gross_margin=0.05, avg_event_cost_margin=COST,
    )
    assert res.loss_per_death_margin == 1.0
    assert res.stress_drag_margin == pytest.approx(0.01)


def test_reuses_the_frozen_gate1_threshold():
    """不引入新阈值：判据沿用门 1 冻结的 edge_over_cost_min。"""
    res = stress_adjusted_edge_test(
        dead_events=1, n_events=1000,
        actual_avg_gross_margin=0.05, avg_event_cost_margin=COST,
    )
    assert res.edge_over_cost_min == SurvivalConfig().edge_over_cost_min == 3.0


@pytest.mark.parametrize(
    "kwargs,expect",
    [
        ({"dead_events": 3, "n_events": 0}, "no_scanned_events"),
        ({"dead_events": 3, "n_events": 100, "avg_event_cost_margin": 0.0},
         "non_positive_cost"),
    ],
)
def test_missing_denominator_is_fail_closed(kwargs, expect):
    """没有分母就不给判定：宁可拒绝，也不要凭空算一个率。"""
    base = {"actual_avg_gross_margin": 0.05, "avg_event_cost_margin": COST}
    base.update(kwargs)
    res = stress_adjusted_edge_test(**base)
    assert res.passed is False
    assert expect in res.blocker


def test_basket_unit_is_named_in_the_blocker():
    res = stress_adjusted_edge_test(
        dead_events=1, n_events=0, actual_avg_gross_margin=0.0,
        avg_event_cost_margin=COST, unit="basket",
    )
    assert "no_scanned_baskets" in res.blocker


# --- 接进门 3 之后的行为 ---


def _market(*, wick: float = 0.0, n: int = 400) -> SymbolData:
    idx = pd.date_range(START, periods=n, freq="1h")
    close = np.full(n, 100.0)
    high = np.full(n, 100.5)
    low = np.full(n, 99.5)
    if wick:
        low[100] = 100.0 * (1.0 - wick)
    ohlcv = pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close,
         "volume": np.full(n, 1000.0)},
        index=idx,
    )
    funding = pd.DataFrame({"rate": np.zeros(n // 8)}, index=idx[::8])
    return SymbolData("BTC", ohlcv, funding, [])


def _event(data: SymbolData) -> SignalEvent:
    idx = data.ohlcv.index
    return SignalEvent(
        symbol="BTC", entry_ts=idx[90], direction=1, entry_price=100.0,
        exit_ts=idx[150], exit_price=100.0, exit_reason="fixed_hold",
    )


def test_survival_gates_expose_both_aggregators():
    """制品必须同时带新判定与旧口径，否则历史制品无法复算。"""
    data = _market(wick=0.30)
    out = run_survival_gates(
        [_event(data)], {"BTC": data},
        leverage=5.0, backtest_config=BacktestConfig(), stop_fraction=1.0,
    )
    shock = out["shock"]
    assert shock["gate_version"] == SHOCK_GATE_VERSION == 2
    assert shock["aggregator"] == "stress_adjusted_edge_over_cost"
    assert "legacy_existence_passed" in shock
    assert "legacy_existence_blocker" in shock
    assert shock["n_events_scanned"] == 1
    assert shock["dead_event_rate"] == 1.0
    stress = shock["stress_edge"]
    assert stress["binding"] is True
    assert stress["would_block_under_existence_aggregator"] is True
    # 判定与披露一致：门的 passed/blocker 就是压力 edge 的
    assert shock["passed"] is stress["passed"]
    assert shock["blocker"] == stress["blocker"]


def test_quiet_corpus_is_not_blocked_by_the_shock_gate():
    """零死亡的平静语料不该被冲击门拦——弱 edge 由门 1 负责。"""
    data = _market()
    out = run_survival_gates(
        [_event(data)], {"BTC": data},
        leverage=5.0, backtest_config=BacktestConfig(), stop_fraction=1.0,
    )
    assert out["shock"]["dead_events"] == 0
    assert out["shock"]["stress_edge"]["binding"] is False
    assert out["shock"]["passed"] is True
    assert not any("AMPLIFIED_SHOCK" in b for b in out["blockers"])


def test_funding_gate_now_discloses_its_denominator():
    """压力 edge 与 funding 门必须共用同一个成本均值，所以分母要能被看到。"""
    data = _market(wick=0.30)
    out = run_survival_gates(
        [_event(data)], {"BTC": data},
        leverage=5.0, backtest_config=BacktestConfig(), stop_fraction=1.0,
    )
    denom = out["funding_persistence"]["avg_event_cost_margin"]
    # BTC 是 deep 滑点档，分母必须是它自己的档位值而不是平档值
    assert denom == pytest.approx(BTC_COST)
    assert out["shock"]["stress_edge"]["avg_event_cost_margin"] == pytest.approx(denom)


# --- 对历史判决中性 ---


def test_new_aggregator_is_verdict_neutral_on_the_real_m1_m2_artifacts():
    """M1/M2 在新口径下仍被拒，所以这次改动不可能是复活通道。

    M1：死亡率 151/2451 = 6.16%，实际毛收益 +4.35% -> 压力后 -1.81%（负）。
    M2：29/9548 = 0.30%，+0.35% -> +0.05%，压力 edge/cost 约 0.05。
    制品在 gitignore 的 reports/ 里，缺失时跳过而不是假装通过。
    """
    base = Path("reports/binance_metrics_v3")
    checked = 0
    for name in ("m1_formal_result.json", "m2_formal_result.json"):
        path = base / name
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        surv = doc["gate_suite"]["gate_3_survival"]
        dead = surv["shock"]["dead_events"]
        n = surv["mae"]["n_events"]
        gross = doc["gate_suite"]["backtest_summary"]["avg_gross_margin_ret"]
        assert dead > 0, f"{name}: 前提是当时确实有压力死亡"
        res = stress_adjusted_edge_test(
            dead_events=dead, n_events=n,
            actual_avg_gross_margin=gross, avg_event_cost_margin=COST,
        )
        assert res.binding is True
        assert res.passed is False, f"{name}: 新口径下仍须判死"
        checked += 1
    if checked == 0:
        pytest.skip("reports/binance_metrics_v3 不在本机（gitignore）")
