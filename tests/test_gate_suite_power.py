# -*- coding: utf-8 -*-
"""门套件功效校准：已知 edge 的策略要能被认出来，且功效读数必须自洽、零 N。

空策略校准（Type I）证明门不放水；这里补的是 Type II：门在当前 N 与样本量下
能不能认出一个真有 edge 的策略。两半合起来才回答"0/86 是市场的答案还是筛子的答案"。
"""
from __future__ import annotations

import math

import pytest

from quantbox.research.gate_suite_calibration import (
    NullUniverseConfig,
    build_null_universe,
    evaluate_events_through_gates,
)
from quantbox.research.gate_suite_power import (
    DETECTION_POWER,
    InformedStrategyConfig,
    informed_events,
    required_per_event_sr,
    run_power_calibration,
)
from quantbox.research.v2_execution_shell import BacktestConfig
from quantbox.research.v2_layer2_gates import ShuffleTestConfig
from quantbox.research.v2_trial_ledger import _expected_max_of_n_normals

SMALL_UNIVERSE = NullUniverseConfig(n_symbols=4, n_bars=24 * 200)
SMALL_SHUFFLE = ShuffleTestConfig(n_permutations=40)


def test_injected_direction_has_the_advertised_accuracy_and_is_non_overlapping():
    """q 就是方向命中率；事件按持有期格子采样，同币内不重叠；q=0.5 是空策略。"""
    data = build_null_universe(SMALL_UNIVERSE)
    for q in (0.5, 0.75, 1.0):
        events = informed_events(
            data, rep=0,
            strategy=InformedStrategyConfig(directional_accuracy=q, n_events_per_rep=300),
        )
        assert len(events) == 300
        hits = 0
        for e in events:
            realized = e.exit_price / e.entry_price - 1.0
            hits += (e.direction > 0) == (realized > 0)
        rate = hits / len(events)
        if q == 1.0:
            assert rate == 1.0
        else:
            assert abs(rate - q) < 0.08, (q, rate)
        by_symbol: dict[str, list] = {}
        for e in events:
            by_symbol.setdefault(e.symbol, []).append(e)
        for evs in by_symbol.values():
            evs.sort(key=lambda e: e.entry_ts)
            for left, right in zip(evs, evs[1:]):
                assert left.exit_ts <= right.entry_ts, "同币事件重叠"


def test_injected_events_are_deterministic_per_rep_and_differ_across_reps():
    data = build_null_universe(SMALL_UNIVERSE)
    cfg = InformedStrategyConfig(directional_accuracy=0.6, n_events_per_rep=120)
    a = informed_events(data, rep=3, strategy=cfg)
    b = informed_events(data, rep=3, strategy=cfg)
    c = informed_events(data, rep=4, strategy=cfg)
    key = lambda evs: [(e.symbol, str(e.entry_ts), e.direction) for e in evs]  # noqa: E731
    assert key(a) == key(b)
    assert key(a) != key(c)


def test_more_accuracy_means_more_gross_edge_through_the_same_gates():
    """注入是单调的：q 越高，同一套门量出来的毛 edge/成本越高；这是功效曲线有意义的前提。"""
    data = build_null_universe(SMALL_UNIVERSE)
    edges = []
    for q in (0.5, 0.7, 0.9):
        fresh = build_null_universe(SMALL_UNIVERSE)
        events = informed_events(
            fresh, rep=0,
            strategy=InformedStrategyConfig(directional_accuracy=q, n_events_per_rep=150),
        )
        cell = evaluate_events_through_gates(
            events, fresh, rep=0, stop_fraction=0.5, leverage=5.0, n_trials=1,
            backtest_config=BacktestConfig(), survival_config=None,
            shuffle_config=SMALL_SHUFFLE,
        )
        edges.append(cell["edge_over_cost"])
    assert edges[0] < edges[1] < edges[2], edges
    assert edges[2] > 3.0, "完美预知在 5x 下必须过门 1，否则成本算术有问题"
    del data


def test_required_sr_closed_form_matches_the_dsr_formula():
    """闭式要求 = E[max of N]/√(T-1) + z/√(T-1)；N=1 时 E[max]=0。"""
    z = 1.6448536269514722
    assert math.isclose(required_per_event_sr(n_trials=1, n_events=430), z / math.sqrt(429), rel_tol=1e-9)
    n87 = required_per_event_sr(n_trials=87, n_events=430)
    assert math.isclose(n87, (_expected_max_of_n_normals(87) + z) / math.sqrt(429), rel_tol=1e-9)
    # 文档里那句 "N=87 下 430 个事件要求逐事件 SR≈0.20（可信上限）" 必须由代码复算得到
    assert 0.195 <= n87 <= 0.205, n87
    # N 从 87 到 1 是数量级的差别；87 到 200 不是（这是"计数范围"裁定的算术基础）
    assert required_per_event_sr(n_trials=1, n_events=430) < n87 / 2.0
    assert required_per_event_sr(n_trials=200, n_events=430) < n87 * 1.2
    with pytest.raises(ValueError):
        required_per_event_sr(n_trials=87, n_events=1)


def _small_power(**overrides):
    kwargs = dict(
        n_trials_grid=(1, 87),
        accuracy_grid=(0.5, 0.9),
        n_events_grid=(120,),
        stop_fractions=(0.5,),
        n_reps=2,
        universe=SMALL_UNIVERSE,
        shuffle_config=SMALL_SHUFFLE,
    )
    kwargs.update(overrides)
    return run_power_calibration(**kwargs)


def test_power_calibration_never_promotes_the_null_and_recognises_a_strong_edge():
    doc = _small_power()
    assert doc["kind"] == "v2_gate_suite_power_calibration"
    assert doc["null_promotion_rate_max"] == 0.0
    strong = [c for c in doc["cells"] if c["directional_accuracy"] == 0.9]
    assert strong, "缺 q=0.9 格子"
    for cell in strong:
        assert cell["gate_1_pass_rate"] == 1.0, cell
        assert cell["gate_7_pass_rate"] == 1.0, cell
        assert cell["realized_gross_sr_mean"] > cell["required_sr_closed_form"]
    n1 = next(c for c in strong if c["n_trials"] == 1)
    assert n1["gate_2_pass_rate"] == 1.0, n1
    assert doc["detection_power"] == DETECTION_POWER


def test_power_calibration_declares_its_zero_n_boundary_and_both_biases():
    doc = _small_power()
    assert doc["data_source"] == "synthetic_deterministic"
    assert doc["reads_real_corpus"] is False
    assert doc["touches_real_ledger"] is False
    assert doc["n_ledger_consumed"] == 0
    assert "upper bound" in doc["injection"]["optimism_disclosure"]
    assert "lower bound" in doc["injection"]["pessimism_disclosure"]
    assert doc["gates_not_covered"] == ["gate_4_orthogonality", "gate_5_event_count", "gate_6_mechanism"]
    assert doc["grid"]["leverage"] == [5.0]
    for cell in doc["cells"]:
        assert cell["leverage"] == 5.0
    for threshold in doc["detection_thresholds"]:
        assert set(threshold) >= {
            "leverage", "n_trials", "n_events", "stop_fraction", "required_sr_closed_form", "detectable",
        }
        if not threshold["detectable"]:
            assert threshold["binding_gate_at_max"] is not None


def test_leverage_only_moves_the_survival_gates():
    """门 1/2/7 与杠杆无关（分子分母同乘 L）；只有门 3 的强平/放大冲击随 L 变。

    这是杠杆维度存在的理由：它把"生存门要求的额外 edge"里来自 5x 本身的部分单独量出来。
    """
    doc = run_power_calibration(
        n_trials_grid=(87,),
        accuracy_grid=(0.7,),
        n_events_grid=(120,),
        stop_fractions=(1.0,),
        leverage_grid=(2.0, 5.0),
        n_reps=2,
        universe=SMALL_UNIVERSE,
        shuffle_config=SMALL_SHUFFLE,
    )
    low = next(c for c in doc["cells"] if c["leverage"] == 2.0)
    high = next(c for c in doc["cells"] if c["leverage"] == 5.0)
    assert low["gate_1_pass_rate"] == high["gate_1_pass_rate"] == 1.0
    # 只在"被强平截断的事件"上略有差异（5x 更早被打出场），比值本身不随 L 缩放
    assert low["edge_over_cost_mean"] == pytest.approx(high["edge_over_cost_mean"], rel=0.05)
    dead_low = sum(r["gate_3_shock_dead_events"] for r in low["reps"])
    dead_high = sum(r["gate_3_shock_dead_events"] for r in high["reps"])
    assert dead_low < dead_high, (dead_low, dead_high)
    liq_low = sum(r["liquidation_events"] for r in low["reps"])
    liq_high = sum(r["liquidation_events"] for r in high["reps"])
    assert liq_low <= liq_high


def test_informed_strategy_config_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        InformedStrategyConfig(directional_accuracy=0.4)
    with pytest.raises(ValueError):
        InformedStrategyConfig(directional_accuracy=1.1)
    with pytest.raises(ValueError):
        InformedStrategyConfig(directional_accuracy=0.6, n_events_per_rep=10)
    data = build_null_universe(SMALL_UNIVERSE)
    with pytest.raises(ValueError, match="non-overlapping slots"):
        informed_events(
            data, rep=0,
            strategy=InformedStrategyConfig(directional_accuracy=0.6, n_events_per_rep=100_000),
        )
