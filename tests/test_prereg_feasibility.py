# -*- coding: utf-8 -*-
"""注册前可行性闸：规格 x 冻结门的算术相容性、最小可检出 edge、洗牌可判定性。

这些测试同时是**对 M1/M2/M3 三次 look 的复盘断言**：把当时的规格喂进这道闸，
它必须在看收益之前就说"不要注册"。
"""
from __future__ import annotations

import pytest

from quantbox.research.prereg_feasibility import (
    PreregFeasibilityConfig,
    PreregFeasibilityError,
    gate1_required_avg_gross,
    minimum_detectable_edge,
    required_per_event_sr,
    run_prereg_feasibility_gate,
    shuffle_measurability,
    unconditional_event_sigma,
    wrapper_gate_arithmetic,
)
from quantbox.research.v2_execution_shell import BacktestConfig
from quantbox.research.v2_layer2_gates import ShuffleTestConfig
from quantbox.research.v2_survival_gates import SurvivalConfig
from quantbox.research.v2_trial_ledger import MultipleTestingConfig


# --- 阈值不得漂移（本闸的全部权威都来自各门的冻结值）---


def test_prereg_thresholds_track_gates():
    """守卫：可行性闸的阈值必须逐个等于对应门的冻结值。

    第二份阈值定义就是第二个真相：漂移之后这道闸会用错门槛做"能不能过"的判断，
    而它的全部用途就是提前说出真实门会怎么判。
    """
    cfg = PreregFeasibilityConfig()
    assert cfg.dsr_threshold == MultipleTestingConfig().dsr_threshold
    assert cfg.min_events_for_dsr == MultipleTestingConfig().min_events_for_dsr
    assert cfg.adverse_tolerance_underlying == (
        SurvivalConfig().adverse_tolerance_underlying
    )
    assert cfg.liquidation_buffer == BacktestConfig().liquidation_buffer
    assert cfg.min_trades == BacktestConfig().min_trades
    assert cfg.n_permutations == ShuffleTestConfig().n_permutations
    assert cfg.block_hours == ShuffleTestConfig().block_hours


# --- ① 执行包装 x 门 3 ---


def test_naked_5x_makes_the_mae_gate_unreachable_by_arithmetic():
    """M1/M2/M3 的执行包装：5x + 不加止损 -> MAE 门算术上不可达。

    `liq_dist = 1/5 - 0.004 = 0.196`，裸奔时 `stop_dist = liq_dist = 0.196`，
    而 MAE 容忍值是 `0.10`。这解释了 M1/M2 正式制品里为什么两次都报出恰好
    `0.196`——那不是市场极值，是强平位这个上限本身（两次的 worst_event_ts
    还是不同的日期）。

    v2.28 起 MAE 已降为纯披露，所以这条**不再产生 blocker**（见下一个测试）；
    算术本身保留，因为它解释了为什么执行包装标准要求声明止损。
    """
    res = wrapper_gate_arithmetic(leverage=5.0, stop_fraction=None)
    assert res["liquidation_distance_underlying"] == pytest.approx(0.196)
    assert res["stop_distance_underlying"] == pytest.approx(0.196)
    assert res["mae_gate_reachable"] is False
    assert res["mae_gate_redundant_with_liquidation"] is True
    # 同时告诉调用方"最大能声明多少止损档才相容"
    assert res["max_stop_fraction_compatible"] == pytest.approx(0.10 / 0.196, rel=1e-6)


def test_prereg_blocker_tracks_whether_the_mae_gate_actually_blocks():
    """守卫：拿"MAE 不可达"拦注册,必须与门 3 是否真的判死保持同步。

    v2.28 把 MAE 降为纯披露之后,如果这里还照旧出 blocker,就是在拦一道不再判死
    的门 —— 注册前闸会比真实门套件更严,而它的全部用途是提前说出真实门会怎么判。
    反过来若有人把 `MAE_IS_BLOCKING` 打回 True,这里必须自动跟着变严。
    """
    from quantbox.research.v2_survival_gates import MAE_IS_BLOCKING

    res = wrapper_gate_arithmetic(leverage=5.0, stop_fraction=None)
    assert res["mae_gate_is_blocking"] is MAE_IS_BLOCKING
    if MAE_IS_BLOCKING:
        assert "PREREG_MAE_GATE_UNREACHABLE" in res["blocker"]
    else:
        assert res["blocker"] is None


def test_declaring_stop_fraction_explicitly_is_not_the_same_as_naked():
    """显式写 1.0 与省略是同一件事（都是裸奔），0.5 才让门 3 变得可达。"""
    naked = wrapper_gate_arithmetic(leverage=5.0, stop_fraction=None)
    explicit = wrapper_gate_arithmetic(leverage=5.0, stop_fraction=1.0)
    assert naked["stop_distance_underlying"] == explicit["stop_distance_underlying"]
    assert explicit["mae_gate_reachable"] is False

    half = wrapper_gate_arithmetic(leverage=5.0, stop_fraction=0.5)
    assert half["stop_distance_underlying"] == pytest.approx(0.098)
    assert half["mae_gate_reachable"] is True
    assert half["mae_gate_redundant_with_liquidation"] is False


def test_mae_gate_interacts_perversely_with_leverage():
    """MAE 门与杠杆的关系是**反直觉**的，这本身值得钉住。

    容忍值是**标的口径** 10%，而强平距离随杠杆变紧（`1/L - buffer`）。于是：
    - 2x 裸奔：强平距离 49.6%，远在容忍值之外 -> 门不可达；
    - 5x 裸奔：19.6% -> 门不可达（M1/M2/M3 都在这里）；
    - 10x 裸奔：9.6% <= 10% -> 门**可达**，因为强平先杀死你、逆向幅度被截在
      9.6%。

    也就是说这道门在低杠杆下比高杠杆下更难通过——它写的是"标的逆向 <= 10%"，
    实质要求是"止损位必须比强平位更紧"，而这件事只在 L >= 1/(0.10+buffer)
    约 9.6x 时才自动成立。门 3 的 docstring 说 10% 是"5x 下约 50% 保证金回撤"，
    但 5x 根本走不到 50% 回撤就先强平了。
    """
    assert wrapper_gate_arithmetic(leverage=2.0, stop_fraction=None)[
        "mae_gate_reachable"
    ] is False
    assert wrapper_gate_arithmetic(leverage=5.0, stop_fraction=None)[
        "mae_gate_reachable"
    ] is False
    ten = wrapper_gate_arithmetic(leverage=10.0, stop_fraction=None)
    assert ten["liquidation_distance_underlying"] == pytest.approx(0.096)
    assert ten["mae_gate_reachable"] is True


def test_wrapper_arithmetic_fail_closed_on_impossible_leverage():
    with pytest.raises(PreregFeasibilityError, match="no liquidation distance"):
        wrapper_gate_arithmetic(leverage=300.0, stop_fraction=1.0)
    with pytest.raises(PreregFeasibilityError, match="must be > 0"):
        wrapper_gate_arithmetic(leverage=0.0, stop_fraction=1.0)


# --- ② 最小可检出 edge ---


def test_required_sr_needs_no_market_data_and_falls_with_more_events():
    """门 2 的要求是 (T, N) 的闭式函数：零数据、零 N 就能算出来。"""
    thin = required_per_event_sr(n_events=100, n_trials=87)
    thick = required_per_event_sr(n_events=2451, n_trials=87)
    assert thin["decidable"] and thick["decidable"]
    assert thin["required_per_event_sr"] > thick["required_per_event_sr"]
    # 事件多 -> SR0 低、sqrt(T-1) 大，要求随之下降
    assert thin["sr0_threshold"] > thick["sr0_threshold"]


def test_required_sr_reproduces_m1_observed_geometry():
    """复盘 M1：T=2451、N=84 时要求的逐事件 SR 应当在 M1 实测 SR 附近。

    M1 制品：`observed_sr=0.083585`、`sr0_threshold=0.049874`、`dsr=0.957517`
    （刚过 0.95）。所以"刚好通过"对应的要求必须与 0.0836 很接近——这道闸在
    注册前就能告出"这次 look 的成败取决于逐事件 SR 有没有到 0.08"。
    """
    res = required_per_event_sr(n_events=2451, n_trials=84)
    assert res["sr0_threshold"] == pytest.approx(0.049874, abs=1e-5)
    assert res["required_per_event_sr"] == pytest.approx(0.0836, abs=0.004)


def test_required_sr_blocks_when_the_bar_is_absurd():
    """事件少 + N 大 -> 要求的逐事件 SR 超过可行上限，直接拦掉注册。"""
    res = required_per_event_sr(n_events=60, n_trials=200)
    assert res["required_per_event_sr"] > res["plausible_ceiling"]
    assert "PREREG_REQUIRED_SR_ABOVE_CEILING" in res["blocker"]


def test_required_sr_fail_closed_on_thin_sample():
    res = required_per_event_sr(n_events=10, n_trials=87)
    assert res["decidable"] is False
    assert "SAMPLE_TOO_THIN" in res["blocker"]


def test_gate1_cost_floor_matches_the_shell():
    """门 1 的成本地板是已知常数：5x + normal 档 = 单事件 1% 保证金成本。"""
    res = gate1_required_avg_gross(symbols=["SOL"], leverage=5.0)
    assert res["avg_round_trip_cost_margin"] == pytest.approx(0.01)
    assert res["required_avg_gross_margin_ret"] == pytest.approx(0.03)
    # 换算回标的：3% 保证金 / 5x = 0.6% 价格变动，逐事件平均
    assert res["implied_avg_underlying_move"] == pytest.approx(0.006)
    # 薄盘档更贵（逐币档位生效）
    thin = gate1_required_avg_gross(symbols=["PARTI"], leverage=5.0)
    assert thin["avg_round_trip_cost_margin"] > res["avg_round_trip_cost_margin"]


def test_minimum_detectable_edge_names_the_binding_gate():
    """给了 sigma 才能把两道门放到同一单位上比，并指出哪道是约束项。"""
    thick = minimum_detectable_edge(
        n_events=2451, n_trials=84, symbols=["SOL", "ADA"],
        leverage=5.0, per_event_sigma_margin=0.25,
    )
    # T=2451 时门 2 要求 0.0836*0.25 ≈ 2.1% < 门 1 的 3% -> 门 1 约束
    assert thick["binding_gate"] == "gate_1_edge_over_cost"

    thin = minimum_detectable_edge(
        n_events=200, n_trials=87, symbols=["SOL"],
        leverage=5.0, per_event_sigma_margin=0.25,
    )
    assert thin["binding_gate"] == "gate_2_dsr"


def test_minimum_detectable_edge_without_sigma_reads_no_prices():
    """默认不读价格值：只给 SR 单位的要求，与既有零收益预检口径一致。"""
    res = minimum_detectable_edge(
        n_events=2451, n_trials=84, symbols=["SOL"], leverage=5.0,
    )
    assert res["gate_2_required_avg_net_margin_ret"] is None
    assert res["binding_gate"] is None
    assert res["gate_2"]["required_per_event_sr"] is not None


def test_minimum_detectable_edge_flags_thin_event_count():
    res = minimum_detectable_edge(
        n_events=40, n_trials=87, symbols=["SOL"], leverage=5.0,
    )
    assert any("FEWER_THAN_60_EVENTS" in b for b in res["blockers"])


def test_unconditional_sigma_is_signal_free_and_declares_itself(monkeypatch):
    import numpy as np
    import pandas as pd

    from quantbox.research.v2_execution_shell import SymbolData

    idx = pd.date_range("2022-01-01", periods=1000, freq="1h")
    rng = np.random.default_rng(3)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, 1000))
    ohlcv = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=idx,
    )
    data = {"SYN": SymbolData("SYN", ohlcv, pd.DataFrame(), [])}
    res = unconditional_event_sigma(data, hold_bars=24, leverage=5.0)
    assert res["read_unconditional_prices"] is True
    # 1%/h 的 24h sigma 约 4.9%，5x 后约 25%
    assert 0.15 < res["sigma_margin"] < 0.40
    assert res["sigma_margin"] == pytest.approx(
        res["sigma_underlying"] * 5.0, abs=1e-5
    )


# --- ③ 门 7 洗牌可判定性（M3 的漏检）---


def test_shuffle_measurability_reproduces_the_m3_failure():
    """复盘 M3：PARTI 只有 3,948 根 bar -> 163 个互异全局平移 < 200，注册即死。

    M3 的执行壳原话：`only 163 distinct global shifts available (shortest used
    symbol has 164 blocks of 24h) but 200 permutations requested`。这道闸必须
    在**看收益之前**给出同一个结论——旧预检验了总窗口长度、总篮子数和币池宽度，
    却没有逐个验"实际入选币"，所以它是误绿。
    """
    res = shuffle_measurability(
        bar_counts={"BTC": 32_000, "SOL": 30_000, "PARTI": 3_948},
        hold_bars={"BTC": 24, "SOL": 24, "PARTI": 24},
        scope="global_per_permutation",
    )
    assert res["shortest_used_symbol"] == "PARTI"
    assert res["per_symbol"]["PARTI"]["blocks"] == 164
    assert res["distinct_global_shifts_available"] == 163
    assert any(
        "DISTINCT_SHIFTS_INSUFFICIENT(163<200" in b for b in res["blockers"]
    )


def test_shuffle_measurability_passes_when_every_used_symbol_is_long_enough():
    res = shuffle_measurability(
        bar_counts={"BTC": 32_000, "SOL": 30_000},
        hold_bars={"BTC": 24, "SOL": 24},
        scope="global_per_permutation",
    )
    assert res["blockers"] == []
    assert res["distinct_global_shifts_available"] >= 200


def test_shuffle_measurability_per_symbol_scope_has_no_global_shift_bar():
    """单币口径每币各抽一个平移量，组合数远大于排列数 -> 不设该门槛。

    但每币 >= 3 个 block 与"持有期留得下轮转范围"这两个既有守卫仍然生效。
    """
    ok = shuffle_measurability(
        bar_counts={"PARTI": 3_948}, hold_bars={"PARTI": 24}, scope="per_symbol",
    )
    assert ok["blockers"] == []

    too_short = shuffle_measurability(
        bar_counts={"NEW": 48}, hold_bars={"NEW": 24}, scope="per_symbol",
    )
    assert any("WINDOW_TOO_SHORT" in b for b in too_short["blockers"])


def test_shuffle_measurability_catches_hold_longer_than_window():
    res = shuffle_measurability(
        bar_counts={"NEW": 200}, hold_bars={"NEW": 190}, scope="per_symbol",
    )
    assert any("NO_ADMISSIBLE_RANGE" in b for b in res["blockers"])


def test_shuffle_measurability_refuses_universe_wide_input():
    """空的 used-symbol 集合必须 fail-closed：按宇宙验就是 M3 那个误绿。"""
    with pytest.raises(PreregFeasibilityError, match="actually selected symbol"):
        shuffle_measurability(bar_counts={}, hold_bars={}, scope="global_per_permutation")


def test_shuffle_measurability_requires_hold_for_every_symbol():
    with pytest.raises(PreregFeasibilityError, match="hold_bars missing"):
        shuffle_measurability(
            bar_counts={"BTC": 32_000, "SOL": 30_000},
            hold_bars={"BTC": 24},
            scope="global_per_permutation",
        )


# --- 聚合闸：三次 look 的复盘 ---


def _new_spec(stop_fraction, ground="funding_extreme_reversion"):
    """一个**新**猎场的最小规格（不受历史豁免保护），只用于包装标准校验。"""
    entry: dict = {"data_inputs": ["ohlcv_1h", "funding"], "leverage": 5.0}
    if stop_fraction is not None:
        entry["stop_fraction"] = stop_fraction
    return {"spec_id": "new_candidate_001", "hunting_ground": ground,
            "entry_rule": entry}


def test_full_gate_blocks_a_new_naked_spec_via_the_wrapper_standard():
    """新猎场裸奔注册 -> 被执行包装标准拦下（不再靠 MAE 那条算术）。

    v2.28 之后拦裸奔的依据换成了放大冲击门：它仍在判死，且真实语料上确实杀掉了
    M1 的 151 笔。MAE 那条算术保留为披露，解释"为什么标准要求声明止损"。
    """
    doc = run_prereg_feasibility_gate(
        spec_id="new_candidate_001",
        leverage=5.0,
        stop_fraction=None,
        n_events_expected=2000,
        n_trials_if_registered=87,
        bar_counts={"BTC": 32_000, "SOL": 30_000},
        hold_bars={"BTC": 24, "SOL": 24},
        shuffle_scope="per_symbol",
        spec=_new_spec(None),
    )
    assert doc["feasible"] is False
    assert any("WRAPPER_STOP_NOT_DECLARED" in b for b in doc["blockers"])
    assert doc["wrapper_standard"]["grandfathered"] is False
    # 披露仍在：注册前就能看到 MAE 在这个包装下不可达
    assert doc["wrapper_arithmetic"]["mae_gate_reachable"] is False
    # 零 N、不读收益，这是它能在注册前跑的前提
    assert doc["reads_performance"] is False
    assert doc["n_ledger_consumed"] == 0
    assert doc["read_unconditional_prices"] is False


def test_full_gate_blocks_a_new_spec_that_declares_a_non_standard_stop():
    """声明了止损但不是标准档（1.0 = 裸奔的另一种写法）也要拦。"""
    doc = run_prereg_feasibility_gate(
        spec_id="new_candidate_002",
        leverage=5.0, stop_fraction=1.0,
        n_events_expected=2000, n_trials_if_registered=87,
        bar_counts={"BTC": 32_000}, hold_bars={"BTC": 24},
        shuffle_scope="per_symbol", spec=_new_spec(1.0),
    )
    assert doc["feasible"] is False
    assert any("WRAPPER_STOP_NOT_STANDARD" in b for b in doc["blockers"])


def test_full_gate_would_still_have_saved_the_m3_look():
    """M3 的洗牌可判定性 blocker 与 MAE 降级无关，仍然成立。

    这是三次 look 里唯一能被注册前闸**整次省下来**的一次：PARTI 只有 163 个互异
    全局平移，门 7 无论如何都给不出判定。
    """
    doc = run_prereg_feasibility_gate(
        spec_id="binance_metrics_v3_m3_large_trader_tilt_sectional_001",
        leverage=5.0,
        stop_fraction=None,
        n_events_expected=1022,
        n_trials_if_registered=86,
        bar_counts={"BTC": 32_000, "SOL": 30_000, "PARTI": 3_948},
        hold_bars={"BTC": 24, "SOL": 24, "PARTI": 24},
        shuffle_scope="global_per_permutation",
    )
    assert doc["feasible"] is False
    kinds = {b.split("(")[0] for b in doc["blockers"]}
    assert "PREREG_SHUFFLE_DISTINCT_SHIFTS_INSUFFICIENT" in kinds


def test_grandfathered_grounds_are_not_retroactively_blocked():
    """M1/M2 的猎场受历史豁免：标准不回溯，MAE 也不再判死 -> 注册前闸放行。

    这条如实钉住改革的边界：v2.28 **不会**让那两次 look 变成"本来可以省下来"。
    它买到的是两件事——M1/M2 的判决里少一票假 blocker（去掉后仍分别剩 4 个和
    7 个，判决不变），以及新的裸奔注册被标准拦住。
    """
    doc = run_prereg_feasibility_gate(
        spec_id="binance_metrics_v3_m1",
        leverage=5.0, stop_fraction=None,
        n_events_expected=2451, n_trials_if_registered=84,
        bar_counts={"BTC": 32_000, "SOL": 30_000},
        hold_bars={"BTC": 24, "SOL": 24},
        shuffle_scope="per_symbol",
        spec=_new_spec(None, ground="oi_deleveraging_reversal"),
    )
    assert doc["wrapper_standard"]["grandfathered"] is True
    assert doc["wrapper_standard"]["compliant"] is True
    assert doc["feasible"] is True
    assert doc["blockers"] == []


def test_full_gate_admits_a_standard_compliant_spec():
    """守卫：这道闸不是"什么都拦"。合标准的包装 + 足够长的币 -> 放行。"""
    doc = run_prereg_feasibility_gate(
        spec_id="hypothetical_coherent_spec",
        leverage=5.0,
        stop_fraction=0.5,
        n_events_expected=2000,
        n_trials_if_registered=87,
        bar_counts={"BTC": 32_000, "SOL": 30_000},
        hold_bars={"BTC": 24, "SOL": 24},
        shuffle_scope="global_per_permutation",
        spec=_new_spec(0.5),
    )
    assert doc["feasible"] is True
    assert doc["blockers"] == []
    assert doc["wrapper_standard"]["compliant"] is True
