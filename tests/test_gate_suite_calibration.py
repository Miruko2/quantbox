# -*- coding: utf-8 -*-
"""门套件校准：空策略必须永不晋级，且要能暴露"与策略无关的结构性拒绝"。

门套件是这个项目里最不能坏的代码。既有测试证明"给定构造好的输入，门给出预期
结论"，但证明不了"门在零假设下的通过率是多少"——而一道永远红的门不筛策略，
它筛的是有统计功效的策略，并且每次都要花一次 look 才能发现。
"""
from __future__ import annotations

import pytest

from quantbox.research.gate_suite_calibration import (
    NullStrategyConfig,
    NullUniverseConfig,
    build_null_universe,
    run_null_calibration,
)
from quantbox.research.v2_layer2_gates import ShuffleTestConfig

# 小配置：校准逻辑与结论不依赖规模，测试里没必要跑满 8 rep x 400 事件。
SMALL_UNIVERSE = NullUniverseConfig(n_symbols=4, n_bars=24 * 200)
SMALL_STRATEGY = NullStrategyConfig(n_events_per_rep=200, n_reps=3)
SMALL_SHUFFLE = ShuffleTestConfig(n_permutations=40)


def _run(**kwargs):
    return run_null_calibration(
        n_trials=86,
        universe=SMALL_UNIVERSE,
        strategy=SMALL_STRATEGY,
        shuffle_config=SMALL_SHUFFLE,
        **kwargs,
    )


def test_synthetic_universe_is_deterministic():
    """同 seed 必须逐位复现——校准结论要可复算，否则它不是证据。"""
    a = build_null_universe(SMALL_UNIVERSE)
    b = build_null_universe(SMALL_UNIVERSE)
    assert sorted(a) == sorted(b)
    for sym in a:
        assert a[sym].ohlcv["close"].tolist() == b[sym].ohlcv["close"].tolist()
        assert a[sym].funding["rate"].tolist() == b[sym].funding["rate"].tolist()
    # OHLC 结构必须自洽，否则插针/跳空语义会失真
    for sym, data in a.items():
        o, h, low, c = (data.ohlcv[k] for k in ("open", "high", "low", "close"))
        assert (h >= o).all() and (h >= c).all(), sym
        assert (low <= o).all() and (low <= c).all(), sym


def test_null_strategy_is_never_promoted():
    """最基本的一条：没有任何真实 edge 的策略，任何一臂都不许晋级。

    若哪天这条变红，说明门套件被改弱了——这是本模块存在的首要理由。
    """
    doc = _run()
    for name, arm in doc["arms"].items():
        assert arm["promotion_rate"] == 0.0, name
        for rep in arm["reps"]:
            assert rep["blockers"], f"{name} rep {rep['rep']} 没有任何 blocker"


def test_null_fails_the_performance_gates_as_it_should():
    """门 1（edge/cost）与门 2（DSR）在零假设下必须全灭：它们是有信息量的门。"""
    doc = _run()
    for name, arm in doc["arms"].items():
        assert arm["gate_1_pass_rate"] == 0.0, name
        assert arm["gate_2_pass_rate"] == 0.0, name


def test_shuffle_gate_does_not_manufacture_significance_under_the_null():
    """门 7 对随机时点不该报"择时有信息"。perm_p 必须散在非显著区间。

    只有 3 个 rep，**不能**据此宣称 perm_p 是均匀分布的（那需要几百次重复）。
    这里只钉住"不出现假显著"这一条弱结论，如实记下限度。
    """
    doc = _run()
    for name, arm in doc["arms"].items():
        assert arm["gate_7_pass_rate"] == 0.0, name
        assert arm["perm_p_min"] > 0.05, f"{name}: 零假设下出现了假显著"
        assert arm["perm_p_max"] <= 1.0


def test_mae_under_the_null_is_set_by_the_declared_stop_not_by_the_market():
    """**核心校准结论**：MAE 的取值由声明的止损档决定，不由策略决定。

    裸奔臂全部超出容忍值（止损位 = 强平位 = 0.196）；0.5 档臂几乎全部**恰好**
    停在 0.098 = 0.5 x (1/5 - 0.004)。同一个随机策略、同一份行情，只因为包装
    不同就从"全红"变成"几乎全绿" —— 这道门量的是规格里已经写着的那个数。
    这就是 v2.28 把它降为纯披露的经验依据（算术依据见 `prereg_feasibility`）。
    """
    doc = _run()
    naked = doc["arms"]["stop_fraction_1.0"]
    stopped = doc["arms"]["stop_fraction_0.5"]
    assert naked["gate_3_mae_pass_rate"] == 0.0
    assert naked["mae_range"][0] > 0.10
    assert stopped["gate_3_mae_pass_rate"] > naked["gate_3_mae_pass_rate"]
    assert stopped["mae_range"][0] == pytest.approx(0.098)


def test_the_only_way_a_stopped_arm_fails_mae_is_a_single_gap_overshoot():
    """0.5 档臂偶尔失败，靠的是**一根跳空**把 MAE 顶过 10%，不是策略变差了。

    合成宇宙的跳空按真实语料标定（M1 制品 wick_library：29 币里只有 SHIB 的
    10.07% 越过 10%）。所以这里失败的 rep 数很少，且失败时 MAE 只微微越线 ——
    0.07 个百分点、一根 bar，决定一整次 look。这正是"存在性聚合子"的问题形态。
    """
    doc = _run()
    stopped = doc["arms"]["stop_fraction_0.5"]
    failed = [r for r in stopped["reps"] if not r["gate_3_mae_passed"]]
    for rep in failed:
        assert 0.10 < rep["gate_3_mae_underlying"] < 0.13, (
            "越线幅度应当很小；若很大说明跳空标定偏离了真实普查"
        )
    assert stopped["mae_range"][1] < 0.13


def test_calibration_universe_reproduces_the_real_gap_census_shape():
    """守卫：合成宇宙的跳空必须与真实普查同形，否则校准结论不可引用。

    真实（M1 制品 wick_library，29 币 / 2022-02~2025-09）：逐币最差 1h 跳空
    绝大多数 0.5%~2%，唯一越过 10% 的是 SHIB 的 10.07%。第一版校准的 `open`
    直接钉在前一根 `close` 上 —— 完全没有跳空，于是放大冲击门恒过、MAE 永远
    精确停在止损位，结论偏乐观。这条测试就是为了不让那种情况再悄悄回来。
    """
    import numpy as np

    # 用**全尺寸**配置：稀有大跳空的期望个数约 1，小配置（4 币 x 4800 bar）里
    # 通常一个都不出现。校准正式跑的也是全尺寸，这里要钉的就是那份宇宙。
    universe = build_null_universe(NullUniverseConfig())
    worst_gaps = []
    for data in universe.values():
        o = data.ohlcv["open"].to_numpy()
        c = data.ohlcv["close"].to_numpy()
        ref = np.concatenate(([o[0]], c[:-1]))
        worst_gaps.append(
            max(np.clip((ref - o) / ref, 0.0, None).max(),
                np.clip((o - ref) / ref, 0.0, None).max())
        )
    worst_gaps.sort()
    # 幅度按真实标定：既要有 SHIB 形态的币，也要有"从没大跳空"的币
    assert worst_gaps[-1] > 0.05, "必须有一个 SHIB 形态的币，否则跳空路径测不到"
    assert worst_gaps[-1] < 0.20, "不能造出真实语料里不存在的巨型跳空"
    assert worst_gaps[0] < 0.02, "必须有从未大跳空的币，两种形态都要在"


def test_calibration_declares_its_zero_n_boundary():
    """校准必须自证不消耗 N、不读真实语料、不碰真实账本。

    在真实语料上跑空策略会产出真实市场的绩效分布，按本项目自己的计数规则
    （crypto_rejection_ledger 明文要求把只读诊断也计入试验次数）那就该计 N。
    """
    doc = _run()
    assert doc["data_source"] == "synthetic_deterministic"
    assert doc["reads_real_corpus"] is False
    assert doc["touches_real_ledger"] is False
    assert doc["n_ledger_consumed"] == 0
    # 覆盖边界必须写在制品里，不能只写在文档里
    assert "gate_4_orthogonality" in doc["gates_not_covered"]
    assert "gate_6_mechanism" in doc["gates_not_covered"]


def test_calibration_reports_the_thresholds_it_measured_against():
    """阈值进制品：将来有人调松了阈值，历史校准结论要能被认出是旧口径的。"""
    doc = _run()
    assert doc["thresholds"]["dsr_threshold"] == 0.95
    assert doc["thresholds"]["adverse_tolerance_underlying"] == 0.10
    assert doc["thresholds"]["edge_over_cost_min"] == 3.0
    assert doc["n_trials_used_for_dsr"] == 86


def test_arms_do_not_contaminate_each_other():
    """两条臂必须各自拿一份干净数据：执行层是**就地**改事件的。

    `apply_stop_execution` / `apply_unstopped_liquidation_execution` 都在原地
    截断 `exit_ts`。若两臂共享同一份 SymbolData 与事件，第二臂量到的就是第一臂
    截断后的路径——那种污染会静默地让校准结论变好看。
    """
    doc = _run()
    naked = doc["arms"]["stop_fraction_1.0"]["reps"]
    stopped = doc["arms"]["stop_fraction_0.5"]["reps"]
    assert [r["n_events"] for r in naked] == [r["n_events"] for r in stopped]
    # 同样的随机时点、不同的止损档 -> 净收益必须不同（止损真的生效了）
    assert any(
        n["avg_net_margin_ret"] != s["avg_net_margin_ret"]
        for n, s in zip(naked, stopped)
    )
