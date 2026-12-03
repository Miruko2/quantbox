# -*- coding: utf-8 -*-
"""截面篮子专项：门 3 的两个冲击场景 + 门 7 的平移分辨率 fail-closed（v2.16）。

这批测试的由来是 `V2_MINER_NEXT_SESSION.md` §3 的口径复核，逐条钉住复核中发现的
两件事：

1. 门 3 场景 1（`max(leg)/n_legs`）的门槛随腿数**线性变松**，5x 下每边 3 腿要求
   单腿 118% 的放大后不利幅度--语料物理上限之外。实测印证：批次 3 的 1 腿候选
   281/306 死在这道门，批次 4/5 的 3 腿候选零死亡。那不是分散化奏效，是门槛越过了
   上限。所以补了场景 2（全史同一小时的真实共动），两个场景任一判死即判死。
2. 门 7 篮子版只有**一个**全局平移量，可取值数由最短历史的腿决定；原守卫（每币
   >= 3 个 block）下零分布可以合法塌缩成 2 个点重复 200 次，而报告照旧写
   `n_permutations=200`。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbox.research.v2_execution_shell import (
    BacktestConfig,
    BasketEvent,
    BasketLeg,
    ExecutionShellError,
    SymbolData,
)
from quantbox.research.v2_layer2_gates import (
    MechanismTestResult,
    ShuffleTestConfig,
    block_shuffle_test_baskets,
    block_shuffle_test_baskets_per_side,
)
from quantbox.research.v2_survival_gates import (
    SurvivalConfig,
    empirical_joint_shock_loss,
    run_basket_survival_gates,
)

START = pd.Timestamp("2024-01-01", tz="UTC")


def _sym(
    symbol: str,
    n: int = 800,
    *,
    shock_at: int | None = None,
    shock_dir: int = -1,
    shock_size: float = 0.0,
) -> SymbolData:
    """平价 1h 序列，可在指定 bar 注入一次**永久**台阶式跳空。

    `shock_dir=-1` 表示该 bar 暴跌（伤多头），`+1` 表示暴涨（伤空头）。
    刻意用台阶而不是尖峰：尖峰会在下一根 bar 造出一个反向跳空（价格弹回），
    那是第二个冲击事件，会让「共同暴跌应完全抵消」这类断言测到错误的东西。
    """
    idx = pd.date_range(START, periods=n, freq="1h")
    level = np.full(n, 100.0)
    if shock_at is not None and shock_size > 0:
        level[shock_at:] = 100.0 * (1.0 + shock_dir * shock_size)
    # 跳空口径：开盘直接越过前收（止损挡不住的那一类），盘内无额外插针
    open_ = level.copy()
    close = level.copy()
    high = level.copy()
    low = level.copy()
    ohlcv = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": np.full(n, 1.0)},
        index=idx,
    )
    funding = pd.DataFrame(
        {"rate": np.zeros(n // 8)},
        index=pd.date_range(START, periods=n // 8, freq="8h"),
    )
    return SymbolData(symbol=symbol, ohlcv=ohlcv, funding=funding, gap_intervals=[])


def _basket(pairs: list[tuple[str, int]], *, hold: int = 72) -> BasketEvent:
    return BasketEvent(
        entry_ts=START + pd.Timedelta(hours=200),
        exit_ts=START + pd.Timedelta(hours=200 + hold),
        legs=[BasketLeg(symbol=s, direction=d, entry_price=100.0, exit_price=100.0)
              for s, d in pairs],
        exit_reason="rebalance",
    )


# --- 场景 2 本身的口径 ---


def test_common_crash_cancels_in_the_empirical_joint_scenario():
    """共同暴跌不该在市场中性篮子里留下亏损--空腿的盈利必须如实抵消多腿的亏损。

    这是 v2.15 那版联合形状（全腿各自史上最惨）306/306 全灭的根源：把有利侧
    clip 成 0，等于凭空制造出「多空同时亏」的场面。
    """
    data = {
        "AAA": _sym("AAA", shock_at=400, shock_dir=-1, shock_size=0.30),
        "BBB": _sym("BBB", shock_at=400, shock_dir=-1, shock_size=0.30),
    }
    legs = _basket([("AAA", 1), ("BBB", -1)]).legs
    out = empirical_joint_shock_loss(legs, data, SurvivalConfig())
    assert out.gap == pytest.approx(0.0, abs=1e-9), "同向暴跌应完全抵消"
    assert out.close == pytest.approx(0.0, abs=1e-9)


def test_dispersion_shock_is_measured_in_the_empirical_joint_scenario():
    """真离散事件（多腿跌、空腿涨）必须留下亏损，且按不利侧的 k 倍放大。"""
    data = {
        "AAA": _sym("AAA", shock_at=400, shock_dir=-1, shock_size=0.20),
        "BBB": _sym("BBB", shock_at=400, shock_dir=+1, shock_size=0.20),
    }
    legs = _basket([("AAA", 1), ("BBB", -1)]).legs
    out = empirical_joint_shock_loss(legs, data, SurvivalConfig())
    # 两腿各 -20%，山寨档 k=1.5 -> 单腿 -30%，均值 -30% -> 亏损 0.30
    assert out.gap == pytest.approx(0.30, rel=1e-6)
    assert out.close == pytest.approx(0.30, rel=1e-6)
    assert out.worst_ts.startswith("2024-01-17"), "应指出时点，便于人工核对"


@pytest.mark.parametrize("size", [0.10, 0.30, 0.60])
def test_amplification_is_symmetric_so_common_moves_never_fabricate_loss(size):
    """对称放大：**任何**幅度的共同行情都恰好抵消，不留残差。

    这条是施工中被测试纠正的设计。最初只放大不利侧（想着「不该放大对冲收益」），
    结果共同暴跌会留下 `size x (k-1)/2` 的亏损--30% 共同暴跌在 k=1.5 下留 7.5%，
    5x 下是 37.5% 保证金，而它纯粹来自放大口径的不对称，不对应任何历史形态。
    `k` 的语义是「同一事件更猛 k 倍」，共同分量必须照旧抵消。
    """
    data = {
        "AAA": _sym("AAA", shock_at=400, shock_dir=-1, shock_size=size),
        "BBB": _sym("BBB", shock_at=400, shock_dir=-1, shock_size=size),
    }
    hedged = _basket([("AAA", 1), ("BBB", -1)]).legs
    out = empirical_joint_shock_loss(hedged, data, SurvivalConfig())
    assert out.close == pytest.approx(0.0, abs=1e-9)

    # 同侧两腿（都做多、都跌）则是真亏，且按 k 放大
    same_side = _basket([("AAA", 1), ("BBB", 1)]).legs
    out_same = empirical_joint_shock_loss(same_side, data, SurvivalConfig())
    assert out_same.close == pytest.approx(1.5 * size, rel=1e-6)


def test_joint_scenario_needs_all_legs_present():
    """缺一腿则整篮不可测量：不拿部分腿凑近似（与门 6 篮子条件变量同口径）。"""
    data = {"AAA": _sym("AAA", shock_at=400, shock_dir=-1, shock_size=0.30)}
    legs = _basket([("AAA", 1), ("MISSING", -1)]).legs
    out = empirical_joint_shock_loss(legs, data, SurvivalConfig())
    assert out.measurable is False
    assert (out.gap, out.close, out.worst_ts) == (0.0, 0.0, "")


def test_intrabar_extremes_are_disclosed_but_never_judged():
    """核心纪律：各腿盘内极值不同时发生，只能当上界披露，不能进判定。

    实测证据（2025-10-10 21:00 真实瀑布）：各币 low 打到 -53%~-67% 而 close 只
    -11%~-17%。对多腿取 low、空腿取 high 得到组合 -35.6%，同时刻收盘约 +0.5%。
    这里用合成数据复现同一形态：共同插针 + 收盘几乎不动。
    """
    idx = pd.date_range(START, periods=400, freq="1h")
    data = {}
    for s in ("AAA", "BBB"):
        px = np.full(400, 100.0)
        low = px.copy()
        high = px.copy()
        low[300] = 40.0     # 两个币在同一小时同时插针 -60%，收盘回到 100
        high[300] = 100.0
        data[s] = SymbolData(
            symbol=s,
            ohlcv=pd.DataFrame(
                {"open": px, "high": high, "low": low, "close": px,
                 "volume": np.ones(400)},
                index=idx,
            ),
            funding=pd.DataFrame(
                {"rate": np.zeros(50)},
                index=pd.date_range(START, periods=50, freq="8h"),
            ),
            gap_intervals=[],
        )
    legs = _basket([("AAA", 1), ("BBB", -1)]).legs
    out = empirical_joint_shock_loss(legs, data, SurvivalConfig())
    # 判定量：同时刻快照上共同插针完全抵消
    assert out.gap == pytest.approx(0.0, abs=1e-9)
    assert out.close == pytest.approx(0.0, abs=1e-9)
    # 上界：多腿吃 low(-60%)、空腿吃 high(0%) -> 均值 -30%，放大 1.5 -> 0.45
    assert out.intrabar_bound == pytest.approx(0.45, rel=1e-6)


def test_joint_scenario_caches_by_leg_configuration():
    """结果只取决于腿配置（币 + 方向），与事件窗口无关 -> 可按腿集缓存。"""
    data = {
        "AAA": _sym("AAA", shock_at=400, shock_dir=-1, shock_size=0.20),
        "BBB": _sym("BBB", shock_at=400, shock_dir=+1, shock_size=0.20),
    }
    cache: dict = {}
    a = empirical_joint_shock_loss(_basket([("AAA", 1), ("BBB", -1)]).legs,
                                  data, SurvivalConfig(), cache)
    b = empirical_joint_shock_loss(_basket([("AAA", 1), ("BBB", -1)], hold=24).legs,
                                  data, SurvivalConfig(), cache)
    assert a == b
    assert len(cache) == 1


# --- 两个场景在门 3 里的协作 ---


def test_single_leg_scenario_reports_its_own_reachability():
    """场景 1 不可达时必须自报 `binding=false`，不能让人把它读成「抗冲击」。"""
    data = {f"S{i}": _sym(f"S{i}") for i in range(6)}
    baskets = [_basket([(f"S{i}", 1 if i < 3 else -1) for i in range(6)])]
    out = run_basket_survival_gates(
        baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        stop_fraction=None, config=SurvivalConfig(),
    )
    single = out["shock"]["single_leg_scenario"]
    # 6 腿 x liq_dist(0.196) = 1.176：语料里不可能有 118% 的放大后不利幅度
    assert single["threshold_on_worst_leg"] == pytest.approx(6 * (1 / 5 - 0.004))
    assert single["binding"] is False
    assert single["headroom"] > 0


def test_empirical_joint_scenario_can_kill_a_basket_that_single_leg_lets_through():
    """本轮复核的核心结论：场景 2 咬得到场景 1 放过的多腿篮子。"""
    # 3 多腿各暴跌 12%、3 空腿各暴涨 12%（同一小时）-> 离散撕裂
    data = {}
    for i in range(6):
        data[f"S{i}"] = _sym(
            f"S{i}", shock_at=400, shock_dir=-1 if i < 3 else +1, shock_size=0.12
        )
    baskets = [_basket([(f"S{i}", 1 if i < 3 else -1) for i in range(6)])]
    out = run_basket_survival_gates(
        baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        stop_fraction=None, config=SurvivalConfig(),
    )
    shock = out["shock"]
    # 单腿口径：最惨腿 0.12*1.5=0.18，除以 6 腿 = 0.03 << 0.196 -> 放过
    assert shock["single_leg_scenario"]["dead_baskets"] == 0
    # 经验联合口径：各腿同时 -18%，均值 -18%；0.18 < 0.196 -> 还差一点
    assert shock["empirical_joint_scenario"][
        "worst_joint_close_loss"
    ] == pytest.approx(0.18, rel=1e-6)

    # 把冲击调到 14% -> 联合亏损 0.21 >= 0.196 -> 场景 2 判死，场景 1 仍放过
    data2 = {}
    for i in range(6):
        data2[f"S{i}"] = _sym(
            f"S{i}", shock_at=400, shock_dir=-1 if i < 3 else +1, shock_size=0.14
        )
    out2 = run_basket_survival_gates(
        baskets, data2, leverage=5.0, backtest_config=BacktestConfig(),
        stop_fraction=None, config=SurvivalConfig(),
    )
    assert out2["shock"]["single_leg_scenario"]["dead_baskets"] == 0
    assert out2["shock"]["empirical_joint_scenario"]["dead_baskets"] == 1
    assert out2["shock"]["dead_baskets"] == 1
    # 旧的存在性口径仍作为披露保留（供历史制品复算）
    assert "AMPLIFIED_SHOCK_LIQUIDATION" in (
        out2["shock"]["legacy_existence_blocker"] or ""
    )
    # v2.29 起门的判定走压力 edge：有死亡 -> 本门咬人 -> 该篮子被拒
    assert out2["shock"]["stress_edge"]["binding"] is True
    assert "AMPLIFIED_SHOCK_STRESS_EDGE_BELOW" in (out2["shock"]["blocker"] or "")


def test_single_leg_scenario_still_bites_at_one_leg_per_side():
    """守卫：新增场景不得削弱场景 1--每边 1 腿时它必须照旧咬人（批次 3 的形态）。"""
    data = {
        "AAA": _sym("AAA", shock_at=400, shock_dir=-1, shock_size=0.30),
        "BBB": _sym("BBB"),
    }
    baskets = [_basket([("AAA", 1), ("BBB", -1)])]
    out = run_basket_survival_gates(
        baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        stop_fraction=None, config=SurvivalConfig(),
    )
    # 最惨腿 0.30*1.5 = 0.45，除以 2 腿 = 0.225 >= 0.196 -> 判死
    assert out["shock"]["single_leg_scenario"]["dead_baskets"] == 1
    assert out["shock"]["single_leg_scenario"]["binding"] is True


def test_quiet_corpus_passes_both_scenarios():
    """守卫：平静语料不得被任一场景误杀（否则新场景就是另一把 306/306 的尺）。"""
    data = {f"S{i}": _sym(f"S{i}") for i in range(6)}
    baskets = [_basket([(f"S{i}", 1 if i < 3 else -1) for i in range(6)])]
    out = run_basket_survival_gates(
        baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        stop_fraction=None, config=SurvivalConfig(),
    )
    assert out["shock"]["dead_baskets"] == 0
    assert out["shock"]["passed"] is True


def test_mae_judges_the_close_path_and_only_discloses_the_intrabar_bound():
    """MAE 判定量 = 同时刻收盘路径；low/high 上界只披露（v2.16）。

    这是本轮最有后果的一条：批次 4/5 的截面候选被 MAE=0.174 判死，而那个数用的是
    「各腿同时触及自身盘内极值」的上界。同一个函数里强平/止损判定走的却是同时刻
    收盘路径，理由是「不用最坏情形冒充成交」--两把尺不能并存。
    """
    data = {f"S{i}": _sym(f"S{i}") for i in range(4)}
    baskets = [_basket([(f"S{i}", 1 if i < 2 else -1) for i in range(4)])]
    # 上界很大但收盘路径干净：应通过，且上界如实出现在审计里
    for ev in baskets:
        ev.worst_joint_adverse = -0.42
        ev.worst_close_path_adverse = -0.01
    out = run_basket_survival_gates(
        baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        config=SurvivalConfig(),
    )
    assert out["mae"]["judged_shape"] == "simultaneous_close_path"
    assert out["mae"]["max_mae_underlying"] == pytest.approx(0.01)
    assert out["mae"]["disclosed_intrabar_bound"] == pytest.approx(0.42)
    assert out["mae"]["passed"] is True

    # 反向守卫：收盘路径本身超容忍值时必须照旧判死
    for ev in baskets:
        ev.worst_close_path_adverse = -0.25
    out2 = run_basket_survival_gates(
        baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        config=SurvivalConfig(),
    )
    assert out2["mae"]["passed"] is False
    assert "MAX_ADVERSE_EXCURSION" in (out2["mae"]["blocker"] or "")


# --- 门 7 的平移分辨率 ---


def _shuffle_inputs(n_bars: int, n_baskets: int = 4):
    rng = np.random.default_rng(11)
    data = {}
    for s in ("AAA", "BBB"):
        idx = pd.date_range(START, periods=n_bars, freq="1h")
        px = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.005, n_bars))
        data[s] = SymbolData(
            symbol=s,
            ohlcv=pd.DataFrame(
                {"open": px, "high": px * 1.001, "low": px * 0.999, "close": px,
                 "volume": np.ones(n_bars)},
                index=idx,
            ),
            funding=pd.DataFrame(
                {"rate": np.zeros(n_bars // 8)},
                index=pd.date_range(START, periods=n_bars // 8, freq="8h"),
            ),
            gap_intervals=[],
        )
    baskets = []
    for b in range(n_baskets):
        entry = START + pd.Timedelta(hours=100 + b * 72)
        baskets.append(BasketEvent(
            entry_ts=entry, exit_ts=entry + pd.Timedelta(hours=72),
            legs=[
                BasketLeg(symbol="AAA", direction=1,
                          entry_price=float(data["AAA"].ohlcv["close"].iloc[0]),
                          exit_price=float(data["AAA"].ohlcv["close"].iloc[10])),
                BasketLeg(symbol="BBB", direction=-1,
                          entry_price=float(data["BBB"].ohlcv["close"].iloc[0]),
                          exit_price=float(data["BBB"].ohlcv["close"].iloc[10])),
            ],
            exit_reason="rebalance",
        ))
    return data, baskets


def test_shuffle_refuses_when_distinct_shifts_are_too_few():
    """可取平移量少于排列数 -> 拒绝给判定，而不是报一个被量化的 perm_p。

    原守卫只要求每币 >= 3 个 block：那时 k 只有 2 个取值，200 次排列的零分布
    会塌缩成 2 个点，而 `perm_p` 仍被报到六位小数、恰好落在 α 附近。
    """
    data, baskets = _shuffle_inputs(n_bars=600)  # 600h/24 = 25 blocks -> 24 个取值
    with pytest.raises(ExecutionShellError, match="distinct global shifts"):
        block_shuffle_test_baskets(
            0.01, baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
            config=ShuffleTestConfig(n_permutations=200),
        )


def test_shuffle_reports_its_shift_resolution():
    """通过时也要把平移分辨率如实报进审计（读 perm_p 的人得看得见粒度）。"""
    data, baskets = _shuffle_inputs(n_bars=6000)  # 250 blocks -> 249 个取值
    res = block_shuffle_test_baskets(
        0.01, baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        config=ShuffleTestConfig(n_permutations=200),
    )
    assert res.shift_scope == "global_per_permutation"
    assert res.distinct_shifts_available == 249
    assert 0 < res.distinct_shifts_drawn <= 200
    assert res.n_permutations == 200


def test_shift_resolution_reaches_the_audit_artifact():
    """守卫：分辨率字段必须真的落进审计制品。

    实测踩到过：字段加在 `ShuffleTestResult` 上了，但 `gates_to_audit_json` 是逐
    字段手抄的，所以在真实批次的审计里三项全是 None--披露没有到达读者手里，
    等于没做。这个守卫比「我记得加过」可靠。
    """
    from quantbox.research.v2_layer2_gates import gates_to_audit_json

    data, baskets = _shuffle_inputs(n_bars=6000)
    shuffle = block_shuffle_test_baskets(
        0.01, baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        config=ShuffleTestConfig(n_permutations=200),
    )
    mech = MechanismTestResult(
        check_method="edge_increases_in_entry_abs_z", n_events=0, bin_edges=[],
        bin_mean_nets=[], top_bottom_contrast=0.0, contrast_ci_low=0.0,
        contrast_ci_high=0.0, spearman=0.0, passed=True, blocker=None,
    )
    doc = gates_to_audit_json(
        {
            "spec_id": "x",
            "hunting_ground": "cross_sectional_structure",
            "symbols": ["AAA", "BBB"],
            "backtest_window": {"start": "2024-01-01", "end": "2024-06-01"},
            "entry_rule": {"rebalance_hours": 72, "basket_size": 1},
            "falsifiable_prediction": {
                "check_method": "edge_increases_in_entry_abs_z", "statement": "s",
            },
        },
        backtest_summary={}, backtest_blockers=[], shuffle=shuffle,
        mechanism=mech, load_reports=[], code_commit="test",
    )
    g7 = doc["gate_7_shuffle"]
    assert g7["shift_scope"] == "global_per_permutation"
    assert g7["distinct_shifts_available"] == 249
    assert 0 < g7["distinct_shifts_drawn"] <= 200
    assert "gate_7_per_side_disclosure" not in doc


def test_per_side_shuffle_is_disclosure_only():
    """按边平移是另一个零假设：shift_scope=per_side，不改全局判定字段。"""
    data, baskets = _shuffle_inputs(n_bars=6000)
    global_res = block_shuffle_test_baskets(
        0.01, baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        config=ShuffleTestConfig(n_permutations=200),
    )
    per_side = block_shuffle_test_baskets_per_side(
        0.01, baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        config=ShuffleTestConfig(n_permutations=200),
    )
    assert per_side.shift_scope == "per_side"
    assert per_side.distinct_shifts_available == 249 * 249
    assert per_side.n_permutations == 200
    assert global_res.shift_scope == "global_per_permutation"

    from quantbox.research.v2_layer2_gates import gates_to_audit_json
    mech = MechanismTestResult(
        check_method="edge_increases_in_entry_abs_z", n_events=0, bin_edges=[],
        bin_mean_nets=[], top_bottom_contrast=0.0, contrast_ci_low=0.0,
        contrast_ci_high=0.0, spearman=0.0, passed=True, blocker=None,
    )
    disclosure = {
        "shift_scope": per_side.shift_scope,
        "perm_p_value": per_side.perm_p_value,
        "note": "并列披露，判定仍用全局平移（提案 §40.3）",
    }
    doc = gates_to_audit_json(
        {
            "spec_id": "x",
            "hunting_ground": "cross_sectional_structure",
            "symbols": ["AAA", "BBB"],
            "backtest_window": {"start": "2024-01-01", "end": "2024-06-01"},
            "entry_rule": {"rebalance_hours": 72, "basket_size": 1},
            "falsifiable_prediction": {
                "check_method": "edge_increases_in_entry_abs_z", "statement": "s",
            },
        },
        backtest_summary={}, backtest_blockers=[], shuffle=global_res,
        mechanism=mech, load_reports=[], code_commit="test",
        per_side_disclosure=disclosure,
    )
    assert doc["gate_7_shuffle"]["shift_scope"] == "global_per_permutation"
    assert doc["gate_7_shuffle"]["passed"] == global_res.passed
    assert doc["gate_7_shuffle"]["blocker"] == global_res.blocker
    assert doc["gate_7_per_side_disclosure"]["shift_scope"] == "per_side"
    assert doc["gate_7_per_side_disclosure"]["note"].startswith("并列披露")


def test_per_side_shuffle_refuses_when_pairs_are_too_few():
    short, baskets_short = _shuffle_inputs(n_bars=96)  # 4 blocks -> 3x3=9
    with pytest.raises(ExecutionShellError, match="per-side shift pairs"):
        block_shuffle_test_baskets_per_side(
            0.01, baskets_short, short, leverage=5.0, backtest_config=BacktestConfig(),
            config=ShuffleTestConfig(n_permutations=200),
        )


def test_shuffle_range_ignores_unused_universe_members():
    """未被选中的宇宙成员不该压窄零分布（原实现对所有币取 min）。"""
    data, baskets = _shuffle_inputs(n_bars=6000)
    # 加一个历史很短、且从未进过腿的币
    short = _sym("SHORT", n=200)
    data["SHORT"] = short
    res = block_shuffle_test_baskets(
        0.01, baskets, data, leverage=5.0, backtest_config=BacktestConfig(),
        config=ShuffleTestConfig(n_permutations=200),
    )
    assert res.distinct_shifts_available == 249, "未用到的币不得影响平移范围"


# --- funding 空洞：装载与窗口校验必须同源（v2.16 实测漏口） ---


class TestFundingGapAppliesToCrossSectional:
    """截面模板声明 `["ohlcv_1h","basis_1h"]`，但持仓必然付 funding。

    v2.15 只把**装载**改成无条件（理由：按 data_inputs 决定装载会让 funding 静默
    按 0 结算 -> 成本低估 -> 门 1 放水），而**窗口校验**仍条件在 data_inputs 上。
    三段拼起来是一条免费通道：规格闸不查空洞 + 篮子信号生成当时无空洞 fail-closed
    + `settle_funding` 在空洞里 mask 选不到行、静默返回 0。
    净效果：窗口整段放进 2025-09-07~2026-04-07 那个空洞 -> funding 成本按 0 算。
    而那正是最新几个币（KAITO/HYPE/PARTI）唯一有数据的区间，鼓励更宽币集时
    矿机会被**推向**这个洞。
    """

    @staticmethod
    def _sectional_spec(start: str, end: str) -> dict:
        return {
            "spec_id": "t",
            "created_at": "2026-08-16T00:00:00+00:00",
            "hunting_ground": "cross_sectional_structure",
            "symbols": sorted(
                ["BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "LINK", "AVAX"]
            ),
            "entry_rule": {
                "data_inputs": ["ohlcv_1h", "basis_1h"],
                "description": "rank by own-history expanding z of mark_basis_bps",
                "rebalance_hours": 72,
                "basket_size": 1,
                "leverage": 5,
            },
            "exit_rule": {"description": "rebalance"},
            "cost_assumption": {
                "taker_bps": 5, "slippage_bps": 5, "funding": "settled_per_8h",
            },
            "economic_mechanism": "basis tension mean reversion across coins",
            "falsifiable_prediction": {
                "check_method": "edge_increases_in_entry_abs_z",
                "statement": "edge is stronger in the top tercile of entry |z|",
            },
            "orthogonality_claim": "ranking key is own-history basis z, not price",
            "backtest_window": {"start": start, "end": end},
        }

    def test_window_inside_the_gap_is_now_rejected(self):
        from quantbox.research.candidate_spec_v2 import validate_candidate_spec

        # 整段落在第二个空洞（2025-09-07T16 ~ 2026-04-07T08）里
        bad = self._sectional_spec("2025-10-01", "2026-03-01")
        errors = validate_candidate_spec(bad)
        assert any("funding gap" in e for e in errors), errors

    def test_clean_window_still_passes(self):
        """守卫：本修复不得把合法窗口也拦掉（截面族目前全部用这类窗口）。"""
        from quantbox.research.candidate_spec_v2 import validate_candidate_spec

        ok = self._sectional_spec("2023-01-01", "2025-09-06")
        assert validate_candidate_spec(ok) == []

    def test_funding_predicate_is_shared_by_gate_and_shell(self):
        """判据单一真相：执行壳的 `needs_funding` 必须就是规格闸用的那一个。

        v2.16 之前执行壳本地写死 `needs_funding = True`、规格闸另按 data_inputs
        判断，两处漂移正是漏口的成因。这里钉住「同源」而不是「值恰好相等」。
        """
        import inspect

        from quantbox.research import v2_execution_shell as shell
        from quantbox.research.candidate_spec_v2 import evaluation_consumes_funding

        # 2026-09-28：装载实现移进 `_prepare_inputs`（历史入口与验证窗口入口共用），
        # 两个公开入口都只委托给它--同源要求照旧落在那唯一一份实现上。
        src = inspect.getsource(shell._prepare_inputs)
        assert "evaluation_consumes_funding(spec)" in src
        assert 'needs_funding = "funding" in' not in src
        for entry in (shell.prepare_backtest_inputs, shell.prepare_validation_window_inputs):
            assert "_prepare_inputs(" in inspect.getsource(entry)

        # 谓词本身的两个方向
        sectional = self._sectional_spec("2023-01-01", "2025-09-06")
        assert evaluation_consumes_funding(sectional) is True
        no_funding = {
            "hunting_ground": "price_momentum_low_priority",
            "entry_rule": {"data_inputs": ["ohlcv_1h"]},
        }
        assert evaluation_consumes_funding(no_funding) is False

    def test_rebalance_points_inside_a_gap_are_dropped(self):
        """纵深防御：逐次调仓也要剔除空洞时点（窗口与空洞部分相交时靠这一层）。"""
        from quantbox.research.v2_execution_shell import (
            generate_basis_dispersion_signals,
        )

        # basis z 热身 60 天（1440 bar）；空洞放在热身之后才测得到剔除行为
        n = 3000
        idx = pd.date_range(START, periods=n, freq="1h")
        gap = (START + pd.Timedelta(hours=2000), START + pd.Timedelta(hours=2500))
        data = {}
        rng = np.random.default_rng(3)
        for i in range(8):
            px = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.004, n))
            basis = pd.DataFrame(
                {"mark_basis_bps": rng.normal(i, 5.0, n)}, index=idx
            )
            data[f"S{i}"] = SymbolData(
                symbol=f"S{i}",
                ohlcv=pd.DataFrame(
                    {"open": px, "high": px, "low": px, "close": px,
                     "volume": np.ones(n)},
                    index=idx,
                ),
                funding=pd.DataFrame(
                    {"rate": np.zeros(n // 8)},
                    index=pd.date_range(START, periods=n // 8, freq="8h"),
                ),
                gap_intervals=[gap],
                basis=basis,
            )
        events = generate_basis_dispersion_signals(
            data, rebalance_hours=24, basket_size=1
        )
        assert events, "空洞之外应当仍有篮子"
        for ev in events:
            assert not (gap[0] < ev.entry_ts < gap[1]), f"{ev.entry_ts} 落在空洞里"
            assert not (gap[0] < ev.exit_ts < gap[1]), f"{ev.exit_ts} 落在空洞里"


# --- 宪章公开的门算法数字必须与代码常量同源（v2.16） ---


class TestConstitutionClaimsMatchTheCode:
    """宪章把门 3 / 门 5 / 门 7 的算法当**规则**公开了，那它就必须是真的。

    宪章原话：「这几条是门的算法本身，公开它是为了让你不必烧一次试验去猜规则」。
    一条错的规则比缺的规则更糟——矿机会照着它算，然后白烧 N。所以这里逐条把宪章
    里的数字与代码常量钉在一起，任何一侧漂移都硬失败。
    """

    @staticmethod
    def _text() -> str:
        from pathlib import Path

        return Path("configs/miner_constitution.md").read_text(encoding="utf-8")

    def test_single_leg_thresholds_quoted_in_the_constitution(self):
        cfg = BacktestConfig()
        liq = 1.0 / cfg.leverage - cfg.liquidation_buffer
        text = self._text()
        assert f"{round(2 * liq * 100)}%" == "39%"
        assert f"{round(6 * liq * 100)}%" == "118%"
        assert "每边 1 腿要单腿 39%" in text
        assert "每边 3 腿要 118%" in text

    def test_stop_one_really_gives_zero_protection(self):
        """宪章说 `stop_fraction=1.0` 在门 3 里等于零保护——用判定阶梯本身验证。"""
        from quantbox.research.v2_survival_gates import _basket_shock_verdict

        cfg = BacktestConfig()
        liq = 1.0 / cfg.leverage - cfg.liquidation_buffer
        share = SurvivalConfig().stop_slippage_share
        # 恰好触及止损位（= 强平距离）时就已经判死，且再往上任何过冲都判死
        for total in (liq, liq * 1.001, liq * 2):
            dead, triggered = _basket_shock_verdict(
                0.0, total, liq_dist=liq, stop_dist=1.0 * liq, slippage_share=share,
            )
            assert dead is True and triggered is True
        # 反面：0.5 档确实提供真实空间（同一个 total 下不判死）
        dead_half, _ = _basket_shock_verdict(
            0.0, 0.6 * liq, liq_dist=liq, stop_dist=0.5 * liq, slippage_share=share,
        )
        assert dead_half is False, "0.5 档必须真的改变生存判定，否则宪章那条是错的"
        assert "在门 3 里等于零保护" in self._text()

    def test_window_length_floor_matches_the_shuffle_config(self):
        """宪章的「窗口长度 >= 201 天」必须由门 7 的排列数与块长推出来。"""
        c = ShuffleTestConfig()
        # 需要 min_blocks - 1 >= n_permutations -> min_blocks >= n+1
        need_days = (c.n_permutations + 1) * c.block_hours / 24
        assert need_days == 201.0
        assert "窗口长度 >= 201 天" in self._text()

    def test_min_baskets_floor_matches_gate_5(self):
        assert BacktestConfig().min_trades == 60
        assert "非重叠篮子数 >= 60" in self._text()

    def test_funding_gap_rule_covers_cross_sectional(self):
        """宪章必须说明空洞约束按「持仓要不要付资金费」判，不按 data_inputs 判。"""
        text = self._text()
        assert "评估会消耗 funding" in text
        assert "cross_sectional_structure" in text

    def test_template_three_claims_match_the_code(self):
        """模板三（异常波动截面）宪章里写的档位/币集下界/数据依赖必须与代码一致，
        且它真的走篮子路径（受 funding 空洞约束、层②按篮子口径判）。"""
        from quantbox.research.candidate_spec_v2 import (
            BASKET_HUNTING_GROUNDS,
            CROSS_SECTIONAL_MIN_SYMBOLS,
            CROSS_SECTIONAL_TEMPLATE_TIERS,
            evaluation_consumes_funding,
        )
        from quantbox.research.v2_execution_shell import (
            BASKET_SIZE_TIERS,
            REBALANCE_HOURS_TIERS,
            VOL_LOOKBACK_BARS,
            VOL_Z_WARMUP_BARS,
        )

        text = self._text()
        assert "cross_sectional_abnormal_vol" in text
        assert "7 天已实现波动" in text
        # 宪章报的档位 = 代码的结构档位（两个模板共享同一组旋钮；v2.22 加 168h）
        assert "24 / 48 / 72 / 168" in text
        assert 168 in REBALANCE_HOURS_TIERS
        assert 168.0 in CROSS_SECTIONAL_TEMPLATE_TIERS["rebalance_hours"]
        assert CROSS_SECTIONAL_TEMPLATE_TIERS["rebalance_hours"] == REBALANCE_HOURS_TIERS
        assert CROSS_SECTIONAL_TEMPLATE_TIERS["basket_size"] == BASKET_SIZE_TIERS
        assert CROSS_SECTIONAL_MIN_SYMBOLS == 8 and "至少 8 个" in text
        # 波动度量窗与 z 热身是冻结常量（不是矿机旋钮），宪章口径不得漂移
        assert VOL_LOOKBACK_BARS == 24 * 7
        assert VOL_Z_WARMUP_BARS == 24 * 60
        # 走篮子闭集 -> 评估消耗 funding -> 窗口压空洞会被规格闸拒
        assert "cross_sectional_abnormal_vol" in BASKET_HUNTING_GROUNDS
        assert evaluation_consumes_funding({
            "hunting_ground": "cross_sectional_abnormal_vol",
            "entry_rule": {"data_inputs": ["ohlcv_1h"]},
        }) is True

    def test_window_bounds_quoted_in_the_constitution_actually_pass_the_gate(self):
        """**宪章报出来的窗口边界必须真的能过规格闸。**

        v2.17 实测教训：我第一版把长段下界写成 `2022-02-26`，而空洞边界带时分秒
        （`2022-02-26T00:00:00`）、窗口按字符串比较，于是 `"2022-02-26" <
        "2022-02-26T00:00:00"` 成立 -> 那个日期**仍然算压空洞**，真正的下界是次日。
        一个错的边界值会让矿机每轮都撞、白烧生成额度，而它长得完全像对的。
        所以这条守卫直接把宪章里的数字喂给闸门跑一遍。
        """
        import re

        from quantbox.research.candidate_spec_v2 import (
            earliest_legal_window_start,
            validate_candidate_spec,
        )

        text = self._text()
        m = re.search(r"长段：`start >= (\d{4}-\d{2}-\d{2})`，`end <= "
                      r"(\d{4}-\d{2}-\d{2})`", text)
        assert m, "宪章里长段边界的写法变了，守卫需要同步"
        start, end = m.group(1), m.group(2)
        assert start == earliest_legal_window_start(), (
            f"宪章写的下界 {start} 与算出来的 {earliest_legal_window_start()} 不一致"
        )
        spec = TestCrossSectionalMeasurabilityIsCheckedAtTheGate._spec(start, end)
        assert validate_candidate_spec(spec) == [], (
            "宪章报出来的窗口边界过不了规格闸——矿机会照着它撞"
        )
        # 反面：下界往前挪一天必须真的被拒（否则这条守卫是空的）
        from datetime import date, timedelta

        earlier = (date.fromisoformat(start) - timedelta(days=1)).isoformat()
        assert any(
            "funding gap" in e
            for e in validate_candidate_spec(
                TestCrossSectionalMeasurabilityIsCheckedAtTheGate._spec(earlier, end)
            )
        )


# --- 规格闸对不可信 LLM 输出必须只「拒绝」、绝不「抛异常」（v2.17 实测） ---


class TestSpecGateNeverCrashesOnMalformedOutput:
    """真跑试运转时撞到的：模型把 `check_method` 写成对象 -> 闸门抛 TypeError。

    后果链比看起来严重：规格闸崩 -> 整批次崩 -> `batch_report.json` 写不出来
    -> 总止损的连击计数器（`collect_batch_outcomes` 读的就是那个文件）**看不见
    这一批** -> 「连续 3 批零幸存自动暂停」再次失效。这与 v2.14 修过的漏口是
    同一条链，只是触发点从「零幸存不注册」换成了「畸形输出崩批次」。
    """

    @staticmethod
    def _ok() -> dict:
        from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK

        import copy

        return copy.deepcopy(TRIAL_SPEC_OK)

    @pytest.mark.parametrize("field,bad", [
        ("hunting_ground", {"name": "funding_extreme_reversion"}),
        ("hunting_ground", 42),
        ("symbols", {"0": "BTC"}),
        ("symbols", "BTC"),
        ("entry_rule", "not an object"),
        ("exit_rule", ["list"]),
        ("economic_mechanism", {"text": "x"}),
        ("orthogonality_claim", 7),
    ])
    def test_wrong_types_become_errors_not_exceptions(self, field, bad):
        from quantbox.research.candidate_spec_v2 import validate_candidate_spec

        spec = self._ok()
        spec[field] = bad
        errors = validate_candidate_spec(spec)   # 不许抛
        assert any(field in e for e in errors), errors

    def test_check_method_as_object_is_rejected_not_crash(self):
        """实测那一例：`check_method` 是 dict -> `not in FROZEN_SET` 会抛。"""
        from quantbox.research.candidate_spec_v2 import validate_candidate_spec

        spec = self._ok()
        spec["falsifiable_prediction"] = {
            "statement": "edge is stronger at high |z|",
            "check_method": {"id": "edge_increases_in_entry_abs_z"},
        }
        errors = validate_candidate_spec(spec)
        assert any("check_method must be a string id" in e for e in errors), errors

    def test_batch_survives_a_spec_gate_crash(self, tmp_path):
        """纵深防御：即使闸门里冒出未预料的异常，批次也必须跑完并出报告。"""
        import json as _json

        from quantbox.research import candidate_spec_v2 as csv2
        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch

        spec = self._ok()
        spec.pop("spec_id", None)
        spec.pop("created_at", None)

        def _boom(_spec):
            raise RuntimeError("simulated unexpected gate failure")

        original = csv2.validate_candidate_spec
        import quantbox.research.v2_miner as miner_mod
        miner_mod.validate_candidate_spec = _boom
        try:
            cfg = MinerConfig(
                max_generations_per_batch=1, max_evaluations_per_batch=1,
                log_root=str(tmp_path / "log"),
                ledger_path=str(tmp_path / "ledger.json"),
            )
            report = run_batch(
                cfg,
                client=FakeMinerClient([_json.dumps(spec, ensure_ascii=False)]),
                dry_run=True,
            )
        finally:
            miner_mod.validate_candidate_spec = original

        # 批次没崩，报告出来了，且异常被如实记成一次规格闸拒绝
        assert report["counts"]["spec_gate_rejected"] == 1
        assert report["counts"]["evaluated"] == 0
        assert report["stop_reason"]


# --- 截面候选的可判定性前置条件必须拦在规格闸（不计 N），v2.17 实测 ---


class TestCrossSectionalMeasurabilityIsCheckedAtTheGate:
    """试运转真产出过 165 天的截面候选（窗口起点对齐到最新上市的币）。

    门 7 需要 >= 201 天才有足够互异平移量，否则**拒绝给判定**；这种候选进执行壳
    一定拿不到判决，**却照样烧一次 N**。确定性的前置条件必须拦在规格闸——与
    「允许注册但无模板」同一纪律（拦在闸门不计 N，拦在执行壳计 N）。
    """

    @staticmethod
    def _spec(start: str, end: str, rebalance: int = 72) -> dict:
        return {
            "spec_id": "t", "created_at": "2026-08-16T00:00:00+00:00",
            "hunting_ground": "cross_sectional_structure",
            "symbols": sorted(
                ["BTC", "ETH", "SOL", "ADA", "XRP", "DOGE", "LINK", "AVAX"]
            ),
            "entry_rule": {
                "data_inputs": ["ohlcv_1h", "basis_1h"],
                "description": "rank by own-history expanding z of mark_basis_bps",
                "rebalance_hours": rebalance, "basket_size": 2, "leverage": 5,
            },
            "exit_rule": {"description": "rebalance"},
            "cost_assumption": {
                "taker_bps": 5, "slippage_bps": 5, "funding": "settled_per_8h",
            },
            "economic_mechanism": "basis tension mean reversion across coins",
            "falsifiable_prediction": {
                "check_method": "edge_increases_in_entry_abs_z",
                "statement": "edge is stronger in the top tercile of entry |z|",
            },
            "orthogonality_claim": "ranking key is own-history basis z, not price",
            "backtest_window": {"start": start, "end": end},
        }

    def test_short_window_is_rejected_before_burning_a_trial(self):
        from quantbox.research.candidate_spec_v2 import validate_candidate_spec

        # 实测那一例：2025-03-26 ~ 2025-09-07 = 165 天
        errors = validate_candidate_spec(self._spec("2025-03-26", "2025-09-07"))
        assert any("gate 7 needs >=" in e for e in errors), errors

    def test_window_just_long_enough_passes(self):
        from quantbox.research.candidate_spec_v2 import validate_candidate_spec

        # 2024-12-11 ~ 2025-09-07 = 270 天（VIRTUAL 上市日起，21 个币可用）
        assert validate_candidate_spec(self._spec("2024-12-11", "2025-09-07")) == []

    def test_gate7_floor_subsumes_gate5_only_below_168h(self):
        """算术事实（v2.22 更新）：201 天门 7 下界在 24/48/72 档上自动满足门 5
        的 60 事件下界；**168h 档例外**——201 天只够 28 个篮子，门 5 变成更紧的
        约束（>= 420 天）。规格闸本来就两项都查：168h + 201 天窗口会被
        「篮子数不足」正确拒绝，不会白烧 N。把这个关系写成测试，免得下一位
        以为门 5 检查是死代码删掉。
        """
        from quantbox.research.candidate_spec_v2 import (
            CROSS_SECTIONAL_MIN_WINDOW_DAYS,
            CROSS_SECTIONAL_TEMPLATE_TIERS,
            MIN_INDEPENDENT_EVENTS,
            validate_candidate_spec,
        )

        for tier in CROSS_SECTIONAL_TEMPLATE_TIERS["rebalance_hours"]:
            n = int(CROSS_SECTIONAL_MIN_WINDOW_DAYS * 24 // tier)
            if tier < 168:
                assert n >= MIN_INDEPENDENT_EVENTS, (
                    f"rebalance={tier} 在 201 天下只有 {n} 个篮子，门 5 会先咬人"
                )
        # 168h 的例外必须真的被闸拦住（201 天窗口 -> 28 篮 -> 拒）
        errors = validate_candidate_spec(
            self._spec("2025-01-01", "2025-07-21", rebalance=168)
        )
        assert any("independent events" in e for e in errors), errors
        # 168h 的合法窗口（420+ 天）两道门都过
        assert validate_candidate_spec(
            self._spec("2024-06-01", "2025-09-07", rebalance=168)
        ) == [], errors
        # 恰好 201 天 + 72h：两道门都过（原判据在新档位集下仍成立的部分）
        assert validate_candidate_spec(
            self._spec("2025-01-01", "2025-07-21", rebalance=72)
        ) == []

    def test_gate_floors_match_upstream_constants(self):
        """守卫：规格闸里写死的两个下界必须等于上游门的真值（避免漂移）。

        `candidate_spec_v2` 刻意不 import 层②（会形成循环依赖），所以两处靠本
        测试钉住。
        """
        from quantbox.research.candidate_spec_v2 import (
            CROSS_SECTIONAL_MIN_WINDOW_DAYS,
            MIN_INDEPENDENT_EVENTS,
        )

        c = ShuffleTestConfig()
        assert CROSS_SECTIONAL_MIN_WINDOW_DAYS == (
            (c.n_permutations + 1) * c.block_hours // 24
        )
        assert MIN_INDEPENDENT_EVENTS == BacktestConfig().min_trades


# --- 零评估批次不构成一次「零幸存」（v2.18 实测：跑批中途模型被卸载） ---


class TestZeroEvaluationBatchDoesNotFeedTheStopLoss:
    """连击的语义是「候选被评估后无人生还」= 形态 A（猎场枯竭）的证据。

    实测踩到：批次 6 跑到一半模型被卸载，5 次连续 `llm_error` 触发熔断，
    `evaluated=0 / survivors=[]` 落盘。若照旧计入，连击会从 5 被推到 6——
    用一次断网去满足本该由猎场触发的「连续 3 批零幸存」条款。
    """

    @staticmethod
    def _status(outcomes):
        from quantbox.research.v2_batch_orchestrator import program_status

        return program_status(
            [], today="2026-08-16", program_start="2026-08-01", outcomes=outcomes,
        )

    def test_endpoint_failure_batch_is_excluded_but_disclosed(self):
        out = self._status([
            {"batch_id": "b1", "evaluated": 3, "n_survivors": 0,
             "spec_gate_pass_rate": 1.0, "miner_competent": True},
            {"batch_id": "b2", "evaluated": 3, "n_survivors": 0,
             "spec_gate_pass_rate": 1.0, "miner_competent": True},
            # 端点故障：模型被卸载，一个候选都没进过门
            {"batch_id": "b3", "evaluated": 0, "n_survivors": 0,
             "spec_gate_pass_rate": None, "miner_competent": False,
             "llm_errors": 5, "no_ideas": 0},
        ])
        assert out["zero_survivor_streak"] == 2, "断网那一批不该被计入连击"
        assert out["zero_survivor_batch_ids"] == ["b1", "b2"]
        assert out["batches_without_evaluations"] == [
            {"batch_id": "b3", "reason": "endpoint_failure"},
        ], "豁免必须可见，且给出归因"
        assert out["status"] == "running"

    def test_real_zero_survivor_batches_still_trigger_pause(self):
        """守卫：本豁免不得削弱总止损本体——真的三批零幸存照旧暂停。"""
        out = self._status([
            {"batch_id": f"b{i}", "evaluated": 3, "n_survivors": 0,
             "spec_gate_pass_rate": 1.0, "miner_competent": True}
            for i in range(1, 4)
        ])
        assert out["zero_survivor_streak"] == 3
        assert out["status"] == "paused"
        assert out["batches_without_evaluations"] == []

    def test_a_zero_eval_batch_does_not_break_an_existing_streak(self):
        """零评估批次既不加连击，也不该把已有连击**打断**（它不是证据，是空洞）。"""
        out = self._status([
            {"batch_id": "b1", "evaluated": 3, "n_survivors": 0,
             "spec_gate_pass_rate": 1.0, "miner_competent": True},
            {"batch_id": "b2", "evaluated": 0, "n_survivors": 0,
             "spec_gate_pass_rate": None, "miner_competent": False,
             "llm_errors": 0, "no_ideas": 3},
            {"batch_id": "b3", "evaluated": 3, "n_survivors": 0,
             "spec_gate_pass_rate": 1.0, "miner_competent": True},
        ])
        assert out["zero_survivor_streak"] == 2
        assert out["batches_without_evaluations"] == [
            {"batch_id": "b2", "reason": "miner_no_idea"},
        ]

    def test_no_eval_reasons_are_distinguished(self):
        """三种归因的判定规则（§26.5 评审问题 2）：llm_errors 优先（端点挂死时
        连 no_idea 都产不出来，两者并见归端点）；其次 no_ideas；都没有 -> unknown
        （旧制品没有这两个字段，诚实说不明而不是猜）。"""
        base = {"evaluated": 0, "n_survivors": 0,
                "spec_gate_pass_rate": None, "miner_competent": None}
        out = self._status([
            {**base, "batch_id": "e1", "llm_errors": 5, "no_ideas": 3},
            {**base, "batch_id": "n1", "llm_errors": 0, "no_ideas": 8},
            {**base, "batch_id": "u1"},
        ])
        assert out["batches_without_evaluations"] == [
            {"batch_id": "e1", "reason": "endpoint_failure"},
            {"batch_id": "n1", "reason": "miner_no_idea"},
            {"batch_id": "u1", "reason": "unknown"},
        ]

    def test_outcomes_carry_llm_error_and_no_idea_counts(self, tmp_path):
        """归因输入来自批次报告的 counts（run_batch 初始化恒有这两个键）；
        旧制品缺键时按 0 处理，归因落到 unknown 而不是崩。"""
        import json as _json

        from quantbox.research.v2_batch_orchestrator import collect_batch_outcomes

        root = tmp_path / "log"
        for bid, counts in (
            ("b1", {"evaluated": 0, "llm_error": 5, "no_idea": 2}),
            ("b2", {"evaluated": 3}),  # 旧制品：counts 里没有这两个键
        ):
            d = root / f"batch_{bid}"
            d.mkdir(parents=True)
            (d / "batch_report.json").write_text(_json.dumps({
                "batch_id": bid, "counts": counts,
                "spec_gate_pass_rate": None, "survivors": [],
            }), encoding="utf-8")
        out = {o["batch_id"]: o for o in collect_batch_outcomes(root)}
        assert out["b1"]["llm_errors"] == 5
        assert out["b1"]["no_ideas"] == 2
        assert out["b2"]["llm_errors"] == 0 and out["b2"]["no_ideas"] == 0

    def test_missing_pass_rate_is_unmeasurable_not_incompetent(self, tmp_path):
        """`spec_gate_pass_rate` 缺失 -> 不可测量（None），不是「矿机不合格」。

        v2.19 实测：端点故障批次一次生成都没成功，pass_rate 落盘为 null，
        原写法把它判成 `miner_incompetent`——而它根本没产出任何规格可供评价。
        「没测到」与「测到了但不合格」在诊断里必须是两件事。
        """
        import json as _json

        from quantbox.research.v2_batch_orchestrator import collect_batch_outcomes

        root = tmp_path / "log"
        for bid, rate, ev in (("b1", None, 0), ("b2", 0.5, 2), ("b3", 1.0, 3)):
            d = root / f"batch_{bid}"
            d.mkdir(parents=True)
            (d / "batch_report.json").write_text(_json.dumps({
                "batch_id": bid, "counts": {"evaluated": ev},
                "spec_gate_pass_rate": rate, "survivors": [],
            }), encoding="utf-8")
        out = {o["batch_id"]: o for o in collect_batch_outcomes(root)}
        assert out["b1"]["miner_competent"] is None, "缺失应为不可测量"
        assert out["b2"]["miner_competent"] is False
        assert out["b3"]["miner_competent"] is True

    def test_http_error_body_is_carried_into_the_error_message(self):
        """LM Studio 的 4xx 响应体通常直接写着原因，不许丢掉（v2.18）。"""
        import urllib.error

        from quantbox.research import v2_miner as mm

        cfg = mm.MinerConfig(request_timeout_s=1)
        client = mm.OpenAICompatibleClient(cfg)

        class _Fake(urllib.error.HTTPError):
            def __init__(self):
                super().__init__("u", 400, "Bad Request", {}, None)

            def read(self):
                return b'{"error":"model unloaded"}'

        def _boom(*_a, **_k):
            raise _Fake()

        original = mm.urllib.request.urlopen
        mm.urllib.request.urlopen = _boom
        try:
            with pytest.raises(mm.MinerLLMError, match="model unloaded"):
                client.generate("sys", "user")
        finally:
            mm.urllib.request.urlopen = original


# --- 端点 usage 误报必须被标注，不许静默接受（v119 实测：completion_tokens=1
# --- 却成功产出完整规格，疑与前缀缓存/推测解码有关） ---


class TestCompletionTokensConsistencyFlag:
    """token 估算已校准（±6%，见 NON_CJK_CHARS_PER_TOKEN 的标定注释），端点
    报数低于估算的 1/3 只能是 usage 误报。处置 = 标注怀疑 + 原值不动：
    端点给的数是事实，低报要在制品里可见。"""

    @staticmethod
    def _generate_with_usage(content: str, completion_tokens: int) -> dict:
        import json as _json
        from unittest import mock

        from quantbox.research import v2_miner as mm

        body = _json.dumps({
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": completion_tokens},
        }).encode("utf-8")

        class _Resp:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *_a):
                return False

            def read(self_inner):
                return body

        with mock.patch("urllib.request.Request", lambda *a, **k: None), \
                mock.patch("urllib.request.urlopen", return_value=_Resp()):
            _, usage = mm.OpenAICompatibleClient(
                mm.MinerConfig(prefill_json=False),
            ).generate("sys", "user")
        return usage

    def test_absurdly_low_completion_tokens_is_flagged_not_altered(self):
        long_spec = '{"hunting_ground": "x", "note": "' + "a" * 300 + '"}'
        usage = self._generate_with_usage(long_spec, 1)
        assert usage["completion_tokens"] == 1, "端点给的数是事实，不许改"
        assert usage["completion_tokens_suspect"] is True

    def test_proportional_completion_tokens_is_not_flagged(self):
        usage = self._generate_with_usage('{"ok": true}', 500)
        assert usage["completion_tokens_suspect"] is False


# --- 数据画像必须在最坏情形下仍装得进提示词（v2.18 批次 7 实测被挤出） ---


def test_data_profile_still_fits_under_worst_case_packing():
    """守卫：宪章 + 满额跨批次死因 + 满额本批摘要之后，画像仍必须装得进。

    批次 7 实测：5 轮里 4 轮画像**被丢**，而且只差 87 token
    （used 8544 / 剩余 956 / 画像需 1396）。画像里装着 basis 覆盖度——被丢掉的
    直接后果是矿机看不见 24 个币的可用性，币集缩回 8 个（试运转里画像每轮都在，
    币集出现 11~14）。根因是宪章长到 6104 token 把画像挤出了刀尖。

    这条守卫的意义：宪章每次增补都会重新逼近这个边界，而「画像被静默丢掉」在批次
    报告里只是一个数字（`rounds_without_data_profile`），很容易被读过去。
    """
    from pathlib import Path

    from quantbox.research.v2_miner import (
        DigestEntry,
        assemble_prompt,
        build_data_profile,
        estimate_tokens,
        load_miner_config,
        profile_to_prompt_text,
    )

    cfg = load_miner_config("configs/miner_config.json")
    cfg.check()
    con = Path(cfg.constitution_path).read_text(encoding="utf-8")
    profile_text = profile_to_prompt_text(build_data_profile(cfg))

    # 最坏情形：死因记忆按当前上限给满（每条都带 5 个 blocker），摘要给满尾部额度
    deaths = [
        f"已死 miner_x_g{i:03d} [rebalance_hours=72 basket_size=3 stop_fraction=0.5] "
        "窗口 2023-01-01~2025-09-06 -> edge_over_cost_below_3x; "
        "AMPLIFIED_SHOCK_LIQUIDATION; MAX_ADVERSE_EXCURSION_EXCEEDS_TOLERANCE; "
        "SHUFFLE_EDGE_NOT_DISTINCTIVE; FUNDING_PERSISTENCE_BREAKS_EDGE"
        for i in range(1, 41)
    ]
    digest = [
        DigestEntry(
            seq=i, spec_id=f"miner_x_g{i:03d}",
            params_gist="reb=48 bs=2 stop=0.5 lev=5",
            blockers=["edge_over_cost_below_3x(0.55)",
                      "SHUFFLE_EDGE_NOT_DISTINCTIVE",
                      "AMPLIFIED_SHOCK_LIQUIDATION(18_baskets)",
                      "DEFLATED_SHARPE_BELOW_0.95(0.000)"],
        )
        for i in range(1, cfg.digest_tail_entries + 1)
    ]
    _s, _u, packing = assemble_prompt(
        constitution=con, profile_text=profile_text, digest_entries=digest,
        digest_aggregate={"evaluated": 12}, near_dup_notes=[
            f"#{i} 与已死 miner_x_g00{i} 同参数邻域（换窗口不算新想法），已打回"
            for i in range(1, 6)
        ],
        task_text="产出恰好一个候选规格 JSON。",
        max_prompt_tokens=cfg.max_prompt_tokens, prior_death_lines=deaths,
    )
    assert packing["profile_included"] is True, (
        "画像在最坏情形下被丢——basis 覆盖度会对矿机不可见；"
        f"est={packing['prompt_tokens_est']} 预算={cfg.max_prompt_tokens}，"
        "要么抬 max_prompt_tokens（context 还有余量），要么精简宪章"
    )
    # 同时确认预算本身没有超出上下文（估算偏高约 5%，仍要留出输出额度）
    assert (
        packing["prompt_tokens_est"] + cfg.max_output_tokens
        < cfg.max_context_tokens
    )
    assert estimate_tokens(profile_text) > 0
