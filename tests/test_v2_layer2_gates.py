# -*- coding: utf-8 -*-
"""层②门 6/7 测试：机制可证伪交互项 + 块置换洗牌（合成市场双向行为验证）。

合成市场设计原则：
- 「真 edge 市场」必须漂移中性且极端符号交替--否则策略方向的净漂移会让随机
  择时也盈利，被 vanish 检查正确判为伪影（那不是 bug，是门在工作）；
- 「carry 市场」全程单边漂移 + 恒定正 funding：做空随时赚钱，洗牌后 edge
  不消失 -> 必须被 SHUFFLE_EDGE_STRUCTURAL 抓获。
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK, validate_candidate_spec
from quantbox.research.v2_execution_shell import (
    BacktestConfig,
    CandidateSpecError,
    ExecutionShellError,
    SignalEvent,
    SymbolData,
    generate_funding_reversion_signals,
    settle_event,
    settle_funding,
)
from quantbox.research.v2_layer2_gates import (
    MechanismTestConfig,
    ShuffleTestConfig,
    block_shuffle_test,
    mechanism_interaction_test,
    run_layer2_gate_suite,
)
from quantbox.research.v2_trial_ledger import GlobalTrialLedger


# --- 合成市场 ---


def _real_edge_market(hours: int = 6000, seed: int = 42) -> SymbolData:
    """漂移中性 + 符号交替 funding 极端块：机制真实，随机择时无利可图。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=hours, freq="1h")
    drift = np.zeros(hours)
    frate = np.full(hours, 0.0001) + rng.normal(0, 0.00003, hours)
    blocks = [
        (800, 1100, +0.004, -0.002),   # 正极端 -> 下跌（做空机会）
        (2400, 2700, -0.004, +0.002),  # 负极端 -> 上涨（做多机会）
        (4000, 4300, +0.008, -0.003),
        (5200, 5500, -0.008, +0.003),
    ]
    for lo, hi, r, d in blocks:
        frate[lo:hi] = r + rng.normal(0, abs(r) * 0.05, hi - lo)
        drift[lo:hi] += d
    assert abs(drift.sum()) < 1e-9
    rets = drift + rng.normal(0, 0.004, hours)
    close = 100.0 * np.cumprod(1.0 + rets)
    ohlcv = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=idx,
    )
    funding = pd.DataFrame({"rate": frate[::8]}, index=idx[::8])
    return SymbolData("SYN", ohlcv, funding, [])


def _carry_market(hours: int = 4000, seed: int = 7):
    """全程温和下跌 + 恒定正 funding：做空在任意时刻都赚结构性的钱。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=hours, freq="1h")
    rets = -0.0005 + rng.normal(0, 0.0015, hours)
    close = 100.0 * np.cumprod(1.0 + rets)
    ohlcv = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=idx,
    )
    funding = pd.DataFrame({"rate": np.full(hours // 8, 0.002)}, index=idx[::8])
    return SymbolData("CARRY", ohlcv, funding, []), idx, close


def _run_signals(data: SymbolData) -> list[SignalEvent]:
    events = generate_funding_reversion_signals(
        data, k_periods=6, z_threshold=2.0, z_neutral=0.5, max_hold_hours=72, leverage=5.0
    )
    for e in events:
        e.funding_paid = settle_funding(e, data)
    return events


# --- 门 6：机制交互项 ---


def _rows_from(z: np.ndarray, net: np.ndarray) -> list[dict]:
    return [
        {"entry_abs_z": float(a), "net_margin_ret": float(b)} for a, b in zip(z, net)
    ]


def test_mechanism_gradient_confirmed():
    rng = np.random.default_rng(11)
    z = rng.uniform(2.0, 9.0, 90)
    net = 0.03 * (z - 5.5) / 2.0 + rng.normal(0, 0.05, 90)
    res = mechanism_interaction_test(
        _rows_from(z, net), check_method="edge_increases_in_entry_abs_z"
    )
    assert res.passed is True
    assert res.blocker is None
    assert res.top_bottom_contrast > 0
    assert res.contrast_ci_low > 0
    assert len(res.bin_mean_nets) == 3  # 三分位


def test_mechanism_flat_noise_falsified():
    rng = np.random.default_rng(12)
    z = rng.uniform(2.0, 9.0, 90)
    net = rng.normal(0, 0.05, 90)  # 纯噪声：叙事再好也没有梯度
    res = mechanism_interaction_test(
        _rows_from(z, net), check_method="edge_increases_in_entry_abs_z"
    )
    assert res.passed is False
    assert res.blocker == "MECHANISM_PREDICTION_NOT_CONFIRMED"
    assert res.contrast_ci_low <= 0


def test_mechanism_reversed_gradient_falsified():
    rng = np.random.default_rng(13)
    z = rng.uniform(2.0, 9.0, 90)
    net = -0.04 * (z - 5.5) / 2.0 + rng.normal(0, 0.05, 90)  # 方向反了
    res = mechanism_interaction_test(
        _rows_from(z, net), check_method="edge_increases_in_entry_abs_z"
    )
    assert res.passed is False
    assert res.blocker == "MECHANISM_PREDICTION_NOT_CONFIRMED"
    assert res.top_bottom_contrast < 0


def test_mechanism_sample_too_thin_fail_closed():
    rng = np.random.default_rng(14)
    z = rng.uniform(2.0, 9.0, 25)  # 3 箱 x 10 下限之下
    res = mechanism_interaction_test(
        _rows_from(z, np.zeros(25)), check_method="edge_increases_in_entry_abs_z"
    )
    assert res.passed is False
    assert res.blocker is not None and "too_thin" in res.blocker


def test_mechanism_drops_rows_without_z():
    rng = np.random.default_rng(15)
    z = rng.uniform(2.0, 9.0, 90)
    net = 0.03 * (z - 5.5) / 2.0
    rows = _rows_from(z, net)
    for r in rows[:70]:
        r["entry_abs_z"] = None  # 大量缺自变量 -> 剩余样本不足，fail-closed
    res = mechanism_interaction_test(rows, check_method="edge_increases_in_entry_abs_z")
    assert res.n_events == 20
    assert res.passed is False
    assert "too_thin" in (res.blocker or "")


def test_mechanism_unknown_check_rejected():
    with pytest.raises(ExecutionShellError, match="not implemented"):
        mechanism_interaction_test(
            _rows_from(np.array([2.0, 3.0]), np.array([0.0, 0.0])),
            check_method="自定义自由文本",
        )


# --- 门 6 新形状（v2.1 评审补充项：单一形状会偏向某类策略）---


def _rows_with(key: str, vals: np.ndarray, net: np.ndarray) -> list[dict]:
    return [{key: float(a), "net_margin_ret": float(b)} for a, b in zip(vals, net)]


def test_mechanism_monotonic_in_condition_quantile():
    rng = np.random.default_rng(31)
    cond = rng.uniform(0, 1, 90)
    net = 0.05 * (cond - 0.5) + rng.normal(0, 0.03, 90)  # 单调升
    res = mechanism_interaction_test(
        _rows_with("condition_var", cond, net),
        check_method="edge_monotonic_in_condition_quantile",
    )
    assert res.passed is True
    assert res.top_bottom_contrast > 0
    # 无梯度时判死
    net0 = rng.normal(0, 0.03, 90)
    res0 = mechanism_interaction_test(
        _rows_with("condition_var", cond, net0),
        check_method="edge_monotonic_in_condition_quantile",
    )
    assert res0.passed is False


def test_mechanism_sign_flip_across_threshold():
    rng = np.random.default_rng(32)
    cond = rng.uniform(0, 1, 90)
    net = np.where(cond >= 0.5, 0.04, -0.04) + rng.normal(0, 0.02, 90)  # 翻转
    res = mechanism_interaction_test(
        _rows_with("condition_var", cond, net),
        check_method="edge_sign_flip_across_threshold",
        params={"var": "realized_vol_24h", "threshold_tier": 0.5},
    )
    assert res.passed is True
    assert res.bin_mean_nets[0] < 0 < res.bin_mean_nets[1]
    assert res.bin_edges == [0.5], "分界点必须是声明的档位，不是样本中位数"
    # 不翻转（整体偏移）判死
    net_shift = 0.04 + rng.normal(0, 0.02, 90)
    res_shift = mechanism_interaction_test(
        _rows_with("condition_var", cond, net_shift),
        check_method="edge_sign_flip_across_threshold",
        params={"var": "realized_vol_24h", "threshold_tier": 0.5},
    )
    assert res_shift.passed is False


def test_mechanism_sign_flip_refuses_unregistered_threshold():
    """未声明阈值 -> 不许通过（v2.13）。

    原实现缺省用样本中位数分半，也就是**从数据里读出分界点**。形状 3 的全部
    意义是事前指定分界点再看符号有没有翻；分界点由结果决定时，「翻转」几乎总能
    被切出来--这是叙事洗白的一种，门 6 恰恰是为拦它而存在。
    """
    rng = np.random.default_rng(32)
    cond = rng.uniform(0, 1, 90)
    net = np.where(cond >= 0.5, 0.04, -0.04) + rng.normal(0, 0.02, 90)
    res = mechanism_interaction_test(
        _rows_with("condition_var", cond, net),
        check_method="edge_sign_flip_across_threshold",
    )
    assert res.passed is False
    assert res.blocker == "MECHANISM_THRESHOLD_UNREGISTERED(median_fallback)"


def test_mechanism_monotonic_honours_declared_direction():
    """direction 是声明，不是拟合：声明反了就该判死，不许自动挑显著的那个方向。"""
    rng = np.random.default_rng(34)
    cond = rng.uniform(0, 1, 120)
    net = 0.1 * cond - 0.05 + rng.normal(0, 0.01, 120)  # edge 随 cond 上升
    rows = _rows_with("condition_var", cond, net)
    up = mechanism_interaction_test(
        rows, check_method="edge_monotonic_in_condition_quantile",
        params={"var": "adx_14", "direction": "increasing"},
    )
    down = mechanism_interaction_test(
        rows, check_method="edge_monotonic_in_condition_quantile",
        params={"var": "adx_14", "direction": "decreasing"},
    )
    assert up.passed is True
    assert down.passed is False, "声明 decreasing 却是上升关系，必须判死"


def test_mechanism_regime_concentration():
    rng = np.random.default_rng(33)
    n = 90
    regime = rng.random(n) < 0.5
    net = np.where(regime, 0.05, 0.0) + rng.normal(0, 0.02, n)  # 集中在 regime 内
    rows = [
        {"regime_var": bool(r), "net_margin_ret": float(x)} for r, x in zip(regime, net)
    ]
    res = mechanism_interaction_test(rows, check_method="edge_concentrates_in_regime")
    assert res.passed is True
    assert res.top_bottom_contrast > 0
    # regime 内外无差别判死
    net_flat = rng.normal(0.0, 0.02, n)
    rows_flat = [
        {"regime_var": bool(r), "net_margin_ret": float(x)}
        for r, x in zip(regime, net_flat)
    ]
    res_flat = mechanism_interaction_test(rows_flat, check_method="edge_concentrates_in_regime")
    assert res_flat.passed is False


def test_spec_rejects_check_method_outside_closed_set():
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    spec["falsifiable_prediction"]["check_method"] = "层②交互项检验：自由文本"
    errors = validate_candidate_spec(spec)
    assert any("implemented set" in e for e in errors)


# --- 门 7：块置换洗牌 ---


def _shuffle_config(**over) -> ShuffleTestConfig:
    return ShuffleTestConfig(n_permutations=200, seed=20260814, **over)


def test_shuffle_real_edge_market_passes():
    data = _real_edge_market()
    events = _run_signals(data)
    cfg = BacktestConfig()
    observed = float(np.mean([
        settle_event(e, data, 5.0, cfg).net_margin_ret
        for e in events if e.exit_price is not None
    ]))
    res = block_shuffle_test(
        observed, events, {"SYN": data}, leverage=5.0,
        backtest_config=cfg, config=_shuffle_config(),
    )
    assert res.perm_p_value <= 0.05       # edge 与随机择时可区分
    assert res.artifact_detected is False  # 随机择时不赚钱（无结构伪影）
    assert res.passed is True
    assert res.blocker is None


def test_shuffle_structural_carry_detected():
    data, idx, close = _carry_market()
    rng = np.random.default_rng(7)
    positions = np.sort(rng.choice(np.arange(100, 3600), 12, replace=False))
    events = []
    cfg = BacktestConfig()
    for p in positions:
        e = SignalEvent(
            symbol="CARRY", entry_ts=idx[p], direction=-1,
            entry_price=float(close[p]),
            exit_ts=idx[p + 72], exit_price=float(close[p + 72]),
        )
        e.funding_paid = settle_funding(e, data)
        events.append(e)
    observed = float(np.mean([
        settle_event(e, data, 5.0, cfg).net_margin_ret for e in events
    ]))
    res = block_shuffle_test(
        observed, events, {"CARRY": data}, leverage=5.0,
        backtest_config=cfg, config=_shuffle_config(),
    )
    assert res.artifact_detected is True
    assert res.blocker == "SHUFFLE_EDGE_STRUCTURAL"
    assert res.timing_on_carry is False  # 纯伪影：无择时成分
    # carry 的签名：随机择时赚得和信号择时一样多
    assert abs(res.shuffled_mean - observed) < 0.05


def test_shuffle_timing_on_carry_flagged_not_killed():
    """真择时 alpha 叠加结构性 carry：带标放行，不判死（评审 Q5 修正案）。

    市场 = 温和负漂移 + 恒定正 funding（随机做空也赚 carry 钱，vanish_p 小），
    事件 = 只在下跌最猛的窗口做空（择时显著优于随机，perm_p 小）。
    旧代码按 vanish_p 单独判死 -> 误杀；新代码必须在 perm_p 足够小时放行。
    """
    rng = np.random.default_rng(21)
    hours = 4000
    idx = pd.date_range("2023-01-01", periods=hours, freq="1h")
    rets = -0.0008 + rng.normal(0, 0.0015, hours)
    close = 100.0 * np.cumprod(1.0 + rets)
    ohlcv = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=idx,
    )
    funding = pd.DataFrame({"rate": np.full(hours // 8, 0.002)}, index=idx[::8])
    data = SymbolData("MIX", ohlcv, funding, [])
    cfg = BacktestConfig()

    # 择时事件：挑未来 72h 跌幅最大的 12 个不重叠窗口入场做空
    step = (close[72:] / close[:-72] - 1.0)
    order = np.argsort(step)  # 最负在前 = 未来跌最猛
    picked: list[int] = []
    for p in order:
        if all(abs(p - q) >= 144 for q in picked):
            picked.append(int(p))
        if len(picked) == 12:
            break
    events = []
    for p in picked:
        e = SignalEvent(
            symbol="MIX", entry_ts=idx[p], direction=-1,
            entry_price=float(close[p]),
            exit_ts=idx[p + 72], exit_price=float(close[p + 72]),
        )
        e.funding_paid = settle_funding(e, data)
        events.append(e)
    observed = float(np.mean([
        settle_event(e, data, 5.0, cfg).net_margin_ret for e in events
    ]))
    res = block_shuffle_test(
        observed, events, {"MIX": data}, leverage=5.0,
        backtest_config=cfg, config=_shuffle_config(),
    )
    assert res.vanish_p_value <= 0.05       # 随机做空也赚 carry（伪影条件一半）
    assert res.perm_p_value <= 0.05         # 但择时显著优于随机（区分度成立）
    assert res.timing_on_carry is True      # 审计标打出
    assert res.artifact_detected is False   # 不算伪影
    assert res.passed is True               # 放行（carry 腿由门 3 funding 场景管辖）
    assert res.blocker is None


def test_shuffle_deterministic_same_seed():
    data = _real_edge_market()
    events = _run_signals(data)
    cfg = BacktestConfig()
    observed = 0.01
    r1 = block_shuffle_test(observed, events, {"SYN": data}, leverage=5.0,
                            backtest_config=cfg, config=_shuffle_config())
    r2 = block_shuffle_test(observed, events, {"SYN": data}, leverage=5.0,
                            backtest_config=cfg, config=_shuffle_config())
    r3 = block_shuffle_test(observed, events, {"SYN": data}, leverage=5.0,
                            backtest_config=cfg,
                            config=ShuffleTestConfig(n_permutations=200, seed=99))
    assert r1.shuffled_avg_nets == r2.shuffled_avg_nets
    assert r1.shuffled_avg_nets != r3.shuffled_avg_nets  # 换种子分布必须变


def test_shuffle_rotation_never_crosses_seam():
    # 90 根 bar / hold 72 -> 可行起点范围 (90-72)//24 = 0 -> fail-closed
    idx = pd.date_range("2023-01-01", periods=90, freq="1h")
    close = np.linspace(100, 90, 90)
    ohlcv = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=idx,
    )
    fidx = idx[::8]
    funding = pd.DataFrame({"rate": np.full(len(fidx), 0.001)}, index=fidx)
    data = SymbolData("TINY", ohlcv, funding, [])
    event = SignalEvent(
        symbol="TINY", entry_ts=idx[0], direction=-1, entry_price=100.0,
        exit_ts=idx[72], exit_price=float(close[72]),
    )
    with pytest.raises(ExecutionShellError, match="admissible rotation range"):
        block_shuffle_test(
            -0.01, [event], {"TINY": data}, leverage=5.0,
            backtest_config=BacktestConfig(), config=_shuffle_config(),
        )


def test_shuffle_block_hours_must_preserve_funding_phase():
    data = _real_edge_market()
    events = _run_signals(data)
    with pytest.raises(ExecutionShellError, match="multiple of"):
        block_shuffle_test(
            0.01, events, {"SYN": data}, leverage=5.0,
            backtest_config=BacktestConfig(),
            config=ShuffleTestConfig(n_permutations=10, block_hours=25),
        )


# --- 层②套件（真实本地数据）---


def test_layer2_suite_smoke_structure_and_honest_verdict(tmp_path):
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    # 必须显式给隔离账本：缺省会落到真实审计制品（v2.13 事故形态，conftest 的
    # _guard_v2_trial_ledger 已兜底重定向，但调用点自己也要说清用的是哪本账）。
    doc = run_layer2_gate_suite(
        spec, as_of="2026-07-12", code_commit="test",
        trial_ledger=GlobalTrialLedger(path=tmp_path / "ledger.json"),
    )
    assert doc["kind"] == "v2_layer2_gate_suite"
    assert doc["spec_id"] == spec["spec_id"]
    assert doc["backtest_summary"]["n_events"] > 0
    assert set(doc["gate_6_mechanism"]) >= {
        "check_method", "top_bottom_contrast", "contrast_ci", "passed", "blocker",
    }
    assert set(doc["gate_7_shuffle"]) >= {
        "perm_p_value", "vanish_p_value", "artifact_detected", "distinctive",
        "passed", "blocker", "shuffled_avg_nets",
    }
    # trial 规格已知会被回测闸判死；门 6/7 的 blocker 必须同样出现在聚合里
    assert doc["eligible_for_validation"] is False
    assert doc["eligible_for_promotion"] is False
    assert any("edge_over_cost" in b or "REJECT_LIQUIDATION" in b for b in doc["blockers"])
    # 未声明验证通道的规格：门 6 仍是硬门（2026-09-28 只对通道规格改为披露）
    gate6 = doc["gate_6_mechanism"]
    assert gate6["is_blocking"] is True and gate6["role"] == "hard_gate"
    if gate6["blocker"]:
        assert gate6["blocker"] in doc["blockers"]


def test_layer2_suite_rejects_invalid_spec():
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    spec["symbols"] = ["BTC", "LIT"]
    with pytest.raises(CandidateSpecError):
        run_layer2_gate_suite(spec, as_of="2026-07-12")
