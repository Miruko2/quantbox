# -*- coding: utf-8 -*-
"""MAE 降级为纯披露（v2.28）+ 执行包装标准 v1。

这两件事是一次改革的两半：把「裸奔 5x 会死」这条判断从一道量不准的门
（MAE，取值由声明的止损档决定）移到注册前的包装标准（依据换成仍在判死的
放大冲击门）。

改动的合法性依据必须可测，所以本文件同时钉住：
① MAE 仍然照算照报，只是不进 blockers；
② 对历史判决中性——去掉 MAE 之后 M1/M2 的 blocker 仍然非空；
③ 风险由三处承担（真实强平 / 放大冲击 / 强制止损），没有一处被顺手关掉。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.research.execution_wrapper_standard import (
    ALLOWED_STOP_TIERS,
    GRANDFATHERED_HUNTING_GROUNDS,
    STANDARD_LEVERAGE,
    STANDARD_STOP_FRACTION,
    WRAPPER_STANDARD_VERSION,
    wrapper_standard_compliance,
)
from quantbox.research.v2_execution_shell import (
    BacktestConfig,
    SignalEvent,
    SymbolData,
)
from quantbox.research.v2_survival_gates import (
    MAE_GATE_VERSION,
    MAE_IS_BLOCKING,
    SurvivalConfig,
    max_adverse_excursion_test,
    run_survival_gates,
)

START = pd.Timestamp("2022-01-01")


def _deep_drawdown_market(depth: float = 0.30) -> SymbolData:
    """一根巨型下插针的行情：MAE 必然超容忍值，但不触发强平（收盘拉回）。

    刻意让强平与 MAE 分离——否则测不出"MAE 单独判死"这件事有没有被移除。
    """
    n = 400
    idx = pd.date_range(START, periods=n, freq="1h")
    close = np.full(n, 100.0)
    high = np.full(n, 100.5)
    low = np.full(n, 99.5)
    low[100] = 100.0 * (1.0 - depth)   # 只在 low 上出现，收盘回到 100
    ohlcv = pd.DataFrame(
        {"open": close, "high": high, "low": low, "close": close,
         "volume": np.full(n, 1000.0)},
        index=idx,
    )
    funding = pd.DataFrame({"rate": np.zeros(n // 8)}, index=idx[::8])
    return SymbolData("BTC", ohlcv, funding, [])


def _long_event(data: SymbolData) -> SignalEvent:
    idx = data.ohlcv.index
    return SignalEvent(
        symbol="BTC", entry_ts=idx[90], direction=1, entry_price=100.0,
        exit_ts=idx[150], exit_price=100.0, exit_reason="fixed_hold",
    )


# --- ① MAE 照算照报，但不判死 ---


def test_mae_is_still_computed_and_disclosed():
    """降级不等于删除：数字、worst_event_ts、passed、blocker 全部照旧产出。

    审计制品少一个字段，将来复算历史口径就没了依据；这里要的是"不判死"，
    不是"不再看"。
    """
    data = _deep_drawdown_market()
    res = max_adverse_excursion_test([_long_event(data)], {"BTC": data})
    assert res.passed is False
    assert res.max_mae_underlying > 0.10
    assert "MAX_ADVERSE_EXCURSION" in (res.blocker or "")


def test_mae_no_longer_enters_survival_blockers():
    """核心断言：门 3 的 blockers 里不再出现 MAE。"""
    data = _deep_drawdown_market()
    out = run_survival_gates(
        [_long_event(data)], {"BTC": data},
        leverage=5.0, backtest_config=BacktestConfig(), stop_fraction=1.0,
    )
    assert out["mae"]["passed"] is False, "前提：这个场景确实超了容忍值"
    assert not any("ADVERSE_EXCURSION" in b for b in out["blockers"])
    # 口径版本与角色必须进制品，否则读者会以为门被静默吞了
    assert out["mae"]["gate_version"] == MAE_GATE_VERSION == 2
    assert out["mae"]["is_blocking"] is False
    assert out["mae"]["role"] == "disclosure_only"


def test_mae_blocking_flag_is_a_constant_not_a_config_knob():
    """守卫：`MAE_IS_BLOCKING` 不能是可传入的配置项。

    做成开关就等于给"这次让它判死、那次让它披露"留了口子，而那正是本次降级
    要消掉的自由度。
    """
    assert MAE_IS_BLOCKING is False
    assert not hasattr(SurvivalConfig(), "mae_is_blocking")


# --- ② 对历史判决中性 ---


def test_demotion_is_verdict_neutral_on_the_real_m1_m2_artifacts():
    """去掉 MAE 之后，M1/M2 的正式 blockers 仍然非空 -> 判决不变。

    这是本次改动**不可能是复活通道**的证据，也是它区别于"输了就改规则"的
    唯一硬依据。制品在 gitignore 的 reports/ 里，缺失时跳过而不是假装通过。
    """
    base = Path("reports/binance_metrics_v3")
    checked = 0
    for name in ("m1_formal_result.json", "m2_formal_result.json"):
        path = base / name
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        blockers = doc["gate_suite"]["blockers"]
        assert any("ADVERSE_EXCURSION" in b for b in blockers), (
            f"{name}: 前提是当时 MAE 确实判死过（口径版本 1）"
        )
        remaining = [b for b in blockers if "ADVERSE_EXCURSION" not in b]
        assert remaining, f"{name}: 去掉 MAE 后不能变成零 blocker"
        assert doc["gate_suite"]["eligible_for_validation"] is False
        checked += 1
    if checked == 0:
        pytest.skip("reports/binance_metrics_v3 不在本机（gitignore）")


# --- ③ 风险仍有三处承担 ---


def test_actual_liquidation_still_blocks():
    """真实路径强平仍是硬拒绝——它是实际发生的资本损毁，存在性聚合子是对的。"""
    data = _deep_drawdown_market(depth=0.30)
    out = run_survival_gates(
        [_long_event(data)], {"BTC": data},
        leverage=5.0, backtest_config=BacktestConfig(), stop_fraction=1.0,
    )
    # 30% 逆向 x 1.5 放大后远超强平距离 -> 放大冲击门判死
    assert out["shock"]["passed"] is False
    assert any("AMPLIFIED_SHOCK" in b for b in out["blockers"])


def test_shock_gate_carries_the_risk_that_mae_no_longer_does():
    """MAE 降级后，压力风险由放大冲击门承担（它的聚合子改动见 v2.29 的测试）。"""
    data = _deep_drawdown_market()
    out = run_survival_gates(
        [_long_event(data)], {"BTC": data},
        leverage=5.0, backtest_config=BacktestConfig(), stop_fraction=1.0,
    )
    assert out["shock"]["dead_events"] >= 1
    assert not out["shock"]["passed"]
    assert any("AMPLIFIED_SHOCK" in b for b in out["blockers"])


# --- 执行包装标准 v1 ---


def test_standard_requires_an_explicitly_declared_standard_stop():
    naked = wrapper_standard_compliance(
        {"hunting_ground": "funding_extreme_reversion", "entry_rule": {}}
    )
    assert naked["compliant"] is False
    assert any("STOP_NOT_DECLARED" in v for v in naked["violations"])

    explicit_naked = wrapper_standard_compliance({
        "hunting_ground": "funding_extreme_reversion",
        "entry_rule": {"stop_fraction": 1.0},
    })
    assert explicit_naked["compliant"] is False
    assert any("STOP_NOT_STANDARD" in v for v in explicit_naked["violations"])

    ok = wrapper_standard_compliance({
        "hunting_ground": "funding_extreme_reversion",
        "entry_rule": {"stop_fraction": STANDARD_STOP_FRACTION},
    })
    assert ok["compliant"] is True
    assert ok["violations"] == []
    assert ok["standard_version"] == WRAPPER_STANDARD_VERSION


def test_standard_rejects_off_tier_stops_and_off_standard_leverage():
    off_tier = wrapper_standard_compliance({
        "hunting_ground": "funding_extreme_reversion",
        "entry_rule": {"stop_fraction": 0.7},
    })
    assert any("OUTSIDE_TIERS" in v for v in off_tier["violations"])
    assert 0.7 not in ALLOWED_STOP_TIERS

    off_lev = wrapper_standard_compliance({
        "hunting_ground": "funding_extreme_reversion",
        "entry_rule": {"stop_fraction": 0.5, "leverage": 20},
    })
    assert any("LEVERAGE_NOT_STANDARD" in v for v in off_lev["violations"])


def test_standard_treats_omitted_leverage_as_the_standard_value():
    """省略 leverage = 走执行壳默认 5x，不该因为"没写"而被判违规。"""
    res = wrapper_standard_compliance({
        "hunting_ground": "funding_extreme_reversion",
        "entry_rule": {"stop_fraction": 0.5},
    })
    assert res["effective_leverage"] == STANDARD_LEVERAGE
    assert res["compliant"] is True


def test_standard_default_matches_the_execution_shell():
    """守卫：标准里的杠杆必须与执行壳默认值一致，漂移要硬失败。"""
    assert STANDARD_LEVERAGE == BacktestConfig().leverage
    assert STANDARD_STOP_FRACTION in ALLOWED_STOP_TIERS


def test_grandfathered_grounds_are_marked_not_silently_passed():
    """M1/M2/M3 的猎场：`compliant=True` 但必须带 `grandfathered=True` 与理由。

    "标准不适用"和"通过了标准"在制品里必须区分得开——否则半年后读制品的人会
    以为那三个规格是合标准的。
    """
    assert GRANDFATHERED_HUNTING_GROUNDS == {
        "oi_deleveraging_reversal",
        "oi_taker_flow_continuation",
        "large_trader_tilt_sectional",
    }
    for ground in sorted(GRANDFATHERED_HUNTING_GROUNDS):
        res = wrapper_standard_compliance(
            {"hunting_ground": ground, "entry_rule": {}}
        )
        assert res["compliant"] is True
        assert res["grandfathered"] is True
        assert res["reason"]


def test_layer2_audit_doc_discloses_wrapper_compliance(tmp_path):
    """任何一份层②制品都要能看出它用的是哪种执行包装。"""
    import copy

    from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK
    from quantbox.research.v2_layer2_gates import run_layer2_gate_suite
    from quantbox.research.v2_trial_ledger import GlobalTrialLedger

    doc = run_layer2_gate_suite(
        copy.deepcopy(TRIAL_SPEC_OK), as_of="2026-07-12",
        trial_ledger=GlobalTrialLedger(path=tmp_path / "ledger.json"),
    )
    compliance = doc["wrapper_standard_compliance"]
    assert compliance["standard_version"] == WRAPPER_STANDARD_VERSION
    assert "compliant" in compliance
    # 披露不进 blockers：强制点在注册前，这里只做记录
    assert not any("WRAPPER_" in b for b in doc["blockers"])
