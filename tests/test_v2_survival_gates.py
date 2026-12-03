# -*- coding: utf-8 -*-
"""层②门 3（杠杆生存门）测试：跳空/插针分解 / 放大冲击（止损在位语义）/
funding 持续性 / 标的口径 MAE。"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK
from quantbox.research.v2_execution_shell import (
    BacktestConfig,
    SignalEvent,
    SymbolData,
    apply_stop_execution,
    settle_event,
    settle_funding,
)
from quantbox.research.v2_survival_gates import (
    SurvivalConfig,
    SurvivalGateError,
    amplified_shock_test,
    build_wick_library,
    event_mae_underlying,
    funding_persistence_test,
    k_for_symbol,
    max_adverse_excursion_test,
)


def _market(
    n: int = 600,
    seed: int = 3,
    *,
    long_wick: float = 0.0,
    short_wick: float = 0.0,
    long_gap: float = 0.0,
    vol: float = 0.002,
    funding_rates: np.ndarray | None = None,
    symbol: str = "BTC",
) -> SymbolData:
    """合成市场 + 可选植入事件（vol=0 为确定性平坦市场，用于止损执行测试）。

    - ``long_wick``：bar 200 的 low 从开盘价直接向下延伸（盘内插针，开盘不跳空）；
    - ``long_gap``：bar 200 的开盘从前一收盘直接跳空向下（后续序列衔接修复，
      不产生假跳空）；
    - ``short_wick``：bar 400 的 high 从开盘向上延伸。
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01", periods=n, freq="1h")
    rets = rng.normal(0.0, vol, n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_ = np.concatenate(([close[0]], close[:-1]))
    high = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.001 if vol else 0.0, n)))
    low = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.001 if vol else 0.0, n)))
    if long_gap > 0:  # bar 200：开盘跳空向下，随后序列从新价位衔接
        open_[200] = close[199] * (1 - long_gap)
        low[200] = open_[200] * 0.999
        high[200] = open_[200] * 1.002
        close[200] = open_[200] * 1.001
        open_[201:] = close[200:-1]          # 后续 bar 从修复后的 close 衔接
        high[201:] = np.maximum(open_[201:], close[201:])
        low[201:] = np.minimum(open_[201:], close[201:])
    if long_wick > 0:  # bar 200：开盘不跳空，low 直接下插
        low[200] = open_[200] * (1 - long_wick)
    if short_wick > 0:  # bar 400：high 直接上插
        high[400] = open_[400] * (1 + short_wick)
    ohlcv = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": 1.0},
        index=idx,
    )
    if funding_rates is None:
        funding_rates = np.full(n // 8, 0.0001)
    funding = pd.DataFrame({"rate": funding_rates}, index=idx[::8][: len(funding_rates)])
    return SymbolData(symbol, ohlcv, funding, [])


def _long_event(data: SymbolData, entry: int = 100, hold: int = 48) -> SignalEvent:
    idx = data.ohlcv.index
    e = SignalEvent(
        symbol=data.symbol, entry_ts=idx[entry], direction=1,
        entry_price=float(data.ohlcv["open"].iloc[entry]),
        exit_ts=idx[entry + hold], exit_price=float(data.ohlcv["close"].iloc[entry + hold]),
    )
    e.funding_paid = settle_funding(e, data)
    return e


# --- 插针库（跳空/插针分解）---


def test_wick_library_decomposes_gap_and_wick():
    data = _market(long_wick=0.12, symbol="BTC")
    lib = build_wick_library({"BTC": data})
    assert lib["BTC"]["worst_long_adverse"] == pytest.approx(0.12, abs=1e-3)
    assert lib["BTC"]["worst_long_ts"] == str(data.ohlcv.index[200])
    # 纯盘内插针：开盘不跳空 -> 跳空分量约为 0，wick 分量 = 12%
    assert lib["BTC"]["worst_gap_long"] < 0.005
    assert lib["BTC"]["worst_wick_beyond_open_long"] == pytest.approx(0.12, abs=1e-3)
    assert {"gap_long", "gap_short"} <= set(lib["BTC"]["top_events"][0])


def test_wick_library_separates_gap_event():
    data = _market(long_gap=0.10, symbol="BTC")
    lib = build_wick_library({"BTC": data})
    assert lib["BTC"]["worst_gap_long"] == pytest.approx(0.10, abs=1e-3)
    assert lib["BTC"]["worst_wick_beyond_open_long"] < 0.05  # 跳空后的延伸很小


def test_k_for_symbol_tiers():
    assert k_for_symbol("BTC") == 2.0
    assert k_for_symbol("ETH") == 2.0
    assert k_for_symbol("SOL") == 1.5


# --- 止损执行层（门 3 新语义的前提）---


def test_stop_wick_fills_at_stop_price():
    data = _market(long_wick=0.12, vol=0.0)  # 平坦市场：入场 100，止损位 90.2
    event = _long_event(data, entry=100, hold=150)  # 覆盖 bar 200
    apply_stop_execution([event], data, leverage=5.0, stop_fraction=0.5)
    stop_price = event.entry_price * (1 - 0.5 * (1 / 5 - 0.004))
    assert event.exit_reason == "stop_wick"
    assert event.exit_price == pytest.approx(stop_price, rel=1e-9)
    assert event.exit_ts == data.ohlcv.index[200]


def test_stop_gap_fills_at_open():
    data = _market(long_gap=0.12, vol=0.0)  # 跳空 12% 越过止损位 9.8%
    event = _long_event(data, entry=100, hold=150)
    apply_stop_execution([event], data, leverage=5.0, stop_fraction=0.5)
    assert event.exit_reason == "stop_gap"
    assert event.exit_price == pytest.approx(
        float(data.ohlcv["open"].iloc[200]), rel=1e-9
    )


def test_gap_liquidation_counts_as_liquidation():
    data = _market(long_gap=0.25, vol=0.0)  # 跳空 25% > 5x 强平距离 19.6%
    event = _long_event(data, entry=100, hold=150)
    apply_stop_execution([event], data, leverage=5.0, stop_fraction=0.5)
    assert event.exit_reason == "gap_liquidation"
    pnl = settle_event(event, data, 5.0, BacktestConfig())
    assert pnl.liquidated is True  # 开盘成交价越过强平价


def test_stop_fraction_structural_tiers_enforced():
    data = _market()
    event = _long_event(data)
    with pytest.raises(Exception, match="structural tiers"):
        apply_stop_execution([event], data, leverage=5.0, stop_fraction=0.7)


def test_stop_truncates_funding_settlement_window():
    rates = np.full(75, 0.001)
    data = _market(funding_rates=rates)
    event = _long_event(data, entry=100, hold=200)
    full_paid = settle_funding(event, data)
    apply_stop_execution([event], data, leverage=5.0, stop_fraction=0.5)
    truncated_paid = settle_funding(event, data)
    # 截短后持仓期变短 -> 结算期数不增
    assert abs(truncated_paid) <= abs(full_paid) + 1e-12


# --- 放大冲击（止损在位语义：跳空判死，盘内插针由止损承接）---


def test_shock_gap_kills_when_k_times_gap_exceeds_liq_distance():
    # BTC 多头跳空 12%，k=2 -> 24% >= 5x 强平距离 19.6%：判死
    data = _market(long_gap=0.12, symbol="BTC")
    event = _long_event(data, entry=100, hold=150)
    apply_stop_execution([event], data, leverage=5.0, stop_fraction=0.5)
    res = amplified_shock_test(
        [event], {"BTC": data}, leverage=5.0,
        backtest_config=BacktestConfig(), stop_fraction=0.5,
    )
    assert res.passed is False
    assert "AMPLIFIED_SHOCK_LIQUIDATION" in (res.blocker or "")
    assert res.margin_of_safety["BTC"] == pytest.approx(0.196 - 0.24, abs=1e-3)


def test_shock_wick_only_survives_with_stop():
    # 纯盘内插针 12%（开盘不跳空）：止损单按止损价成交 -> 不判死，但足迹入报告
    data = _market(long_wick=0.12, symbol="BTC")
    event = _long_event(data, entry=100, hold=150)
    apply_stop_execution([event], data, leverage=5.0, stop_fraction=0.5)
    res = amplified_shock_test(
        [event], {"BTC": data}, leverage=5.0,
        backtest_config=BacktestConfig(), stop_fraction=0.5,
    )
    assert res.worst_amplified_gap["BTC"] < 0.01  # 全史无跳空
    assert res.dead_events == 0
    assert res.passed is True
    assert res.stop_would_trigger_events == 1  # k x wick = 24% 越过止损位 9.8%


def test_shock_passes_with_margin_and_reports_stop_trigger():
    # 跳空 5% x k=2 = 10% < 19.6%：存活；越过 0.5 档止损位 9.8% -> 止损会触发
    data = _market(long_gap=0.05, symbol="BTC")
    event = _long_event(data)
    res = amplified_shock_test(
        [event], {"BTC": data}, leverage=5.0,
        backtest_config=BacktestConfig(), stop_fraction=0.5,
    )
    assert res.passed is True
    assert res.dead_events == 0
    assert res.stop_would_trigger_events == 1


def test_shock_stacks_gap_on_underwater_watermark():
    # 已水下 ~10% 的仓位 + 跳空 8%x2=16% -> 26% >= 19.6% 判死（水位叠加）
    data = _market(long_gap=0.08, symbol="BTC")
    idx = data.ohlcv.index
    e = SignalEvent(
        symbol="BTC", entry_ts=idx[100], direction=1,
        entry_price=110.0,  # 高于市价 -> 立刻深水下
        exit_ts=idx[250], exit_price=float(data.ohlcv["close"].iloc[250]),
    )
    res = amplified_shock_test(
        [e], {"BTC": data}, leverage=5.0,
        backtest_config=BacktestConfig(), stop_fraction=1.0,
    )
    assert res.passed is False


def test_shock_rejects_nonstructural_stop_fraction():
    data = _market(long_gap=0.05)
    with pytest.raises(SurvivalGateError, match="structural tiers"):
        amplified_shock_test(
            [_long_event(data)], {"BTC": data}, leverage=5.0,
            backtest_config=BacktestConfig(), stop_fraction=0.7,
        )


def test_shock_uses_full_history_gap_source():
    # 窗口内平静、全史里有大跳空：注入幅度必须取全史（wick_symbol_data）
    window_data = _market(long_gap=0.03, symbol="BTC")
    full_data = _market(long_gap=0.12, symbol="BTC")
    event = _long_event(window_data)
    res = amplified_shock_test(
        [event], {"BTC": window_data}, leverage=5.0,
        backtest_config=BacktestConfig(), stop_fraction=0.5,
        wick_symbol_data={"BTC": full_data},
    )
    assert res.passed is False  # 2x12% 判死，即使窗口内只有 3% 跳空
    assert res.margin_of_safety["BTC"] == pytest.approx(0.196 - 0.24, abs=1e-3)


# --- funding 持续性场景 ---


def test_funding_persistence_breaks_edge():
    # 做空，价格毛收益 50%/事件（保证金口径），但史上最负费率 -2%/期：
    # 6 期 x -2% x 5x = -60% -> 场景 edge 崩塌
    rates = np.full(75, 0.0001)
    rates[10] = -0.02
    data = _market(funding_rates=rates, symbol="SOL")
    idx = data.ohlcv.index
    e = SignalEvent(
        symbol="SOL", entry_ts=idx[100], direction=-1, entry_price=100.0,
        exit_ts=idx[148], exit_price=90.0,  # 做空价格跌 10% -> 毛保证金收益 +50%
    )
    e.funding_paid = settle_funding(e, data)
    res = funding_persistence_test(
        [e], {"SOL": data}, leverage=5.0, backtest_config=BacktestConfig()
    )
    assert res.passed is False
    assert "FUNDING_PERSISTENCE_BREAKS_EDGE" in (res.blocker or "")
    assert res.scenario_avg_gross_margin < 0


def test_funding_persistence_passes_when_robust():
    rates = np.full(75, 0.0001)
    rates[10] = -0.001  # 最负也只有 -0.1%/期
    data = _market(funding_rates=rates, symbol="SOL")
    idx = data.ohlcv.index
    e = SignalEvent(
        symbol="SOL", entry_ts=idx[100], direction=-1, entry_price=100.0,
        exit_ts=idx[148], exit_price=90.0,
    )
    e.funding_paid = settle_funding(e, data)
    res = funding_persistence_test(
        [e], {"SOL": data}, leverage=5.0, backtest_config=BacktestConfig()
    )
    assert res.passed is True
    assert res.blocker is None
    assert res.scenario_edge_over_cost >= 3.0


# --- 标的口径 MAE 门 ---


def test_mae_gate_measures_underlying_excursion():
    data = _market()
    idx = data.ohlcv.index
    e = SignalEvent(
        symbol="BTC", entry_ts=idx[100], direction=1,
        entry_price=100.0, exit_ts=idx[148], exit_price=101.0,
    )
    res = max_adverse_excursion_test([e], {"BTC": data})
    assert res.passed is True
    assert res.max_mae_underlying < 0.10

    data2 = _market(long_wick=0.15)
    e2 = SignalEvent(
        symbol="BTC", entry_ts=idx[99], direction=1,  # 插针 bar 200 在持仓期内
        entry_price=float(data2.ohlcv["open"].iloc[99]),
        exit_ts=idx[250], exit_price=100.0,
    )
    res2 = max_adverse_excursion_test([e2], {"BTC": data2})
    assert res2.passed is False
    assert "MAX_ADVERSE_EXCURSION" in (res2.blocker or "")


def test_mae_bounded_by_stop_after_execution():
    # 止损执行后：MAE 被截在止损成交价，不再出现裸奔深坑
    data = _market(long_wick=0.30, vol=0.0)  # 30% 盘内插针，无跳空
    event = _long_event(data, entry=100, hold=150)
    apply_stop_execution([event], data, leverage=5.0, stop_fraction=0.5)
    mae = event_mae_underlying(event, data)
    assert mae is not None
    assert mae <= 0.5 * (1 / 5 - 0.004) + 1e-6  # 恰好停在止损位


def test_event_mae_direction_semantics():
    data = _market()
    idx = data.ohlcv.index
    long_e = SignalEvent(
        symbol="BTC", entry_ts=idx[10], direction=1,
        entry_price=100.0, exit_ts=idx[60], exit_price=100.0,
    )
    mae = event_mae_underlying(long_e, data)
    assert mae is not None and mae >= 0.0


# --- 套件集成（真实本地数据）---


def test_layer2_suite_includes_survival_section(tmp_path):
    from quantbox.research.v2_layer2_gates import run_layer2_gate_suite
    from quantbox.research.v2_trial_ledger import GlobalTrialLedger

    spec = copy.deepcopy(TRIAL_SPEC_OK)
    doc = run_layer2_gate_suite(
        spec, as_of="2026-07-12", code_commit="test",
        trial_ledger=GlobalTrialLedger(path=tmp_path / "ledger.json"),
    )
    surv = doc["gate_3_survival"]
    assert set(surv["wick_library"]) == {"BTC", "ETH", "SOL"}
    # 全史口径：BTC 的最差插针不应小于窗口内已知值（2021-05-19 在窗口外）
    assert surv["wick_library"]["BTC"]["worst_long_adverse"] >= 0.10
    assert {"shock", "funding_persistence", "mae", "blockers"} <= set(surv)
    assert doc["eligible_for_validation"] is False
    # 止损执行已生效：退出原因直方图入审计，总数对账
    reasons = doc["backtest_summary"]["exit_reasons"]
    assert sum(reasons.values()) == doc["backtest_summary"]["n_events"]
    assert {"stop_wick", "stop_gap", "gap_liquidation", "z_neutral",
            "time_stop", "window_end"} >= set(reasons)
