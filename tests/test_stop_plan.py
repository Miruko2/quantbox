"""StopPlan / RiskPlan 回测-live 同源契约测试（R2-4 起，R2.1-A 纠偏）。

R2.1-A 契约：自然止损由策略给出（带可审计来源），风控再判杠杆资格；
杠杆资格**不再**按构造恒通过。量化后所有风险字段与实际下单量一致。
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone

import pytest

from quantbox.risk.liquidation import parse_position_tiers
from quantbox.risk.risk_budget import RiskBudgetConfig, UnsafeLeverageError
from quantbox.risk.stop_plan import (
    STOP_PLAN_VERSION,
    StopPlan,
    StopPlanError,
    assert_plan_current,
    build_stop_plan,
    deterministic_client_id,
    place_stop_loss_from_plan,
    quantize_price,
    quantize_qty_contracts,
)


_TIERS = parse_position_tiers([
    {"tier": "1", "minSz": "0", "maxSz": "1000", "mmr": "0.004", "imr": "0.01", "maxLever": "125"},
    {"tier": "2", "minSz": "1000", "maxSz": "5000", "mmr": "0.005", "imr": "0.02", "maxLever": "100"},
])
# 高 mmr 档，用于构造"止损落在强平价之外"的失败用例
_TIERS_HIGH_MMR = parse_position_tiers([
    {"tier": "1", "minSz": "0", "maxSz": "100000", "mmr": "0.08", "imr": "0.1", "maxLever": "10"},
])


# 固定参考时刻：data_ts 与 now 都锚定它，使 mark 时效闸的判定与"套件跑多久"无关
# （否则完整套件跑很久后 _FRESH_TS 会超 60s 被判过期）。plan_hash 也因 data_ts 固定而确定。
_NOW = datetime.now(timezone.utc)
_FRESH_TS = _NOW.isoformat()


def _plan(**over):
    # 默认 10x + 自然止损 3%（0.3/0.03=10 恰好支持 10x），由策略信号给出。
    base = dict(
        symbol="BTC/USDT", inst_id="BTC-USDT-SWAP", side=1,
        entry_intent_price=30000.0, leverage=10,
        natural_stop_distance=0.03, natural_stop_source="signal:atr_vol_v1",
        tiers=_TIERS, ct_val=0.01, tick_sz=0.1, lot_sz=0.01, equity=100_000.0,
        risk_config=RiskBudgetConfig(), risk_budget_pct=0.0025,
        stressed_slippage=0.001, fees=0.0005, mark_price=30000.0,
        data_ts=_FRESH_TS, now=_NOW,
        config_hash="cfg", protocol_hash="proto", data_fingerprint="9a0e3c75d205",
        spec_hash="spec", client_id=deterministic_client_id("fam", "BTC/USDT", "1d", "2026-07-12", "open"),
    )
    base.update(over)
    return build_stop_plan(**base)


# ---------------------------------------------------------------------------
# 量化
# ---------------------------------------------------------------------------


def test_quantize_price_long_floors_short_ceils():
    assert quantize_price(29999.97, 0.1, side=1) == pytest.approx(29999.9)
    assert quantize_price(30000.03, 0.1, side=-1) == pytest.approx(30000.1)
    # 恰在网格上不变
    assert quantize_price(30000.0, 0.1, side=1) == pytest.approx(30000.0)


def test_quantize_qty_floor():
    assert quantize_qty_contracts(25.678, 0.01) == pytest.approx(25.67)
    assert quantize_qty_contracts(3.0, 1.0) == pytest.approx(3.0)


def test_quantize_rejects_bad_grid():
    with pytest.raises(StopPlanError):
        quantize_price(100, 0, side=1)
    with pytest.raises(StopPlanError):
        quantize_qty_contracts(10, 0)


def test_client_id_deterministic():
    a = deterministic_client_id("fam", "BTC/USDT", "1d", "2026-07-12", "open")
    b = deterministic_client_id("fam", "BTC/USDT", "1d", "2026-07-12", "open")
    c = deterministic_client_id("fam", "BTC/USDT", "1d", "2026-07-12", "close")
    assert a == b and a != c
    assert a.startswith("qs") and len(a) <= 32


# ---------------------------------------------------------------------------
# 构建 + 与回测同源
# ---------------------------------------------------------------------------


def test_plan_basic_fields():
    p = _plan()
    assert p.version == STOP_PLAN_VERSION == 2
    # 自然止损由入参给出，不再由 leverage/fraction 反推
    assert p.natural_stop_distance == pytest.approx(0.03)
    assert p.natural_stop_source == "signal:atr_vol_v1"
    # 止损价 = entry*(1-dist) 向下对齐 tick
    assert p.stop_price <= 30000.0 * (1 - p.natural_stop_distance) + 1e-9
    assert abs(round(p.stop_price / 0.1) * 0.1 - p.stop_price) < 1e-6  # 在 tick 网格上
    # 张数在 lot 网格上
    assert abs(round(p.qty_contracts / 0.01) * 0.01 - p.qty_contracts) < 1e-9
    # 止损严格落在（最悲观）估算强平价之内
    assert p.liq_stop_buffer > 0
    assert p.est_liq_distance > p.natural_stop_distance
    # mark==entry 时入场距离与当前mark距离一致
    assert p.mark_liq_distance == pytest.approx(p.est_liq_distance)


def test_plan_short_side():
    p = _plan(side=-1)
    assert p.stop_price >= 30000.0 * (1 + p.natural_stop_distance) - 1e-6
    assert p.est_liq_price > 30000.0  # 空头强平价在上方
    assert p.liq_stop_buffer > 0


def test_plan_rejects_stale_mark():
    # 相对固定参考 _NOW 偏移 600s；now 仍为 _NOW，age=600>60 -> 过期拒绝。
    stale = (_NOW - timedelta(seconds=600)).isoformat()
    with pytest.raises(StopPlanError):
        _plan(data_ts=stale)


def test_plan_mark_distance_closer_than_entry_when_price_moved_adverse():
    # 多头：当前 mark 低于入场 -> 当前 mark 到强平距离 < 入场到强平距离（更悲观）
    p = _plan(mark_price=29000.0)
    assert p.mark_liq_distance < p.est_liq_distance


def test_plan_version_is_current_and_guard_rejects_stale():
    p = _plan()
    assert_plan_current(p)  # 当前版本放行

    class _Stale:
        version = 1

    with pytest.raises(StopPlanError):
        assert_plan_current(_Stale())


# ---------------------------------------------------------------------------
# R2.1-A：杠杆资格由自然止损决定（不再按构造恒通过）
# ---------------------------------------------------------------------------


def test_five_pct_natural_stop_allows_5x_rejects_10x_20x():
    # 5% 自然止损：0.3/0.05=6 -> 最多 6x
    assert _plan(natural_stop_distance=0.05, leverage=5).leverage == 5
    assert _plan(natural_stop_distance=0.05, leverage=6).leverage == 6
    with pytest.raises(UnsafeLeverageError):
        _plan(natural_stop_distance=0.05, leverage=10)
    with pytest.raises(UnsafeLeverageError):
        _plan(natural_stop_distance=0.05, leverage=20)


def test_three_pct_natural_stop_allows_up_to_10x_rejects_20x():
    assert _plan(natural_stop_distance=0.03, leverage=10).leverage == 10
    with pytest.raises(UnsafeLeverageError):
        _plan(natural_stop_distance=0.03, leverage=20)


def test_one_and_half_pct_natural_stop_allows_20x():
    assert _plan(natural_stop_distance=0.015, leverage=20).leverage == 20


def test_leverage_not_supported_by_construction_regression():
    """回归：以前的构造（fraction*cap）会让任意杠杆恒通过；现在自然止损太宽必须拒绝。

    5% 自然止损配 20x 是典型"先想用高杠杆、再强行收紧止损"的反例，必须 REJECT_UNSAFE_LEVERAGE。
    """
    with pytest.raises(UnsafeLeverageError):
        _plan(natural_stop_distance=0.05, leverage=20)
    # 且不得通过任何自动收紧把它偷偷放行：请求 20x 时计划不会把止损改成 1.5%
    with pytest.raises(UnsafeLeverageError):
        _plan(natural_stop_distance=0.04, leverage=20)


def test_planned_loss_invariant_across_leverage_same_natural_stop():
    """同自然止损 + 同风险预算，5/10/20x 的计划亏损/名义不变，只有 margin 递减。"""
    p5 = _plan(natural_stop_distance=0.015, leverage=5)
    p10 = _plan(natural_stop_distance=0.015, leverage=10)
    p20 = _plan(natural_stop_distance=0.015, leverage=20)
    assert p5.planned_loss == pytest.approx(p10.planned_loss) == pytest.approx(p20.planned_loss)
    assert p5.notional == pytest.approx(p10.notional) == pytest.approx(p20.notional)
    assert p5.margin > p10.margin > p20.margin
    assert p10.margin == pytest.approx(p5.margin / 2)
    assert p20.margin == pytest.approx(p5.margin / 4)


# ---------------------------------------------------------------------------
# R2.1-A：量化后风险字段逐字段一致
# ---------------------------------------------------------------------------


def test_quantized_plan_fields_are_mutually_consistent():
    p = _plan()
    # notional = 实际张数 * 面值 * 入场价
    assert p.notional == pytest.approx(p.qty_contracts * 0.01 * p.entry_intent_price)
    assert p.qty_base == pytest.approx(p.qty_contracts * 0.01)
    # margin = notional / leverage
    assert p.margin == pytest.approx(p.notional / p.leverage)
    # 量化后止损距离
    stop_dist = 1.0 - p.stop_price / p.entry_intent_price
    # planned_loss = notional * (量化后止损距离 + slippage + fees)
    assert p.planned_loss == pytest.approx(p.notional * (stop_dist + 0.001 + 0.0005))
    # buffer = 最悲观强平距离 - 量化后止损距离；最悲观 = min(入场估算, 当前mark, 保守0.6/lev)
    pessimistic = min(p.est_liq_distance, p.mark_liq_distance, 0.6 / p.leverage)
    assert p.liq_stop_buffer == pytest.approx(pessimistic - stop_dist)
    # planned_loss 不超过风险预算（量化只会更保守或极小放大，此处校验落在预算量级内）
    assert p.planned_loss <= 100_000 * 0.0025 * 1.05


def test_lot_quantization_reduces_qty_and_keeps_consistency():
    # 用较大的 lot 迫使张数明显向下取整，验证重算后字段仍一致
    p = _plan(lot_sz=1.0)
    assert abs(p.qty_contracts - round(p.qty_contracts)) < 1e-9
    assert p.notional == pytest.approx(p.qty_contracts * 0.01 * p.entry_intent_price)
    assert p.margin == pytest.approx(p.notional / p.leverage)


# ---------------------------------------------------------------------------
# fail-closed
# ---------------------------------------------------------------------------


def test_plan_rejects_zero_qty():
    # 名义太小 / lot 太大 -> 量化张数为 0
    with pytest.raises(StopPlanError):
        _plan(lot_sz=1000.0)


def test_plan_rejects_stop_outside_liq():
    # 高 mmr 使真实强平距离 < 自然止损距离 -> buffer<=0 拒绝
    with pytest.raises(StopPlanError):
        _plan(natural_stop_distance=0.03, leverage=10, tiers=_TIERS_HIGH_MMR, ct_val=1.0,
              entry_intent_price=100.0, tick_sz=0.001, lot_sz=0.001, mark_price=100.0)


def test_plan_rejects_risk_budget_over_leg_limit():
    # risk_budget_pct 超过单腿预算（默认 0.25%）应拒
    with pytest.raises(StopPlanError):
        _plan(risk_budget_pct=0.50)  # 50%
    with pytest.raises(StopPlanError):
        _plan(risk_budget_pct=0.01)  # 1% > 0.25%


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -0.001])
def test_plan_rejects_bad_natural_stop(bad):
    with pytest.raises(StopPlanError):
        _plan(natural_stop_distance=bad)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -0.1])
def test_plan_rejects_bad_risk_budget(bad):
    with pytest.raises((StopPlanError, ValueError)):
        _plan(risk_budget_pct=bad)


def test_plan_rejects_negative_costs():
    with pytest.raises(ValueError):
        _plan(stressed_slippage=-0.001)
    with pytest.raises(ValueError):
        _plan(fees=-0.0005)


def test_plan_rejects_leverage_over_hard_cap():
    # >20x：先被杠杆资格（任意 natural 都 <=20x）拦下
    with pytest.raises((UnsafeLeverageError, StopPlanError, ValueError)):
        _plan(natural_stop_distance=0.005, leverage=25)


def test_plan_rejects_empty_natural_source():
    with pytest.raises(StopPlanError):
        _plan(natural_stop_source="")
    with pytest.raises(StopPlanError):
        _plan(natural_stop_source="   ")


def test_plan_rejects_bad_inputs():
    with pytest.raises(StopPlanError):
        _plan(side=0)
    with pytest.raises(StopPlanError):
        _plan(entry_intent_price=0)
    with pytest.raises(StopPlanError):
        _plan(client_id="")
    with pytest.raises(StopPlanError):
        _plan(trigger_price_type="bogus")
    with pytest.raises(StopPlanError):
        _plan(equity=0)


# ---------------------------------------------------------------------------
# plan hash 敏感性
# ---------------------------------------------------------------------------


def test_plan_hash_deterministic():
    assert _plan().plan_hash() == _plan().plan_hash()


@pytest.mark.parametrize("field,val", [
    ("natural_stop_distance", 0.02),
    ("natural_stop_source", "signal:other_v2"),
    ("spec_hash", "spec2"),
    ("trigger_price_type", "mark"),
    ("tick_sz", 7.0),   # 改变止损价量化结果（29100 不在 7 的网格上）
    ("lot_sz", 1.0),    # 改变张数量化结果
])
def test_plan_hash_sensitive_to_key_fields(field, val):
    base = _plan()
    changed = _plan(**{field: val})
    assert changed.plan_hash() != base.plan_hash()


# ---------------------------------------------------------------------------
# live 消费点（mock broker，不联网）
# ---------------------------------------------------------------------------


class _MockBroker:
    def __init__(self):
        self.calls = []

    def place_stop_loss(self, symbol, qty_base, trigger_px, *, trigger_px_type=None, algo_cl_ord_id=None):
        self.calls.append(dict(symbol=symbol, qty_base=qty_base, trigger_px=trigger_px,
                               trigger_px_type=trigger_px_type, algo_cl_ord_id=algo_cl_ord_id))
        return {"algo_id": "mock-algo-1", "algo_cl_ord_id": algo_cl_ord_id}


def test_place_stop_loss_from_plan_forwards_args():
    p = _plan()
    broker = _MockBroker()
    place_stop_loss_from_plan(broker, p)
    assert len(broker.calls) == 1
    call = broker.calls[0]
    assert call["symbol"] == "BTC/USDT"
    assert call["trigger_px"] == pytest.approx(p.stop_price)
    assert call["trigger_px_type"] == p.trigger_price_type
    assert call["algo_cl_ord_id"] == p.client_id
    assert call["qty_base"] == pytest.approx(p.qty_base)


def test_to_broker_stop_args_matches_plan():
    p = _plan()
    args = p.to_broker_stop_args()
    assert args["trigger_px"] == p.stop_price
    assert args["qty_base"] == p.qty_base
    assert args["algo_cl_ord_id"] == p.client_id


# ---------------------------------------------------------------------------
# live.runner.set_stop_from_plan 消费点（stub broker，不联网）
# ---------------------------------------------------------------------------


class _StubEx:
    def fetch_ohlcv(self, *a, **k):
        return []


class _StubBroker:
    is_futures = True
    SL_TRIGGER_PX_TYPE_DEFAULT = "last"

    def __init__(self):
        self.exchange = _StubEx()
        self.portfolio = object()


class _StubStrategy:
    warmup_bars = 0


def test_runner_set_stop_from_plan_consumes_same_plan(tmp_path):
    from quantbox.live.runner import LiveRunner

    runner = LiveRunner(
        ["BTC/USDT"], _StubStrategy(), _StubBroker(), timeframe="1m",
        lookback=1, log_dir=tmp_path, leverage=10,
        data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    p = _plan()
    runner.set_stop_from_plan(p)
    # set_stop 已消费计划止损价
    assert runner._stop_target["BTC/USDT"] == pytest.approx(p.stop_price)
    # 登记了 plan_hash/client_id 供 reconcile/dashboard 核验（同源）
    rec = runner._stop_plans["BTC/USDT"]
    assert rec["plan_hash"] == p.plan_hash()
    assert rec["client_id"] == p.client_id
    assert rec["trigger_price_type"] == "last"


def test_runner_rejects_plan_trigger_type_mismatch(tmp_path):
    from quantbox.live.runner import LiveRunner

    runner = LiveRunner(
        ["BTC/USDT"], _StubStrategy(), _StubBroker(), timeframe="1m",
        lookback=1, log_dir=tmp_path, leverage=10,
        data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    p = _plan(trigger_price_type="mark")  # broker 默认 last -> 不同源应拒
    with pytest.raises(ValueError):
        runner.set_stop_from_plan(p)
