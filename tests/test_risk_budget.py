"""风险预算 + 风险反推定仓 + 杠杆资格测试（R2-1，5.14.2）。

核心不变式：
- R1 杠杆资格由自然止损决定（6%->5x, 3%->10x, 1.5%->20x）。
- R2 planned_loss = equity*risk_budget_pct，**与杠杆无关**（杠杆是上限不是放大器）。
- R3 提高杠杆只降 margin，不放大账户计划亏损。
- R4 单币保证金上限收缩仓位时 planned_loss 更小、margin_capped=True。
- R5 篮子相关同向腿聚合为一个独立风险单位，不当独立风险。
- R6 篮子计划亏损 <= risk_per_basket_pct（必要时整体缩放）。
- R7 协议参数越界即拒绝（不可按收益放宽）。
- R8 确定性。
"""
from __future__ import annotations

import random

import pytest

from quantbox.risk import (
    BasketRiskAllocation,
    LegRiskSpec,
    RiskBudgetConfig,
    STOP_CAP_COEF,
    UnsafeLeverageError,
    allocate_basket_risk,
    assert_leverage_supported_by_stop,
    max_leverage_for_stop,
    size_position,
)
from quantbox.risk.risk_budget import stop_distance_cap


# ---------------------------------------------------------------------------
# R7 协议校验
# ---------------------------------------------------------------------------


def test_default_config_valid():
    cfg = RiskBudgetConfig()
    assert cfg.risk_per_leg_pct == 0.0025
    assert cfg.risk_per_basket_pct == 0.0100
    assert cfg.daily_loss_limit_pct == 0.0200
    assert 0.20 <= cfg.max_total_margin_pct <= 0.25


@pytest.mark.parametrize("kwargs", [
    {"risk_per_leg_pct": 0.0},
    {"risk_per_leg_pct": 0.006},        # > 0.50% 硬上限
    {"risk_per_leg_pct": 0.02, "risk_per_basket_pct": 0.01},  # leg > basket
    {"daily_loss_limit_pct": 0.06},     # > 5% 硬上限
    {"max_total_margin_pct": 0.30},     # > 25% 硬上限
    {"consecutive_stop_pause": 0},
])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        RiskBudgetConfig(**kwargs)


# ---------------------------------------------------------------------------
# R1 杠杆资格
# ---------------------------------------------------------------------------


def test_stop_cap_coef_is_0_3():
    assert STOP_CAP_COEF == pytest.approx(0.3)
    assert stop_distance_cap(5) == pytest.approx(0.06)
    assert stop_distance_cap(10) == pytest.approx(0.03)
    assert stop_distance_cap(20) == pytest.approx(0.015)


@pytest.mark.parametrize("natural,expected", [
    (0.06, 5), (0.03, 10), (0.015, 20),
    (0.12, 2), (0.30, 1), (0.5, 0),
    (0.01, 20),  # 更紧的止损被 hard_cap 夹到 20
])
def test_max_leverage_for_stop(natural, expected):
    assert max_leverage_for_stop(natural) == expected


def test_leverage_eligibility_gate():
    # 自然止损 5% -> 最多 6x；请求 10x/20x 应拒
    assert_leverage_supported_by_stop(0.05, 5)  # ok
    assert_leverage_supported_by_stop(0.05, 6)  # 0.3/0.05=6 ok
    with pytest.raises(UnsafeLeverageError):
        assert_leverage_supported_by_stop(0.05, 10)
    with pytest.raises(UnsafeLeverageError):
        assert_leverage_supported_by_stop(0.05, 20)


def test_max_leverage_rejects_bad_natural():
    with pytest.raises(ValueError):
        max_leverage_for_stop(0.0)
    with pytest.raises(ValueError):
        max_leverage_for_stop(-0.01)


# ---------------------------------------------------------------------------
# R2/R3 风险反推定仓 + 杠杆不放大计划亏损
# ---------------------------------------------------------------------------


def test_size_position_basic():
    s = size_position(equity=100_000, risk_budget_pct=0.0025,
                      natural_stop_distance=0.015, stressed_slippage=0.001, fees=0.0005,
                      leverage=20, price=100.0)
    assert s.planned_loss == pytest.approx(100_000 * 0.0025)  # 250
    assert s.stressed_loss_distance == pytest.approx(0.0165)
    assert s.notional == pytest.approx(250 / 0.0165)
    assert s.margin == pytest.approx(s.notional / 20)
    assert s.qty == pytest.approx(s.notional / 100.0)
    assert s.margin_capped is False


def test_planned_loss_invariant_across_leverage():
    """R3：同风险预算/同止损，杠杆 5/10/20 -> planned_loss 与 notional 不变，margin 递减。"""
    common = dict(equity=100_000, risk_budget_pct=0.0025,
                  natural_stop_distance=0.015, stressed_slippage=0.001, fees=0.0005)
    s5 = size_position(**common, leverage=5)
    s10 = size_position(**common, leverage=10)
    s20 = size_position(**common, leverage=20)
    # 计划亏损完全相同（杠杆不放大账户风险）
    assert s5.planned_loss == pytest.approx(s10.planned_loss) == pytest.approx(s20.planned_loss)
    # 名义敞口相同（由风险和止损决定，与杠杆无关）
    assert s5.notional == pytest.approx(s10.notional) == pytest.approx(s20.notional)
    # 保证金随杠杆递减
    assert s5.margin > s10.margin > s20.margin
    assert s10.margin == pytest.approx(s5.margin / 2)
    assert s20.margin == pytest.approx(s5.margin / 4)


def test_margin_cap_shrinks_position():
    # 极小止损 + 高风险预算 -> notional 巨大, margin 触及单币上限
    # notional=0.005*1e5/0.003=166666.7, 10x -> margin=16666.7 > 10%*1e5=10000 -> 收缩
    s = size_position(equity=100_000, risk_budget_pct=0.005,
                      natural_stop_distance=0.002, stressed_slippage=0.0005, fees=0.0005,
                      leverage=10, max_margin_pct=0.10)
    assert s.margin_capped is True
    assert s.margin == pytest.approx(100_000 * 0.10)
    assert s.notional == pytest.approx(s.margin * 10)
    # 收缩后计划亏损小于未收缩的 equity*risk_budget_pct
    assert s.planned_loss < 100_000 * 0.005


@pytest.mark.parametrize("kwargs", [
    {"equity": 0},
    {"equity": -1},
    {"risk_budget_pct": 0},
    {"leverage": 0.5},
])
def test_size_position_validation(kwargs):
    base = dict(equity=100_000, risk_budget_pct=0.0025, natural_stop_distance=0.015,
                stressed_slippage=0.001, fees=0.0005, leverage=10)
    base.update(kwargs)
    with pytest.raises(ValueError):
        size_position(**base)


# ---------------------------------------------------------------------------
# R5/R6 篮子风险分配
# ---------------------------------------------------------------------------


def _leg(sym, side, cluster, *, natural=0.015, lev=20):
    return LegRiskSpec(symbol=sym, side=side, natural_stop_distance=natural,
                       stressed_slippage=0.001, fees=0.0005, leverage=lev, cluster=cluster)


def test_independent_legs_each_get_full_leg_budget():
    cfg = RiskBudgetConfig()  # leg 0.25%, basket 1.00%
    legs = [_leg("BTC", 1, "c1"), _leg("ETH", -1, "c2")]  # 不同簇 -> 2 个独立单位
    alloc = allocate_basket_risk(legs, cfg, equity=100_000)
    assert alloc.n_independent_units == 2
    assert alloc.scaled_down is False
    for s in ("BTC", "ETH"):
        assert alloc.per_leg_risk_pct[s] == pytest.approx(0.0025)
    # 篮子计划亏损 = 2 * 0.25% = 0.5% <= 1%
    assert alloc.total_planned_loss_pct == pytest.approx(0.005, abs=1e-6)


def test_correlated_same_direction_legs_share_one_unit():
    """R5：SOL/AVAX/SUI 同簇同向 -> 只算一个独立风险单位，合计一份 leg 预算。"""
    cfg = RiskBudgetConfig()
    legs = [_leg("SOL", 1, "alt-l1"), _leg("AVAX", 1, "alt-l1"), _leg("SUI", 1, "alt-l1")]
    alloc = allocate_basket_risk(legs, cfg, equity=100_000)
    assert alloc.n_independent_units == 1
    # 三腿等分一份 0.25%
    for s in ("SOL", "AVAX", "SUI"):
        assert alloc.per_leg_risk_pct[s] == pytest.approx(0.0025 / 3)
    # 合计仍是一份 leg 预算（不是 3 份）
    total = sum(alloc.per_leg_risk_pct.values())
    assert total == pytest.approx(0.0025)


def test_opposite_directions_same_cluster_are_separate_units():
    cfg = RiskBudgetConfig()
    legs = [_leg("SOL", 1, "alt-l1"), _leg("AVAX", -1, "alt-l1")]  # 同簇但反向
    alloc = allocate_basket_risk(legs, cfg, equity=100_000)
    assert alloc.n_independent_units == 2


def test_basket_budget_scaling_when_too_many_units():
    """R6：独立单位过多使合计超篮子预算 -> 整体缩放，篮子计划亏损 <= 1%。"""
    cfg = RiskBudgetConfig()  # leg 0.25%, basket 1.00% -> 最多 4 个独立单位不缩放
    legs = [_leg(f"C{i}", 1, f"c{i}") for i in range(6)]  # 6 个独立单位 -> 1.5% > 1%
    alloc = allocate_basket_risk(legs, cfg, equity=100_000)
    assert alloc.n_independent_units == 6
    assert alloc.scaled_down is True
    assert alloc.total_planned_loss_pct <= cfg.risk_per_basket_pct + 1e-9
    # 缩放后每腿 = 0.25% * (1% / 1.5%)
    for i in range(6):
        assert alloc.per_leg_risk_pct[f"C{i}"] == pytest.approx(0.0025 * (0.01 / 0.015))


def test_basket_rejects_leg_with_unsafe_leverage():
    cfg = RiskBudgetConfig()
    # 自然止损 5% 只支持 6x，却请求 20x -> 整篮拒绝
    legs = [_leg("BTC", 1, "c1"), _leg("BAD", -1, "c2", natural=0.05, lev=20)]
    with pytest.raises(UnsafeLeverageError):
        allocate_basket_risk(legs, cfg, equity=100_000)


# ---------------------------------------------------------------------------
# fuzz：篮子预算上界 + 单币保证金上限 + 确定性
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(50))
def test_fuzz_basket_within_budget_and_margin_caps(seed):
    rng = random.Random(seed)
    cfg = RiskBudgetConfig()
    n = rng.randint(1, 8)
    legs = []
    for k in range(n):
        # 先定自然止损，再选合法杠杆，保证资格
        natural = rng.choice([0.015, 0.02, 0.03, 0.05, 0.06])
        max_lev = max_leverage_for_stop(natural)
        lev = rng.randint(1, max_lev)
        side = rng.choice([1, -1])
        cluster = rng.choice(["a", "b", "c", "d"])
        legs.append(_leg(f"S{k}", side, cluster, natural=natural, lev=lev))
    alloc = allocate_basket_risk(legs, cfg, equity=100_000)

    # R6：篮子计划亏损不超过预算
    assert alloc.total_planned_loss_pct <= cfg.risk_per_basket_pct + 1e-9
    # 每腿保证金不超过单币上限
    for s in alloc.per_leg_sizing.values():
        assert s.margin <= 100_000 * cfg.max_per_symbol_margin_pct + 1e-6
    # 独立单位数 = 不同 (cluster, 方向) 组合数
    units = {(leg.cluster, 1 if leg.side >= 0 else -1) for leg in legs}
    assert alloc.n_independent_units == len(units)


@pytest.mark.parametrize("seed", range(20))
def test_fuzz_determinism(seed):
    rng = random.Random(seed)
    cfg = RiskBudgetConfig()
    legs = [_leg(f"S{k}", rng.choice([1, -1]), rng.choice(["a", "b", "c"]),
                 natural=0.015, lev=rng.randint(1, 20)) for k in range(rng.randint(1, 6))]
    a1 = allocate_basket_risk(legs, cfg, equity=100_000)
    a2 = allocate_basket_risk(legs, cfg, equity=100_000)
    assert a1.per_leg_risk_pct == a2.per_leg_risk_pct
    assert a1.total_planned_loss_pct == a2.total_planned_loss_pct
