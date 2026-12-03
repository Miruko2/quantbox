"""账户风险预算 + 风险反推定仓 + 杠杆资格（R2-1，AI_HANDOFF_NEXT 5.14.2）。

核心原则：**杠杆是上限，不是仓位放大器**。
- 仓位由"每笔/每篮允许亏掉账户的多少"反推，而不是所有杠杆都固定 size_frac=0.10。
- 同一策略从 5x 提到 10x/20x，允许保证金下降，但**账户最大计划亏损不随杠杆线性放大**。
- 杠杆资格由**自然止损空间**决定：结构安全上限 stop_cap = 0.3/leverage
  （= liq_distance*0.5，见 protective_stops）。自然止损 6% 最多 5x、3% 最多 10x、
  1.5% 才可能 20x。策略需要 5% 波动空间时，不得为了用 20x 强行收紧到 1.5%——
  该档直接 REJECT_UNSAFE_LEVERAGE。
- 篮子各腿先分配风险预算，再按相关性/同类币**聚合**：高度相关的同方向腿（如
  SOL/AVAX/SUI）不能当独立风险，整簇只按一个独立风险单位计。

防过拟合铁律：本模块所有数值都是**风控协议**，不允许按 OOS 收益网格搜索调优。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from quantbox.research.protective_stops import LIQ_COEF, STOP_CAP_FRACTION


# 结构性止损上限系数：stop_distance_cap = STOP_CAP_COEF / leverage。
# 与 protective_stops 同源（LIQ_COEF=0.6, STOP_CAP_FRACTION=0.5 -> 0.3）。
STOP_CAP_COEF = LIQ_COEF * STOP_CAP_FRACTION

# 无止损时的杠杆硬上限（与 sectional_momentum._MAX_LEVERAGE_WITH_STOP 一致的语义上界）。
_LEVERAGE_HARD_CAP = 20


class UnsafeLeverageError(ValueError):
    """给定自然止损空间下该杠杆不安全（自然止损 > 结构安全上限）。"""


# ---------------------------------------------------------------------------
# 风险预算协议
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskBudgetConfig:
    """账户级风险预算（冻结协议，不可按收益调参）。

    百分比均以账户权益为基数（0.0025 = 0.25%）。
    """

    # 单腿愿意亏掉账户权益的比例（默认 0.25%，硬上限 0.50%）
    risk_per_leg_pct: float = 0.0025
    # 单篮（多腿聚合后）愿意亏掉账户权益的比例（默认 1.00%）
    risk_per_basket_pct: float = 0.0100
    # 日亏损上限：达到后当天禁止新开仓，只允许减仓/平仓（默认 2.00%）
    daily_loss_limit_pct: float = 0.0200
    # 全账户占用保证金上限（默认 20%，允许放宽到 25%）
    max_total_margin_pct: float = 0.20
    # 单币保证金上限
    max_per_symbol_margin_pct: float = 0.10
    # 同方向合计保证金上限
    max_same_direction_margin_pct: float = 0.15
    # 单相关性簇合计保证金上限（相关同类币不当独立风险）
    max_cluster_margin_pct: float = 0.15
    # 全账户 gross 名义敞口 / 权益 上限（倍数）
    max_account_gross_notional_mult: float = 2.0
    # 连续止损次数达到该值后进入冷却/暂停开仓
    consecutive_stop_pause: int = 3

    # 校验用硬边界（协议自证，不可被收益覆盖）
    _RISK_PER_LEG_HARD_MAX: float = field(default=0.0050, repr=False)
    _MAX_TOTAL_MARGIN_HARD_MAX: float = field(default=0.25, repr=False)
    _DAILY_LOSS_HARD_MAX: float = field(default=0.05, repr=False)

    def __post_init__(self) -> None:
        # 所有比例/倍数都必须是有限正数（NaN/inf/<=0 一律拒绝）。
        _RATIO_FIELDS = (
            "risk_per_leg_pct",
            "risk_per_basket_pct",
            "daily_loss_limit_pct",
            "max_total_margin_pct",
            "max_per_symbol_margin_pct",
            "max_same_direction_margin_pct",
            "max_cluster_margin_pct",
            "max_account_gross_notional_mult",
        )
        for name in _RATIO_FIELDS:
            v = getattr(self, name)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0.0):
                raise ValueError(f"{name}={v} 必须是有限正数")

        # 硬上限（协议自证，不可被收益覆盖）
        if self.risk_per_leg_pct > self._RISK_PER_LEG_HARD_MAX + 1e-12:
            raise ValueError(
                f"risk_per_leg_pct={self.risk_per_leg_pct} 超过硬上限 {self._RISK_PER_LEG_HARD_MAX}"
            )
        if self.daily_loss_limit_pct > self._DAILY_LOSS_HARD_MAX + 1e-12:
            raise ValueError(
                f"daily_loss_limit_pct={self.daily_loss_limit_pct} 超过硬上限 {self._DAILY_LOSS_HARD_MAX}"
            )
        if self.max_total_margin_pct > self._MAX_TOTAL_MARGIN_HARD_MAX + 1e-12:
            raise ValueError(
                f"max_total_margin_pct={self.max_total_margin_pct} 超过硬上限 {self._MAX_TOTAL_MARGIN_HARD_MAX}"
            )

        # 必要关系（子集预算/上限不得超过其父集）
        if self.risk_per_leg_pct > self.risk_per_basket_pct + 1e-12:
            raise ValueError("risk_per_leg_pct 不得超过 risk_per_basket_pct")
        # 篮子计划亏损预算不得超过日亏损硬门（否则一个篮子就能击穿当日止损线）
        if self.risk_per_basket_pct > self.daily_loss_limit_pct + 1e-12:
            raise ValueError("risk_per_basket_pct 不得超过 daily_loss_limit_pct")
        # 单币保证金上限 <= 同方向 / 相关簇上限 <= 总账户上限
        if self.max_per_symbol_margin_pct > self.max_same_direction_margin_pct + 1e-12:
            raise ValueError("max_per_symbol_margin_pct 不得超过 max_same_direction_margin_pct")
        if self.max_per_symbol_margin_pct > self.max_cluster_margin_pct + 1e-12:
            raise ValueError("max_per_symbol_margin_pct 不得超过 max_cluster_margin_pct")
        if self.max_same_direction_margin_pct > self.max_total_margin_pct + 1e-12:
            raise ValueError("max_same_direction_margin_pct 不得超过 max_total_margin_pct")
        if self.max_cluster_margin_pct > self.max_total_margin_pct + 1e-12:
            raise ValueError("max_cluster_margin_pct 不得超过 max_total_margin_pct")

        if self.consecutive_stop_pause < 1:
            raise ValueError("consecutive_stop_pause 必须 >= 1")


# ---------------------------------------------------------------------------
# 杠杆资格（由自然止损空间决定）
# ---------------------------------------------------------------------------


def stop_distance_cap(leverage: float) -> float:
    """给定杠杆的结构性止损上限 = STOP_CAP_COEF / leverage。"""
    return STOP_CAP_COEF / max(float(leverage), 1.0)


def max_leverage_for_stop(natural_stop_distance: float, *, hard_cap: int = _LEVERAGE_HARD_CAP) -> int:
    """给定策略需要的自然止损空间，返回结构上允许的最大整数杠杆。

    需 natural_stop_distance <= STOP_CAP_COEF/leverage，即 leverage <= STOP_CAP_COEF/natural。
    向下取整并夹到 [0, hard_cap]。0 表示连 1x 都不满足（自然止损 > STOP_CAP_COEF）。
    """
    if not (natural_stop_distance > 0.0):
        raise ValueError(f"natural_stop_distance={natural_stop_distance} 必须 > 0")
    lev = math.floor(STOP_CAP_COEF / natural_stop_distance + 1e-9)
    return max(0, min(lev, hard_cap))


def assert_leverage_supported_by_stop(natural_stop_distance: float, leverage: float) -> None:
    """自然止损空间不支持该杠杆时抛 UnsafeLeverageError。

    禁止"为了用高杠杆而收紧止损"：调用方传入的是策略**本来需要**的波动空间。
    """
    max_lev = max_leverage_for_stop(natural_stop_distance)
    if leverage > max_lev:
        raise UnsafeLeverageError(
            f"自然止损 {natural_stop_distance:.4f} 只支持到 {max_lev}x，"
            f"请求 {leverage:g}x 不安全（需 <= {stop_distance_cap(leverage):.4f}）。"
            f"不得为使用高杠杆强行收紧止损。"
        )


# ---------------------------------------------------------------------------
# 风险反推定仓
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PositionSizing:
    """单腿风险反推定仓结果。

    planned_loss = equity * risk_budget_pct（**与杠杆无关**）。
    notional = planned_loss / stressed_loss_distance；margin = notional / leverage。
    杠杆升高时 margin 下降，但 planned_loss 不变——杠杆是上限不是放大器。
    """

    notional: float
    margin: float
    qty: float | None
    planned_loss: float
    stressed_loss_distance: float
    risk_budget_pct: float
    leverage: float
    margin_capped: bool  # 是否因单币保证金上限而被收缩


def size_position(
    *,
    equity: float,
    risk_budget_pct: float,
    natural_stop_distance: float,
    stressed_slippage: float,
    fees: float,
    leverage: float,
    price: float | None = None,
    max_margin_pct: float | None = None,
) -> PositionSizing:
    """由风险预算反推仓位。

    stressed_loss_distance = natural_stop_distance + stressed_slippage + fees。
    notional = equity * risk_budget_pct / stressed_loss_distance；margin = notional/leverage。

    若给定 max_margin_pct 且 margin 超过 equity*max_margin_pct，则按上限收缩 notional
    （更保守，planned_loss 随之下降），并标 margin_capped=True。
    """
    def _finite(name: str, v: float) -> float:
        if not (isinstance(v, (int, float)) and math.isfinite(v)):
            raise ValueError(f"{name}={v} 必须是有限数（拒绝 NaN/inf）")
        return float(v)

    equity = _finite("equity", equity)
    risk_budget_pct = _finite("risk_budget_pct", risk_budget_pct)
    natural_stop_distance = _finite("natural_stop_distance", natural_stop_distance)
    stressed_slippage = _finite("stressed_slippage", stressed_slippage)
    fees = _finite("fees", fees)
    leverage = _finite("leverage", leverage)

    if not (equity > 0):
        raise ValueError("equity 必须 > 0")
    if not (0.0 < risk_budget_pct):
        raise ValueError("risk_budget_pct 必须 > 0")
    if not (natural_stop_distance > 0):
        raise ValueError("natural_stop_distance 必须 > 0")
    if stressed_slippage < 0:
        raise ValueError("stressed_slippage 不得为负")
    if fees < 0:
        raise ValueError("fees 不得为负")
    if not (leverage >= 1.0):
        raise ValueError("leverage 必须 >= 1")
    if leverage > _LEVERAGE_HARD_CAP + 1e-9:
        raise ValueError(f"leverage={leverage:g} 超过项目硬上限 {_LEVERAGE_HARD_CAP}")
    if max_margin_pct is not None:
        max_margin_pct = _finite("max_margin_pct", max_margin_pct)
        if not (0.0 < max_margin_pct <= 1.0):
            raise ValueError("max_margin_pct 必须在 (0, 1]")
    stressed_loss_distance = natural_stop_distance + stressed_slippage + fees
    if not (stressed_loss_distance > 0):
        raise ValueError("stressed_loss_distance 必须 > 0")

    planned_loss = equity * risk_budget_pct
    notional = planned_loss / stressed_loss_distance
    margin = notional / leverage
    margin_capped = False

    if max_margin_pct is not None:
        margin_cap = equity * max_margin_pct
        if margin > margin_cap + 1e-12:
            margin = margin_cap
            notional = margin * leverage
            planned_loss = notional * stressed_loss_distance  # 收缩后的实际计划亏损（更小）
            margin_capped = True

    qty = (notional / price) if (price is not None and price > 0) else None
    return PositionSizing(
        notional=notional,
        margin=margin,
        qty=qty,
        planned_loss=planned_loss,
        stressed_loss_distance=stressed_loss_distance,
        risk_budget_pct=risk_budget_pct,
        leverage=float(leverage),
        margin_capped=margin_capped,
    )


# ---------------------------------------------------------------------------
# 篮子风险分配（相关性聚合，不把相关腿当独立风险）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegRiskSpec:
    """篮子内一条腿的风险输入。"""

    symbol: str
    side: int  # +1 / -1
    natural_stop_distance: float
    stressed_slippage: float
    fees: float
    leverage: float
    cluster: str  # 相关性簇标识（如 "L1-majors"/"SOL-eco"）；无相关就给唯一值


@dataclass(frozen=True)
class BasketRiskAllocation:
    """篮子风险分配结果。"""

    per_leg_risk_pct: dict[str, float]      # symbol -> 分配到的风险预算比例
    per_leg_sizing: dict[str, PositionSizing]
    total_planned_loss_pct: float           # 聚合后篮子计划亏损占权益比例
    n_independent_units: int                # 独立风险单位数（相关同向腿算一个）
    scaled_down: bool                        # 是否因超篮子预算被整体缩放


def _cluster_key(leg: LegRiskSpec) -> tuple[str, int]:
    """相关性单位 = (簇, 方向)。同簇同方向视为一个独立风险单位。"""
    return (leg.cluster, 1 if leg.side >= 0 else -1)


def allocate_basket_risk(
    legs: list[LegRiskSpec],
    cfg: RiskBudgetConfig,
    *,
    equity: float,
) -> BasketRiskAllocation:
    """把篮子风险预算分配到各腿，相关同向腿聚合为一个独立风险单位。

    规则：
    1. 按 (cluster, 方向) 分组；每组是一个"独立风险单位"，整组共享 **一份**
       risk_per_leg_pct（组内等分），因为高度相关同向腿会一起亏，不享受分散化。
    2. 各独立单位的风险预算合计若超过 risk_per_basket_pct，则整体等比缩放，
       使篮子计划亏损 <= risk_per_basket_pct。
    3. 每腿再用 size_position 反推 notional/margin（受单币保证金上限约束）。
    """
    if not legs:
        raise ValueError("篮子至少要有一条腿")

    # 每腿必须先满足自身杠杆资格（自然止损空间）
    for leg in legs:
        assert_leverage_supported_by_stop(leg.natural_stop_distance, leg.leverage)

    # 1. 分组
    groups: dict[tuple[str, int], list[LegRiskSpec]] = {}
    for leg in legs:
        groups.setdefault(_cluster_key(leg), []).append(leg)
    n_units = len(groups)

    # 2. 每个独立单位一份 risk_per_leg_pct；组内等分
    per_leg_risk_pct: dict[str, float] = {}
    for key, group_legs in groups.items():
        share = cfg.risk_per_leg_pct / len(group_legs)
        for leg in group_legs:
            per_leg_risk_pct[leg.symbol] = share

    # 3. 篮子预算约束：合计独立单位预算 = n_units * risk_per_leg_pct
    total_unit_budget = n_units * cfg.risk_per_leg_pct
    scaled_down = False
    if total_unit_budget > cfg.risk_per_basket_pct + 1e-15:
        scale = cfg.risk_per_basket_pct / total_unit_budget
        per_leg_risk_pct = {s: p * scale for s, p in per_leg_risk_pct.items()}
        scaled_down = True

    # 4. 每腿反推定仓
    per_leg_sizing: dict[str, PositionSizing] = {}
    for leg in legs:
        per_leg_sizing[leg.symbol] = size_position(
            equity=equity,
            risk_budget_pct=per_leg_risk_pct[leg.symbol],
            natural_stop_distance=leg.natural_stop_distance,
            stressed_slippage=leg.stressed_slippage,
            fees=leg.fees,
            leverage=leg.leverage,
            max_margin_pct=cfg.max_per_symbol_margin_pct,
        )

    total_planned_loss = sum(s.planned_loss for s in per_leg_sizing.values())
    total_planned_loss_pct = total_planned_loss / equity if equity > 0 else 0.0

    return BasketRiskAllocation(
        per_leg_risk_pct=per_leg_risk_pct,
        per_leg_sizing=per_leg_sizing,
        total_planned_loss_pct=total_planned_loss_pct,
        n_independent_units=n_units,
        scaled_down=scaled_down,
    )
