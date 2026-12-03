"""回测—Demo 同源的 StopPlan / RiskPlan（R2-4，AI_HANDOFF_NEXT 5.14.5）。

一个**版本化、可 hash** 的止损计划，由预注册策略在入场前产生，同一个 StopPlan 被：
  1. research/backtest 执行器消费（止损价/张数口径与回测一致）；
  2. live.runner.set_stop 消费（目标止损价）；
  3. OkxPerpDemoBroker.place_stop_loss 消费（reduceOnly 市价止损，见 to_broker_stop_args）；
  4. state/reconcile/heartbeat/dashboard 核验（plan_hash + client_id）。

这样"回测里算的止损"和"实盘挂的止损"是同一份口径，不会出现回测=一套、下单=另一套。

止损价距由结构性 fraction（protective_stops）给出、由风险预算反推仓位（risk_budget）、
用 OKX 真实分层 MMR 校验强平缓冲（liquidation）；tick/lot 量化后落地。缺任何前置或
止损未严格落在真实强平价之内 -> fail-closed，不生成计划。

本模块是纯计算 + 契约，不联网、不下单。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP

import math

from quantbox.risk.risk_budget import (
    RiskBudgetConfig,
    _LEVERAGE_HARD_CAP,
    assert_leverage_supported_by_stop,
    size_position,
)
from quantbox.risk.liquidation import (
    LiquidationSpecError,
    PositionTier,
    assert_mark_fresh,
    build_liquidation_context,
    effective_liquidation_distance,
    estimated_liquidation_price,
    estimated_liquidation_distance,
    mark_to_liquidation_distance,
    DEFAULT_TRIGGER_PRICE_TYPE,
    TRIGGER_PRICE_TYPES,
)
from datetime import datetime, timezone


# v2（R2.1-A）：部署路径改为"策略先给自然止损、风控再判杠杆"。
# 旧 v1 用 stop_fraction+leverage 反推自然止损（杠杆资格按构造恒通过），已作废；
# 任何 version != STOP_PLAN_VERSION 的 plan 一律 stale，不得静默进入运行路径。
STOP_PLAN_VERSION = 2


class StopPlanError(ValueError):
    """StopPlan 无法安全生成（前置缺失/止损未在强平价之内/量化异常）。"""


def assert_plan_current(plan: "StopPlan") -> None:
    """运行路径消费前的版本闸：非当前版本的 plan 一律拒绝（不静默兼容）。"""
    if getattr(plan, "version", None) != STOP_PLAN_VERSION:
        raise StopPlanError(
            f"StopPlan 版本 {getattr(plan, 'version', None)} 非当前 {STOP_PLAN_VERSION}，"
            f"旧版本 plan/hash 已 stale，禁止进入运行路径"
        )


# ---------------------------------------------------------------------------
# tick/lot 量化
# ---------------------------------------------------------------------------


def quantize_price(price: float, tick_sz: float, *, side: int) -> float:
    """把止损价对齐到 tick 网格。

    多头止损在下方：向下取整到 tick（更保守，止损更靠近强平前触发但不穿过网格）；
    空头止损在上方：向上取整到 tick。保证量化后仍是合法挂单价且不比原计划更松。
    """
    if tick_sz <= 0:
        raise StopPlanError(f"tick_sz={tick_sz} 非法")
    p = Decimal(str(price))
    t = Decimal(str(tick_sz))
    steps = p / t
    if side == 1:
        q = steps.to_integral_value(rounding=ROUND_DOWN)
    else:
        # 向上取整
        q = steps.to_integral_value(rounding=ROUND_DOWN)
        if q * t < p:
            q += 1
    return float(q * t)


def quantize_qty_contracts(qty_contracts: float, lot_sz: float) -> float:
    """把张数向下取整到 lot 网格（不能挂超过可成交的量）。"""
    if lot_sz <= 0:
        raise StopPlanError(f"lot_sz={lot_sz} 非法")
    q = Decimal(str(qty_contracts))
    l = Decimal(str(lot_sz))
    n = (q / l).to_integral_value(rounding=ROUND_DOWN)
    return float(n * l)


def deterministic_client_id(strategy: str, symbol: str, timeframe: str, bar_ts: str, action: str) -> str:
    """确定性 client id（同 bar 同 action 恒定），与 live.state.make_algo_cl_ord_id 同构。"""
    raw = f"stopplan|{strategy}|{symbol}|{timeframe}|{bar_ts}|{action}"
    digest = hashlib.md5(raw.encode()).hexdigest()[:24]
    cid = f"qs{digest}"
    return cid


# ---------------------------------------------------------------------------
# StopPlan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StopPlan:
    """入场前冻结的止损/风险计划（版本化、可 hash）。"""

    version: int
    symbol: str
    inst_id: str
    side: int  # +1 多 / -1 空
    entry_intent_price: float
    leverage: float
    # 风险与仓位
    risk_budget_pct: float
    notional: float
    margin: float
    planned_loss: float
    qty_base: float
    qty_contracts: float  # lot 量化后
    # 止损
    natural_stop_distance: float
    natural_stop_source: str  # 自然止损的可审计来源（策略信号配置，不得由杠杆/收益反推）
    stop_price: float  # tick 量化后
    trigger_price_type: str  # last/mark/index
    # 强平缓冲（OKX 分层 MMR **估算**，非交易所保证真实值）
    est_liq_price: float          # 估算强平价（mark 计价）
    est_liq_distance: float       # 入场到估算强平的正距离
    mark_liq_distance: float      # 当前 mark 到估算强平的正距离
    liq_stop_buffer: float        # 最悲观强平距离 - 量化后自然止损距离（必须 > 0）
    # 篮子/执行
    basket_id: str
    sync_exit_members: tuple[str, ...]
    max_exit_latency_ms: int
    # 溯源 hash + 确定性 id
    config_hash: str
    protocol_hash: str
    data_fingerprint: str
    spec_hash: str
    client_id: str

    def canonical(self) -> dict:
        """用于 hash 的规范化字段（排除 plan_hash 自身）。"""
        d = asdict(self)
        d["sync_exit_members"] = list(self.sync_exit_members)
        return d

    def plan_hash(self) -> str:
        blob = json.dumps(self.canonical(), sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def to_broker_stop_args(self) -> dict:
        """转成 OkxPerpDemoBroker.place_stop_loss 的参数（reduceOnly 市价止损）。

        止损方向与持仓相反：多头持仓 -> 卖出止损；空头 -> 买入止损（由 broker 依 side 处理，
        这里给 qty_base>0 + trigger_px + 触发价类型 + 确定性 client id）。
        """
        return {
            "symbol": self.symbol,
            "qty_base": self.qty_base,
            "trigger_px": self.stop_price,
            "trigger_px_type": self.trigger_price_type,
            "algo_cl_ord_id": self.client_id,
        }


def build_stop_plan(
    *,
    symbol: str,
    inst_id: str,
    side: int,
    entry_intent_price: float,
    leverage: float,
    natural_stop_distance: float,
    natural_stop_source: str,
    tiers: list[PositionTier],
    ct_val: float,
    tick_sz: float,
    lot_sz: float,
    equity: float,
    risk_config: RiskBudgetConfig,
    risk_budget_pct: float,
    stressed_slippage: float,
    fees: float,
    mark_price: float,
    data_ts: str,
    config_hash: str,
    protocol_hash: str,
    data_fingerprint: str,
    spec_hash: str,
    client_id: str,
    trigger_price_type: str = DEFAULT_TRIGGER_PRICE_TYPE,
    liq_fee_rate: float = 0.0,
    basket_id: str = "",
    sync_exit_members: tuple[str, ...] = (),
    max_exit_latency_ms: int = 5000,
    now: datetime | None = None,
    max_mark_age_sec: float = 60.0,
) -> StopPlan:
    """入场前构建 StopPlan，全程 fail-closed（R2.1-A 部署契约）。

    **契约（相对 v1 的关键纠偏）**：自然止损距离由策略/信号**先给出**并带可审计来源
    （natural_stop_source），风控**再**判定该杠杆是否合格；**不得**再用 leverage/stop_fraction
    或任何收益反推自然止损，因此杠杆资格不再按构造恒通过。

    - `assert_leverage_supported_by_stop(natural_stop_distance, leverage)`：5% 自然止损最多 6x，
      请求 10x/20x 直接 REJECT_UNSAFE_LEVERAGE（UnsafeLeverageError），不得自动收紧成 3%/1.5%。
    - `risk_budget_pct` 必须满足 0 < value <= risk_config.risk_per_leg_pct（后者 <= 0.5% 硬上限）。
    - 风险反推仓位（size_position），受单币保证金上限约束。
    - 张数 lot 量化、止损价 tick 量化后，**用最终实际张数重算** notional/margin/planned_loss，
      使计划字段与将要下单的数量/止损价一致（不留矛盾）。
    - 用 OKX 真实分层 MMR 算真实强平价，校验量化后止损**严格落在强平价之内**（buffer>0），否则拒。
    """
    if side not in (1, -1):
        raise StopPlanError(f"side 必须 +1/-1，收到 {side}")
    if not (isinstance(entry_intent_price, (int, float)) and math.isfinite(entry_intent_price) and entry_intent_price > 0):
        raise StopPlanError("entry_intent_price 必须是有限正数")
    if trigger_price_type not in TRIGGER_PRICE_TYPES:
        raise StopPlanError(f"trigger_price_type={trigger_price_type} 非法")
    if not client_id:
        raise StopPlanError("client_id 必须非空（确定性重试去重）")
    if not (ct_val > 0):
        raise StopPlanError("ct_val 必须 > 0")
    if not (isinstance(natural_stop_distance, (int, float)) and math.isfinite(natural_stop_distance) and natural_stop_distance > 0):
        raise StopPlanError("natural_stop_distance 必须是有限正数（由策略给出，不得反推）")
    if not (isinstance(natural_stop_source, str) and natural_stop_source.strip()):
        raise StopPlanError("natural_stop_source 必须非空（自然止损的可审计来源）")

    # risk_budget_pct 上界：不得超过单腿风险预算（后者已被 RiskBudgetConfig 限在 0.5% 硬上限内）。
    if not (isinstance(risk_budget_pct, (int, float)) and math.isfinite(risk_budget_pct) and risk_budget_pct > 0):
        raise StopPlanError("risk_budget_pct 必须是有限正数")
    if risk_budget_pct > risk_config.risk_per_leg_pct + 1e-12:
        raise StopPlanError(
            f"risk_budget_pct={risk_budget_pct} 超过单腿风险预算 "
            f"risk_per_leg_pct={risk_config.risk_per_leg_pct}"
        )

    # 杠杆资格：自然止损**先**决定杠杆是否合格（不安全直接 REJECT_UNSAFE_LEVERAGE）。
    assert_leverage_supported_by_stop(natural_stop_distance, leverage)

    if not (equity > 0):
        raise StopPlanError("equity 必须 > 0")
    sizing = size_position(
        equity=equity,
        risk_budget_pct=risk_budget_pct,
        natural_stop_distance=natural_stop_distance,
        stressed_slippage=stressed_slippage,
        fees=fees,
        leverage=leverage,
        price=None,
        max_margin_pct=risk_config.max_per_symbol_margin_pct,
    )

    # 张数：名义（绝对 USDT）/ (入场价 * 合约面值)，再 lot 量化（向下取整，不超过可成交量）。
    raw_qty_contracts = sizing.notional / (entry_intent_price * ct_val)
    qty_contracts = quantize_qty_contracts(raw_qty_contracts, lot_sz)
    if qty_contracts <= 0:
        raise StopPlanError("量化后张数为 0（名义太小或 lot 太大），无法下单")
    qty_base = qty_contracts * ct_val

    # 止损价（tick 量化）
    if side == 1:
        raw_stop = entry_intent_price * (1.0 - natural_stop_distance)
    else:
        raw_stop = entry_intent_price * (1.0 + natural_stop_distance)
    stop_price = quantize_price(raw_stop, tick_sz, side=side)
    if not (stop_price > 0):
        raise StopPlanError("量化后止损价 <= 0，拒绝生成计划")

    # 量化后实际止损距离（多空均为正；量化会略微放大距离，风险口径取实际值更保守）
    if side == 1:
        stop_dist_after_quant = 1.0 - stop_price / entry_intent_price
    else:
        stop_dist_after_quant = stop_price / entry_intent_price - 1.0
    if not (stop_dist_after_quant > 0):
        raise StopPlanError("量化后止损距离 <= 0，拒绝生成计划")

    # 用最终实际张数/止损价重算 notional/margin/planned_loss，保证计划字段与下单量一致。
    final_notional = qty_contracts * ct_val * entry_intent_price
    final_margin = final_notional / leverage
    stressed_loss_distance_final = stop_dist_after_quant + float(stressed_slippage) + float(fees)
    final_planned_loss = final_notional * stressed_loss_distance_final

    # 估算强平价（OKX 分层 MMR）——按最终量化张数选档；mark/data_ts 在 ctx 里已校验有限/带时区
    ctx = build_liquidation_context(
        inst_id=inst_id, tiers=tiers, side=side, entry_price=entry_intent_price,
        leverage=leverage, num_contracts=qty_contracts, ct_val=ct_val,
        mark_price=mark_price, data_ts=data_ts, liq_fee_rate=liq_fee_rate,
        trigger_price_type=trigger_price_type,
    )
    # 行情时效 fail-closed：陈旧 mark 不得用于估算强平/生成计划。
    try:
        assert_mark_fresh(ctx, now=now, max_age_sec=max_mark_age_sec)
    except LiquidationSpecError as exc:
        raise StopPlanError(str(exc)) from exc

    est_liq_price = estimated_liquidation_price(ctx)
    est_liq_dist = estimated_liquidation_distance(ctx)
    mark_liq_dist = mark_to_liquidation_distance(ctx)
    # 安全校验用最悲观（最近）的强平距离：min(入场估算, 当前mark, 保守0.6/lev)。
    pessimistic_liq_dist = effective_liquidation_distance(ctx)

    # 校验量化后止损严格落在最悲观强平距离之内（buffer>0）
    liq_stop_buffer = pessimistic_liq_dist - stop_dist_after_quant
    if liq_stop_buffer <= 0:
        raise StopPlanError(
            f"量化后止损距离 {stop_dist_after_quant:.4f} 未落在最悲观强平距离 "
            f"{pessimistic_liq_dist:.4f} 之内（buffer<=0），拒绝生成计划"
        )

    return StopPlan(
        version=STOP_PLAN_VERSION,
        symbol=symbol, inst_id=inst_id, side=side,
        entry_intent_price=entry_intent_price, leverage=leverage,
        risk_budget_pct=risk_budget_pct,
        notional=final_notional, margin=final_margin, planned_loss=final_planned_loss,
        qty_base=qty_base, qty_contracts=qty_contracts,
        natural_stop_distance=natural_stop_distance,
        natural_stop_source=natural_stop_source,
        stop_price=stop_price,
        trigger_price_type=trigger_price_type,
        est_liq_price=est_liq_price, est_liq_distance=est_liq_dist,
        mark_liq_distance=mark_liq_dist,
        liq_stop_buffer=liq_stop_buffer,
        basket_id=basket_id, sync_exit_members=tuple(sync_exit_members),
        max_exit_latency_ms=int(max_exit_latency_ms),
        config_hash=config_hash, protocol_hash=protocol_hash,
        data_fingerprint=data_fingerprint, spec_hash=spec_hash,
        client_id=client_id,
    )


def place_stop_loss_from_plan(broker, plan: StopPlan):
    """用 StopPlan 在 broker 上挂原生止损（同源消费点 #3）。

    broker 需实现 place_stop_loss(symbol, qty_base, trigger_px, *, trigger_px_type, algo_cl_ord_id)。
    这里只做参数转发，不连接真实 Demo；测试用 mock broker。
    """
    args = plan.to_broker_stop_args()
    return broker.place_stop_loss(
        args["symbol"], args["qty_base"], args["trigger_px"],
        trigger_px_type=args["trigger_px_type"], algo_cl_ord_id=args["algo_cl_ord_id"],
    )
