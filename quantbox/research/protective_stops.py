"""通用**模拟**保护止损 + 整篮同步退出协议（研究/回测执行层基础设施）。

术语（R2-0.3 冻结）：本模块是**回测模拟**的保护退出语义，**不是** OKX 原生算法止损。
只有当 `StopPlan` 通过同源适配器真正生成并核验 OKX reduceOnly 算法止损单
（`live.runner.set_stop` -> `OkxPerpDemoBroker.place_stop_loss`）后，才能称"OKX 原生保护止损"。
在此之前，一切表述统一为"模拟保护止损 / 保护退出协议"。

动机（AI_HANDOFF_NEXT v46l 定下的下一主线）
--------------------------------------------------
look_004（8 周截面反转篮子）在 **5x 无止损**下 90 个篮子打出 **60 次强平**，
主档 MDD 31.43%，被永久判为 REJECT_LIQUIDATION。根因不是 alpha，而是执行/风险层：
无止损时引擎（`sectional_momentum._MAX_LEVERAGE_NO_STOP=5`）只允许 <=5x，且 5x 的
12% 强平价距在 crypto 高波动下仍频繁被击穿；空头腿（做空过去赢家）尤其危险。

本模块把"5x 为何频繁强平"当作**通用的、与具体 alpha 无关**的执行层问题来解：
在强平价**之前**放置一个模拟保护止损，把"损失全部保证金的强平"转换成"损失可控
比例的止损"，并保证整篮（多腿）**原子同步退出**——任一腿触发保护退出时，全篮在
同一根 bar 一起离场，绝不留孤儿腿。

防过拟合铁律（本模块的设计约束）
--------------------------------------------------
1. **止损价距是结构性约束，不是调出来的参数**：
   `liq_distance = 0.6/leverage`；`stop_distance = fraction_of_cap * stop_distance_cap`，
   其中 `stop_distance_cap = liq_distance * STOP_CAP_FRACTION(=0.5)`，`fraction_of_cap ∈ (0,1]`。
   于是 `stop_distance` 永远严格 < `liq_distance`（止损总在强平价之内先触发）。
   这个关系由几何/风控推导，**不是**从任何回测收益里挑的"最优值"。
2. **不在 look_004 历史上加止损重跑，也不用收益挑 stop 参数**。本模块只定义并用
   合成数据/property/fuzz 验证执行语义；alpha 研究须另起回合、先预注册正交家族。
3. **成交口径保守（不制造前视优势）**：
   - 跳空穿越止损按该 bar 的 **open** 成交（比 stop_price 更差），不假设恰在 stop 成交。
   - 同步退出腿按触发 bar 的 **close** 成交（close 发生在触发事件之后，可实现），
     并收一次额外单边成本（taker + slippage），与 `sectional_momentum` 的 X6c 口径一致。
   - 同一 bar 内多腿都触发时，1d 粒度无法判定先后，全部记为触发腿（intrabar 未知）。

property/fuzz 测试见 ``tests/test_protective_stops.py``。
"""
from __future__ import annotations

from dataclasses import dataclass


# 止损价距上限相对强平价距的比例（与 swing_backtest.LeverageModel.stop_distance_cap 一致）。
STOP_CAP_FRACTION = 0.5

# 逐仓强平价距的保守系数：liq_distance = LIQ_COEF / leverage（与 LeverageModel 一致）。
LIQ_COEF = 0.6


class UnsafeStopError(ValueError):
    """止损价距不安全（<=0 或超过 liq_distance * STOP_CAP_FRACTION）。"""


# ---------------------------------------------------------------------------
# 结构性距离推导（纯函数，无数据依赖）
# ---------------------------------------------------------------------------


def liq_distance_for_leverage(leverage: float) -> float:
    """逐仓强平价距的保守估计 = LIQ_COEF / max(leverage, 1)。"""
    return LIQ_COEF / max(float(leverage), 1.0)


def stop_distance_cap(leverage: float) -> float:
    """给定杠杆下允许的最大止损价距 = liq_distance * STOP_CAP_FRACTION。

    止损必须远小于强平价距，才能在强平前先离场。超过此上限即不安全。
    """
    return liq_distance_for_leverage(leverage) * STOP_CAP_FRACTION


def assert_stop_safe(stop_distance: float, leverage: float) -> None:
    """止损价距不安全时抛 UnsafeStopError（0 < stop_distance <= cap）。"""
    cap = stop_distance_cap(leverage)
    if not (stop_distance > 0.0):
        raise UnsafeStopError(f"stop_distance={stop_distance} 必须 > 0")
    if stop_distance > cap + 1e-12:
        raise UnsafeStopError(
            f"stop_distance={stop_distance:.6f} 超过 {leverage:g}x 安全上限 {cap:.6f} "
            f"(=liq_distance*{STOP_CAP_FRACTION})"
        )


def stop_distance_from_fraction(leverage: float, fraction_of_cap: float) -> float:
    """由"占上限的比例"结构性地得到止损价距，保证一定安全。

    fraction_of_cap ∈ (0, 1]；返回 fraction_of_cap * stop_distance_cap(leverage)。
    因为上限本身已 < liq_distance，任何合法 fraction 得到的止损都严格在强平价之内。
    """
    if not (0.0 < fraction_of_cap <= 1.0):
        raise ValueError(f"fraction_of_cap={fraction_of_cap} 必须在 (0, 1]")
    return fraction_of_cap * stop_distance_cap(leverage)


# ---------------------------------------------------------------------------
# 单腿保护退出扫描
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LegExit:
    """单腿保护退出结果（相对入场 bar 的偏移量）。

    exit_offset: 退出发生在入场后第几根 bar（0 = 入场后第一根）。
    exit_price:  成交价。
    exit_reason: "stop" | "stop_gap" | "time_exit"。
    max_adverse: 持仓窗口内最不利价位相对入场价的比例（<=0）。
    protective:  是否由保护止损触发（stop/stop_gap）。
    liq_would_breach_offset: 若无止损，第一根会触及强平价的 bar 偏移（None=不会）。
      仅用于对照/审计——保护止损存在时不会走到强平。
    gapped_through_liq: 触发 bar 的 open 是否已跳空穿过强平价（唯一止损也救不了的情形）。
    """

    exit_offset: int
    exit_price: float
    exit_reason: str
    max_adverse: float
    protective: bool
    liq_would_breach_offset: int | None
    gapped_through_liq: bool


def find_leg_protective_exit(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    *,
    side: int,
    entry_price: float,
    stop_distance: float,
    leverage: float,
    max_hold: int | None = None,
) -> LegExit:
    """扫描入场后的 bar，返回单腿的首个保护退出。

    bar 列表是**入场之后**的连续 OHLC（opens[0] 即入场后第一根 bar）。
    side=+1 多头 / -1 空头。stop_distance 必须已通过 assert_stop_safe。

    成交口径（无前视、保守）：
    - long: stop_price = entry*(1-stop_distance)；liq_price = entry*(1-liq_distance)。
      因 stop_distance < liq_distance，stop_price > liq_price，下跌时先碰 stop。
      · 若某 bar open <= stop_price（跳空穿止损）：按 open 成交，reason="stop_gap"。
      · 否则若 low <= stop_price（盘中触及）：按 stop_price 成交，reason="stop"。
      · 都没触发则持有到 max_hold-1，按该 bar close 平仓，reason="time_exit"。
    - short 对称（方向取反）。

    同时记录"若无止损第一根会触及强平价的 bar"，用于对照：保护退出 offset 必然
    <= 该 offset（除非同一根 bar 直接跳空穿过强平价，此时 open 成交、gapped_through_liq=True，
    这是隔夜跳空、任何止损单都无法避免的诚实最坏情形）。
    """
    assert_stop_safe(stop_distance, leverage)
    if side not in (1, -1):
        raise ValueError(f"side 必须是 +1/-1，收到 {side}")
    if not (entry_price > 0):
        raise ValueError(f"entry_price 必须 > 0，收到 {entry_price}")

    n = len(opens)
    if not (len(highs) == len(lows) == len(closes) == n):
        raise ValueError("OHLC 序列长度必须一致")
    if max_hold is None:
        max_hold = n
    last = min(max_hold, n) - 1
    if last < 0:
        raise ValueError("bar 序列为空或 max_hold<=0，无法退出")

    liq_distance = liq_distance_for_leverage(leverage)
    if side == 1:
        stop_price = entry_price * (1.0 - stop_distance)
        liq_price = entry_price * (1.0 - liq_distance)
    else:
        stop_price = entry_price * (1.0 + stop_distance)
        liq_price = entry_price * (1.0 + liq_distance)

    max_adv = 0.0
    liq_would_breach_offset: int | None = None

    for b in range(0, last + 1):
        op = float(opens[b])
        hi = float(highs[b])
        lo = float(lows[b])
        cl = float(closes[b])

        # 记录最不利价位（<=0 为不利）
        if side == 1:
            adv = lo / entry_price - 1.0
        else:
            adv = entry_price / hi - 1.0 if hi > 0 else 0.0
        max_adv = min(max_adv, adv)

        # 记录首个会触及强平价的 bar（对照用）
        if liq_would_breach_offset is None:
            if side == 1 and lo <= liq_price:
                liq_would_breach_offset = b
            elif side == -1 and hi >= liq_price:
                liq_would_breach_offset = b

        if side == 1:
            if op <= stop_price:
                # 跳空穿止损：按 open 成交（比 stop 更差）
                return LegExit(
                    exit_offset=b, exit_price=op, exit_reason="stop_gap",
                    max_adverse=max_adv, protective=True,
                    liq_would_breach_offset=liq_would_breach_offset,
                    gapped_through_liq=(op <= liq_price),
                )
            if lo <= stop_price:
                return LegExit(
                    exit_offset=b, exit_price=stop_price, exit_reason="stop",
                    max_adverse=max_adv, protective=True,
                    liq_would_breach_offset=liq_would_breach_offset,
                    gapped_through_liq=False,
                )
        else:
            if op >= stop_price:
                return LegExit(
                    exit_offset=b, exit_price=op, exit_reason="stop_gap",
                    max_adverse=max_adv, protective=True,
                    liq_would_breach_offset=liq_would_breach_offset,
                    gapped_through_liq=(op >= liq_price),
                )
            if hi >= stop_price:
                return LegExit(
                    exit_offset=b, exit_price=stop_price, exit_reason="stop",
                    max_adverse=max_adv, protective=True,
                    liq_would_breach_offset=liq_would_breach_offset,
                    gapped_through_liq=False,
                )

        if b == last:
            return LegExit(
                exit_offset=b, exit_price=cl, exit_reason="time_exit",
                max_adverse=max_adv, protective=False,
                liq_would_breach_offset=liq_would_breach_offset,
                gapped_through_liq=False,
            )

    # 理论上不可达（循环内 b==last 必返回）
    raise RuntimeError("find_leg_protective_exit 未能退出——不应发生")


def realized_leg_return(exit: LegExit, *, side: int, entry_price: float) -> float:
    """单腿价格收益（1x 名义，未含成本/funding）。side=+1/-1。"""
    px = exit.exit_price
    if side == 1:
        return px / entry_price - 1.0
    return entry_price / px - 1.0 if px > 0 else 0.0


# ---------------------------------------------------------------------------
# 整篮同步退出协议
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BasketLegSpec:
    """篮子里一条腿的定义（喂给同步退出协议）。

    symbol/side/entry_price + 入场后的 OHLC 序列（等长、同一时间轴）。
    """

    symbol: str
    side: int
    entry_price: float
    opens: list[float]
    highs: list[float]
    lows: list[float]
    closes: list[float]


@dataclass(frozen=True)
class BasketLegResult:
    """篮子内单腿的最终退出（经同步协议裁决后）。

    注意：exit_offset 是**会计意图**上的整篮同步 bar（basket_exit_intent），
    回测里假设该腿在同一 bar 成交（fill）。这只表示会计/意图原子，**不代表**
    交易所层面 N 币跨腿原子成交（真实成交价/延迟/部分成交由 R2-4 的 live 状态机处理）。
    """

    symbol: str
    side: int
    entry_price: float
    exit_offset: int
    exit_price: float
    exit_reason: str  # "stop" | "stop_gap" | "protective_sync_exit" | "time_exit"
    is_trigger: bool  # 是不是触发本次同步退出的腿
    is_sync: bool  # 是不是被别的腿拖着同步退出的腿
    extra_exit_cost: float  # 同步退出腿的额外单边成本（触发腿=0）
    max_adverse: float
    gap_through_liq: bool = False  # 触发腿是否跳空穿过强平价（止损也救不了的真强平）


@dataclass(frozen=True)
class BasketExit:
    """整篮同步退出裁决结果。"""

    exit_offset: int
    legs: list[BasketLegResult]
    trigger_symbols: list[str]  # 在 exit_offset 触发保护退出的腿（可能多条）
    any_protective: bool  # 是否由保护止损触发（否则是时间到期）
    intrabar_order_unknown: bool  # 多腿同 bar 触发，先后未知
    liquidation_avoided: bool  # 是否有腿本会强平、但被保护止损在同 bar 或更早拦下


def apply_basket_sync_exit(
    legs: list[BasketLegSpec],
    *,
    leverage: float,
    stop_distance: float,
    sync_exit_cost: float | dict[str, float],
    max_hold: int | None = None,
) -> BasketExit:
    """整篮原子同步退出：任一腿触发保护退出，全篮在同一 bar 一起离场。

    这是**双腿与 N 腿共用的唯一执行器**（R2-3）：sectional_momentum（2 腿）与
    sectional_basket（N 腿）都调用它裁决退出 bar/价格/触发归属，各自再做 funding/成本/PnL，
    不再各写一份分叉的 pair-only / basket-only 同步退出逻辑。

    步骤：
    1. 对每条腿独立扫描保护退出（find_leg_protective_exit）。
    2. 取所有"触发保护退出"腿里最早的 exit_offset 作为整篮同步 bar（basket_exit_intent）。
       没有任何腿触发 → 全篮在共同的时间到期 bar 一起平仓（time_exit）。
    3. 在同步 bar 上：
       - 恰在该 bar 触发（stop/stop_gap）的腿 = 触发腿，按其保护价成交，不额外收费；
         透传 gap_through_liq（跳空穿强平价 = 止损也救不了的真强平）。
       - 其余腿 = 同步退出腿，按该 bar 的 **close** 成交 + 一次额外单边成本
         （sync_exit_cost，含 taker+slippage），reason="protective_sync_exit"。
    4. 多条腿在同一最早 bar 触发时，全部记为触发腿，intrabar_order_unknown=True。

    这保证**没有孤儿腿**：所有腿共享同一个 exit_offset。它只表示**会计/意图原子**，
    不代表交易所层面 N 币跨腿原子成交（真实成交/延迟/部分成交由 R2-4 live 状态机处理）。

    sync_exit_cost 可为标量（所有腿同成本）或 dict[symbol]->成本（各腿按各自成本档，
    如 sectional_momentum._resolve_one_side_exit_cost 逐币给出）。
    """
    if not legs:
        raise ValueError("篮子至少要有一条腿")
    assert_stop_safe(stop_distance, leverage)

    def _sync_cost_for(sym: str) -> float:
        if isinstance(sync_exit_cost, dict):
            if sym not in sync_exit_cost:
                raise ValueError(f"sync_exit_cost 缺少腿 {sym} 的成本")
            return float(sync_exit_cost[sym])
        return float(sync_exit_cost)

    n = min(len(leg.opens) for leg in legs)
    if max_hold is not None:
        n = min(n, max_hold)
    if n <= 0:
        raise ValueError("篮子各腿的可用 bar 数为 0")

    # 1. 每腿独立扫描
    leg_exits: dict[str, LegExit] = {}
    for leg in legs:
        leg_exits[leg.symbol] = find_leg_protective_exit(
            leg.opens, leg.highs, leg.lows, leg.closes,
            side=leg.side, entry_price=leg.entry_price,
            stop_distance=stop_distance, leverage=leverage, max_hold=n,
        )

    # 2. 找最早的保护触发 bar
    protective_offsets = [
        ex.exit_offset for ex in leg_exits.values() if ex.protective
    ]
    if protective_offsets:
        sync_offset = min(protective_offsets)
        any_protective = True
    else:
        # 无保护触发：全篮时间到期，共同的最后一根 bar
        sync_offset = n - 1
        any_protective = False

    trigger_symbols = [
        leg.symbol for leg in legs
        if leg_exits[leg.symbol].protective
        and leg_exits[leg.symbol].exit_offset == sync_offset
    ]
    intrabar_order_unknown = len(trigger_symbols) > 1

    # 是否有腿本会在同步 bar 当根或之后强平（被保护止损避免了）
    liquidation_avoided = any(
        ex.liq_would_breach_offset is not None
        and ex.liq_would_breach_offset >= sync_offset
        and not ex.gapped_through_liq
        for ex in leg_exits.values()
    )

    # 3. 组装每腿结果
    results: list[BasketLegResult] = []
    trigger_set = set(trigger_symbols)
    for leg in legs:
        ex = leg_exits[leg.symbol]
        if any_protective and leg.symbol in trigger_set:
            # 触发腿：用自己的保护价
            results.append(BasketLegResult(
                symbol=leg.symbol, side=leg.side, entry_price=leg.entry_price,
                exit_offset=sync_offset, exit_price=ex.exit_price,
                exit_reason=ex.exit_reason, is_trigger=True, is_sync=False,
                extra_exit_cost=0.0, max_adverse=ex.max_adverse,
                gap_through_liq=bool(ex.gapped_through_liq),
            ))
        elif any_protective:
            # 同步退出腿：按同步 bar 的 close 成交 + 单边成本
            sync_close = float(leg.closes[sync_offset])
            results.append(BasketLegResult(
                symbol=leg.symbol, side=leg.side, entry_price=leg.entry_price,
                exit_offset=sync_offset, exit_price=sync_close,
                exit_reason="protective_sync_exit", is_trigger=False, is_sync=True,
                extra_exit_cost=_sync_cost_for(leg.symbol), max_adverse=ex.max_adverse,
                gap_through_liq=False,
            ))
        else:
            # 无保护触发：全篮时间到期，按同步 bar close 平仓，无额外成本
            time_close = float(leg.closes[sync_offset])
            results.append(BasketLegResult(
                symbol=leg.symbol, side=leg.side, entry_price=leg.entry_price,
                exit_offset=sync_offset, exit_price=time_close,
                exit_reason="time_exit", is_trigger=False, is_sync=False,
                extra_exit_cost=0.0, max_adverse=ex.max_adverse,
            ))

    return BasketExit(
        exit_offset=sync_offset,
        legs=results,
        trigger_symbols=sorted(trigger_symbols),
        any_protective=any_protective,
        intrabar_order_unknown=intrabar_order_unknown,
        liquidation_avoided=liquidation_avoided,
    )


def basket_bounded_loss_per_leg(
    stop_distance: float,
    leverage: float,
    size_frac: float,
    sync_exit_cost: float,
) -> float:
    """单腿在**无跳空**时的最坏已实现亏损上界（scaled，含单边同步成本）。

    触发腿最坏亏 stop_distance；同步腿 close 成交理论上可能比 stop 更差，但同步 bar
    是"最早触发"bar，其它腿此刻大多还没到各自止损，保守用 stop_distance 作为价距上界
    并叠加一次单边成本。返回敞口口径的亏损上界（正数表示亏损幅度）。

    注意：跳空穿越（stop_gap / gapped_through_liq）会突破此界——那是隔夜跳空的诚实
    最坏情形，property 测试单独覆盖。
    """
    exposure = float(leverage) * float(size_frac)
    return (stop_distance + float(sync_exit_cost)) * exposure
