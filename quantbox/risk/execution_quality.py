"""高分辨率执行质量审计（R2-5，AI_HANDOFF_NEXT 5.14.6）。

1h/1d 数据只能验证信号与粗粒度止损语义，**不能**证明 20x 的 1.5% 以内止损能按预期成交。
本模块用 1m/5m 高分辨率数据评估执行质量，并据此给每币/时段/杠杆档一个可部署性判定：

  - 每 bar 逆向偏移（adverse excursion）分位：p50/p95/p99/p99.9；
  - 跳空穿越次数（1m open 跳过止损价 / 真实强平价的次数）；
  - stop -> liq 缓冲覆盖率（多少比例的逆向偏移仍落在止损与强平之间）；
  - 压力最坏退出距离 = p99.9 逆向偏移 + 压力滑点 + 费用；
  - 杠杆可部署性：压力最坏退出必须仍在真实强平价之内，否则该档拒绝。

铁律：数据不足时高杠杆不得给"可部署"结论（fail-closed 到 STRUCTURAL_ONLY）。
所有阈值是风控协议，不按收益调参。本模块纯计算，不联网。
"""
from __future__ import annotations

import math
from dataclasses import dataclass


# 判定高分辨率数据是否"足够"支撑可部署结论的最小 1m bar 数（约 30 天 = 43200）。
DEFAULT_MIN_1M_BARS = 43_200


def percentile(values: list[float], p: float) -> float:
    """线性插值分位（p∈[0,1]）。空序列返回 0.0。"""
    if not values:
        return 0.0
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"p={p} 必须在 [0,1]")
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    idx = p * (len(xs) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(xs[lo])
    frac = idx - lo
    return float(xs[lo] * (1 - frac) + xs[hi] * frac)


def adverse_excursions(
    highs: list[float],
    lows: list[float],
    *,
    side: int,
    entry_price: float,
) -> list[float]:
    """每根 bar 相对入场价的**正**逆向偏移比例（多头看 low 下探，空头看 high 上冲）。"""
    if entry_price <= 0:
        raise ValueError("entry_price 必须 > 0")
    out: list[float] = []
    if side == 1:
        for lo in lows:
            out.append(max(0.0, 1.0 - float(lo) / entry_price))
    elif side == -1:
        for hi in highs:
            out.append(max(0.0, float(hi) / entry_price - 1.0))
    else:
        raise ValueError(f"side 必须 +1/-1，收到 {side}")
    return out


def count_gap_through(
    opens: list[float],
    *,
    side: int,
    entry_price: float,
    level_distance: float,
) -> int:
    """统计 open 跳空穿过给定价距（相对入场）的 bar 数。

    level_distance 是相对入场价的正距离（如止损距离或强平距离）。
    多头：open <= entry*(1-level_distance) 记一次；空头：open >= entry*(1+level_distance)。
    """
    if entry_price <= 0 or level_distance <= 0:
        raise ValueError("entry_price/level_distance 必须 > 0")
    n = 0
    if side == 1:
        thr = entry_price * (1.0 - level_distance)
        n = sum(1 for o in opens if float(o) <= thr)
    else:
        thr = entry_price * (1.0 + level_distance)
        n = sum(1 for o in opens if float(o) >= thr)
    return n


@dataclass(frozen=True)
class ExecutionQualityReport:
    symbol: str
    n_bars: int
    data_sufficient: bool
    adv_p50: float
    adv_p95: float
    adv_p99: float
    adv_p999: float
    spread_p50: float
    spread_p95: float
    spread_p99: float
    spread_p999: float
    gap_through_stop: int
    gap_through_liq: int
    stop_to_liq_coverage: float  # 逆向偏移落在 (stop, liq) 之间的比例
    worst_case_exit_distance: float  # p99.9 逆向 + 压力滑点 + 费用
    natural_stop_distance: float
    real_liq_distance: float
    spread_missing: bool = False  # R2.1-E: 无 spread 数据（缺 -> 高杠杆不可 DEPLOYABLE）


def assess_execution_quality(
    *,
    symbol: str,
    opens: list[float],
    highs: list[float],
    lows: list[float],
    side: int,
    entry_price: float,
    natural_stop_distance: float,
    real_liq_distance: float,
    stressed_slippage: float,
    fees: float,
    spreads: list[float] | None = None,
    min_bars: int = DEFAULT_MIN_1M_BARS,
) -> ExecutionQualityReport:
    """从高分辨率 bar 计算执行质量报告。spreads 为 None 时点差分位记 0（缺前向快照）。"""
    n = len(opens)
    if not (len(highs) == len(lows) == n):
        raise ValueError("OHLC 序列长度必须一致")
    adv = adverse_excursions(highs, lows, side=side, entry_price=entry_price)
    adv_p999 = percentile(adv, 0.999)
    worst_case = adv_p999 + float(stressed_slippage) + float(fees)

    # stop->liq 缓冲覆盖率：逆向偏移落在 [stop, liq) 的比例（止损能在强平前兜住的样本）
    if adv:
        in_buffer = sum(1 for a in adv if natural_stop_distance <= a < real_liq_distance)
        coverage = in_buffer / len(adv)
    else:
        coverage = 0.0

    sp = spreads or []
    return ExecutionQualityReport(
        symbol=symbol,
        n_bars=n,
        data_sufficient=(n >= min_bars),
        adv_p50=percentile(adv, 0.50),
        adv_p95=percentile(adv, 0.95),
        adv_p99=percentile(adv, 0.99),
        adv_p999=adv_p999,
        spread_p50=percentile(sp, 0.50),
        spread_p95=percentile(sp, 0.95),
        spread_p99=percentile(sp, 0.99),
        spread_p999=percentile(sp, 0.999),
        gap_through_stop=count_gap_through(opens, side=side, entry_price=entry_price,
                                           level_distance=natural_stop_distance),
        gap_through_liq=count_gap_through(opens, side=side, entry_price=entry_price,
                                          level_distance=real_liq_distance),
        stop_to_liq_coverage=coverage,
        worst_case_exit_distance=worst_case,
        natural_stop_distance=natural_stop_distance,
        real_liq_distance=real_liq_distance,
        spread_missing=(not bool(spreads)),
    )


# 杠杆可部署性判定
DEPLOYABLE = "DEPLOYABLE"
STRUCTURAL_ONLY = "STRUCTURAL_ONLY"
COARSE_RESEARCH_ONLY = "COARSE_RESEARCH_ONLY"
REJECT_STOP_BEHIND_LIQ = "REJECT_STOP_BEHIND_LIQ"


def leverage_deployability(report: ExecutionQualityReport, leverage: float) -> str:
    """给定执行质量报告，判定该杠杆档的可部署性（风控协议，不按收益调参）。

    - 压力最坏退出 >= 真实强平距离，或存在跳空穿强平：该档 REJECT_STOP_BEHIND_LIQ
      （压力下止损兜不住，止损形同虚设）。
    - 否则：
      * leverage <= 5：COARSE_RESEARCH_ONLY（可做粗粒度研究，但已计入压力滑点）。
      * 5 < leverage <= 10：数据充足 -> DEPLOYABLE，否则 STRUCTURAL_ONLY。
      * leverage > 10（含 20x）：数据充足 **且** 无 1m 跳空穿止损 -> DEPLOYABLE，否则 STRUCTURAL_ONLY。
    """
    if report.worst_case_exit_distance >= report.real_liq_distance or report.gap_through_liq > 0:
        return REJECT_STOP_BEHIND_LIQ
    if leverage <= 5:
        return COARSE_RESEARCH_ONLY
    if leverage <= 10:
        return DEPLOYABLE if report.data_sufficient else STRUCTURAL_ONLY
    # >10x（含 20x）：更严——数据充足且无跳空穿止损
    if report.data_sufficient and report.gap_through_stop == 0:
        return DEPLOYABLE
    return STRUCTURAL_ONLY


# 20x 初期仅允许进入后续验证的币种。
ALLOWED_20X_SYMBOLS = frozenset({"BTC/USDT", "ETH/USDT"})


def production_leverage_deployability(
    report: ExecutionQualityReport,
    leverage: float,
    *,
    sufficiency: dict,
    symbol: str | None = None,
) -> str:
    """生产入口的可部署性判定：在 leverage_deployability 之上叠加**不可绕过**的数据闸。

    - sufficiency 来自 execution_track.derive_data_sufficiency（由 manifest + 冻结协议推导，
      **不接受调用方传入的 min_bars**），不充分 -> 最多 STRUCTURAL_ONLY。
    - 缺 spread（report.spread_missing 或 sufficiency spread 缺失）且 >10x -> 最多 STRUCTURAL_ONLY。
    - >10x（含 20x）初期只允许 BTC/ETH 进入后续验证；其它币最多 STRUCTURAL_ONLY。
    REJECT_STOP_BEHIND_LIQ 永远优先（压力下止损兜不住不因数据充足而放行）。
    """
    base = leverage_deployability(report, leverage)
    if base == REJECT_STOP_BEHIND_LIQ:
        return base

    def _cap(result: str) -> str:
        return STRUCTURAL_ONLY if result == DEPLOYABLE else result

    if not sufficiency.get("sufficient", False):
        base = _cap(base)
    if leverage > 10:
        if report.spread_missing or not sufficiency.get("spread_ok", False):
            base = _cap(base)
        sym = symbol if symbol is not None else report.symbol
        if sym not in ALLOWED_20X_SYMBOLS:
            base = _cap(base)
    return base
