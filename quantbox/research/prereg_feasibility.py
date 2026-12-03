# -*- coding: utf-8 -*-
"""注册前可行性闸（零 N、不读收益）：规格 x 冻结门的算术相容性。

## 它要解决的事

M1/M2/M3 三次 look 有很大一部分是被"注册那一刻就已注定"的条件烧掉的：

> **v2.28 更新**：MAE 已降为纯披露（见 `v2_survival_gates` 的「MAE 降级」一节），
> 所以下面第 1 条不再是硬 blocker——`wrapper_gate_arithmetic` 的 blocker 现在跟着
> `MAE_IS_BLOCKING` 自动开关。裸奔规格改由**执行包装标准**
> （`execution_wrapper_standard`）拦，依据换成仍在判死的放大冲击门。第 1 条的
> 算术保留为披露，因为它仍然解释了"为什么标准要求声明止损"。

1. **门 3 的 MAE 容忍值与 5x 裸奔的算术互斥。** `apply_stop_execution` 的
   `liq_dist = 1/leverage - buffer`，5x + buffer 0.004 = **0.196**；
   `stop_dist = stop_fraction * liq_dist`，裸奔（`stop_fraction=1.0`）时
   stop_dist = 0.196。而 `SurvivalConfig.adverse_tolerance_underlying = 0.10`。
   于是 MAE 门要求"数千笔持仓里没有任何一笔逆向到 10%"——比"不被强平"（19.6%）
   严格一倍。M1/M2 的正式制品里 `max_mae_underlying` 都恰好是 `0.196`，而
   `worst_event_ts` 一个是 `2024-08-04 10:00`、另一个是 `2025-06-08 21:00`：
   同一个数字、不同的事件，说明它不是市场极值而是**强平位这个上限本身**。
   门 3 的模块 docstring 早就写着「未声明 stop_fraction 的裸奔规格会被…淘汰」，
   三个机制却都声明了不加止损。这是可以在看收益前用四则运算算出来的。
2. **门 2 的 DSR 要求可以在零数据下算出来。** DSR 只依赖 (T, N) 与收益序列的
   SR：给定事件数 T 和全局 N，"要多大的逐事件 SR 才能到 0.95"是纯闭式解，
   不需要任何市场数据。若它高到任何真实信号都到不了，这次 look 就不该花。
3. **门 7 的可判定性必须按"实际入选的币"逐个验。** M3 死在这里：预检验了总窗口
   长度、总篮子数和币池宽度，却没验"每个**实际进过腿**的币的价格历史是否够
   200 个互异全局平移"。PARTI 只有 3,948 根 bar = 164 个 24h block = 163 个
   非零平移 < 200，于是门 7 fail-closed，一次 look 报废。

## 纪律

- 本模块**不读任何收益**：没有 entry/exit price、没有 return、没有 PnL、
  没有门结果。因此 `n_ledger_consumed = 0`，不消耗 N。
- 无条件波动率（`unconditional_event_sigma`）需要读价格**值**，这与既有零收益
  预检的口径（"只读时间戳与 readiness 标志，不读价格值"）冲突，所以**默认关闭**。
  需要把门 2 的要求换算成收益单位时才显式开启，并在报告里如实登记
  `read_unconditional_prices=true`。它仍不含任何信号条件，不产生候选的绩效估计。
- 阈值全部从各门自己的冻结配置**引用**而来（见 `PreregFeasibilityConfig` 的
  默认值与守卫测试）：第二份阈值定义就是第二个真相。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from statistics import NormalDist
from typing import Any

import numpy as np

from quantbox.research.candidate_spec_v2 import spec_uses_validation_channel
from quantbox.research.execution_wrapper_standard import wrapper_standard_compliance
from quantbox.research.v2_execution_shell import (
    BacktestConfig,
    SymbolData,
    resolve_backtest_config,
    round_trip_cost,
)
from quantbox.research.v2_survival_gates import MAE_IS_BLOCKING
# 刻意复用门 2 自己的 E[max of N normals]，不在这里另写一份：可行性闸报出的
# 门槛必须与真实门用同一个 SR0，否则会出现"预检说能过、门说不能过"的两个真相。
from quantbox.research.v2_trial_ledger import _expected_max_of_n_normals

# 逐事件 SR 的可行性上限（**本模块唯一的判断性常数**，其余都是引用冻结值）。
#
# 单位是"逐事件"夏普，即 mean/std of per-event margin returns。0.20 的含义：
# 平均每笔赚 0.2 个单笔标准差。作为参照，一个逐事件 SR=0.2、每年 500 笔的策略
# 年化夏普约 0.2*sqrt(500) ≈ 4.5 —— 在公开、免费、聚合的永续数据上没有先例。
# 所以要求超过它，基本等于"这次 look 在统计上注定过不了门 2"。
#
# 刻意取一个**宽松**的值：这道闸的目的是拦掉注定失败的注册，不是替人做研究判断。
# 改动须开新版本留痕（与其它冻结阈值同一纪律）。
MAX_PLAUSIBLE_PER_EVENT_SR = 0.20


class PreregFeasibilityError(RuntimeError):
    """可行性闸输入不合法。fail-closed。"""


@dataclass(frozen=True)
class PreregFeasibilityConfig:
    """全部默认值都必须等于对应门的冻结值（`test_prereg_thresholds_track_gates`）。"""

    dsr_threshold: float = 0.95              # MultipleTestingConfig
    min_events_for_dsr: int = 20             # MultipleTestingConfig
    edge_over_cost_min: float = 3.0          # run_backtest 门 1
    min_trades: int = 60                     # BacktestConfig 门 5
    adverse_tolerance_underlying: float = 0.10   # SurvivalConfig 门 3
    liquidation_buffer: float = 0.004        # BacktestConfig / StopExecutionConfig
    n_permutations: int = 200                # ShuffleTestConfig 门 7
    block_hours: int = 24                    # ShuffleTestConfig 门 7
    min_blocks_per_symbol: int = 3           # block_shuffle_test 的既有守卫
    max_plausible_per_event_sr: float = MAX_PLAUSIBLE_PER_EVENT_SR


# ----------------------------------------------------------------------
# ① 执行包装 x 门 3 的算术相容性
# ----------------------------------------------------------------------


def wrapper_gate_arithmetic(
    *,
    leverage: float,
    stop_fraction: float | None,
    config: PreregFeasibilityConfig | None = None,
) -> dict[str, Any]:
    """声明的杠杆/止损档能否让门 3 的 MAE 门**在原理上**通过。

    公式与 `apply_stop_execution` / `apply_unstopped_liquidation_execution` 同源：
    `liq_dist = 1/leverage - buffer`，`stop_dist = stop_fraction * liq_dist`；
    `stop_fraction=None` 表示裸奔，等价于 1.0。

    判据（必要条件，非充分）：`stop_dist <= MAE 容忍值`。
    - 不充分的原因：跳空可以在开盘瞬间越过止损位，MAE 会带上越界部分。所以通过
      本检查只说明"不是注册即死"，不预测门 3 会过。
    - 必要的原因：止损位本身就在容忍值之外时，任何一笔走到止损的持仓都直接把
      max MAE 顶到容忍值以上，而 MAE 门取的是**全事件最大值**、没有样本量修正，
      事件越多越必然触发。
    """
    config = config or PreregFeasibilityConfig()
    if leverage <= 0:
        raise PreregFeasibilityError(f"leverage {leverage} must be > 0")
    liq_dist = 1.0 / leverage - config.liquidation_buffer  # 同 apply_stop_execution
    if liq_dist <= 0:
        raise PreregFeasibilityError(
            f"leverage {leverage} leaves no liquidation distance"
        )
    effective_stop = 1.0 if stop_fraction is None else float(stop_fraction)
    stop_dist = effective_stop * liq_dist
    tol = config.adverse_tolerance_underlying
    reachable = stop_dist <= tol

    # 裸奔时止损位 == 强平位，于是"任一笔强平"必然把 MAE 顶到 liq_dist：
    # MAE 门与 REJECT_LIQUIDATION 报的是同一个事实，两道门只有一票信息。
    redundant = effective_stop >= 1.0

    return {
        "leverage": float(leverage),
        "stop_fraction_declared": stop_fraction,
        "stop_fraction_effective": effective_stop,
        "liquidation_distance_underlying": round(liq_dist, 6),
        "stop_distance_underlying": round(stop_dist, 6),
        "mae_tolerance_underlying": tol,
        "mae_gate_reachable": bool(reachable),
        "mae_gate_redundant_with_liquidation": bool(redundant),
        "max_stop_fraction_compatible": round(min(1.0, tol / liq_dist), 6),
        # blocker 与门 3 的实际口径**自动同步**（v2.28）：MAE 降为纯披露之后，
        # 拿"MAE 不可达"拦注册就是拦一道不再判死的门。若将来有人把
        # `MAE_IS_BLOCKING` 打回 True，这里会跟着重新变成硬 blocker，不需要记得
        # 来改两个地方。裸奔规格现在由**执行包装标准**拦（见
        # `wrapper_standard_compliance`），依据是放大冲击门——那道门仍在判死，
        # 且在真实语料上确实杀掉了 M1 的 151 笔。
        "mae_gate_is_blocking": bool(MAE_IS_BLOCKING),
        "blocker": None if (reachable or not MAE_IS_BLOCKING) else (
            f"PREREG_MAE_GATE_UNREACHABLE(stop_distance={stop_dist:.4f}>"
            f"tolerance={tol:.4f})"
        ),
        "note": (
            "necessary condition only: gaps can overshoot the stop, so passing "
            "this check does not predict gate 3 will pass"
        ),
    }


# ----------------------------------------------------------------------
# ② 最小可检出 edge（门 1 与门 2 各自的要求，换算到同一单位）
# ----------------------------------------------------------------------


def required_per_event_sr(
    *,
    n_events: int,
    n_trials: int,
    config: PreregFeasibilityConfig | None = None,
) -> dict[str, Any]:
    """要过门 2（DSR>=阈值）所需的**逐事件 SR**闭式解。零数据、零 N。

    DSR = Phi( (SR - SR0) * sqrt(T-1) / sqrt(1 - g3*SR + (g4-1)/4*SR^2) )，
    SR0 = E[max of N standard normals] / sqrt(T-1)。

    本函数取正态口径（g3=0、g4=3），denom = sqrt(1 + SR^2/2)，于是
    `SR - SR0 = a*sqrt(1+SR^2/2)`（a = z_alpha/sqrt(T-1)），整理成
    `SR^2*(1-a^2/2) - 2*SR0*SR + (SR0^2-a^2) = 0`，取 >= SR0 的根。

    **口径诚实说明**：真实收益有偏有峰（M1 实测 skew 1.02 / kurt 14.5），
    `-g3*SR` 会压低 denom（要求变松）、`(g4-1)/4*SR^2` 会抬高 denom（要求变紧），
    所以正态解既不是上界也不是下界，是一个**同数量级的参考值**。它的用途是
    在注册前判断"要求是 0.05 还是 0.5"这种量级差异，不是精确门槛。
    """
    config = config or PreregFeasibilityConfig()
    t_obs = int(n_events)
    if n_trials < 1:
        raise PreregFeasibilityError("n_trials must be >= 1")
    if t_obs < config.min_events_for_dsr:
        return {
            "n_events": t_obs,
            "n_trials": n_trials,
            "sr0_threshold": None,
            "required_per_event_sr": None,
            "decidable": False,
            "blocker": (
                f"PREREG_DSR_SAMPLE_TOO_THIN({t_obs}_events<"
                f"{config.min_events_for_dsr})"
            ),
        }

    z = NormalDist().inv_cdf(config.dsr_threshold)
    sr0 = _expected_max_of_n_normals(n_trials) / math.sqrt(t_obs - 1)
    a = z / math.sqrt(t_obs - 1)
    qa = 1.0 - a * a / 2.0
    if qa <= 0:
        # T 太小时正态解退化（要求趋于无穷）——如实报不可判定，不给一个假数字
        return {
            "n_events": t_obs,
            "n_trials": n_trials,
            "sr0_threshold": round(sr0, 6),
            "required_per_event_sr": None,
            "decidable": False,
            "blocker": f"PREREG_DSR_REQUIREMENT_DEGENERATE({t_obs}_events)",
        }
    disc = 4.0 * sr0 * sr0 - 4.0 * qa * (sr0 * sr0 - a * a)
    sr_req = (2.0 * sr0 + math.sqrt(max(disc, 0.0))) / (2.0 * qa)
    feasible = sr_req <= config.max_plausible_per_event_sr
    return {
        "n_events": t_obs,
        "n_trials": n_trials,
        "sr0_threshold": round(sr0, 6),
        "required_per_event_sr": round(sr_req, 6),
        "plausible_ceiling": config.max_plausible_per_event_sr,
        "decidable": True,
        "blocker": None if feasible else (
            f"PREREG_REQUIRED_SR_ABOVE_CEILING({sr_req:.3f}>"
            f"{config.max_plausible_per_event_sr})"
        ),
    }


def gate1_required_avg_gross(
    *,
    symbols: list[str],
    leverage: float,
    backtest_config: BacktestConfig | None = None,
    config: PreregFeasibilityConfig | None = None,
) -> dict[str, Any]:
    """要过门 1（edge/cost>=3）所需的平均毛保证金收益。成本是已知常数，零数据。

    分母口径与 `run_backtest` 一致：门 1 比的是 `avg_gross`（**含 funding**）
    对逐事件实际成本的均值。这里用逐币 `round_trip_cost` 的均值近似"逐事件实际
    成本的均值"——两者只在各币事件数不均时有差，量级不受影响。
    """
    config = config or PreregFeasibilityConfig()
    cfg = backtest_config or BacktestConfig()
    if not symbols:
        raise PreregFeasibilityError("need at least one symbol to price the cost floor")
    costs = {s: round_trip_cost(leverage, cfg, s) for s in symbols}
    avg_cost = sum(costs.values()) / len(costs)
    required_gross = config.edge_over_cost_min * avg_cost
    return {
        "avg_round_trip_cost_margin": round(avg_cost, 6),
        "cost_by_symbol": {s: round(c, 6) for s, c in sorted(costs.items())},
        "edge_over_cost_min": config.edge_over_cost_min,
        "required_avg_gross_margin_ret": round(required_gross, 6),
        # 换算回标的口径：保证金收益 / 杠杆 = 标的价格变动
        "implied_avg_underlying_move": round(required_gross / leverage, 6),
    }


def unconditional_event_sigma(
    symbol_data: dict[str, SymbolData],
    *,
    hold_bars: int,
    leverage: float,
) -> dict[str, Any]:
    """持有期收益的**无条件**标准差（保证金口径），用于把 SR 要求换算成收益。

    只读价格值、不读任何信号条件、不筛事件、不算方向收益——因此不产生候选的
    绩效估计。但它确实**读了价格值**，越过了既有零收益预检"只读时间戳"的界线，
    所以调用方必须显式开启，报告里也会登记这件事。

    做法：逐币取重叠的 `hold_bars` 步简单收益，池化后求标准差，再乘杠杆。
    重叠窗口会低估独立样本数，但这里只要一个尺度量，不做推断。
    """
    if hold_bars < 1:
        raise PreregFeasibilityError(f"hold_bars {hold_bars} must be >= 1")
    pooled: list[np.ndarray] = []
    per_symbol: dict[str, float] = {}
    for sym, data in sorted(symbol_data.items()):
        close = data.ohlcv["close"].to_numpy(dtype=float)
        if len(close) <= hold_bars:
            continue
        rets = close[hold_bars:] / close[:-hold_bars] - 1.0
        rets = rets[np.isfinite(rets)]
        if len(rets) < 2:
            continue
        pooled.append(rets)
        per_symbol[sym] = round(float(rets.std(ddof=1)) * leverage, 6)
    if not pooled:
        raise PreregFeasibilityError(
            f"no symbol has more than {hold_bars} bars; cannot estimate sigma"
        )
    allr = np.concatenate(pooled)
    return {
        "hold_bars": int(hold_bars),
        "sigma_margin": round(float(allr.std(ddof=1)) * leverage, 6),
        "sigma_underlying": round(float(allr.std(ddof=1)), 6),
        "sigma_margin_by_symbol": per_symbol,
        "n_overlapping_windows": int(len(allr)),
        "read_unconditional_prices": True,
    }


def minimum_detectable_edge(
    *,
    n_events: int,
    n_trials: int,
    symbols: list[str],
    leverage: float,
    per_event_sigma_margin: float | None = None,
    backtest_config: BacktestConfig | None = None,
    config: PreregFeasibilityConfig | None = None,
) -> dict[str, Any]:
    """门 1 与门 2 的要求并列报出，并指出哪一道是**约束项**。

    `per_event_sigma_margin` 给了才能把门 2 的 SR 要求换算成收益单位
    （见 `unconditional_event_sigma` 的口径说明）；不给时门 2 只报 SR 要求。
    """
    config = config or PreregFeasibilityConfig()
    dsr = required_per_event_sr(
        n_events=n_events, n_trials=n_trials, config=config
    )
    gate1 = gate1_required_avg_gross(
        symbols=symbols, leverage=leverage,
        backtest_config=backtest_config, config=config,
    )

    gate2_required_net: float | None = None
    if per_event_sigma_margin is not None and dsr["required_per_event_sr"] is not None:
        if per_event_sigma_margin <= 0:
            raise PreregFeasibilityError("per_event_sigma_margin must be > 0")
        gate2_required_net = round(
            dsr["required_per_event_sr"] * float(per_event_sigma_margin), 6
        )

    binding: str | None = None
    if gate2_required_net is not None:
        binding = (
            "gate_2_dsr"
            if gate2_required_net > gate1["required_avg_gross_margin_ret"]
            else "gate_1_edge_over_cost"
        )

    blockers = [b for b in (dsr.get("blocker"),) if b]
    if n_events < config.min_trades:
        blockers.append(
            f"PREREG_FEWER_THAN_{config.min_trades}_EVENTS({n_events})"
        )
    return {
        "gate_1": gate1,
        "gate_2": dsr,
        "gate_2_required_avg_net_margin_ret": gate2_required_net,
        "per_event_sigma_margin": per_event_sigma_margin,
        "binding_gate": binding,
        "blockers": blockers,
    }


# ----------------------------------------------------------------------
# ③ 门 7 洗牌可判定性（M3 漏检的那一项）
# ----------------------------------------------------------------------


def shuffle_measurability(
    *,
    bar_counts: dict[str, int],
    hold_bars: dict[str, int],
    scope: str,
    config: PreregFeasibilityConfig | None = None,
) -> dict[str, Any]:
    """门 7 能否给出判定，逐**实际入选**币验。

    `bar_counts` / `hold_bars` 只包含**实际进过事件或篮子腿**的币——这正是 M3
    的漏检点：旧预检看的是总窗口长度、总篮子数和币池宽度，而门 7 的分辨率由
    "最短的那个**用到的**币"决定。宇宙里有 29 个币不代表每个篮子腿都有 29 个
    币那么长的历史。

    `scope`：
    - `"global_per_permutation"`（篮子口径，`block_shuffle_test_baskets`）：
      每个排列只抽**一个**全局平移量，可取值数 = `min_blocks - 1`，必须 >=
      `n_permutations`，否则 perm_p 被量化到 `1/可取值数`。
    - `"per_symbol"`（单币口径，`block_shuffle_test`）：每币各抽一个平移量，
      互异组合数是各币可取值数之积，远大于排列数，故不设该门槛；仍需满足每币
      `>= 3` 个 block 与"持有期留得下轮转范围"。
    """
    config = config or PreregFeasibilityConfig()
    if scope not in ("global_per_permutation", "per_symbol"):
        raise PreregFeasibilityError(f"unknown shuffle scope {scope!r}")
    if not bar_counts:
        raise PreregFeasibilityError(
            "no used symbols given - measurability must be checked per actually "
            "selected symbol, not per universe member (this was the M3 gap)"
        )
    missing = sorted(set(bar_counts) - set(hold_bars))
    if missing:
        raise PreregFeasibilityError(f"hold_bars missing for {missing}")

    blockers: list[str] = []
    per_symbol: dict[str, Any] = {}
    for sym in sorted(bar_counts):
        bars = int(bar_counts[sym])
        hold = int(hold_bars[sym])
        blocks = bars // config.block_hours
        span = (bars - hold) // config.block_hours
        row = {
            "bars": bars,
            "hold_bars": hold,
            "blocks": blocks,
            "distinct_shifts": max(0, blocks - 1),
            "admissible_rotation_blocks": span,
        }
        if blocks < config.min_blocks_per_symbol:
            blockers.append(
                f"PREREG_SHUFFLE_WINDOW_TOO_SHORT({sym}:{blocks}_blocks<"
                f"{config.min_blocks_per_symbol})"
            )
        if span < 1:
            blockers.append(
                f"PREREG_SHUFFLE_NO_ADMISSIBLE_RANGE({sym}:hold={hold}h)"
            )
        per_symbol[sym] = row

    shortest = min(per_symbol, key=lambda s: per_symbol[s]["blocks"])
    available = max(0, per_symbol[shortest]["blocks"] - 1)
    if scope == "global_per_permutation" and available < config.n_permutations:
        blockers.append(
            f"PREREG_SHUFFLE_DISTINCT_SHIFTS_INSUFFICIENT("
            f"{available}<{config.n_permutations};shortest={shortest})"
        )
    return {
        "scope": scope,
        "n_permutations_required": config.n_permutations,
        "block_hours": config.block_hours,
        "n_used_symbols": len(per_symbol),
        "shortest_used_symbol": shortest,
        "distinct_global_shifts_available": available,
        "per_symbol": per_symbol,
        "blockers": blockers,
    }


# ----------------------------------------------------------------------
# 验证通道 v1（2026-09-28）：显著性改在未读前瞻窗口上检验时的可达性
# ----------------------------------------------------------------------


def validation_channel_reachability(
    *,
    spec: dict[str, Any],
    n_events_expected: int,
) -> dict[str, Any]:
    """零 N：声明了验证通道的规格，在**最乐观**假设下能否在协议上限内被检验。

    最乐观 = 规划 SR 取协议上限（发现期 SR 再高也不会更乐观）+ 名单只有它一个
    （N=1）。事件频率只用注册前本来就要报的 `n_events_expected` 与发现窗口天数，
    不读收益。连这都到不了上限，就说明这次 look 无论历史上多好看都没法在验证窗口
    上证明——注册它只是白烧一次 N。真实窗口长度在冻结名单时按发现期 SR 另算。
    """
    # 延迟导入：v2_validation_channel 复用本模块的闭式解，模块级导入会成环。
    from quantbox.research.v2_validation_channel import (
        horizon_for_planning_sr,
        load_validation_protocol,
    )

    protocol, protocol_sha = load_validation_protocol()
    rule = protocol["validation"]["horizon_rule"]
    window = spec.get("backtest_window") or {}
    try:
        days = (date.fromisoformat(window["end"]) - date.fromisoformat(window["start"])).days
    except (KeyError, TypeError, ValueError) as exc:
        raise PreregFeasibilityError(f"backtest_window unusable for the event rate: {exc}") from exc
    base = {
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha,
        "discovery_days": days,
        "n_events_expected": int(n_events_expected),
        "assumption": "best case: planning SR at the protocol ceiling, shortlist of one",
    }
    if days <= 0 or n_events_expected <= 0:
        return {**base, "best_case": None, "blocker": (
            f"PREREG_VALIDATION_NO_EVENT_RATE({n_events_expected}_events/{days}_days)"
        )}
    ceiling = float(rule["planning_sr_ceiling"])
    # 最乐观：规划 SR 直接取上限（不论发现期 SR 多高、筛了多少个都不会更乐观），名单只有它一个。
    best = horizon_for_planning_sr(
        n_shortlist=1,
        planning_per_event_sr=ceiling,
        events_per_day=n_events_expected / days,
        rule=rule,
    )
    return {**base, "best_case": best, "blocker": None if best["feasible"] else (
        f"PREREG_VALIDATION_HORIZON_UNREACHABLE(needs_{best['days_needed']}d>"
        f"{int(rule['max_horizon_days'])}d_even_at_sr_{ceiling})"
    )}


# ----------------------------------------------------------------------
# 聚合：一份注册前可行性报告
# ----------------------------------------------------------------------


def run_prereg_feasibility_gate(
    *,
    spec_id: str,
    leverage: float,
    stop_fraction: float | None,
    n_events_expected: int,
    n_trials_if_registered: int,
    bar_counts: dict[str, int],
    hold_bars: dict[str, int],
    shuffle_scope: str,
    per_event_sigma_margin: float | None = None,
    spec: dict[str, Any] | None = None,
    backtest_config: BacktestConfig | None = None,
    config: PreregFeasibilityConfig | None = None,
) -> dict[str, Any]:
    """注册前可行性总闸。`feasible=False` 时**不应该**把这个规格送进执行壳。

    `n_trials_if_registered` 应当传"登记后的 N"（当前全局 N + 1）——门 2 的 DSR
    会把本候选自己算进去，可行性判断必须用同一个 N，否则会比真实门槛乐观一档。

    给了 `spec` 就一并校验**执行包装标准**（`execution_wrapper_standard`）。这是
    标准的强制点：放在注册前而不是规格闸，因为规格闸要保持历史批次的可复算性
    （大量已判死的规格是裸奔的），而注册前拦截零成本、不计 N。
    """
    config = config or PreregFeasibilityConfig()
    if spec is not None:
        # 门 1 的成本地板必须用规格声明的成本口径（v3 = 实测快照），与执行壳同源。
        backtest_config = resolve_backtest_config(spec, backtest_config)
    wrapper = wrapper_gate_arithmetic(
        leverage=leverage, stop_fraction=stop_fraction, config=config
    )
    standard = wrapper_standard_compliance(spec) if spec is not None else None
    edge = minimum_detectable_edge(
        n_events=n_events_expected,
        n_trials=n_trials_if_registered,
        symbols=sorted(bar_counts),
        leverage=leverage,
        per_event_sigma_margin=per_event_sigma_margin,
        backtest_config=backtest_config,
        config=config,
    )
    shuffle = shuffle_measurability(
        bar_counts=bar_counts, hold_bars=hold_bars,
        scope=shuffle_scope, config=config,
    )
    # 验证通道 v1：门 2（全局 N 的 DSR）在发现期只披露，所以它的注册前要求也只披露；
    # 换成"验证窗口在协议上限内能否到达"这道闸。未声明 = 历史口径，一字不变。
    channel = (
        validation_channel_reachability(spec=spec, n_events_expected=n_events_expected)
        if spec is not None and spec_uses_validation_channel(spec) else None
    )
    edge_blockers = list(edge["blockers"])
    if channel is not None:
        gate2_blocker = edge["gate_2"].get("blocker")
        edge_blockers = [b for b in edge_blockers if b != gate2_blocker]
    blockers: list[str] = []
    if wrapper["blocker"]:
        blockers.append(wrapper["blocker"])
    if standard is not None and not standard["compliant"]:
        blockers.extend(f"PREREG_{v}" for v in standard["violations"])
    blockers.extend(edge_blockers)
    blockers.extend(shuffle["blockers"])
    if channel is not None and channel["blocker"]:
        blockers.append(channel["blocker"])

    return {
        "kind": "v2_prereg_feasibility_report",
        "spec_id": spec_id,
        "reads_performance": False,
        "read_unconditional_prices": per_event_sigma_margin is not None,
        "n_ledger_consumed": 0,
        "n_trials_if_registered": n_trials_if_registered,
        "gate_2_is_blocking": channel is None,
        "validation_channel": channel,
        "wrapper_standard": standard,
        "wrapper_arithmetic": wrapper,
        "minimum_detectable_edge": edge,
        "shuffle_measurability": shuffle,
        "feasible": not blockers,
        "blockers": blockers,
        "note": (
            "Zero-N pre-registration gate: no entry/exit price, return, PnL, label "
            "or gate result is read. An infeasible spec must be fixed or dropped "
            "BEFORE it enters the execution shell - running it anyway spends a look "
            "on an outcome that is already determined by frozen-gate arithmetic."
        ),
    }
