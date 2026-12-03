# -*- coding: utf-8 -*-
"""门套件功效校准：把**带已知 edge 的合成策略**送进门 1/2/3/7，量它们能不能被认出来。零 N。

## 为什么必须有这个（`gate_suite_calibration` 的另一半）

空策略校准回答的是 Type I：门在零假设下是否放水。它回答不了 Type II：
**一个真有 edge 的策略，在当前 N 与样本量下有多大概率过门。** 一道什么都拒绝的
门套件同样零假阳性。86 次 look 零幸存，到底是市场给的答案还是筛子给的答案，
只有把已知 edge 的策略喂进同一套门才能分开。

## 注入方式（刻意简单、可解释）

事件的时点与空策略一样是随机的、按持有期非重叠采样；**只有方向带信息**：
以概率 q 与该次持有的已实现收益同向，否则反向。于是逐事件毛收益的期望恰为
(2q-1)·E|r|，q=0.5 退化成空策略，q=1.0 是完美预知。q 单调映射到真实的逐事件
SR，而 SR 与 edge/cost 通过合成宇宙的波动率与 5x 成本耦合——这个耦合是真实的
（basis 截面候选 g005 的 SR 0.0625 恰好对应 edge/cost 2.46，与本宇宙 q≈0.56 同形）。

## 零 N 的理由

与空策略校准完全相同：只用合成宇宙、不读真实语料、不碰真实账本。注入的 edge 是
构造出来的，不是从任何市场里量出来的，所以不构成选择通道。

## 覆盖边界

同 `gate_suite_calibration`：覆盖门 1/2/3/7，不覆盖门 4/5/6。另有一处方向偏乐观须
如实记档：方向"预知"的是终点不是路径，所以带信息的策略比真实策略更少经历不利
逆行，门 3 的通过率会略高于同 SR 的真实策略——本模块量出来的功效是**上界**。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

from quantbox.research.gate_suite_calibration import (
    NullUniverseConfig,
    _rate,
    build_null_universe,
    evaluate_events_through_gates,
)
from quantbox.research.v2_execution_shell import BacktestConfig, SignalEvent, SymbolData
from quantbox.research.v2_layer2_gates import ShuffleTestConfig
from quantbox.research.v2_survival_gates import SurvivalConfig
from quantbox.research.v2_trial_ledger import (
    MultipleTestingConfig,
    _expected_max_of_n_normals,
)

POWER_KIND = "v2_gate_suite_power_calibration"
# 常规功效口径：真效应被认出来的概率 >= 0.8 才算"可检出"
DETECTION_POWER = 0.8


@dataclass(frozen=True)
class InformedStrategyConfig:
    """带已知方向信息的策略。`directional_accuracy=0.5` 即空策略。"""

    directional_accuracy: float
    n_events_per_rep: int = 400
    hold_bars: int = 24
    n_reps: int = 8
    leverage: float = 5.0
    seed: int = 4242

    def __post_init__(self) -> None:
        if not 0.5 <= self.directional_accuracy <= 1.0:
            raise ValueError("directional_accuracy must be in [0.5, 1.0]")
        if self.n_events_per_rep < 20:
            raise ValueError("n_events_per_rep too small for the DSR gate (>=20)")
        if self.hold_bars < 1 or self.n_reps < 1 or self.leverage <= 0:
            raise ValueError("invalid informed strategy config")


def required_per_event_sr(*, n_trials: int, n_events: int, dsr_threshold: float = 0.95) -> float:
    """门 2 的闭式要求：SR0 + z(dsr_threshold)/sqrt(T-1)，忽略偏度/峭度修正。

    这就是 `CRYPTO_BRIEF_HANDOFF` 里 "4.1/√T" 那条曲线的精确版；放在制品里是为了
    让功效读数旁边总有一个"理论上该在哪"的对照，功效低于理论线太多就说明其它门在咬。
    """
    if n_events < 2:
        raise ValueError("n_events must be >= 2")
    z = NormalDist().inv_cdf(dsr_threshold)
    return (_expected_max_of_n_normals(n_trials) + z) / math.sqrt(n_events - 1)


def _grid_slots(symbol_data: dict[str, SymbolData], hold_bars: int) -> list[tuple[str, int]]:
    """按持有期切成互不重叠的格子；同币内任两格不共享任何 bar。"""
    slots: list[tuple[str, int]] = []
    for sym in sorted(symbol_data):
        n = len(symbol_data[sym].ohlcv)
        for pos in range(0, n - hold_bars - 1, hold_bars):
            slots.append((sym, pos))
    return slots


def informed_events(
    symbol_data: dict[str, SymbolData],
    *,
    rep: int,
    strategy: InformedStrategyConfig,
) -> list[SignalEvent]:
    """随机时点（非重叠）+ 以概率 q 与已实现持有收益同向的方向 + 固定持有。"""
    rng = np.random.default_rng(strategy.seed + rep)
    slots = _grid_slots(symbol_data, strategy.hold_bars)
    if strategy.n_events_per_rep > len(slots):
        raise ValueError(
            f"universe has only {len(slots)} non-overlapping slots, "
            f"need {strategy.n_events_per_rep}"
        )
    chosen = rng.choice(len(slots), size=strategy.n_events_per_rep, replace=False)
    events: list[SignalEvent] = []
    for index in sorted(int(i) for i in chosen):
        sym, pos = slots[index]
        data = symbol_data[sym]
        entry_price = float(data.ohlcv["open"].iloc[pos])
        exit_price = float(data.ohlcv["open"].iloc[pos + strategy.hold_bars])
        realized = exit_price / entry_price - 1.0
        if realized == 0.0:
            signed = int(rng.choice([-1, 1]))
        else:
            signed = 1 if realized > 0 else -1
        informed = bool(rng.random() < strategy.directional_accuracy)
        events.append(
            SignalEvent(
                symbol=sym,
                entry_ts=data.ohlcv.index[pos],
                direction=signed if informed else -signed,
                entry_price=entry_price,
                exit_ts=data.ohlcv.index[pos + strategy.hold_bars],
                exit_price=exit_price,
                exit_reason="fixed_hold",
            )
        )
    return events


def _realized_gross_sr(symbol_data: dict[str, SymbolData], events: list[SignalEvent], leverage: float) -> float:
    """注入前的毛保证金收益 SR（不含成本、不含路径执行），作为该 rep 的"真效应"读数。"""
    grosses = [
        e.direction * (e.exit_price / e.entry_price - 1.0) * leverage
        for e in events
        if e.exit_price is not None
    ]
    arr = np.asarray(grosses, dtype=float)
    sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean() / sd) if sd > 0 else 0.0


def _cell(
    symbol_data: dict[str, SymbolData],
    *,
    strategy: InformedStrategyConfig,
    n_trials: int,
    stop_fraction: float,
    backtest_config: BacktestConfig,
    survival_config: SurvivalConfig | None,
    shuffle_config: ShuffleTestConfig,
) -> dict[str, Any]:
    reps: list[dict[str, Any]] = []
    realized_srs: list[float] = []
    for rep in range(strategy.n_reps):
        fresh = {
            s: SymbolData(d.symbol, d.ohlcv.copy(), d.funding.copy(), list(d.gap_intervals))
            for s, d in symbol_data.items()
        }
        events = informed_events(fresh, rep=rep, strategy=strategy)
        realized_srs.append(_realized_gross_sr(fresh, events, strategy.leverage))
        reps.append(
            evaluate_events_through_gates(
                events, fresh,
                rep=rep, stop_fraction=stop_fraction, leverage=strategy.leverage,
                n_trials=n_trials, backtest_config=backtest_config,
                survival_config=survival_config, shuffle_config=shuffle_config,
            )
        )
    observed = [r["gate_2_observed_sr"] for r in reps if r["gate_2_observed_sr"] is not None]
    edges = [r["edge_over_cost"] for r in reps if r["edge_over_cost"] is not None]
    return {
        "directional_accuracy": strategy.directional_accuracy,
        "n_events": strategy.n_events_per_rep,
        "n_trials": n_trials,
        "stop_fraction": stop_fraction,
        "leverage": strategy.leverage,
        "n_reps": len(reps),
        "realized_gross_sr_mean": round(float(np.mean(realized_srs)), 4),
        "observed_net_sr_mean": round(float(np.mean(observed)), 4) if observed else None,
        "edge_over_cost_mean": round(float(np.mean(edges)), 4) if edges else None,
        "required_sr_closed_form": round(
            required_per_event_sr(n_trials=n_trials, n_events=strategy.n_events_per_rep), 4
        ),
        "promotion_rate": _rate(reps, "promoted"),
        "gate_1_pass_rate": _rate(reps, "gate_1_passed"),
        "gate_2_pass_rate": _rate(reps, "gate_2_passed"),
        "gate_3_shock_pass_rate": _rate(reps, "gate_3_shock_passed"),
        "gate_3_funding_pass_rate": _rate(reps, "gate_3_funding_passed"),
        "gate_7_pass_rate": _rate(reps, "gate_7_passed"),
        "liquidation_free_reps": sum(1 for r in reps if r["liquidation_events"] == 0),
        "reps": reps,
    }


def _binding_gate(cell: dict[str, Any]) -> str | None:
    """晋级率 < 功效线时，通过率最低的那道门就是当前的约束。"""
    if cell["promotion_rate"] >= DETECTION_POWER:
        return None
    rates = {
        "gate_1_edge_over_cost": cell["gate_1_pass_rate"],
        "gate_2_dsr": cell["gate_2_pass_rate"],
        "gate_3_shock": cell["gate_3_shock_pass_rate"],
        "gate_3_funding": cell["gate_3_funding_pass_rate"],
        "gate_7_shuffle": cell["gate_7_pass_rate"],
        "liquidation": (
            cell["liquidation_free_reps"] / cell["n_reps"] if cell["n_reps"] else 0.0
        ),
    }
    return min(rates, key=lambda name: (rates[name], name))


def _detection_threshold(cells: list[dict[str, Any]]) -> dict[str, Any]:
    """同一 (N, T, stop) 下，按 q 升序找第一个晋级率 >= 0.8 的格子。"""
    ordered = sorted(cells, key=lambda c: c["directional_accuracy"])
    for cell in ordered:
        if cell["promotion_rate"] >= DETECTION_POWER:
            return {
                "detectable": True,
                "min_directional_accuracy": cell["directional_accuracy"],
                "min_realized_gross_sr": cell["realized_gross_sr_mean"],
                "min_edge_over_cost": cell["edge_over_cost_mean"],
            }
    worst = ordered[-1]
    return {
        "detectable": False,
        "max_accuracy_tested": worst["directional_accuracy"],
        "promotion_rate_at_max": worst["promotion_rate"],
        "binding_gate_at_max": _binding_gate(worst),
    }


def run_power_calibration(
    *,
    n_trials_grid: tuple[int, ...] = (1, 87),
    accuracy_grid: tuple[float, ...] = (0.50, 0.55, 0.60, 0.65, 0.70, 0.80),
    n_events_grid: tuple[int, ...] = (265, 430, 1000),
    stop_fractions: tuple[float, ...] = (1.0, 0.5),
    leverage_grid: tuple[float, ...] = (5.0,),
    n_reps: int = 8,
    hold_bars: int = 24,
    universe: NullUniverseConfig | None = None,
    backtest_config: BacktestConfig | None = None,
    survival_config: SurvivalConfig | None = None,
    shuffle_config: ShuffleTestConfig | None = None,
) -> dict[str, Any]:
    """功效曲面：晋级率 / 逐门通过率 随 (N, T, 注入准确率, 止损档, 杠杆) 变化。

    `n_trials_grid` 默认同时给 N=1（单假设样本外验证的口径）与 N=87（当前全局账本
    口径），两者之差就是"计数范围"这条裁定值多少功效。`leverage_grid` 默认只有冻结的
    5x；门 1/2/7 与杠杆无关（分子分母同乘 L），只有门 3 的强平/放大冲击随 L 变，所以
    杠杆维度回答的是"生存门在 5x 下要求的额外 edge 有多少来自杠杆本身"。
    """
    universe = universe or NullUniverseConfig()
    backtest_config = backtest_config or BacktestConfig()
    shuffle_config = shuffle_config or ShuffleTestConfig()
    symbol_data = build_null_universe(universe)
    cells: list[dict[str, Any]] = []
    for leverage in leverage_grid:
        for stop_fraction in stop_fractions:
            for n_trials in n_trials_grid:
                for n_events in n_events_grid:
                    for accuracy in accuracy_grid:
                        strategy = InformedStrategyConfig(
                            directional_accuracy=accuracy,
                            n_events_per_rep=n_events,
                            hold_bars=hold_bars,
                            n_reps=n_reps,
                            leverage=leverage,
                        )
                        cells.append(_cell(
                            symbol_data,
                            strategy=strategy, n_trials=n_trials, stop_fraction=stop_fraction,
                            backtest_config=backtest_config, survival_config=survival_config,
                            shuffle_config=shuffle_config,
                        ))
    thresholds: list[dict[str, Any]] = []
    for leverage in leverage_grid:
        for stop_fraction in stop_fractions:
            for n_trials in n_trials_grid:
                for n_events in n_events_grid:
                    group = [
                        c for c in cells
                        if c["stop_fraction"] == stop_fraction
                        and c["n_trials"] == n_trials
                        and c["n_events"] == n_events
                        and c["leverage"] == leverage
                    ]
                    thresholds.append({
                        "leverage": leverage,
                        "stop_fraction": stop_fraction,
                        "n_trials": n_trials,
                        "n_events": n_events,
                        "required_sr_closed_form": round(
                            required_per_event_sr(n_trials=n_trials, n_events=n_events), 4
                        ),
                        **_detection_threshold(group),
                    })
    null_cells = [c for c in cells if c["directional_accuracy"] == 0.5]
    return {
        "kind": POWER_KIND,
        "data_source": "synthetic_deterministic",
        "reads_real_corpus": False,
        "touches_real_ledger": False,
        "n_ledger_consumed": 0,
        "detection_power": DETECTION_POWER,
        "universe": universe.__dict__,
        "grid": {
            "n_trials": list(n_trials_grid),
            "directional_accuracy": list(accuracy_grid),
            "n_events": list(n_events_grid),
            "stop_fractions": list(stop_fractions),
            "leverage": list(leverage_grid),
            "n_reps": n_reps,
            "hold_bars": hold_bars,
        },
        "injection": {
            "method": "direction_matches_realized_hold_return_with_probability_q",
            "expected_gross_edge": "(2q-1) * E|r|; q=0.5 is the null strategy",
            "optimism_disclosure": (
                "direction is informed about the end point, not the path, so gate 3 "
                "(shock/MAE/liquidation) sees fewer adverse excursions than a real "
                "strategy of equal SR would; on that axis measured power is an upper bound"
            ),
            "pessimism_disclosure": (
                "the synthetic universe inherits the null calibration's deliberately "
                "high large-gap frequency (tail_realism in null_calibration.json); "
                "on that axis measured power is a lower bound. Sanity anchor: the "
                "amplified-shock death rate it produces at 5x/24h (~6-7%) matches M1's "
                "real 151/2451 = 6.2%."
            ),
        },
        "gates_covered": ["gate_1_edge_over_cost", "gate_2_dsr",
                          "gate_3_survival", "gate_7_shuffle"],
        "gates_not_covered": ["gate_4_orthogonality", "gate_5_event_count",
                              "gate_6_mechanism"],
        "thresholds": {
            "dsr_threshold": MultipleTestingConfig().dsr_threshold,
            "adverse_tolerance_underlying": (
                survival_config or SurvivalConfig()
            ).adverse_tolerance_underlying,
            "edge_over_cost_min": 3.0,
            "shuffle_alpha": shuffle_config.alpha,
        },
        "null_promotion_rate_max": max((c["promotion_rate"] for c in null_cells), default=0.0),
        "detection_thresholds": thresholds,
        "cells": cells,
        "note": (
            "Power is the probability that a strategy with a KNOWN injected edge is "
            "promoted by gates 1/2/3/7. A gate suite that never promotes the null is "
            "necessary; one that also promotes plausible true edges is sufficient. "
            "The gap between the N=1 and N=87 rows is the cost of applying the "
            "search-phase trial count to a pre-registered single-hypothesis test."
        ),
    }


__all__ = [
    "DETECTION_POWER",
    "InformedStrategyConfig",
    "POWER_KIND",
    "informed_events",
    "required_per_event_sr",
    "run_power_calibration",
]
