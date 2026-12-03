# -*- coding: utf-8 -*-
"""门套件校准：把**随机入场的空策略**送进门 1/2/3/7，看各门给出什么。零 N。

## 为什么必须有这个

门套件是这个项目里最不能坏的代码——它是唯一挡在"我觉得这个策略行"和"上实盘"
之间的东西。但既有测试只证明"给定构造好的输入，门给出预期结论"，证明不了两件
更重要的事：

1. **门在零假设下的通过率是多少。** 一道永远红的门不筛策略，它筛的是"有统计
   功效的策略"，而且每次都要用一次 look 才能发现。
2. **门是不是被静默改弱了。** 单元测试用的合成输入通常很极端（必过或必挂），
   对阈值的小幅漂移不敏感。

空策略是唯一能同时回答这两件事的探针：它**没有任何真实 edge**，所以任何"通过"
都是门的问题，任何"必然拒绝"都能暴露出与策略无关的结构性拒绝。

## 零 N 的理由（重要）

本模块**只用合成价格**（确定性 RNG 的几何随机游走 + 泊松跳），**不读任何真实
语料**，也**不碰真实账本**（`GlobalTrialLedger` 只接受调用方传入的隔离路径）。
因此它不构成对市场的选择通道，不产生任何关于真实市场的绩效估计，不消耗 N。

为什么不在真实语料上跑空策略：那会读取真实价格并产出真实的绩效分布，按本项目
自己的计数规则（`crypto_rejection_ledger` 明文要求把只读诊断也计入试验次数，
X5 的下界 8 就是这么来的），那就该计 N。校准要回答的问题不需要真实语料——
MAE 门与强平位的算术关系是纯算术（见 `prereg_feasibility`），门在零假设下的
通过率只需要"有 crypto 量级尾部的价格过程"。合成数据够用，且可复现、可离线跑。

## 覆盖边界（诚实清单）

覆盖：门 1（edge/cost）、门 2（DSR）、门 3（插针库 / 放大冲击 / funding 持续性
/ MAE）、门 7（块洗牌）。
**不覆盖**：门 4 正交性（参照序列要读盘上的被拒家族制品）、门 5（事件数）与
门 6（机制交互，需要规格声明的条件变量）。这三道要么依赖真实制品，要么依赖
具体规格，不属于"门套件在零假设下的行为"这个问题。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from quantbox.research.v2_execution_shell import (
    BacktestConfig,
    SignalEvent,
    SymbolData,
    apply_stop_execution,
    apply_unstopped_liquidation_execution,
    round_trip_cost,
    settle_event,
    settle_funding,
)
from quantbox.research.v2_layer2_gates import ShuffleTestConfig, block_shuffle_test
from quantbox.research.v2_survival_gates import SurvivalConfig, run_survival_gates
from quantbox.research.v2_trial_ledger import MultipleTestingConfig, deflated_sharpe

CALIBRATION_START = pd.Timestamp("2022-01-01", tz=None)


@dataclass(frozen=True)
class NullUniverseConfig:
    """合成宇宙的参数。全部冻结，改动会改变校准结论，须留痕。

    尺度按真实 alt 永续对齐（口径粗，只求同量级）：
    - `hourly_sigma=0.010`：1%/h -> 24h 约 4.9%，与池子里 normal 档的币同量级；
    - 泊松跳：均值 1/720h（约每月一次）、幅度 3~8 sigma，制造 crypto 特有的
      插针尾部。没有跳的纯 GBM 会系统性低估 MAE/放大冲击门的触发率，那样校准
      出来的通过率会偏乐观（方向错了）。
    """

    n_symbols: int = 6
    n_bars: int = 24 * 400          # 400 天 1h bars
    hourly_sigma: float = 0.010
    jump_prob_per_bar: float = 1.0 / 720.0
    jump_sigma_multiple_low: float = 3.0
    jump_sigma_multiple_high: float = 8.0
    intrabar_wick_sigma_multiple: float = 0.8   # bar 内极值相对步长的额外延伸
    # 稀有巨型插针：真实语料里逐币最差"开盘后极值延伸"是 0.15~0.95（M1 制品
    # wick_library 的 `worst_wick_beyond_open_*`），比常态步长大两个数量级。
    # 不放进来的话放大冲击门在合成宇宙里恒过，而它在真实语料上杀掉了 M1 的
    # 151 笔——那就成了一份"看起来门很松"的假校准。
    large_wick_prob_per_bar: float = 1.0 / 4_800.0
    large_wick_low: float = 0.15
    large_wick_high: float = 0.60
    funding_rate_sigma: float = 0.0004          # 每 8h 结算，约 ±4bps
    # —— 跳空（v2 修正）——
    #
    # 第一版把 `open` 直接钉在前一根 `close` 上，于是合成宇宙**完全没有跳空**。
    # 那让两道门失去意义：放大冲击门注入的是"最差跳空 x k"（恒为 0，naked 臂
    # 白白全过），MAE 在声明止损时永远精确停在止损位（跳空越界这条路径不存在）。
    # 结论方向是偏乐观的，必须修。
    #
    # **幅度**按真实语料标定（M1 制品的 wick_library，29 币 / 2022-02~2025-09）：
    # 逐币最差 1h 跳空绝大多数在 0.5%~2%，唯一越过 10% 的是 SHIB 的 10.07%。
    # 所以用"小跳空为常态 + 稀有大跳空"两段。
    #
    # **频率刻意高于真实语料，这是一处如实披露的偏离。** 真实频率约等于
    # 1/(29 币 x 30,000 bar)，在 6 币 x 9,600 bar 的合成宇宙里期望个数不到 0.1，
    # 跳空越界这条路径在 8 个 rep 里根本不会出现——而那条路径正是需要覆盖的。
    # 所以这里把频率调到"若干个币各有一次"的量级：幅度真实、频率保守偏高。
    # 后果是方向安全的（更容易触发跳空相关的拒绝，不会让门看起来更松）。
    gap_sigma: float = 0.0035
    large_gap_prob_per_bar: float = 1.0 / 50_000.0
    large_gap_low: float = 0.05
    large_gap_high: float = 0.12
    seed: int = 20260822


@dataclass(frozen=True)
class NullStrategyConfig:
    """空策略：随机时点、随机方向、固定持有。没有任何信号。"""

    n_events_per_rep: int = 400
    hold_bars: int = 24
    n_reps: int = 8
    leverage: float = 5.0
    seed: int = 811


def build_null_universe(
    config: NullUniverseConfig | None = None,
) -> dict[str, SymbolData]:
    """确定性合成宇宙。同 seed 必须逐位复现（有测试钉住）。"""
    config = config or NullUniverseConfig()
    rng = np.random.default_rng(config.seed)
    idx = pd.date_range(CALIBRATION_START, periods=config.n_bars, freq="1h")
    out: dict[str, SymbolData] = {}
    for i in range(config.n_symbols):
        sym = f"NULL{i}"
        step = rng.normal(0.0, config.hourly_sigma, config.n_bars)
        jumps = rng.random(config.n_bars) < config.jump_prob_per_bar
        jump_size = rng.uniform(
            config.jump_sigma_multiple_low,
            config.jump_sigma_multiple_high,
            config.n_bars,
        ) * config.hourly_sigma
        step = step + jumps * jump_size * rng.choice([-1.0, 1.0], config.n_bars)

        # 跳空：open 相对**前一根 close** 跳一段，close = open x (1+step)。
        # 首根没有前收，跳空置 0。
        gap = rng.normal(0.0, config.gap_sigma, config.n_bars)
        big = rng.random(config.n_bars) < config.large_gap_prob_per_bar
        gap = gap + big * rng.uniform(
            config.large_gap_low, config.large_gap_high, config.n_bars
        ) * rng.choice([-1.0, 1.0], config.n_bars)
        gap[0] = 0.0
        close = 100.0 * np.cumprod((1.0 + gap) * (1.0 + step))
        prev_close = np.concatenate(([100.0], close[:-1]))
        open_ = prev_close * (1.0 + gap)
        # bar 内极值：在 open/close 区间之外再延伸一段，制造插针。
        # 常态延伸 + 稀有巨型插针（后者只朝一侧，插针是单向事件）
        extra = np.abs(
            rng.normal(0.0, config.hourly_sigma * config.intrabar_wick_sigma_multiple,
                       config.n_bars)
        )
        big_wick = rng.random(config.n_bars) < config.large_wick_prob_per_bar
        wick_size = big_wick * rng.uniform(
            config.large_wick_low, config.large_wick_high, config.n_bars
        )
        wick_down = wick_size * (rng.random(config.n_bars) < 0.5)
        wick_up = wick_size - wick_down
        high = np.maximum(open_, close) * (1.0 + extra + wick_up)
        low = np.minimum(open_, close) * (1.0 - extra - wick_down)
        ohlcv = pd.DataFrame(
            {
                "open": open_, "high": high, "low": low, "close": close,
                "volume": np.full(config.n_bars, 1_000.0),
            },
            index=idx,
        )
        fidx = idx[::8]
        funding = pd.DataFrame(
            {"rate": rng.normal(0.0, config.funding_rate_sigma, len(fidx))},
            index=fidx,
        )
        out[sym] = SymbolData(sym, ohlcv, funding, [])
    return out


def _null_events(
    symbol_data: dict[str, SymbolData],
    *,
    rep: int,
    strategy: NullStrategyConfig,
) -> list[SignalEvent]:
    """随机时点 + 随机方向 + 固定持有。刻意**不**做任何去重叠或择时。"""
    rng = np.random.default_rng(strategy.seed + rep)
    symbols = sorted(symbol_data)
    events: list[SignalEvent] = []
    for _ in range(strategy.n_events_per_rep):
        sym = symbols[int(rng.integers(0, len(symbols)))]
        data = symbol_data[sym]
        n = len(data.ohlcv)
        pos = int(rng.integers(0, n - strategy.hold_bars - 1))
        entry_ts = data.ohlcv.index[pos]
        exit_ts = data.ohlcv.index[pos + strategy.hold_bars]
        events.append(
            SignalEvent(
                symbol=sym,
                entry_ts=entry_ts,
                direction=int(rng.choice([-1, 1])),
                entry_price=float(data.ohlcv["open"].iloc[pos]),
                exit_ts=exit_ts,
                exit_price=float(data.ohlcv["open"].iloc[pos + strategy.hold_bars]),
                exit_reason="fixed_hold",
            )
        )
    return events


def _settle_arm(
    events: list[SignalEvent],
    symbol_data: dict[str, SymbolData],
    *,
    stop_fraction: float,
    leverage: float,
    backtest_config: BacktestConfig,
) -> list[dict[str, Any]]:
    """执行 + 结算一条臂，产出与 `run_backtest.per_event` 同形的行。

    执行路径与真实壳同源：声明止损走 `apply_stop_execution`，裸奔走
    `apply_unstopped_liquidation_execution`。这一点很关键——校准若自己另写一套
    执行，量出来的就不是真实门套件的行为。
    """
    per_symbol: dict[str, list[SignalEvent]] = {}
    for e in events:
        per_symbol.setdefault(e.symbol, []).append(e)
    for sym, evs in per_symbol.items():
        if stop_fraction >= 1.0:
            apply_unstopped_liquidation_execution(
                evs, symbol_data[sym], leverage=leverage,
                liquidation_buffer=backtest_config.liquidation_buffer,
            )
        else:
            apply_stop_execution(
                evs, symbol_data[sym], leverage=leverage,
                stop_fraction=stop_fraction,
            )
    rows: list[dict[str, Any]] = []
    for e in events:
        if e.exit_price is None or e.exit_ts is None:
            continue
        e.funding_paid = settle_funding(e, symbol_data[e.symbol])
        pnl = settle_event(e, symbol_data[e.symbol], leverage, backtest_config)
        rows.append({
            "symbol": e.symbol,
            "entry_ts": str(e.entry_ts),
            "exit_ts": str(e.exit_ts),
            "direction": e.direction,
            "gross_margin_ret": pnl.gross_margin_ret,
            "funding_margin_ret": pnl.funding_margin_ret,
            "cost_margin_ret": pnl.cost_margin_ret,
            "net_margin_ret": pnl.net_margin_ret,
            "exit_reason": e.exit_reason,
            "liquidated": pnl.liquidated or e.exit_reason in (
                "gap_liquidation", "wick_liquidation",
            ),
        })
    return rows


def evaluate_events_through_gates(
    events: list[SignalEvent],
    symbol_data: dict[str, SymbolData],
    *,
    rep: int,
    stop_fraction: float,
    leverage: float,
    n_trials: int,
    backtest_config: BacktestConfig,
    survival_config: SurvivalConfig | None,
    shuffle_config: ShuffleTestConfig,
) -> dict[str, Any]:
    """Settle one arm of events and run gates 1/2/3/7 on it, exactly as the shell would.

    Shared by the null calibration (random events) and the power calibration
    (events with a known injected edge); the gate logic must be literally the same
    code in both, otherwise "power" and "null" would be measured against different
    sieves.
    """
    rows = _settle_arm(
        events, symbol_data, stop_fraction=stop_fraction,
        leverage=leverage, backtest_config=backtest_config,
    )
    nets = [r["net_margin_ret"] for r in rows]
    grosses = [r["gross_margin_ret"] + r["funding_margin_ret"] for r in rows]
    avg_net = sum(nets) / len(nets)
    avg_gross = sum(grosses) / len(grosses)
    avg_cost = sum(abs(r["cost_margin_ret"]) for r in rows) / len(rows)
    liq = sum(1 for r in rows if r["liquidated"])

    gate1_pass = avg_cost > 0 and avg_gross / avg_cost >= 3.0
    dsr = deflated_sharpe(nets, n_trials=n_trials)
    survival = run_survival_gates(
        events, symbol_data,
        leverage=leverage,
        backtest_config=backtest_config,
        stop_fraction=stop_fraction,
        config=survival_config,
    )
    shuffle = block_shuffle_test(
        avg_net, events, symbol_data,
        leverage=leverage,
        backtest_config=backtest_config,
        config=shuffle_config,
    )
    blockers: list[str] = []
    if liq:
        blockers.append("REJECT_LIQUIDATION")
    if not gate1_pass:
        blockers.append(f"edge_over_cost_below_3x({avg_gross / avg_cost:.2f})")
    if dsr["blocker"]:
        blockers.append(dsr["blocker"])
    blockers.extend(survival["blockers"])
    if shuffle.blocker:
        blockers.append(shuffle.blocker)

    return {
        "rep": rep,
        "n_events": len(rows),
        "avg_gross_margin_ret": round(avg_gross, 6),
        "avg_net_margin_ret": round(avg_net, 6),
        "edge_over_cost": round(avg_gross / avg_cost, 4) if avg_cost else None,
        "liquidation_events": liq,
        "gate_1_passed": bool(gate1_pass),
        "gate_2_dsr": dsr["dsr"],
        "gate_2_observed_sr": dsr.get("observed_sr"),
        "gate_2_sr0_threshold": dsr.get("sr0_threshold"),
        "gate_2_passed": bool(dsr["passed"]),
        "gate_3_mae_underlying": survival["mae"]["max_mae_underlying"],
        "gate_3_mae_passed": bool(survival["mae"]["passed"]),
        "gate_3_shock_passed": bool(survival["shock"]["passed"]),
        "gate_3_shock_dead_events": survival["shock"]["dead_events"],
        "gate_3_funding_passed": bool(survival["funding_persistence"]["passed"]),
        "gate_7_perm_p": shuffle.perm_p_value,
        "gate_7_passed": bool(shuffle.passed),
        "blockers": blockers,
        "promoted": not blockers,
    }


def _run_one_rep(
    symbol_data: dict[str, SymbolData],
    *,
    rep: int,
    stop_fraction: float,
    strategy: NullStrategyConfig,
    n_trials: int,
    backtest_config: BacktestConfig,
    survival_config: SurvivalConfig | None,
    shuffle_config: ShuffleTestConfig,
) -> dict[str, Any]:
    events = _null_events(symbol_data, rep=rep, strategy=strategy)
    return evaluate_events_through_gates(
        events, symbol_data,
        rep=rep, stop_fraction=stop_fraction, leverage=strategy.leverage,
        n_trials=n_trials, backtest_config=backtest_config,
        survival_config=survival_config, shuffle_config=shuffle_config,
    )


def _rate(rows: list[dict[str, Any]], key: str) -> float:
    return round(sum(1 for r in rows if r[key]) / len(rows), 4) if rows else 0.0


def run_null_calibration(
    *,
    n_trials: int,
    universe: NullUniverseConfig | None = None,
    strategy: NullStrategyConfig | None = None,
    stop_fractions: tuple[float, ...] = (1.0, 0.5),
    backtest_config: BacktestConfig | None = None,
    survival_config: SurvivalConfig | None = None,
    shuffle_config: ShuffleTestConfig | None = None,
) -> dict[str, Any]:
    """跑完整校准，返回逐臂通过率 + 逐 rep 明细。

    `n_trials` 必须显式传入：校准结论依赖门 2 的 N，用真实程序当前的 N
    （目前 86）才能回答"在当前 N 下这些门长什么样"。刻意不去读真实账本——
    本模块不接触 `reports/`。

    `stop_fractions` 默认同时跑 `1.0`（裸奔，M1/M2/M3 声明的那种）与 `0.5`
    （门 3 设计时假定的那种）。两条臂的差异就是"注册前算术闸"要拦的东西。
    """
    universe = universe or NullUniverseConfig()
    strategy = strategy or NullStrategyConfig()
    backtest_config = backtest_config or BacktestConfig()
    shuffle_config = shuffle_config or ShuffleTestConfig()
    symbol_data = build_null_universe(universe)

    arms: dict[str, Any] = {}
    for sf in stop_fractions:
        reps = [
            _run_one_rep(
                {s: SymbolData(
                    d.symbol, d.ohlcv.copy(), d.funding.copy(), list(d.gap_intervals)
                ) for s, d in symbol_data.items()},
                rep=r, stop_fraction=sf, strategy=strategy, n_trials=n_trials,
                backtest_config=backtest_config, survival_config=survival_config,
                shuffle_config=shuffle_config,
            )
            for r in range(strategy.n_reps)
        ]
        perm_ps = [r["gate_7_perm_p"] for r in reps]
        arms[f"stop_fraction_{sf}"] = {
            "stop_fraction": sf,
            "n_reps": len(reps),
            "promotion_rate": _rate(reps, "promoted"),
            "gate_1_pass_rate": _rate(reps, "gate_1_passed"),
            "gate_2_pass_rate": _rate(reps, "gate_2_passed"),
            "gate_3_mae_pass_rate": _rate(reps, "gate_3_mae_passed"),
            "gate_3_shock_pass_rate": _rate(reps, "gate_3_shock_passed"),
            "gate_3_funding_pass_rate": _rate(reps, "gate_3_funding_passed"),
            "gate_7_pass_rate": _rate(reps, "gate_7_passed"),
            "liquidation_free_reps": sum(1 for r in reps if r["liquidation_events"] == 0),
            "mae_range": [
                min(r["gate_3_mae_underlying"] for r in reps),
                max(r["gate_3_mae_underlying"] for r in reps),
            ],
            "perm_p_min": round(min(perm_ps), 4),
            "perm_p_median": round(float(np.median(perm_ps)), 4),
            "perm_p_max": round(max(perm_ps), 4),
            "reps": reps,
        }

    return {
        "kind": "v2_gate_suite_null_calibration",
        "data_source": "synthetic_deterministic",
        "reads_real_corpus": False,
        "touches_real_ledger": False,
        "n_ledger_consumed": 0,
        "n_trials_used_for_dsr": n_trials,
        "universe": universe.__dict__,
        "strategy": strategy.__dict__,
        "tail_realism": {
            "gap_magnitude_anchor": (
                "M1 wick_library census, 29 symbols 2022-02..2025-09: worst 1h gap "
                "mostly 0.5%-2%, only SHIB exceeds 10% (10.07%)"
            ),
            "gap_frequency_deviation": (
                "large-gap frequency is deliberately HIGHER than the real corpus so "
                "the gap-overshoot path occurs at all in a few reps; magnitudes are "
                "real-anchored. Direction is safe (easier to trigger rejection)."
            ),
            "wick_magnitude_anchor": (
                "real worst intrabar adverse per symbol is 0.15-0.95; without rare "
                "huge wicks the amplified shock gate never fires in synthetic data"
            ),
        },
        "gates_covered": ["gate_1_edge_over_cost", "gate_2_dsr",
                          "gate_3_survival", "gate_7_shuffle"],
        "gates_not_covered": ["gate_4_orthogonality", "gate_5_event_count",
                              "gate_6_mechanism"],
        "arms": arms,
        "thresholds": {
            "dsr_threshold": MultipleTestingConfig().dsr_threshold,
            "adverse_tolerance_underlying": (
                survival_config or SurvivalConfig()
            ).adverse_tolerance_underlying,
            "edge_over_cost_min": 3.0,
            "shuffle_alpha": shuffle_config.alpha,
        },
        "note": (
            "A null strategy must never be promoted. Any gate whose pass rate is "
            "0.0 under the null while liquidations are absent is rejecting a "
            "property of the universe x horizon, not of the strategy - it carries "
            "no discriminating information but still costs a look to discover."
        ),
    }
