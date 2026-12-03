# -*- coding: utf-8 -*-
"""层②门 3：杠杆生存门--历史插针库 + 合成放大冲击 + funding 持续性 + 标的口径 MAE。

CRYPTO_RESEARCH_PROGRAM_V2_PROPOSAL.md（v2.0）§2.2 门 3 与 §3 的落地：

- **历史插针事件库**：逐币扫描 1h bar，提取「上一收盘 -> 本 bar 最不利极值」的
  逆向幅度（持仓视角的最差路径），并分解为**跳空分量**（开盘越过前收）与
  **盘内插针分量**（开盘后的极值延伸）。事件库回放只证明「活过了见过的情景」
  --它本身不是门，是放大冲击的输入。
- **合成放大冲击**：把该币历史最差跳空/插针按 k 倍放大（BTC/ETH k=2、
  其余 k=1.5，提案 §2.2 门 3 冻结值）注入到每个持仓上。**止损在位语义**
  （提案 §3.3 + look_004）：盘内插针由止损单按止损价成交（损失有界，不判死，
  足迹记入 stop_would_trigger）；跳空在开盘瞬间穿越--「水位 + k x 最差跳空
  >= 强平距离」即真强平判死。执行壳已实现止损执行（apply_stop_execution），
  事件水位天然被截在止损位；未声明 stop_fraction 的裸奔规格会被上一版口径
  （合并幅度判死）或本门一起淘汰。
- **funding 持续性场景**：不用期均费率折算。取该币历史上对持仓方向**最不利的**
  单期结算收入（可能为负 = 付费），假设整个持仓期每期都停在那一档
  （「连续多日处于极端 funding 档」的字面执行），重算 edge/成本比，
  仍须 >= 3（门 1 在场景下不豁免）。
- **标的口径 MAE**：单事件最大逆向幅度（标的 %）对 10%（§6.2 用户确认值；
  5x 下约 50% 保证金回撤）。止损执行后 MAE 天然截在止损位 + 跳空越界部分。
  **v2.28 起降为纯披露，不再进 blockers**，理由见下方「MAE 降级」一节。

全部确定性、不联网、不写业务数据；审计制品由调用方落盘。

## MAE 降级为披露（v2.28，2026-08-22）

`MAE_GATE_VERSION = 2`。旧版把「全事件最大 MAE > 容忍值」当硬 blocker，
本版保留全部计算与 `passed` / `blocker` 字段（供披露与历史复算），但**不再把它
聚合进 `blockers`**。三条依据：

1. **它的取值由声明的止损档决定，不由市场决定。** `stop_dist = stop_fraction x
   (1/leverage - buffer)`。5x 裸奔时 stop_dist = liq_dist = 0.196，于是任何一笔
   走到止损/强平的事件都把 max MAE 顶到 0.196 —— M1、M2 的正式制品里
   `max_mae_underlying` 都恰好是 `0.196`，而 `worst_event_ts` 一个是
   `2024-08-04 10:00`、另一个是 `2025-06-08 21:00`：同一个数字、不同的事件。
   声明 0.5 档后它被钉在 0.098。也就是说这道门量的是"止损位在哪"，而那件事在
   规格里写着，不需要用一次 look 去测。
2. **聚合子是「存在性」，在数千事件上必然触发。** 取全事件最大值、没有样本量
   修正，所以门的严格程度随事件数单调上升，与策略好坏无关。空策略校准
   （`gate_suite_calibration`，合成数据、零 N）：5x 裸奔臂 8/8 全红；而按真实
   语料标定跳空后，0.5 档臂 7/8 通过，唯一那次失败是一根跳空把 MAE 顶到
   0.1007 —— 0.07 个百分点、一根 bar，决定一整次 look。真实语料里同样的形态
   只有 SHIB 一个（最差跳空 10.07%，29 币里唯一越过 10% 的）。
3. **它对历史判决是中性的，所以不可能是复活通道。** M1 五个 blocker 去掉 MAE
   还剩四个（REJECT_LIQUIDATION / MECHANISM_PREDICTION_NOT_CONFIRMED /
   AMPLIFIED_SHOCK_LIQUIDATION / FUNDING_PERSISTENCE_BREAKS_EDGE），M2 八个剩
   七个，M3 死在门 7 根本没走到这里。没有任何已判死的候选能因本次改动复活。

**没有换成分位口径**（如 P99.5 <= 10%）：那要引入两个新的任意数（分位、阈值），
而在声明止损之后 P99.5 与 max 会给出几乎相同的结论（都被钉在止损位），等于花
一次版本变更买一个没有差别的口径。真正需要一道"这个策略在这个杠杆下跑不跑得动"
的门时，正确的统计量是止损触发率与触发后的反事实收益（执行壳已在算，见
`run_backtest` 的 `counterfactual_net_margin_ret`），不是 MAE。

风险由三处承担，都保持原样：`REJECT_LIQUIDATION`（真实路径实际发生的强平）、
放大冲击门、以及执行包装标准要求的止损声明（`execution_wrapper_standard`）。

## 放大冲击门换聚合子（v2.29，2026-08-22）

`SHOCK_GATE_VERSION = 2`。旧版与 MAE 旧版是同一个毛病：**存在性聚合子**
（`dead_events > 0` 即判死）。在数千事件上它几乎必然触发，而且它把最有信息量的
那个量扔掉了——M1 的压力死亡率是 `151/2451 = 6.16%`，M2 是 `29/9548 = 0.30%`，
相差 20 倍，却拿到完全一样的 blocker。空策略校准（合成数据、零 N）里它在裸奔与
0.5 档两条臂上都 0/8。

新聚合子把计数换成**经济量**，且**不引入任何新阈值**：

    压力拖累 = 死亡率 x 每次死亡的保证金损失（= 1.0，5x 强平即该仓位保证金全损）
    压力后毛收益 = 实际平均毛保证金收益 - 压力拖累
    判据：压力后毛收益 / 逐事件成本均值 >= edge_over_cost_min（沿用冻结的 3.0）

问的是同一件事的经济形式：「把这个压力情景的强平成本算进去之后，这个策略还有
edge 吗」。它保留了区分度——`p=0.0001` 且毛收益 4% 的策略会通过，而旧口径把它
和 M1 一样拒掉。

**零死亡时本门不咬**（`binding=False`）。压力没有拖累任何东西时
`adjusted == actual`，判据退化成门 1 自己那一条；再判一次只会产出一个误导的
blocker（读者看到 `AMPLIFIED_SHOCK` 却发现 `deaths=0/50`）。这不是漏口：edge
水平本来就由门 1 把关，零死亡的弱 edge 候选照样被它拦。这里刻意与 funding 持续性
门的形状不同——那道门冻结在「门 1 在场景下不豁免」，它的场景**永远**有拖累
（最不利费率档一直在付费），所以无条件判是对的；而冲击场景的拖累可以恰好为零。

**对历史判决中性**（与 MAE 降级同一标准，有测试读真实制品钉住）：

| look | 死亡率 | 实际毛收益 | 压力后毛收益 | 压力 edge/cost | 判定 |
|---|---|---|---|---|---|
| M1 | 6.16% | +4.35% | **-1.81%** | 负 | 仍拒 |
| M2 | 0.30% | +0.35% | +0.05% | **0.05** | 仍拒 |

旧口径的判定仍作为披露保留（`would_block_under_existence_aggregator`），这样任何
一份历史制品都能被复算成旧口径。`ShockTestResult.passed` / `.blocker` 保持旧语义
（存在性），门的判定由 `run_survival_gates` 用压力 edge 给出——与 MAE 同一模式：
子检验报原始口径，聚合层决定判死。

**为什么每次死亡记 1.0 而不是别的数**：5x 下强平就是该仓位保证金全损，这不是
可调参数。它偏保守（真实强平会有残值），方向安全。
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
    round_trip_cost,
    settle_event,
)

MAJOR_SYMBOLS = frozenset({"BTC", "ETH"})  # k=2 档（提案冻结值）

# MAE 口径版本。1 = 硬 blocker（M1/M2/M3 三次正式判决用的口径）；
# 2 = 纯披露（v2.28 起）。历史制品里没有这个字段即为版本 1。
MAE_GATE_VERSION = 2
# 放大冲击门聚合子版本。1 = 存在性（任一笔死即判死，M1/M2/M3 用的口径）；
# 2 = 压力情景 edge/cost（v2.29 起）。历史制品无此字段即为版本 1。
SHOCK_GATE_VERSION = 2
# 每次压力死亡的保证金损失。5x 强平 = 该仓位保证金全损，**不是可调参数**。
# 偏保守（真实强平有残值），方向安全。
STRESS_LOSS_PER_DEATH_MARGIN = 1.0
# 版本 2 下 MAE 是否进 blockers。**常数而非配置项**：做成可调开关就等于给
# "这次让它判死、那次让它披露"留了口子，而那正是本次降级要消掉的自由度。
MAE_IS_BLOCKING = False

# 止损族退出原因：退出 bar 的最不利极值 = 成交价（止损单首触即成交，
# bar 内低于止损价的路径对该仓位从未发生）
STOP_EXIT_REASONS = frozenset({
    "stop_wick", "stop_gap", "gap_liquidation", "wick_liquidation",
})


class SurvivalGateError(RuntimeError):
    """生存门输入违反硬约束。fail-closed：调用方不得产出结果。"""


@dataclass(frozen=True)
class SurvivalConfig:
    k_btc_eth: float = 2.0
    k_alts: float = 1.5
    adverse_tolerance_underlying: float = 0.10  # §6.2：标的口径 10%
    edge_over_cost_min: float = 3.0             # 门 1 在 funding 场景下仍须满足
    top_events_in_audit: int = 3
    # 止损滑点穿价系数（评审 Q2①）：瀑布行情里 stop-market 单实际成交差于
    # 止损价，仓位部分参与止损位之后的插针。s=0.5 = 吃掉过冲的一半
    # （冻结值，提案 §10 Q2 裁定；修改须开新版本留痕）。
    stop_slippage_share: float = 0.5


def k_for_symbol(symbol: str, config: SurvivalConfig | None = None) -> float:
    config = config or SurvivalConfig()
    return config.k_btc_eth if symbol in MAJOR_SYMBOLS else config.k_alts


def _adverse_arrays(data: SymbolData) -> tuple[np.ndarray, np.ndarray]:
    """逐 bar 逆向幅度（上一收盘锚定，跳空+插针合并）。

    返回 (long_adverse, short_adverse)：多头怕 (prev_close-low)/prev_close，
    空头怕 (high-prev_close)/prev_close；首 bar 用自身开盘价锚定。
    """
    ohlcv = data.ohlcv
    close = ohlcv["close"].to_numpy(dtype=float)
    high = ohlcv["high"].to_numpy(dtype=float)
    low = ohlcv["low"].to_numpy(dtype=float)
    open_ = ohlcv["open"].to_numpy(dtype=float)
    ref = np.concatenate(([open_[0]], close[:-1]))
    long_adv = np.clip((ref - low) / ref, 0.0, None)
    short_adv = np.clip((high - ref) / ref, 0.0, None)
    return long_adv, short_adv


def _gap_wick_arrays(data: SymbolData) -> dict[str, np.ndarray]:
    """把逐 bar 逆向幅度分解为跳空分量与盘内插针分量。

    有止损在位时两类分量的后果不同（look_004 / 提案 §3.3 语义）：

    - **跳空**（开盘越过上一收盘）：止损单在开盘瞬间按开盘价成交，开盘
      直接越过强平价 = 真强平——止损挡不住跳空；
    - **盘内插针**（开盘后向不利方向的延伸）：止损单触发即按止损价成交
      （放大冲击门给这类路径留 k 倍余量，见 amplified_shock_test）。

    首 bar 用自身开盘价锚定（无前收盘可跳）。
    """
    ohlcv = data.ohlcv
    close = ohlcv["close"].to_numpy(dtype=float)
    high = ohlcv["high"].to_numpy(dtype=float)
    low = ohlcv["low"].to_numpy(dtype=float)
    open_ = ohlcv["open"].to_numpy(dtype=float)
    ref = np.concatenate(([open_[0]], close[:-1]))
    safe_open = np.where(open_ > 0, open_, 1.0)
    return {
        "gap_long": np.clip((ref - open_) / ref, 0.0, None),
        "gap_short": np.clip((open_ - ref) / ref, 0.0, None),
        "wick_long": np.clip((open_ - low) / safe_open, 0.0, None),
        "wick_short": np.clip((high - open_) / safe_open, 0.0, None),
    }


def build_wick_library(
    symbol_data: dict[str, SymbolData],
    config: SurvivalConfig | None = None,
) -> dict[str, Any]:
    """历史插针事件库（审计制品的一部分）：逐币最差逆向幅度 + top 事件。

    同时报告合并口径（跳空+插针）与分解口径（gap / 盘内 wick）——
    放大冲击门用的是分解口径（止损在位时两者后果不同，见 _gap_wick_arrays）。
    """
    config = config or SurvivalConfig()
    library: dict[str, Any] = {}
    for sym, data in sorted(symbol_data.items()):
        if data.ohlcv.empty:
            continue
        long_adv, short_adv = _adverse_arrays(data)
        gw = _gap_wick_arrays(data)
        lib: dict[str, Any] = {
            "worst_long_adverse": round(float(long_adv.max()), 6),
            "worst_long_ts": str(data.ohlcv.index[int(long_adv.argmax())]),
            "worst_short_adverse": round(float(short_adv.max()), 6),
            "worst_short_ts": str(data.ohlcv.index[int(short_adv.argmax())]),
            "worst_gap_long": round(float(gw["gap_long"].max()), 6),
            "worst_gap_short": round(float(gw["gap_short"].max()), 6),
            "worst_wick_beyond_open_long": round(float(gw["wick_long"].max()), 6),
            "worst_wick_beyond_open_short": round(float(gw["wick_short"].max()), 6),
            "top_events": [],
        }
        combined = np.maximum(long_adv, short_adv)
        top_idx = np.argsort(combined)[::-1][: config.top_events_in_audit]
        for i in top_idx:
            lib["top_events"].append(
                {
                    "ts": str(data.ohlcv.index[int(i)]),
                    "long_adverse": round(float(long_adv[i]), 6),
                    "short_adverse": round(float(short_adv[i]), 6),
                    "gap_long": round(float(gw["gap_long"][i]), 6),
                    "gap_short": round(float(gw["gap_short"][i]), 6),
                }
            )
        library[sym] = lib
    return library


def event_mae_underlying(event: SignalEvent, data: SymbolData) -> float | None:
    """单事件实际最大逆向幅度（标的口径，止损成交语义）。

    普通退出：入场到退出 bar 的裸路径极值。止损族退出（stop_wick/stop_gap/
    gap_liquidation）：退出 bar 的极值 = 成交价（止损单首触即成交，bar 内更深
    的路径对该仓位从未发生）；之前的 bar 仍按裸路径计。
    """
    if event.exit_ts is None or data.ohlcv.empty:
        return None
    lo = int(data.ohlcv.index.searchsorted(event.entry_ts))
    hi = int(data.ohlcv.index.searchsorted(event.exit_ts))
    if hi <= lo or event.entry_price <= 0:
        return None

    if event.exit_reason in STOP_EXIT_REASONS:
        scan_hi = hi  # 退出 bar 除外（成交价代替）
        fill = event.exit_price if event.exit_price is not None else event.entry_price
        fill_adverse = max(0.0, abs(event.entry_price - fill) / event.entry_price)
    else:
        scan_hi = hi + 1
        fill_adverse = 0.0

    if scan_hi <= lo:
        return fill_adverse
    if event.direction > 0:
        worst = float(data.ohlcv["low"].iloc[lo:scan_hi].min())
        raw = max(0.0, (event.entry_price - worst) / event.entry_price)
    else:
        worst = float(data.ohlcv["high"].iloc[lo:scan_hi].max())
        raw = max(0.0, (worst - event.entry_price) / event.entry_price)
    return max(raw, fill_adverse)


@dataclass
class ShockTestResult:
    k_by_symbol: dict[str, float]
    liq_distance_underlying: float
    stop_distance_underlying: float
    worst_shocked_adverse: dict[str, float]     # 逐币冲击后最大逆向（水位 + k x gap）
    worst_amplified_gap: dict[str, float]       # 逐币 k x 最差跳空
    worst_stressed_stop_fill: dict[str, float]  # 逐币压力口径止损成交逆向（含 s x 过冲）
    margin_of_safety: dict[str, float]          # liq_distance - k x worst_gap（入场水位 0）
    dead_events: int
    stop_would_trigger_events: int
    passed: bool
    blocker: str | None
    # 实际被扫到的事件数（跳过 exit_ts 为空 / 缺语料 / 水位不可算的那些）。
    # 死亡**率**的分母必须是这个数，不能借用别处的事件计数——两者跳过条件不完全
    # 相同，混用会让率悄悄失真。`passed` / `blocker` 保持**旧的存在性语义**，
    # 门的判定由 `run_survival_gates` 用压力 edge 给出（v2.29，同 MAE 的模式）。
    n_events_scanned: int = 0


def amplified_shock_test(
    events: list[SignalEvent],
    symbol_data: dict[str, SymbolData],
    *,
    leverage: float,
    backtest_config: BacktestConfig,
    stop_fraction: float = 1.0,
    config: SurvivalConfig | None = None,
    wick_symbol_data: dict[str, SymbolData] | None = None,
) -> ShockTestResult:
    """合成放大冲击（止损在位语义，提案 §2.2 门 3 + §3.3 + §10 Q2①）。

    注入幅度取 `wick_symbol_data`（建议传 as_of 全史装载--「历史最差」指全部
    已知历史，不能因回测窗口恰好错过 2021-05-19 类事件而低估尾部）。事件路径
    水位用 `symbol_data`（实际持仓走过的路；止损已执行的水位天然被截在止损位）。

    死亡判定：任一持仓 bar 上「当前水位 + k x 全史最差跳空 >= 强平距离」
    --跳空在开盘瞬间穿越强平，止损单只能按开盘价成交，是真强平。
    盘内插针分量不单独判死（止损单按止损价成交，损失有界）；但它必须越过
    止损位才被成交，因此 stop_would_trigger 计数报告 k x wick 的冲击足迹。

    止损滑点穿价（stop slippage through，评审 Q2①）：止损成交不假设按
    止损价完美成交。压力模式下冲击事件的止损成交价 = 止损价 + s x (水位 -
    止损位)（s 冻结 0.5）：瀑布行情里 stop-market 单部分参与止损位之后的
    延伸。压力后亏损 = (止损距离 + s x 过冲) x 杠杆，计入 worst_slippage_fill
    审计字段；压力亏损本身不判死（它已经在强平距离内），用于给层④真钱决策
    提供最差路径口径。
    """
    config = config or SurvivalConfig()
    if stop_fraction not in (0.5, 1.0):
        raise SurvivalGateError(
            f"stop_fraction {stop_fraction} outside structural tiers (0.5/1.0 only, "
            "no grid search - proposal §2.2 gate 3)"
        )
    liq_dist = 1.0 / leverage - backtest_config.liquidation_buffer
    if liq_dist <= 0:
        raise SurvivalGateError(
            f"leverage {leverage} leaves no liquidation distance"
        )
    stop_dist = stop_fraction * liq_dist

    wick_source = wick_symbol_data or symbol_data
    worst: dict[str, dict[str, float]] = {}
    for sym, data in wick_source.items():
        gw = _gap_wick_arrays(data)
        worst[sym] = {
            "gap_long": float(gw["gap_long"].max()),
            "gap_short": float(gw["gap_short"].max()),
            "wick_long": float(gw["wick_long"].max()),
            "wick_short": float(gw["wick_short"].max()),
        }

    worst_shocked: dict[str, float] = {}
    worst_slippage_fill: dict[str, float] = {}
    dead = 0
    stop_trig = 0
    scanned = 0
    for e in events:
        if e.exit_ts is None or e.symbol not in symbol_data:
            continue
        data = symbol_data[e.symbol]
        ohlcv = data.ohlcv
        lo = int(ohlcv.index.searchsorted(e.entry_ts))
        hi = int(ohlcv.index.searchsorted(e.exit_ts))
        if hi < lo or e.symbol not in worst:
            continue
        k = k_for_symbol(e.symbol, config)
        side = "long" if e.direction > 0 else "short"
        gap_shock = k * worst[e.symbol][f"gap_{side}"]
        wick_shock = k * worst[e.symbol][f"wick_{side}"]

        # 路径水位：止损成交语义的 MAE（stop 族退出的事件天然截在成交价）
        watermark = event_mae_underlying(e, data)
        if watermark is None:
            continue
        scanned += 1

        shocked = watermark + gap_shock
        worst_shocked[e.symbol] = max(worst_shocked.get(e.symbol, 0.0), shocked)
        if shocked >= liq_dist:
            dead += 1
        if watermark + max(gap_shock, wick_shock) >= stop_dist:
            stop_trig += 1
            # 压力口径止损成交：止损价 + s x (水位 - 止损位) 的穿透
            overshoot = max(0.0, watermark - stop_dist)
            stressed_fill = stop_dist + config.stop_slippage_share * overshoot
            key = e.symbol
            worst_slippage_fill[key] = max(
                worst_slippage_fill.get(key, 0.0), stressed_fill
            )

    amplified_gap = {
        s: round(
            k_for_symbol(s, config) * max(worst[s]["gap_long"], worst[s]["gap_short"]), 6
        )
        for s in sorted(worst)
    }
    margin_of_safety = {
        s: round(liq_dist - amplified_gap[s], 6) for s in sorted(worst)
    }
    passed = dead == 0
    return ShockTestResult(
        k_by_symbol={s: k_for_symbol(s, config) for s in sorted(symbol_data)},
        liq_distance_underlying=round(liq_dist, 6),
        stop_distance_underlying=round(stop_dist, 6),
        worst_shocked_adverse={s: round(v, 6) for s, v in sorted(worst_shocked.items())},
        worst_amplified_gap=amplified_gap,
        worst_stressed_stop_fill={s: round(v, 6) for s, v in sorted(worst_slippage_fill.items())},
        margin_of_safety=margin_of_safety,
        dead_events=dead,
        stop_would_trigger_events=stop_trig,
        n_events_scanned=scanned,
        passed=passed,
        blocker=None if passed else f"AMPLIFIED_SHOCK_LIQUIDATION({dead}_events)",
    )


@dataclass
class FundingScenarioResult:
    worst_income_per_settlement: dict[str, dict[int, float]]  # 逐币 x 方向的最不利单期收入
    actual_avg_gross_margin: float
    scenario_avg_gross_margin: float
    scenario_edge_over_cost: float
    passed: bool
    blocker: str | None
    # 本门 edge/cost 的分母（逐事件成本均值）。v2.29 起显式报出来，两个理由：
    # ① 制品里原先没有分母，读者无法复算 `scenario_edge_over_cost`；
    # ② 压力 edge 门必须用**同一个**分母——第二次计算就是第二个真相。
    avg_event_cost_margin: float = 0.0


def funding_persistence_test(
    events: list[SignalEvent],
    symbol_data: dict[str, SymbolData],
    *,
    leverage: float,
    backtest_config: BacktestConfig,
    config: SurvivalConfig | None = None,
    wick_symbol_data: dict[str, SymbolData] | None = None,
) -> FundingScenarioResult:
    """funding 持续性场景：整段持仓期每期都停在史上对方向最不利的一档。

    最不利档取 `wick_symbol_data`（as_of 全史）里的费率极值；缺省回退窗口内。
    """
    config = config or SurvivalConfig()
    # 逐币成本（v2.27 滑点分档）：本门比的是「实际 vs 最不利 funding 场景」的
    # 净额，两侧都必须用该币自己的成本档，否则两个场景的差里混进成本口径差。
    cost_by_symbol = {
        s: round_trip_cost(leverage, backtest_config, s) for s in symbol_data
    }
    rate_source = wick_symbol_data or symbol_data

    worst_income: dict[str, dict[int, float]] = {}
    for sym, data in rate_source.items():
        if data.funding.empty:
            worst_income[sym] = {1: 0.0, -1: 0.0}
            continue
        rates = data.funding["rate"].to_numpy(dtype=float)
        # 方向语义：收入/期 = -direction x rate。多头最不利档 = 史上最大正费率
        # （付费最多）；空头最不利档 = 史上最负费率。
        worst_income[sym] = {
            1: round(float(-rates.max()), 6),
            -1: round(float(rates.min()), 6),
        }

    actual_gross: list[float] = []
    scenario_gross: list[float] = []
    event_costs: list[float] = []
    for e in events:
        if e.exit_ts is None or e.symbol not in symbol_data:
            continue
        data = symbol_data[e.symbol]
        pnl = settle_event(e, data, leverage, backtest_config)
        event_costs.append(cost_by_symbol[e.symbol])
        n_settle = (
            data.funding.index.searchsorted(e.exit_ts, side="right")
            - data.funding.index.searchsorted(e.entry_ts, side="right")
        )
        scenario_fund = n_settle * worst_income[e.symbol][e.direction] * leverage
        actual_gross.append(pnl.gross_margin_ret + pnl.funding_margin_ret)
        scenario_gross.append(pnl.gross_margin_ret + scenario_fund)

    actual_avg = float(np.mean(actual_gross)) if actual_gross else 0.0
    scenario_avg = float(np.mean(scenario_gross)) if scenario_gross else 0.0
    # 分母 = 参与事件的**逐币成本均值**，与 run_backtest 的门 1 分母同一口径
    cost = float(np.mean(event_costs)) if event_costs else round_trip_cost(
        leverage, backtest_config
    )
    ratio = scenario_avg / cost if cost > 0 else float("inf")
    passed = ratio >= config.edge_over_cost_min
    return FundingScenarioResult(
        worst_income_per_settlement=worst_income,
        actual_avg_gross_margin=round(actual_avg, 6),
        avg_event_cost_margin=round(cost, 6),
        scenario_avg_gross_margin=round(scenario_avg, 6),
        scenario_edge_over_cost=round(ratio, 2),
        passed=passed,
        blocker=None if passed else (
            f"FUNDING_PERSISTENCE_BREAKS_EDGE({ratio:.2f}<{config.edge_over_cost_min})"
        ),
    )


@dataclass(frozen=True)
class StressEdgeResult:
    """压力情景 edge/cost（v2.29 起放大冲击门的判定量）。"""

    dead_events: int
    n_events: int
    death_rate: float
    loss_per_death_margin: float
    actual_avg_gross_margin: float
    avg_event_cost_margin: float
    stress_drag_margin: float
    stress_adjusted_avg_gross_margin: float
    stress_adjusted_edge_over_cost: float
    edge_over_cost_min: float
    # 零死亡时本门不咬：压力没有拖累任何东西，判据会退化成门 1 自己那一条。
    binding: bool
    passed: bool
    blocker: str | None
    would_block_under_existence_aggregator: bool


def stress_adjusted_edge_test(
    *,
    dead_events: int,
    n_events: int,
    actual_avg_gross_margin: float,
    avg_event_cost_margin: float,
    unit: str = "event",
    config: SurvivalConfig | None = None,
) -> StressEdgeResult:
    """把压力情景的强平计入成本后，策略是否还有 edge（v2.29）。

    替代旧的存在性聚合子（`dead > 0` 即判死）。**不引入新阈值**——沿用门 1 的
    冻结 `edge_over_cost_min = 3.0`：

        压力拖累 = 死亡率 x 每次死亡的保证金损失（1.0，5x 强平即保证金全损）
        压力后毛收益 = 实际平均毛保证金收益 - 压力拖累
        判据：压力后毛收益 / 逐事件成本均值 >= 3.0

    保留区分度是这次改动的要点：M1 的死亡率 6.16% 与 M2 的 0.30% 相差 20 倍，
    旧口径给它们完全一样的 blocker。新口径下 `p=0.0001` 且毛收益 4% 的策略会
    通过，而旧口径把它和 M1 一样拒掉。

    `n_events <= 0` 或成本 <= 0 时 fail-closed：没有分母就不给判定。
    """
    config = config or SurvivalConfig()
    if n_events <= 0:
        return StressEdgeResult(
            dead_events=int(dead_events), n_events=0, death_rate=0.0,
            loss_per_death_margin=STRESS_LOSS_PER_DEATH_MARGIN,
            actual_avg_gross_margin=round(actual_avg_gross_margin, 6),
            avg_event_cost_margin=round(avg_event_cost_margin, 6),
            stress_drag_margin=0.0, stress_adjusted_avg_gross_margin=0.0,
            stress_adjusted_edge_over_cost=0.0,
            edge_over_cost_min=config.edge_over_cost_min,
            binding=True,
            passed=False,
            blocker=f"AMPLIFIED_SHOCK_NOT_MEASURABLE(no_scanned_{unit}s)",
            would_block_under_existence_aggregator=bool(dead_events),
        )
    if avg_event_cost_margin <= 0:
        return StressEdgeResult(
            dead_events=int(dead_events), n_events=int(n_events),
            death_rate=round(dead_events / n_events, 6),
            loss_per_death_margin=STRESS_LOSS_PER_DEATH_MARGIN,
            actual_avg_gross_margin=round(actual_avg_gross_margin, 6),
            avg_event_cost_margin=round(avg_event_cost_margin, 6),
            stress_drag_margin=0.0, stress_adjusted_avg_gross_margin=0.0,
            stress_adjusted_edge_over_cost=0.0,
            edge_over_cost_min=config.edge_over_cost_min,
            binding=True,
            passed=False,
            blocker="AMPLIFIED_SHOCK_NOT_MEASURABLE(non_positive_cost)",
            would_block_under_existence_aggregator=bool(dead_events),
        )

    rate = dead_events / n_events
    drag = rate * STRESS_LOSS_PER_DEATH_MARGIN
    adjusted = actual_avg_gross_margin - drag
    ratio = adjusted / avg_event_cost_margin
    # 零死亡 -> 本门**不咬**（`binding=False`）。压力情景没有拖累任何东西时，
    # `adjusted == actual`，判据就退化成门 1 自己那一条；再判一次只会产出
    # 一个误导的 blocker（读者看到 AMPLIFIED_SHOCK 却发现 deaths=0/50）。
    # 这不是漏口：edge 水平本来就由门 1 把关，零死亡的弱 edge 候选照样被它拦。
    binding = dead_events > 0
    passed = (not binding) or ratio >= config.edge_over_cost_min
    return StressEdgeResult(
        dead_events=int(dead_events),
        n_events=int(n_events),
        death_rate=round(rate, 6),
        loss_per_death_margin=STRESS_LOSS_PER_DEATH_MARGIN,
        actual_avg_gross_margin=round(actual_avg_gross_margin, 6),
        avg_event_cost_margin=round(avg_event_cost_margin, 6),
        stress_drag_margin=round(drag, 6),
        stress_adjusted_avg_gross_margin=round(adjusted, 6),
        stress_adjusted_edge_over_cost=round(ratio, 4),
        edge_over_cost_min=config.edge_over_cost_min,
        binding=binding,
        passed=passed,
        blocker=None if passed else (
            f"AMPLIFIED_SHOCK_STRESS_EDGE_BELOW_{config.edge_over_cost_min}x"
            f"({ratio:.2f};deaths={dead_events}/{n_events})"
        ),
        would_block_under_existence_aggregator=bool(dead_events),
    )


@dataclass
class MaeTestResult:
    max_mae_underlying: float
    worst_event_ts: str
    n_events: int
    tolerance: float
    passed: bool
    blocker: str | None


def max_adverse_excursion_test(
    events: list[SignalEvent],
    symbol_data: dict[str, SymbolData],
    *,
    config: SurvivalConfig | None = None,
) -> MaeTestResult:
    """标的口径 MAE 门：单事件最大逆向 <= 容忍值（默认 10%，§6.2）。"""
    config = config or SurvivalConfig()
    worst = -1.0
    worst_ts = ""
    n = 0
    for e in events:
        if e.exit_ts is None or e.symbol not in symbol_data:
            continue
        mae = event_mae_underlying(e, symbol_data[e.symbol])
        if mae is None:
            continue
        n += 1
        if mae > worst:
            worst = mae
            worst_ts = str(e.entry_ts)
    passed = worst <= config.adverse_tolerance_underlying
    return MaeTestResult(
        max_mae_underlying=round(max(worst, 0.0), 6),
        worst_event_ts=worst_ts,
        n_events=n,
        tolerance=config.adverse_tolerance_underlying,
        passed=passed,
        blocker=None if passed else (
            f"MAX_ADVERSE_EXCURSION_EXCEEDS_TOLERANCE({worst:.4f})"
        ),
    )


def run_survival_gates(
    events: list[SignalEvent],
    symbol_data: dict[str, SymbolData],
    *,
    leverage: float,
    backtest_config: BacktestConfig,
    stop_fraction: float = 1.0,
    config: SurvivalConfig | None = None,
    wick_symbol_data: dict[str, SymbolData] | None = None,
) -> dict[str, Any]:
    """门 3 全套：插针库 + 放大冲击 + funding 持续性 + MAE。blockers 聚合。

    `wick_symbol_data`：as_of 全史装载（不按回测窗口过滤）。插针库、放大冲击的
    注入幅度、funding 最不利档都从全史取（「历史最差」语义）；缺省回退窗口内。
    """
    config = config or SurvivalConfig()
    wick_source = wick_symbol_data or symbol_data
    shock = amplified_shock_test(
        events, symbol_data, leverage=leverage,
        backtest_config=backtest_config, stop_fraction=stop_fraction, config=config,
        wick_symbol_data=wick_symbol_data,
    )
    funding = funding_persistence_test(
        events, symbol_data, leverage=leverage,
        backtest_config=backtest_config, config=config,
        wick_symbol_data=wick_symbol_data,
    )
    mae = max_adverse_excursion_test(events, symbol_data, config=config)
    # v2.29：放大冲击门的判定量换成压力情景 edge/cost（见模块 docstring
    # 「放大冲击门换聚合子」）。分母复用 funding 门算出的同一个成本均值——
    # 第二次计算就是第二个真相。
    stress = stress_adjusted_edge_test(
        dead_events=shock.dead_events,
        n_events=shock.n_events_scanned,
        actual_avg_gross_margin=funding.actual_avg_gross_margin,
        avg_event_cost_margin=funding.avg_event_cost_margin,
        config=config,
    )

    # v2.28：MAE 不再进 blockers（模块 docstring「MAE 降级」一节给出三条依据与
    # 历史中性证明）。`mae.blocker` 仍然照算照报，供披露与历史口径复算。
    mae_blockers = [mae.blocker] if (MAE_IS_BLOCKING and mae.blocker) else []
    blockers = [b for b in (stress.blocker, funding.blocker, *mae_blockers) if b]
    return {
        "wick_library": build_wick_library(wick_source, config),
        "shock": {
            "k_by_symbol": shock.k_by_symbol,
            "liq_distance_underlying": shock.liq_distance_underlying,
            "stop_distance_underlying": shock.stop_distance_underlying,
            "worst_shocked_adverse": shock.worst_shocked_adverse,
            "worst_amplified_gap": shock.worst_amplified_gap,
            "worst_stressed_stop_fill": shock.worst_stressed_stop_fill,
            "margin_of_safety": shock.margin_of_safety,
            "dead_events": shock.dead_events,
            "n_events_scanned": shock.n_events_scanned,
            "dead_event_rate": stress.death_rate,
            "stop_would_trigger_events": shock.stop_would_trigger_events,
            # v2.29：聚合子换成压力 edge。下面两个字段保持**旧的存在性语义**，
            # 供历史制品复算；门的判定看 `stress_edge`。
            "gate_version": SHOCK_GATE_VERSION,
            "aggregator": "stress_adjusted_edge_over_cost",
            "legacy_existence_passed": shock.passed,
            "legacy_existence_blocker": shock.blocker,
            "stress_edge": {
                "death_rate": stress.death_rate,
                "loss_per_death_margin": stress.loss_per_death_margin,
                "actual_avg_gross_margin": stress.actual_avg_gross_margin,
                "avg_event_cost_margin": stress.avg_event_cost_margin,
                "stress_drag_margin": stress.stress_drag_margin,
                "stress_adjusted_avg_gross_margin": (
                    stress.stress_adjusted_avg_gross_margin
                ),
                "stress_adjusted_edge_over_cost": (
                    stress.stress_adjusted_edge_over_cost
                ),
                "edge_over_cost_min": stress.edge_over_cost_min,
                "binding": stress.binding,
                "would_block_under_existence_aggregator": (
                    stress.would_block_under_existence_aggregator
                ),
                "passed": stress.passed,
                "blocker": stress.blocker,
            },
            "passed": stress.passed,
            "blocker": stress.blocker,
        },
        "funding_persistence": {
            "worst_income_per_settlement": funding.worst_income_per_settlement,
            "actual_avg_gross_margin": funding.actual_avg_gross_margin,
            # v2.29：分母进制品，`scenario_edge_over_cost` 才可复算
            "avg_event_cost_margin": funding.avg_event_cost_margin,
            "scenario_avg_gross_margin": funding.scenario_avg_gross_margin,
            "scenario_edge_over_cost": funding.scenario_edge_over_cost,
            "passed": funding.passed,
            "blocker": funding.blocker,
        },
        "mae": {
            "max_mae_underlying": mae.max_mae_underlying,
            "worst_event_ts": mae.worst_event_ts,
            "n_events": mae.n_events,
            "tolerance_underlying": mae.tolerance,
            "passed": mae.passed,
            "blocker": mae.blocker,
            # v2.28：口径版本与是否判死必须进制品。否则半年后读一份带
            # `passed=false` 却没进 blockers 的制品，会以为门被静默吞掉了。
            "gate_version": MAE_GATE_VERSION,
            "is_blocking": MAE_IS_BLOCKING,
            "role": "disclosure_only" if not MAE_IS_BLOCKING else "hard_gate",
        },
        "blockers": blockers,
    }


# ————————————————————————————————————————————
# 门 3 的截面篮子口径（v2.15；评审 §10 Q2 ④「篮子同时冲击」的兑现）
# ————————————————————————————————————————————


def _worst_leg_components(
    symbol: str, direction: int, data: SymbolData, config: SurvivalConfig
) -> tuple[float, float]:
    """该腿在自己不利方向上的全史最差 (跳空分量, 盘内插针分量)，已乘 k。"""
    gw = _gap_wick_arrays(data)
    k = k_for_symbol(symbol, config)
    if direction > 0:
        return (
            k * float(gw["gap_long"].max()),
            k * float(gw["wick_long"].max()),
        )
    return (
        k * float(gw["gap_short"].max()),
        k * float(gw["wick_short"].max()),
    )


def _signed_worst_series(
    data: SymbolData, direction: int, config: SurvivalConfig
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """逐 bar 的**有符号**放大后有向收益：(跳空, 收盘, 盘内极值)，单腿口径。

    与 `_adverse_arrays` 的关系：那里把有利侧 clip 成 0（单币只关心自己多坏），
    这里**保留有利侧**--市场中性篮子的要害正是各腿有利/不利如何相互抵消。
    若沿用 clip，共同暴跌里空腿的盈利会被抹成 0，篮子会被判成「多腿全亏」，
    那是凭空制造出来的亏损（这正是「全腿同时各自史上最惨」那版 306/306 全灭的
    根源）。返回值为负 = 该腿在该 bar 的最坏路径点上仍是亏的。

    **放大对两侧对称**（都乘 `k`），这一条是施工中被测试纠正过的：我最初只放大
    不利侧、想着「压力测试不该放大对冲收益」，结果**共同**暴跌在 k=1.5 下会留下
    `s x (k-1)/2` 的亏损（30% 共同暴跌 -> 7.5%，5x 下 37.5% 保证金），而那笔亏损
    纯粹来自放大口径的不对称，不是任何历史形态。`k` 的语义是「同一个事件比历史
    更猛 k 倍」，对称放大才兑现这个语义：共同分量照旧抵消，离散分量按 k 放大。
    不对称放大等于从共同行情里**捏造**离散度--与老版本 306/306 全灭同一个毛病。

    **返回三条而不是两条，是本轮实测逼出来的更要紧的一条纪律**：跨腿聚合只有在
    **同时刻**快照上才成立。`open` 与 `close` 是同时刻的（各腿开盘/收盘同一瞬间），
    而 `low`/`high` **不是**--多腿的 low 与空腿的 high 在同一根 1h bar 内不同时
    发生。实测证据（2025-10-10 21:00 瀑布）：各币 low 打到 -53%~-67% 而 close 只
    -11%~-17%；对多腿取 low、空腿取 high 得到组合 -35.6%，而同时刻收盘口径约
    +0.5%（共同暴跌，多空如实抵消）。前者不是「稍偏保守」，它是判定量的**主项**，
    且对应一个**没有发生过**的瞬间。所以盘内极值只作披露上界，不参与判定。
    """
    ohlcv = data.ohlcv
    close = ohlcv["close"].to_numpy(dtype=float)
    open_ = ohlcv["open"].to_numpy(dtype=float)
    ref = np.concatenate(([open_[0]], close[:-1]))
    extreme = (
        ohlcv["low"].to_numpy(dtype=float) if direction > 0
        else ohlcv["high"].to_numpy(dtype=float)
    )
    scale = k_for_symbol(data.symbol, config) * direction / ref
    return (
        pd.Series(scale * (open_ - ref), index=ohlcv.index),
        pd.Series(scale * (close - ref), index=ohlcv.index),
        pd.Series(scale * (extreme - ref), index=ohlcv.index),
    )


@dataclass(frozen=True)
class JointShockLoss:
    """腿配置在全史上最差的**同时刻**联合亏损 + 一个只披露的盘内上界。"""

    gap: float               # 判定：开盘同一瞬间的跨腿快照（止损挡不住）
    close: float             # 判定：收盘同一瞬间的跨腿快照（真实走过的路径点）
    intrabar_bound: float    # **只披露**：各腿同时触及自身盘内极值（非同时事件）
    worst_ts: str
    measurable: bool


def empirical_joint_shock_loss(
    legs: list[Any],
    wick_source: dict[str, SymbolData],
    config: SurvivalConfig,
    _cache: dict[tuple, JointShockLoss] | None = None,
) -> JointShockLoss:
    """该腿配置在**全史同一小时**上最差的联合冲击亏损。

    为什么需要它（v2.16，复核 §3.2 时实测发现）：既有判定量 `max(leg)/n_legs`
    的形状是「最惨一条腿爆掉、其余腿不帮忙」。它在算术上随腿数线性变松--5x 下
    `liq_dist=0.196`，单腿门槛 = `n x 0.196`，即每边 1 腿(n=2) 要 39%、
    每边 3 腿(n=6) 要 **118%** 的放大后不利幅度。语料里的历史插针 17~34%，
    所以 n>=4 起这一支**事实上不可达**：批次 3 的 1 腿候选 281/306 死在这道门，
    批次 4/5 的 3 腿候选一个都没死--那不是分散化奏效，是门槛越过了物理上限。

    本函数补上缺的那一支：不假设独立（不像 max/n 那样放行），也不假设完全共动
    （不像「全腿各自史上最惨」那样全灭），而是扫全史每一个**各腿数据齐备**的
    小时，用该小时各腿的真实共动算篮子有向收益均值，取最差。共同暴跌会如实
    相互抵消，只有真正把多空撕开的离散事件才会留下大额亏损。

    **判定只用同时刻快照**（`gap` 与 `close`），盘内极值口径只作披露--见
    `_signed_worst_series` 的最后一段：各腿的 low/high 不同时发生，拿它们做跨腿
    聚合是在判一个没发生过的瞬间。

    结果只取决于**腿配置**（币 + 方向），与事件自身窗口无关--与单币门用全史
    最差跳空同一纪律，所以按腿集缓存。
    """
    key = tuple(sorted((leg.symbol, int(leg.direction)) for leg in legs))
    if _cache is not None and key in _cache:
        return _cache[key]
    unmeasurable = JointShockLoss(0.0, 0.0, 0.0, "", False)
    gaps, closes, bounds = [], [], []
    for sym, direction in key:
        data = wick_source.get(sym)
        if data is None or data.ohlcv.empty:
            # 缺腿 -> 整篮不可测量：只报不可测量，不凭残缺输入判死也不放行
            if _cache is not None:
                _cache[key] = unmeasurable
            return unmeasurable
        g, c, b = _signed_worst_series(data, direction, config)
        gaps.append(g)
        closes.append(c)
        bounds.append(b)
    # 全腿齐备的时刻才算（缺一腿不拿部分腿凑近似，与门 6 篮子条件变量同口径）
    gap_joint = pd.concat(gaps, axis=1, join="inner").mean(axis=1)
    close_joint = pd.concat(closes, axis=1, join="inner").mean(axis=1)
    bound_joint = pd.concat(bounds, axis=1, join="inner").mean(axis=1)
    if gap_joint.empty or close_joint.empty:
        result = unmeasurable
    else:
        result = JointShockLoss(
            gap=max(0.0, -float(gap_joint.min())),
            close=max(0.0, -float(close_joint.min())),
            intrabar_bound=max(0.0, -float(bound_joint.min())),
            worst_ts=str(close_joint.idxmin()),
            measurable=True,
        )
    if _cache is not None:
        _cache[key] = result
    return result


def _basket_shock_verdict(
    gap_adv: float,
    total_adv: float,
    *,
    liq_dist: float,
    stop_dist: float | None,
    slippage_share: float,
) -> tuple[bool, bool]:
    """篮子冲击判定阶梯的**唯一**实现（两个场景共用）-> (判死, 止损会触发)。

    语义沿用单币（`_gap_wick_arrays`）：跳空在开盘瞬间穿越，止损挡不住；
    盘内插针由止损承接但要吃过冲滑点（评审 Q2①）。
    """
    if gap_adv >= liq_dist:
        return True, False
    if stop_dist is None:
        return total_adv >= liq_dist, False
    if total_adv < stop_dist:
        return False, False
    filled = stop_dist + slippage_share * (total_adv - stop_dist)
    return filled >= liq_dist, True


def run_basket_survival_gates(
    baskets: list[Any],
    symbol_data: dict[str, SymbolData],
    *,
    leverage: float,
    backtest_config: BacktestConfig,
    stop_fraction: float | None = None,
    config: SurvivalConfig | None = None,
    wick_symbol_data: dict[str, SymbolData] | None = None,
    per_event: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """门 3 的篮子口径：离散冲击（**两个场景**）+ funding 持续性 + 组合 MAE。

    **冲击的形状与单币不同，这是本函数的核心判断。** 单币的尾部是「价格朝一个
    方向暴走」；市场中性篮子在**共同**暴走里多空互相抵消，真正杀死它的是相对
    价差被撕开。两个场景都判，任一判死即判死（v2.16 复核后从一个场景扩为两个）：

    1. **单腿爆仓场景**（`single_leg`，v2.15 原实现）：最惨一条腿吃全史最差
       跳空/插针，其余腿不提供对冲帮助 -> `max(leg)/n_legs`。
    2. **经验联合场景**（`empirical_joint`，v2.16 新增）：扫全史每个小时，用该
       小时各腿的**真实共动**算组合亏损，取最差，再叠加该篮子实际水位
       （`worst_joint_adverse`）--与单币门「水位 + 全史最差跳空」同一形状。

    **为什么必须有第二个场景**：场景 1 的门槛随腿数线性变松（5x 下单腿需
    `n x 0.196`，每边 3 腿即 118%，语料物理上限之外），实测批次 3 的 1 腿候选
    281/306 死在这道门、批次 4/5 的 3 腿候选零死亡--门槛跨过物理上限后这一支
    就不再检验任何东西。而 v2.15 当时拒绝的联合形状（全腿各自史上最惨同时发生）
    确实过严（306/306 全灭，与候选好坏无关），所以第二个场景改用**经验共动**：
    共同暴跌如实抵消，只有真离散事件留下亏损。详见 `empirical_joint_shock_loss`。

    阈值仍在「各腿有向收益均值」空间里复用单币那套常数（`liq_dist=1/lev-buffer`、
    `stop_dist=stop_fraction*liq_dist`），不新增自由参数；判定阶梯是共用的
    `_basket_shock_verdict`（跳空止损挡不住、盘内插针由止损承接吃过冲滑点）。
    """
    config = config or SurvivalConfig()
    wick_source = wick_symbol_data or symbol_data
    liq_dist = 1.0 / leverage - backtest_config.liquidation_buffer
    if liq_dist <= 0:
        raise SurvivalGateError(f"leverage {leverage} leaves no liquidation distance")
    stop_dist = (
        float(stop_fraction) * liq_dist if stop_fraction is not None else None
    )

    dead = 0
    dead_single_leg = 0
    dead_joint = 0
    stop_would_trigger = 0
    worst_shocked = 0.0
    worst_gap_only = 0.0
    worst_joint_disclosed = 0.0
    worst_leg_observed = 0.0
    worst_single_leg_threshold = 0.0
    worst_joint_empirical = 0.0
    worst_joint_empirical_ts = ""
    worst_joint_intrabar_bound = 0.0
    joint_unmeasurable = 0
    joint_cache: dict[tuple, JointShockLoss] = {}
    for ev in baskets:
        gaps, totals = [], []
        for leg in ev.legs:
            src = wick_source.get(leg.symbol) or symbol_data[leg.symbol]
            gap, wick = _worst_leg_components(leg.symbol, leg.direction, src, config)
            gaps.append(gap)
            totals.append(gap + wick)
        n = len(ev.legs)
        # 场景 1（v2.15）：最惨一条腿爆掉、其余腿不提供对冲帮助。
        # 保留它的理由：这是「篮子把总名义拆到 n 条腿」这一事实的正确算术，
        # 每边 1 腿时它确实咬人（批次 3：281/306）。**但它随 n 线性变松**，
        # n>=4 起单腿门槛越过语料物理上限，这一支就不再检验任何东西--
        # 所以 v2.16 另加场景 2，并把这一支的可达性如实报进审计。
        gap_adv = max(gaps) / n
        total_adv = max(totals) / n
        worst_leg_observed = max(worst_leg_observed, max(totals))
        worst_single_leg_threshold = max(worst_single_leg_threshold, n * liq_dist)
        # 全腿联合极值（全史最惨同时发生）仍只报不判：它是诊断上界，不是历史
        worst_joint_disclosed = max(worst_joint_disclosed, sum(totals) / n)
        worst_gap_only = max(worst_gap_only, gap_adv)
        worst_shocked = max(worst_shocked, total_adv)

        d1, s1 = _basket_shock_verdict(
            gap_adv, total_adv,
            liq_dist=liq_dist, stop_dist=stop_dist,
            slippage_share=config.stop_slippage_share,
        )

        # 场景 2（v2.16）：全史同一小时的真实共动 + 该篮子实际水位。
        # 叠加水位是为了与单币门（`watermark + 全史最差跳空`）放在同一把尺上
        # --§5 问题 4 要的那个一致性审计，答案就落在这里。
        # 水位用**同时刻收盘路径**（`worst_close_path_adverse`），不用 low/high
        # 上界：后者是各腿盘内极值同时发生的假设，不是走过的路径。
        joint = empirical_joint_shock_loss(ev.legs, wick_source, config, joint_cache)
        watermark = abs(float(getattr(ev, "worst_close_path_adverse", 0.0) or 0.0))
        if joint.close > worst_joint_empirical:
            worst_joint_empirical = joint.close
            worst_joint_empirical_ts = joint.worst_ts
        worst_joint_intrabar_bound = max(
            worst_joint_intrabar_bound, joint.intrabar_bound
        )
        if joint.measurable:
            d2, s2 = _basket_shock_verdict(
                watermark + joint.gap, watermark + joint.close,
                liq_dist=liq_dist, stop_dist=stop_dist,
                slippage_share=config.stop_slippage_share,
            )
        else:
            # 不可测量不给判定（既不判死也不当通过），只计数并在审计里报出来
            joint_unmeasurable += 1
            d2 = s2 = False

        dead_single_leg += int(d1)
        dead_joint += int(d2)
        dead += int(d1 or d2)
        stop_would_trigger += int(s1 or s2)

    # 旧的存在性判定：保留为披露，供历史制品复算（v2.29 起不再是门的判定）
    legacy_shock_blocker = (
        f"AMPLIFIED_SHOCK_LIQUIDATION({dead}_baskets)" if dead else None
    )

    # funding 持续性：逐腿取全史最不利档，按持仓结算数折算，取篮子均值。
    # 成本按 v2.27 逐币分档，逐篮子取其腿的均值（= 按名义加权，与
    # `basket_round_trip_cost` / `settle_basket` 同一算术）。
    cost_by_symbol = {
        s: round_trip_cost(leverage, backtest_config, s) for s in symbol_data
    }
    basket_costs: list[float] = []
    actual_gross = scenario_gross = 0.0
    n_settled = 0
    for ev in baskets:
        if ev.exit_ts is None:
            continue
        settlements = max(
            1,
            int((ev.exit_ts - ev.entry_ts).total_seconds() // (3600 * 8)),
        )
        legs_actual, legs_scenario = [], []
        for leg in ev.legs:
            data = symbol_data[leg.symbol]
            price_ret = (
                (leg.exit_price - leg.entry_price) / leg.entry_price
                if leg.exit_price else 0.0
            )
            gross = price_ret * leg.direction * leverage
            legs_actual.append(gross + leg.funding_paid * leverage)
            src = wick_source.get(leg.symbol) or data
            if src.funding.empty:
                worst_rate = 0.0
            else:
                rates = src.funding["rate"].to_numpy(dtype=float)
                # 最不利 = 该腿方向下收入最小的那一档
                worst_rate = float(rates.max() if leg.direction > 0 else rates.min())
            worst_income = -leg.direction * worst_rate * settlements
            legs_scenario.append(gross + worst_income * leverage)
        actual_gross += sum(legs_actual) / len(legs_actual)
        scenario_gross += sum(legs_scenario) / len(legs_scenario)
        basket_costs.append(
            sum(cost_by_symbol[lg.symbol] for lg in ev.legs) / len(ev.legs)
        )
        n_settled += 1

    if n_settled:
        actual_avg = actual_gross / n_settled
        scenario_avg = scenario_gross / n_settled
        cost = sum(basket_costs) / len(basket_costs)
        scenario_ratio = scenario_avg / cost if cost else 0.0
    else:
        actual_avg = scenario_avg = scenario_ratio = 0.0
    funding_blocker = (
        None if scenario_ratio >= config.edge_over_cost_min
        else f"FUNDING_PERSISTENCE_BREAKS_EDGE({round(scenario_ratio, 2)}"
             f"<{config.edge_over_cost_min})"
    )

    # 组合 MAE（v2.16 换判定量）：用**同时刻收盘路径**的最差点，不用
    # `worst_joint_adverse`（各腿同时触及自身盘内极值的上界）。
    #
    # 为什么必须换--两条理由，第二条是决定性的：
    # ① **内部一致性**：同一个函数（`apply_basket_stop_execution`）里，强平与止损
    #    判定走的就是同时刻收盘路径，理由写在它的 docstring：「不用最坏情形冒充
    #    成交」。让 MAE 用上界而强平用收盘路径，是同一个门里的两把尺。
    # ② **上界是主项，且对应没发生过的瞬间**：1h OHLC 无法确定腿间盘内时序，多腿
    #    的 low 与空腿的 high 不同时发生。实测 2025-10-10 21:00 瀑布：各币 low
    #    -53%~-67% 而 close 只 -11%~-17%，上界口径给出组合 -35.6%，同时刻收盘约
    #    +0.5%（共同暴跌，多空如实抵消）。批次 4/5 那两个截面候选就是被
    #    MAE=0.174 判死的，而那个数的主项来自这个假设。
    # 上界仍逐篮子如实披露（`disclosed_intrabar_bound`），不藏尾部。
    maes = [
        abs(float(getattr(ev, "worst_close_path_adverse", 0.0) or 0.0))
        for ev in baskets
    ]
    mae_bounds = [
        abs(float(getattr(ev, "worst_joint_adverse", 0.0) or 0.0)) for ev in baskets
    ]
    max_mae = max(maes) if maes else 0.0
    mae_blocker = (
        None if max_mae <= config.adverse_tolerance_underlying
        else f"MAX_ADVERSE_EXCURSION_EXCEEDS_TOLERANCE({round(max_mae, 4)})"
    )

    # v2.28：MAE 降为纯披露，与单币口径同步（见模块 docstring「MAE 降级」）。
    # 篮子侧的降级还多一层理由：批次 4/5 那两个截面候选就是被 MAE=0.174 判死的，
    # 而 v2.16 已经查明那个数的主项来自"各腿同时触及盘内极值"这个没发生过的瞬间；
    # 换成同时刻收盘路径之后，剩下的判定量与止损档几乎重合。
    # v2.29：篮子侧同步换聚合子。样本单位是篮子，所以死亡率的分母是篮子数
    # （腿不是样本，look_003 教训）。
    stress = stress_adjusted_edge_test(
        dead_events=dead,
        n_events=n_settled,
        actual_avg_gross_margin=actual_avg,
        avg_event_cost_margin=(
            sum(basket_costs) / len(basket_costs) if basket_costs else 0.0
        ),
        unit="basket",
        config=config,
    )
    mae_blockers = [mae_blocker] if (MAE_IS_BLOCKING and mae_blocker) else []
    blockers = [b for b in (stress.blocker, funding_blocker, *mae_blockers) if b]
    return {
        "implemented_for": "cross_sectional_baskets",
        "shock_shape": "dispersion（各腿同时朝各自不利方向，非共同冲击）",
        "wick_library": build_wick_library(wick_source, config),
        "shock": {
            "liq_distance_underlying": round(liq_dist, 6),
            "stop_distance_underlying": (
                round(stop_dist, 6) if stop_dist is not None else None
            ),
            "verdict_shape": (
                "two judged scenarios, dead if either kills: "
                "single_leg = max(leg)/n_legs; "
                "empirical_joint = watermark + worst same-hour co-movement"
            ),
            "worst_shocked_basket_adverse": round(worst_shocked, 6),
            "worst_simultaneous_gap_adverse": round(worst_gap_only, 6),
            # 只报不判：全腿同时各自历史最惨（联合事件，远罕于单币门的边际事件）
            "disclosed_all_legs_joint_worst": round(worst_joint_disclosed, 6),
            "single_leg_scenario": {
                "dead_baskets": dead_single_leg,
                # 可达性诊断（v2.16）：单腿门槛 = n_legs x liq_dist。它随腿数
                # 线性变松，越过语料物理上限后这一支不再检验任何东西--
                # `binding=false` 时不要把「没死在这里」读成「抗冲击」。
                "threshold_on_worst_leg": round(worst_single_leg_threshold, 6),
                "observed_worst_leg_amplified": round(worst_leg_observed, 6),
                "headroom": round(
                    worst_single_leg_threshold - worst_leg_observed, 6
                ),
                "binding": worst_leg_observed >= worst_single_leg_threshold,
            },
            "empirical_joint_scenario": {
                "dead_baskets": dead_joint,
                "worst_joint_close_loss": round(worst_joint_empirical, 6),
                "worst_joint_ts": worst_joint_empirical_ts,
                # 只披露、不判定：各腿同时触及自身盘内极值。1h OHLC 无法确定腿间
                # 盘内时序，这个数是**上界**而非事件。实测它能是判定量的数倍
                # （2025-10-10 瀑布：上界 0.49 vs 同时刻收盘约 0.00）。
                "disclosed_intrabar_bound_not_judged": round(
                    worst_joint_intrabar_bound, 6
                ),
                "unmeasurable_baskets": joint_unmeasurable,
                "note": (
                    "判定只用同时刻快照（开盘跳空 + 收盘），两侧对称乘 k；"
                    "共同暴跌如实抵消。盘内极值口径不同时发生，只作上界披露"
                ),
            },
            "dead_baskets": dead,
            "n_baskets_settled": n_settled,
            "dead_basket_rate": stress.death_rate,
            "stop_would_trigger_baskets": stop_would_trigger,
            # v2.29：判定换成压力 edge；下面两个字段保持旧的存在性语义供复算。
            "gate_version": SHOCK_GATE_VERSION,
            "aggregator": "stress_adjusted_edge_over_cost",
            "legacy_existence_passed": legacy_shock_blocker is None,
            "legacy_existence_blocker": legacy_shock_blocker,
            "stress_edge": {
                "death_rate": stress.death_rate,
                "loss_per_death_margin": stress.loss_per_death_margin,
                "actual_avg_gross_margin": stress.actual_avg_gross_margin,
                "avg_event_cost_margin": stress.avg_event_cost_margin,
                "stress_drag_margin": stress.stress_drag_margin,
                "stress_adjusted_avg_gross_margin": (
                    stress.stress_adjusted_avg_gross_margin
                ),
                "stress_adjusted_edge_over_cost": (
                    stress.stress_adjusted_edge_over_cost
                ),
                "edge_over_cost_min": stress.edge_over_cost_min,
                "binding": stress.binding,
                "would_block_under_existence_aggregator": (
                    stress.would_block_under_existence_aggregator
                ),
                "passed": stress.passed,
                "blocker": stress.blocker,
            },
            "passed": stress.passed,
            "blocker": stress.blocker,
        },
        "funding_persistence": {
            "actual_avg_gross_margin": round(actual_avg, 6),
            "scenario_avg_gross_margin": round(scenario_avg, 6),
            "scenario_edge_over_cost": round(scenario_ratio, 2),
            "passed": funding_blocker is None,
            "blocker": funding_blocker,
        },
        "mae": {
            "max_mae_underlying": round(max_mae, 6),
            "n_baskets": len(baskets),
            "tolerance_underlying": config.adverse_tolerance_underlying,
            "judged_shape": "simultaneous_close_path",
            # 只披露的上界：各腿同时触及自身盘内极值（非同时事件）。它与判定量
            # 的差距就是「腿间盘内时序不可知」这件事的大小，必须看得见。
            "disclosed_intrabar_bound": round(
                max(mae_bounds) if mae_bounds else 0.0, 6
            ),
            "note": (
                "判定 = 同时刻收盘路径最差点（与强平/止损判定同一条路径）；"
                "low/high 上界只披露--各腿盘内极值不同时发生，1h OHLC 不可知"
            ),
            "passed": mae_blocker is None,
            "blocker": mae_blocker,
            "gate_version": MAE_GATE_VERSION,
            "is_blocking": MAE_IS_BLOCKING,
            "role": "disclosure_only" if not MAE_IS_BLOCKING else "hard_gate",
        },
        "blockers": blockers,
    }
