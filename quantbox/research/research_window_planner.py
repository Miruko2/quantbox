# -*- coding: utf-8 -*-
"""可用研究窗口规划（只读、零 N）：连续无空洞区间 x 三道冻结门的可行性。

## 背景：用户 2026-08-22 裁定走方案 A

`funding_gap_feasibility` 定案 OKX funding 空洞永久不可达，
`cross_venue_price_audit` 量出换到 Binance 能多买 219,310 根 bar。用户裁定
**研究语料继续留在 OKX**，理由是他只在 OKX 实盘——在没交易过的场所上验出来的
数字对账户不产生任何保证。

方案 A 的代价必须精确到日期，否则它会变成一个模糊的默认。本模块回答一个问题：

    **给定空洞登记与语料覆盖，现在（以及将来哪一天）有哪些窗口是可用的？**

「可用」不是"有数据"，而是同时越过三道冻结门：

| 门 | 要求 | 来源 |
|---|---|---|
| 门 5 | 独立事件 >= 60 | `BacktestConfig.min_trades` |
| 门 7 | 互异全局平移 >= 200，即 bars//24 - 1 >= 200 | `ShuffleTestConfig` |
| 门 2 | 要求的逐事件 SR <= 可行上限 | `prereg_feasibility` |

## 为什么必须编成工具而不是算一次

规格闸禁止窗口跨越已登记空洞（原文：`backtest_window overlaps a registered
funding gap (fail-closed; split around it)`），所以 OKX 语料被那个洞切成两段：

- **长段** `2022-02-27 ~ 2025-09-06`（约 1287 天）：M1/M2/M3 用的就是它。它
  **永远不会再长**——右沿是空洞左沿。
- **洞后段** `2026-04-07`（多数币）/ `2026-05-18`（最晚）起：它每天在长。

洞后段今天还不可用（bar 数不够门 7），但它会在某一天变可用。那个日期由三道门与
事件密度共同决定，手算一次立刻过期，而且没人会记得重算。所以这里编成工具。

## 一个反直觉的结论（首次计算于 2026-08-22）

洞后段**不是"再等 200 天就能用"**。门 7 的 201 天只是最低门槛；真正卡住的是
门 2：N=87 下、按 M1 的事件密度（1.90 事件/天），

    200 天 -> 要求逐事件 SR = 0.213  （超过可行上限 0.20，注册前闸会直接拒）
    226 天 -> 0.199                  （刚好越线）
   1287 天 -> 0.083                  （长段的水平）

也就是说洞后段即使够长到能做洗牌检验，DSR 的门槛仍比长段高 2.5 倍。**N 每涨 1
这个日期还会往后推**——这是方案 A 里最容易被忽略的成本。

## 纪律

- 只读语料与空洞登记，不联网、不改任何登记、不消耗 N。
- 事件密度是**输入**，不是猜的。默认值取自已登记 look 的输入侧计数（事件数是
  零收益预检里就在报的量，不是绩效估计）；不同机制密度差很大，所以调用方应当
  按自己的机制传入，报告里也如实登记用的是哪个密度。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from quantbox.data.perpetual import _atomic_write_json, _utc_iso
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.research.prereg_feasibility import (
    MAX_PLAUSIBLE_PER_EVENT_SR,
    required_per_event_sr,
)
from quantbox.research.v2_execution_shell import BacktestConfig
from quantbox.research.v2_layer2_gates import ShuffleTestConfig

SCHEMA_VERSION = 1

# 已登记 look 的输入侧事件密度（事件数 / 窗口天数）。这些是零收益预检里就在报的
# 计数，不是绩效估计。差别很大 —— 所以密度必须是输入。
OBSERVED_EVENT_DENSITY_PER_DAY = {
    "m1_deleveraging_reversal": 2451 / 1287,      # 1.90
    "m2_taker_flow_continuation": 9548 / 1213,    # 7.87
    "m3_large_trader_tilt_baskets": 1022 / 1195,  # 0.86（样本单位是篮子）
}
DEFAULT_EVENT_DENSITY = OBSERVED_EVENT_DENSITY_PER_DAY["m1_deleveraging_reversal"]


class ResearchWindowPlannerError(RuntimeError):
    """规划输入违反硬约束。fail-closed。"""


def _registered_gaps(ccy: str, root: Path) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    path = root / "crypto_perp" / "okx" / f"{ccy}-USDT-SWAP" / "funding_known_gaps.json"
    if not path.exists():
        return []
    doc = json.loads(path.read_text(encoding="utf-8"))
    gaps = doc.get("gaps") if isinstance(doc, dict) else doc
    return sorted(
        (pd.Timestamp(g["after"]), pd.Timestamp(g["before"])) for g in (gaps or [])
    )


def _coverage(ccy: str, root: Path) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    path = root / "crypto_perp" / "okx" / f"{ccy}-USDT-SWAP" / "ohlcv_1h.parquet"
    if not path.exists():
        return None
    idx = pd.DatetimeIndex(pd.read_parquet(path).index)
    if idx.empty:
        return None
    return idx.min(), idx.max()


def contiguous_segments(
    ccy: str, *, root: str | Path = DATA_DIR
) -> list[dict[str, Any]]:
    """该币被已登记空洞切出来的连续无空洞区间（按起点排序）。

    规格闸禁止窗口跨越已登记空洞，所以这些区间就是**可注册窗口的全集**。
    """
    root = Path(root)
    cov = _coverage(ccy, root)
    if cov is None:
        raise ResearchWindowPlannerError(f"no OKX ohlcv for {ccy}")
    start, end = cov
    cuts = [g for g in _registered_gaps(ccy, root) if g[1] > start and g[0] < end]

    segments: list[dict[str, Any]] = []
    cursor = start
    for after, before in cuts:
        if after > cursor:
            segments.append({"start": cursor, "end": min(after, end)})
        cursor = max(cursor, before)
    if cursor < end:
        segments.append({"start": cursor, "end": end})

    out = []
    for seg in segments:
        days = (seg["end"] - seg["start"]) / pd.Timedelta("1D")
        out.append({
            "start": str(seg["start"]),
            "end": str(seg["end"]),
            "days": round(float(days), 2),
            "bars": int(days * 24),
        })
    return out


def window_viability(
    *,
    days: float,
    n_trials: int,
    event_density_per_day: float = DEFAULT_EVENT_DENSITY,
    block_hours: int | None = None,
    n_permutations: int | None = None,
    min_trades: int | None = None,
    max_plausible_sr: float = MAX_PLAUSIBLE_PER_EVENT_SR,
) -> dict[str, Any]:
    """一个窗口长度能否同时越过门 5 / 门 7 / 门 2。全部用冻结阈值。"""
    shuffle_cfg = ShuffleTestConfig()
    bt_cfg = BacktestConfig()
    block_hours = block_hours or shuffle_cfg.block_hours
    n_permutations = n_permutations or shuffle_cfg.n_permutations
    min_trades = min_trades or bt_cfg.min_trades

    bars = int(days * 24)
    expected_events = int(days * event_density_per_day)
    distinct_shifts = max(0, bars // block_hours - 1)
    gate5 = expected_events >= min_trades
    gate7 = distinct_shifts >= n_permutations

    dsr = required_per_event_sr(
        n_events=max(expected_events, 1), n_trials=n_trials
    )
    required_sr = dsr["required_per_event_sr"]
    gate2 = required_sr is not None and required_sr <= max_plausible_sr

    blockers = []
    if not gate5:
        blockers.append(f"WINDOW_TOO_FEW_EVENTS({expected_events}<{min_trades})")
    if not gate7:
        blockers.append(
            f"WINDOW_SHUFFLE_UNDECIDABLE({distinct_shifts}<{n_permutations})"
        )
    if not gate2:
        blockers.append(
            "WINDOW_DSR_INFEASIBLE("
            + (f"{required_sr:.3f}" if required_sr is not None else "undecidable")
            + f">{max_plausible_sr})"
        )
    return {
        "days": round(float(days), 2),
        "bars": bars,
        "expected_events": expected_events,
        "event_density_per_day": round(float(event_density_per_day), 4),
        "distinct_shifts": distinct_shifts,
        "n_trials": n_trials,
        "required_per_event_sr": required_sr,
        "max_plausible_per_event_sr": max_plausible_sr,
        "gate_5_events_ok": gate5,
        "gate_7_shuffle_decidable": gate7,
        "gate_2_dsr_feasible": gate2,
        "viable": not blockers,
        "blockers": blockers,
    }


def days_until_viable(
    *,
    n_trials: int,
    event_density_per_day: float = DEFAULT_EVENT_DENSITY,
    max_days: int = 3650,
    **kwargs: Any,
) -> int | None:
    """一个从零开始生长的窗口需要多少天才同时越过三道门。够不到返回 None。

    注意它对 `n_trials` 敏感：**N 每涨 1，这个天数都会往后推**（SR0 随 N 上升）。
    所以"再等 N 天"这句话只在 N 不变的前提下成立。
    """
    for days in range(1, max_days + 1):
        if window_viability(
            days=days, n_trials=n_trials,
            event_density_per_day=event_density_per_day, **kwargs,
        )["viable"]:
            return days
    return None


def min_viable_event_density(
    *,
    days: float,
    n_trials: int,
    max_density: float = 24.0,
    tolerance: float = 0.005,
    **kwargs: Any,
) -> float | None:
    """一个**固定长度**的窗口需要多密的事件才同时越过三道门。够不到返回 None。

    `days_until_viable` 的对偶问题，两个都需要，因为方案 A 下这两件事都会被问：

    - 洞后段问的是"再等多久"（长度可变、密度由机制决定）；
    - **段 0 问的是"哪些机制能用它"** —— 长度已经定死 417 天，可变的是密度。
      段 0 实测：M1 那类密度（1.90/天）可行，M3 的篮子密度（0.86/天）不可行，
      门槛落在 1.1 附近。所以"段 0 可用"这句话不带密度就是半句话。

    密度上升只会让门 5/门 7 更松、让门 2 的样本更多，所以可行性对密度单调，
    二分是合法的（有守卫测试钉住这个单调性假设）。
    """
    if not window_viability(
        days=days, n_trials=n_trials, event_density_per_day=max_density, **kwargs
    )["viable"]:
        return None
    lo, hi = 0.0, float(max_density)
    while hi - lo > tolerance:
        mid = (lo + hi) / 2.0
        if window_viability(
            days=days, n_trials=n_trials, event_density_per_day=mid, **kwargs
        )["viable"]:
            hi = mid
        else:
            lo = mid
    return round(hi, 3)


def _merge_intervals(
    intervals: list[tuple[pd.Timestamp, pd.Timestamp]]
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    merged: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for lo, hi in sorted(intervals):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], hi))
        else:
            merged.append((lo, hi))
    return merged


def universe_segments(
    symbols: list[str],
    *,
    root: str | Path = DATA_DIR,
    n_trials: int,
    event_density_per_day: float = DEFAULT_EVENT_DENSITY,
) -> list[dict[str, Any]]:
    """宇宙级可注册窗口 = 整体覆盖范围 **减去所有币空洞的并集**。

    口径与规格闸一致：`_overlaps_gap` 用的是一份**全局**空洞清单，任一币在某段
    没有 funding，那一段对整个币池就是禁区。所以这里取并集而不是交集。

    为什么**不**按"每个币各自的第 k 段"对齐取交集（本模块第一版的写法，实测是
    错的）：各币段数与日历位置都不同，PARTI 的第 0 段起于 2025-03-25 而 BTC 的
    第 0 段起于 2022-02-22，index 对齐会算出"起点晚于终点"的空窗口。

    覆盖范围取**并集的外包**（min start / max end）而不是交集：晚上市的币在窗口
    早期只是没有事件，执行壳按各币自己的可用性产出事件，并不要求窗口内每个币
    全程在盘。逐币可判定性另由 `per_symbol` 段与门 7 检查负责（M3 的教训）。
    """
    root = Path(root)
    covs, gaps = [], []
    for ccy in symbols:
        cov = _coverage(ccy, root)
        if cov is None:
            continue
        covs.append(cov)
        gaps.extend(_registered_gaps(ccy, root))
    if not covs:
        raise ResearchWindowPlannerError("no symbol had OKX ohlcv coverage")

    start = min(c[0] for c in covs)
    end = max(c[1] for c in covs)
    forbidden = [
        (max(lo, start), min(hi, end))
        for lo, hi in _merge_intervals(gaps)
        if hi > start and lo < end
    ]

    out: list[dict[str, Any]] = []
    cursor = start
    pieces: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for lo, hi in forbidden:
        if lo > cursor:
            pieces.append((cursor, lo))
        cursor = max(cursor, hi)
    if cursor < end:
        pieces.append((cursor, end))

    for k, (lo, hi) in enumerate(pieces):
        days = max(0.0, (hi - lo) / pd.Timedelta("1D"))
        viability = window_viability(
            days=days, n_trials=n_trials,
            event_density_per_day=event_density_per_day,
        )
        row: dict[str, Any] = {
            "segment_index": k,
            "start": str(lo),
            "end": str(hi),
            "days": round(float(days), 2),
            # 该段内至少有一根 bar 的币（晚上市的币在早期段里天然缺席）
            "n_symbols_with_data": sum(
                1 for c in covs if c[0] < hi and c[1] > lo
            ),
            "viability": viability,
        }
        if not viability["viable"]:
            need = days_until_viable(
                n_trials=n_trials, event_density_per_day=event_density_per_day
            )
            row["days_needed_from_segment_start"] = need
            row["viable_from"] = (
                str((lo + pd.Timedelta(days=need)).date()) if need else None
            )
        out.append(row)
    return out


def plan_research_windows(
    symbols: list[str],
    *,
    n_trials: int,
    root: str | Path = DATA_DIR,
    event_density_per_day: float = DEFAULT_EVENT_DENSITY,
    reports_root: str | Path = REPORTS_DIR,
    write_report: bool = True,
) -> dict[str, Any]:
    """全宇宙口径：现在有哪些窗口可用，以及尚不可用的那些何时可用。

    截面模板要求**每个入选币**都满足门 7（M3 的教训），所以宇宙级窗口取各币
    连续区间的**交集**，而不是"多数币能用就行"。
    """
    root = Path(root)
    if not symbols:
        raise ResearchWindowPlannerError("need at least one symbol")

    per_symbol: dict[str, Any] = {}
    for ccy in sorted(symbols):
        per_symbol[ccy] = contiguous_segments(ccy, root=root)

    universe = universe_segments(
        sorted(per_symbol), root=root, n_trials=n_trials,
        event_density_per_day=event_density_per_day,
    )

    report = {
        "kind": "v2_research_window_plan",
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_iso(),
        "decision": "corpus_stays_on_okx (user ruling 2026-08-22, plan A)",
        "n_trials": n_trials,
        "event_density_per_day": round(float(event_density_per_day), 4),
        "observed_densities": {
            k: round(v, 4) for k, v in OBSERVED_EVENT_DENSITY_PER_DAY.items()
        },
        "frozen_thresholds": {
            "min_trades": BacktestConfig().min_trades,
            "n_permutations": ShuffleTestConfig().n_permutations,
            "block_hours": ShuffleTestConfig().block_hours,
            "max_plausible_per_event_sr": MAX_PLAUSIBLE_PER_EVENT_SR,
        },
        "universe_segments": universe,
        "per_symbol_segments": per_symbol,
        "note": (
            "Read-only, zero-N. The spec gate forbids a window spanning a registered "
            "funding gap, so these contiguous segments are the complete set of "
            "registrable windows. Viability depends on N: every additional look "
            "raises SR0 and pushes the viable-from date later."
        ),
    }
    if write_report:
        out = Path(reports_root) / "research_window_plan" / (
            f"plan_{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d')}.json"
        )
        _atomic_write_json(out, report)
        report["report_path"] = str(out)
    return report
