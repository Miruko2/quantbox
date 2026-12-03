# -*- coding: utf-8 -*-
"""可注册窗口的语料可信度审计（只读、零 N）：段 0 是不是真的能用。

## 背景：为什么这是方案 A 之后的第一步

用户 2026-08-22 裁定研究语料留在 OKX（方案 A）。`research_window_planner` 随即
量出方案 A 下可注册窗口的真实形状，并意外发现**段 0**
（`2021-01-01 ~ 2022-02-22`、417 天、19 个币）三道冻结门全过，而 M1/M2/M3 的窗口
全都从 `2022-02-27` 起 —— **它从来没被搜索过**。

但"规划器说三道门全过"只是必要条件的一半：那三道门算的是**天数与事件密度**，
一根 bar 都没读。段 0 是否可用还取决于该时期的语料本身是否可信，而现有审计
（`CRYPTO_DATA_AUDIT_BATCH0`）覆盖的是长段（`2022-02-27~2025-09-06`），不含它。
本模块补的就是这一段审计。

## 与既有审计的关系：不重写口径，只把它收窄到窗口内

结构检查直接调用 `perpetual._audit_candles`（同一份口径），所以本模块不会长出
"第二个真相"。它只加三件既有审计做不到的事：

1. **窗口口径**。`audit_dataset` 是整份语料的判定，一个只影响 2024 年的缺陷会
   把段 0 一起判红，反之段 0 的缺陷也会被 5.5 年的健康数据稀释。
2. **逐 8h 结算网格的完整性**。既有 funding 检查只拦 **>24h** 的空洞，于是"少一次
   结算"（间隔 16h）会静默通过。窗口内的结算点是可枚举的，所以这里按网格逐点数，
   缺一次即红。这是收紧，不是放宽。
3. **可注册性与语料质量分开报**。`passed` 只回答"这段数据可不可信"；能不能注册
   由 `gate_feasibility` 按事件密度分别回答 —— 两者混成一个布尔值会让人误以为
   "数据干净"等于"可以注册"。

## 段 0 的两个反直觉结论（首次计算于 2026-08-22）

- **规格闸其实一直放行段 0。** `_overlaps_gap("2021-01-01","2022-02-22")` 是
  `False`，把 `TRIAL_SPEC_OK` 的窗口换成段 0 也**零错误**通过规格闸。真正把段 0
  藏起来的是 `v2_miner` 渲染数据画像时按 `earliest_legal_window_start()`
  （`2022-02-27`）夹过一次 —— 也就是说矿机**从来没见过**这个窗口，不是它注册被拒。
  这两件事的修法完全不同，所以本模块把它们分开报（`spec_gate` vs
  `miner_profile_clamp`），并且**不改任何一处**：放开画像夹取是需要留痕的决定。
- **段 0 对篮子类机制不可行。** 下一候选登记后的前瞻 N=87（当前账本 N=86）下，
  按 M3 的篮子密度（0.86/天），段 0 要求的
  逐事件 SR 是 0.220 > 可行上限 0.20，注册前闸会直接拒。段 0 只对**事件够密**的
  机制可行（门槛密度由 `min_viable_event_density` 算出）。所以"段 0 可用"这句话
  必须带上机制的密度才成立。

## 纪律

- 只读语料，不联网、不写语料、不改任何登记、不消耗 N。
- 不读任何收益、不筛事件、不算方向收益：报的是覆盖率、时间戳、结算网格、异常
  bar 计数与跨所一致性。**异常 bar 只披露不判死** —— 2021 年真的有 ±67% 的小时
  （DOGE 2021-05），把它当数据缺陷剔掉才是污染。
- Binance 语料按 §3.11 ④ 的边界只作**独立交叉校验**（抓 scale / 映射错误），
  **不得**进 `data_inputs` 作价格用。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.data.perpetual import (
    _atomic_write_json,
    _audit_candles,
    _load_frame,
    _load_funding_known_gaps,
    _partition_funding_gaps,
    _utc_iso,
)
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.research.candidate_spec_v2 import (
    CROSS_SECTIONAL_MIN_SYMBOLS,
    HISTORY_END,
    _overlaps_gap,
    earliest_legal_window_start,
)
from quantbox.research.binance_metrics_v3_join import DEFAULT_JOIN_PATH
from quantbox.research.prereg_feasibility import shuffle_measurability
from quantbox.research.research_window_planner import (
    OBSERVED_EVENT_DENSITY_PER_DAY,
    min_viable_event_density,
    universe_segments,
    window_viability,
)

SCHEMA_VERSION = 1

# —— 资金费结算节奏（v2.32 按真实语料改口径）——
#
# **第一版这里写的是"每 8h 结算、落在 00/08/16 整点"，三条都是错的**，2026-08-22
# 把本机语料刷新到当日之后当场暴露（段 0 没被咬到纯属运气：那 19 个币在 2021 年
# 恰好都是干净的 8h）：
#
# 1. **周期不是都 8h，而且会中途切换**：HMSTR/HYPE/KAITO/PARTI/VIRTUAL 实测有
#    4h、2h、甚至 1h 的结算；HYPE 是 8h -> 4h，KAITO 是 4h/2h/1h 混。周期切换是
#    交易所行为，不是语料缺陷。
# 2. **相位不固定**：老币里大量出现 `hour=2` 的结算，NEAR 还有 `hour=17`。所以
#    "hour ∈ {0,8,16}"这种相位判据会把正常数据判红。
# 3. **有秒级抖动**：`8.000277…`（+1s）/ `7.999722…`（-1s）成千上万条。整小时
#    相等判据在真实语料上直接崩。
#
# 现在的口径只看**相邻间隔**，不看相位：间隔落在允许节奏集合（容忍抖动）就是正常，
# 是节奏的整数倍就是"缺了 k-1 次结算"，两者都不是就是真异常（口径/时区被动过）。
ALLOWED_FUNDING_CADENCES_HOURS = (1.0, 2.0, 4.0, 8.0)
# 抖动容差取 1 分钟：实测抖动是 ±1 秒量级，1 分钟给足余量又远小于最细节奏 1h。
FUNDING_JITTER_HOURS = 1.0 / 60.0
# 兜底节奏：窗口内一条合法间隔都没有时用它算覆盖容差（OKX 的标准档）。
FUNDING_DEFAULT_CADENCE_HOURS = 8.0
# 判定"换周期"而不是"缺结算"所需的连续步数。4h 币少一次结算恰好产生 8h 间隔，
# 而 8h 本身是合法节奏 —— 唯一能区分的是**持续性**：真换周期持续几百步（HYPE 实测），
# 缺结算是孤立事件。取 3 是保守下限：连续三次都变了，就不是丢数据了。
MIN_CADENCE_RUN_STEPS = 3

def _classify_funding_steps(
    idx: pd.DatetimeIndex,
    *,
    jitter: float = FUNDING_JITTER_HOURS,
) -> dict[str, Any]:
    """把相邻结算间隔分成：正常节奏 / 缺结算的洞 / 真异常。**只看间隔，不看相位。**

    为什么不看相位：OKX 真实语料里结算落在 `hour=2`、`hour=17` 的都有（见模块顶部
    常量注释）。相位判据会把交易所的正常错峰判成缺陷，而缺陷本身（少一次结算、
    口径被动过）在间隔上一定看得见。
    """
    if len(idx) < 2:
        return {
            "cadence_hours": None, "cadence_transitions": [],
            "holes": [], "irregular_steps": [],
        }
    diffs = idx.to_series().diff().dropna().dt.total_seconds() / 3600.0

    def _match(hours: float) -> float | None:
        for cad in ALLOWED_FUNDING_CADENCES_HOURS:
            if abs(hours - cad) <= jitter:
                return cad
        return None

    raw = [
        (pos, ts, float(hours), _match(float(hours)))
        for pos, (ts, hours) in enumerate(diffs.items(), start=1)
    ]
    # 分成"相同匹配值"的连续段（run）。**必须按 run 判而不是逐步判**：4h 币少一次
    # 结算恰好产生 8h 间隔，而 8h 自己也是合法节奏 —— 逐步判会把缺结算读成"换周期"，
    # 于是收紧被自己稀释掉。区分依据是**持续性**：真换周期会持续几百步，缺结算是
    # 孤立事件。
    runs: list[tuple[float | None, list[tuple[int, pd.Timestamp, float, float | None]]]]
    runs = []
    for item in raw:
        if runs and runs[-1][0] == item[3]:
            runs[-1][1].append(item)
        else:
            runs.append((item[3], [item]))

    matched = [c for _pos, _ts, _h, c in raw if c is not None]
    cadence = next(
        (val for val, run in runs
         if val is not None and len(run) >= MIN_CADENCE_RUN_STEPS),
        max(set(matched), key=matched.count) if matched
        else FUNDING_DEFAULT_CADENCE_HOURS,
    )
    transitions: list[dict[str, Any]] = []
    holes: list[dict[str, Any]] = []
    irregular: list[dict[str, Any]] = []

    def _as_hole_or_irregular(pos: int, ts: pd.Timestamp, hours: float) -> None:
        multiple = hours / cadence
        k = round(multiple)
        if k >= 2 and abs(multiple - k) * cadence <= jitter:
            holes.append({
                "after": str(idx[pos - 1]), "before": str(ts), "hours": hours,
                "missing_settlements": int(k - 1), "cadence_hours": cadence,
            })
        else:
            irregular.append({
                "after": str(idx[pos - 1]), "before": str(ts),
                "hours": round(hours, 4), "cadence_hours": cadence,
            })

    for val, run in runs:
        if val == cadence:
            continue
        if val is not None and len(run) >= MIN_CADENCE_RUN_STEPS:
            transitions.append({
                "at": str(run[0][1]), "from_hours": cadence, "to_hours": val,
                "n_steps": len(run),
            })
            cadence = val
            continue
        for pos, ts, hours, _c in run:
            _as_hole_or_irregular(pos, ts, hours)
    return {
        "cadence_hours": cadence if matched else None,
        "cadence_transitions": transitions,
        "holes": holes,
        "irregular_steps": irregular,
    }


# 新上市合约的**首次结算宽限**：K 线开始之后多久必须出现第一次资金费结算。
#
# 这不是随手取的余量，是交易所事实。段 0 实测：SHIB 首根 bar `2021-05-09 05:00`
# 而首次结算在 `2021-05-10 00:00`（滞后 19h，跳过了 08:00 与 16:00 两个网格点）；
# SOL 首根 bar `2021-01-22 06:00`、首次结算 `16:00`（滞后 10h）。也就是说新合约
# 在上市当天可能不结算资金费 —— 这是 OKX 的行为，不是语料缺陷。
#
# 取 24h（一个 UTC 日）而不是更宽：它刚好覆盖实测的两个案例，再长就会开始掩盖
# 真正的首端缺口。**只对"在窗口内上市"的币放宽**；窗口开始前就已上市的币，
# funding 必须从窗口起点就在（容差一个结算间隔），否则那是真空洞。
#
# 落到研究上的后果必须被消费方看到，所以逐币报 `bars_before_first_settlement`：
# 那几根 bar 上任何消耗 funding 的机制都必须 fail-closed。
FIRST_SETTLEMENT_GRACE_HOURS = 24

# 门 7 的默认持有期（M1/M3 都是 24h）。可判定性对它敏感，所以是显式参数。
DEFAULT_HOLD_BARS = 24

# 语料新鲜度上限（天）。**这条闸是"定时任务"的替代品**（v2.32 裁定，见交接文档
# §5.1 第 4 条）：本机没有可靠的定时机制（Windows 计划任务已被弃用、启动器只在
# 开着面板时跑），服务器的 `quantbox-perp-refresh.timer` 刷的是**服务器自己的**
# 语料而研究在本地跑，而同步清单不含 OKX 1h 语料。
#
# 所以正确的机制不是"记得定期刷新"，而是**用之前会被拦下**：只要审计的窗口右沿
# 就是语料末端（= 还在长大的那一段），语料落后超过这个天数就报可注册性 blocker。
# 7 天是"周级新鲜"的口味选择；真正的硬上界是 83 天 —— `--max-pages 20` 一次
# 追赶的极限，超过它就得连跑几次才收敛。
MAX_CORPUS_LAG_DAYS = 7


class WindowCorpusAuditError(RuntimeError):
    """审计输入违反硬约束。fail-closed。"""


def _folder(ccy: str, root: str | Path) -> Path:
    return Path(root) / "crypto_perp" / "okx" / f"{ccy}-USDT-SWAP"


def _slice(frame: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp) -> pd.DataFrame:
    if frame.empty:
        return frame
    idx = pd.DatetimeIndex(frame.index)
    return frame[(idx >= lo) & (idx <= hi)]


def _window_bounds(
    window: tuple[str | pd.Timestamp, str | pd.Timestamp]
) -> tuple[pd.Timestamp, pd.Timestamp]:
    lo, hi = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    if hi <= lo:
        raise WindowCorpusAuditError(f"window end {hi} must be after start {lo}")
    return lo, hi


def segment_windows(
    symbols: list[str], *, root: str | Path = DATA_DIR, n_trials: int
) -> list[dict[str, Any]]:
    """段边界的单一来源 = 规划器。审计不自己切段，避免第二个真相。"""
    return universe_segments(sorted(symbols), root=root, n_trials=n_trials)


# ----------------------------------------------------------------------
# ① 逐币窗口内结构审计
# ----------------------------------------------------------------------


def _tail_extremes(frame: pd.DataFrame) -> dict[str, float]:
    """跳空 / 盘内插针的最差幅度。口径与 `_gap_wick_arrays` 一致（门 3 的判定量）。"""
    o = frame["open"].to_numpy(dtype=float)
    h = frame["high"].to_numpy(dtype=float)
    low = frame["low"].to_numpy(dtype=float)
    c = frame["close"].to_numpy(dtype=float)
    ref = np.concatenate(([o[0]], c[:-1]))
    safe_o = np.where(o > 0, o, 1.0)
    gap = np.maximum(
        np.clip((ref - o) / ref, 0.0, None), np.clip((o - ref) / ref, 0.0, None)
    )
    wick = np.maximum(
        np.clip((o - low) / safe_o, 0.0, None), np.clip((h - o) / safe_o, 0.0, None)
    )
    return {
        "worst_gap": round(float(gap.max()), 6),
        "worst_wick": round(float(wick.max()), 6),
    }


def funding_window_audit(
    ccy: str,
    *,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp],
    presence: tuple[pd.Timestamp, pd.Timestamp],
    root: str | Path = DATA_DIR,
) -> dict[str, Any]:
    """窗口内资金费结算的完整性。**按 8h 网格逐点数**，缺一次即红。

    为什么比既有检查严：`audit_dataset` 只拦 >24h 的空洞（因为它要放过已登记的
    大洞），于是"少一次结算"（间隔 16h）无人过问。而 carry / funding 类机制在
    缺一次结算的 bar 上算出来的持仓成本是错的，不是缺失 —— 那是静默污染。

    **节奏由数据推断，不由常量写死**（v2.32）：见 `_classify_funding_steps` 与模块
    顶部常量注释。周期切换与相位错峰都是交易所行为，如实报出但不判死；判死的只有
    "缺结算"与"间隔既不是节奏也不是节奏的整数倍"。

    `presence` = 该币在窗口内**实际有 K 线**的区间。晚上市的币不该因为窗口早期
    没有结算而判红（那不是缺陷，是还没上市），首次结算滞后另按
    `FIRST_SETTLEMENT_GRACE_HOURS` 放宽并逐币披露滞后了几根 bar。
    """
    lo, hi = _window_bounds(window)
    folder = _folder(ccy, root)
    funding = _load_frame(folder / "funding.parquet")
    if funding.empty:
        return {"passed": False, "rows": 0, "blocker": "FUNDING_ABSENT"}
    fw = _slice(funding, lo, hi)
    if fw.empty:
        return {"passed": False, "rows": 0, "blocker": "FUNDING_EMPTY_IN_WINDOW"}

    idx = pd.DatetimeIndex(fw.index)
    diffs = idx.to_series().diff().dropna().dt.total_seconds() / 3600.0

    # ① 逐间隔分类：正常节奏 / 缺结算的洞 / 真异常（口径见 `_classify_funding_steps`）
    steps = _classify_funding_steps(idx)

    # ② 洞按既有口径分成"已登记"与"未登记"（未登记 = 硬失败）。这里把**所有**洞
    #    都送去比对，而不是只送 >24h 的那些：登记本身要求 >24h，所以小洞必然落进
    #    unexpected —— 这正是想要的（少一次结算就是缺陷，不是免检项）。
    unexpected, allowlisted = _partition_funding_gaps(
        [{k: h[k] for k in ("after", "before", "hours")} for h in steps["holes"]],
        _load_funding_known_gaps(folder),
    )
    by_edge = {(h["after"], h["before"]): h for h in steps["holes"]}
    missing_settlements = sum(
        by_edge[(g["after"], g["before"])]["missing_settlements"]
        for g in unexpected if (g["after"], g["before"]) in by_edge
    )

    # ③ 覆盖该币**实际在盘**的区间（晚上市不算缺陷）
    first_bar, last_bar = presence
    cadence = steps["cadence_hours"] or FUNDING_DEFAULT_CADENCE_HOURS
    listed_inside_window = bool(first_bar > lo + pd.Timedelta("1h"))
    # 容差本身也要吸收抖动：不加的话首/末结算差 1 秒就能翻转覆盖判定，而实测抖动
    # 就是 ±1 秒量级 —— 那是刀刃式判据，不是严格。
    tol = pd.Timedelta(
        hours=(FIRST_SETTLEMENT_GRACE_HOURS if listed_inside_window else cadence)
        + FUNDING_JITTER_HOURS
    )
    covers_start = bool(idx.min() <= first_bar + tol)
    covers_end = bool(
        idx.max() >= last_bar - pd.Timedelta(hours=cadence + FUNDING_JITTER_HOURS)
    )
    lag_hours = (idx.min() - first_bar) / pd.Timedelta("1h")

    finite = bool(np.isfinite(fw["rate"].to_numpy(dtype=float)).all())
    blockers: list[str] = []
    if steps["irregular_steps"]:
        blockers.append(
            f"FUNDING_IRREGULAR_STEPS({len(steps['irregular_steps'])};"
            f"first={steps['irregular_steps'][0]['hours']}h)"
        )
    if missing_settlements:
        blockers.append(f"FUNDING_MISSING_SETTLEMENTS({missing_settlements})")
    if unexpected:
        blockers.append(f"FUNDING_UNREGISTERED_GAPS({len(unexpected)})")
    if not covers_start:
        blockers.append(
            f"FUNDING_STARTS_LATE(lag={lag_hours:.0f}h>tolerance="
            f"{tol / pd.Timedelta('1h'):.0f}h)"
        )
    if not covers_end:
        blockers.append(f"FUNDING_ENDS_EARLY({idx.max()}<{last_bar})")
    if not finite:
        blockers.append("FUNDING_NONFINITE_RATE")
    if not idx.is_monotonic_increasing or idx.duplicated().any():
        blockers.append("FUNDING_INDEX_NOT_STRICTLY_INCREASING")

    return {
        "passed": not blockers,
        "rows": int(len(fw)),
        "first": str(idx.min()),
        "last": str(idx.max()),
        "cadence_hours": steps["cadence_hours"],
        # 节奏切换是交易所行为，如实报出、**不判死**
        "cadence_transitions": steps["cadence_transitions"],
        "missing_settlements": int(missing_settlements),
        # 已登记空洞里跳过的结算次数：披露用，**不计入** missing_settlements
        # （登记的语义就是"这段没有观测、研究侧 fail-closed"，不是语料坏了）
        "registered_gap_settlements_skipped": sum(
            by_edge[(g["after"], g["before"])]["missing_settlements"]
            for g in allowlisted if (g["after"], g["before"]) in by_edge
        ),
        "missing_settlement_holes": [
            by_edge[(g["after"], g["before"])] for g in unexpected
            if (g["after"], g["before"]) in by_edge
        ][:5],
        "irregular_steps": steps["irregular_steps"][:5],
        "interval_hours_min": float(diffs.min()) if not diffs.empty else None,
        "interval_hours_median": float(diffs.median()) if not diffs.empty else None,
        "interval_hours_max": float(diffs.max()) if not diffs.empty else None,
        "registered_gaps_in_window": allowlisted,
        "unexpected_gaps": unexpected,
        "covers_presence_start": covers_start,
        "covers_presence_end": covers_end,
        "listed_inside_window": listed_inside_window,
        "first_settlement_lag_hours": round(float(lag_hours), 2),
        "coverage_tolerance_hours": float(tol / pd.Timedelta("1h")),
        # 这几根 bar 早于首次结算：消耗 funding 的机制必须在它们上 fail-closed
        "bars_before_first_settlement": int(max(0.0, lag_hours)),
        "first_settlement_grace_hours": int(tol / pd.Timedelta("1h")),
        "blockers": blockers,
    }


def symbol_window_audit(
    ccy: str,
    *,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp],
    root: str | Path = DATA_DIR,
) -> dict[str, Any]:
    """单币在窗口内的语料可信度。结构口径复用 `_audit_candles`，不另写一份。

    三种状态要分清（把它们混成 `passed=False` 会让"晚上市"看起来像"数据坏了"）：

    - `absent`：目录/文件不在盘上 —— 这个币根本不能进该窗口的币池。
    - `not_listed_in_window`：语料在，但窗口内没有 bar（上市晚于窗口右沿）。
    - `measured`：有数据，逐项判定。
    """
    lo, hi = _window_bounds(window)
    folder = _folder(ccy, root)
    ohlcv_path = folder / "ohlcv_1h.parquet"
    if not ohlcv_path.exists():
        return {"status": "absent", "passed": False, "reason": f"missing {ohlcv_path}"}

    ohlcv = _load_frame(ohlcv_path)
    ow = _slice(ohlcv, lo, hi)
    if ow.empty:
        return {
            "status": "not_listed_in_window",
            "passed": False,
            "corpus_first": str(ohlcv.index[0]) if len(ohlcv) else None,
            "corpus_last": str(ohlcv.index[-1]) if len(ohlcv) else None,
        }

    first_bar, last_bar = ow.index[0], ow.index[-1]
    checks = {"ohlcv": _audit_candles(ow, "1h", require_volume=True)}
    for name, fn in (("mark", "mark_1h.parquet"), ("index", "index_1h.parquet")):
        frame = _slice(_load_frame(folder / fn), lo, hi)
        checks[name] = _audit_candles(frame, "1h", require_volume=False)

    basis = _slice(_load_frame(folder / "basis_1h.parquet"), lo, hi)
    denominator = max(
        1, min(len(ow), len(_slice(_load_frame(folder / "mark_1h.parquet"), lo, hi)),
               len(_slice(_load_frame(folder / "index_1h.parquet"), lo, hi)))
    )
    basis_cols = {
        "contract_close", "mark_close", "index_close",
        "mark_basis_bps", "contract_basis_bps",
    }
    basis_ratio = len(basis) / denominator
    checks["basis"] = {
        "passed": bool(
            not basis.empty and basis_cols.issubset(basis.columns)
            and basis_ratio >= 1.0
        ),
        "rows": int(len(basis)),
        "alignment_ratio": round(float(basis_ratio), 6),
    }
    checks["funding"] = funding_window_audit(
        ccy, window=window, presence=(first_bar, last_bar), root=root
    )

    # 覆盖率：以该币**实际在盘**的区间为分母，晚上市不算缺失
    hours_present = int((last_bar - first_bar) / pd.Timedelta("1h")) + 1
    window_hours = int((hi - lo) / pd.Timedelta("1h")) + 1
    close = ow["close"].to_numpy(dtype=float)
    rets = close[1:] / close[:-1] - 1.0

    row = {
        "status": "measured",
        "bars": int(len(ow)),
        "first_bar": str(first_bar),
        "last_bar": str(last_bar),
        "hours_between_first_and_last": hours_present,
        "contiguous": bool(len(ow) == hours_present),
        "covers_window_start": bool(first_bar <= lo + pd.Timedelta("1h")),
        "covers_window_end": bool(last_bar >= hi - pd.Timedelta("1h")),
        "window_presence_ratio": round(len(ow) / window_hours, 6),
        "checks": checks,
        # —— 以下只披露、不判死 ——
        "anomalies": {
            "flat_bars": int(
                ((ow["open"] == ow["high"]) & (ow["high"] == ow["low"])
                 & (ow["low"] == ow["close"])).sum()
            ),
            "zero_volume_bars": int((ow["volume"] <= 0).sum()),
            "max_abs_1h_return": round(float(np.abs(rets).max()), 6) if len(rets) else None,
            "p999_abs_1h_return": (
                round(float(np.quantile(np.abs(rets), 0.999)), 6) if len(rets) else None
            ),
            **_tail_extremes(ow),
        },
    }
    row["passed"] = bool(
        all(c["passed"] for c in checks.values())
        and row["contiguous"]
        and (folder / "specs.jsonl").exists()
        and (folder / "costs.json").exists()
    )
    row["mapping_and_specs_present"] = bool(
        (folder / "specs.jsonl").exists() and (folder / "costs.json").exists()
    )
    return row


# ----------------------------------------------------------------------
# ② 截面宽度（窗口内逐小时）
# ----------------------------------------------------------------------


def cross_section_width(
    symbols: list[str],
    *,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp],
    root: str | Path = DATA_DIR,
    min_width: int = CROSS_SECTIONAL_MIN_SYMBOLS,
) -> dict[str, Any]:
    """窗口内**逐小时**有 bar 的币数。截面模板的 `min_cross_section_width` 依据。

    为什么必须逐小时而不是数"窗口内有数据的币"：段 0 里 SHIB 上市于 2021-05-09、
    SOL 上市于 2021-01-22，所以"19 个币"这个数在窗口前 4 个月是不成立的。截面
    宽度的下界由**最窄的那一小时**决定，不是由币池大小决定。
    """
    lo, hi = _window_bounds(window)
    hours = pd.date_range(lo, hi, freq="1h")
    width = pd.Series(0, index=hours, dtype=int)
    listings: dict[str, str] = {}
    for ccy in sorted(symbols):
        path = _folder(ccy, root) / "ohlcv_1h.parquet"
        if not path.exists():
            continue
        ow = _slice(_load_frame(path), lo, hi)
        if ow.empty:
            continue
        listings[ccy] = str(ow.index[0])
        width = width.add(
            pd.Series(1, index=pd.DatetimeIndex(ow.index)).reindex(hours, fill_value=0)
        )
    if not listings:
        raise WindowCorpusAuditError("no symbol had OKX ohlcv inside the window")

    below = width[width < min_width]
    return {
        "n_symbols_with_data": len(listings),
        "min_width": int(width.min()),
        "median_width": float(width.median()),
        "max_width": int(width.max()),
        "min_width_required": int(min_width),
        "hours_below_required": int(len(below)),
        "first_hour_below_required": str(below.index[0]) if len(below) else None,
        "width_ok": bool(width.min() >= min_width),
        "first_bar_by_symbol": dict(sorted(listings.items())),
        "hours_in_window": int(len(hours)),
    }


# ----------------------------------------------------------------------
# ③ 门可行性（窗口 x 密度 x N）与门 7 逐币可判定性
# ----------------------------------------------------------------------


def window_gate_feasibility(
    *,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp],
    bar_counts: dict[str, int],
    n_trials: int,
    hold_bars: int = DEFAULT_HOLD_BARS,
    densities: dict[str, float] | None = None,
) -> dict[str, Any]:
    """三道冻结门在该窗口下的判定，**按事件密度分别报**。

    只给一个布尔值是误导：段 0 对 M1 那类密度（1.90/天）可行，对 M3 的篮子密度
    （0.86/天）不可行。所以这里报每个已登记密度的结论 + 越线所需的最低密度。
    """
    lo, hi = _window_bounds(window)
    days = (hi - lo) / pd.Timedelta("1D")
    densities = densities or dict(OBSERVED_EVENT_DENSITY_PER_DAY)
    by_density = {
        name: window_viability(
            days=days, n_trials=n_trials, event_density_per_day=dens
        )
        for name, dens in sorted(densities.items())
    }
    shuffle = {
        scope: shuffle_measurability(
            bar_counts=bar_counts,
            hold_bars={s: hold_bars for s in bar_counts},
            scope=scope,
        )
        for scope in ("global_per_permutation", "per_symbol")
    }
    return {
        "days": round(float(days), 2),
        "n_trials": n_trials,
        "hold_bars": hold_bars,
        "by_density": by_density,
        "min_viable_event_density_per_day": min_viable_event_density(
            days=days, n_trials=n_trials
        ),
        "shuffle_measurability": shuffle,
        "viable_for": sorted(k for k, v in by_density.items() if v["viable"]),
        "infeasible_for": sorted(k for k, v in by_density.items() if not v["viable"]),
    }


# ----------------------------------------------------------------------
# ③b 信息输入的覆盖（跨所信息量允许，但它有自己的历史边界）
# ----------------------------------------------------------------------

# 已登记 look 的机制族 -> 点时连接层里那一族的 readiness 旗标。用旗标而不是自己
# 数非空列：旗标是**执行壳实际用的**可用性定义（含 warmup、结构检查与 fail-closed），
# 自己数一遍就是第二个真相。
METRICS_READY_FLAGS = {
    "m1_deleveraging_reversal": "m1_join_ready",
    "m2_taker_flow_continuation": "m2_join_ready",
    "m3_large_trader_tilt_baskets": "m3_join_ready",
}


def metrics_input_coverage(
    *,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp],
    symbols: list[str] | None = None,
    min_symbols: int = CROSS_SECTIONAL_MIN_SYMBOLS,
    panel_path: str | Path | None = None,
    block_hours: int = DEFAULT_HOLD_BARS,
    n_permutations: int = 200,
) -> dict[str, Any]:
    """窗口内 Binance metrics 的可用子窗口 —— **段 0 真正的约束在这里**。

    OKX 价格/funding 在段 0 完整，但 M1/M2/M3 那一族机制还要读 Binance metrics
    作信息量（§3.11 ④ 允许跨所）。而 Binance Vision 的 `metrics` 日归档**只从
    2021-12-01 起**（BTC 例外，2020-09-01 起）—— 这是数据源边界，不是导入缺口
    （35/35 币已审计、零失败）。

    后果：段 0 里 metrics 只覆盖 `2021-12-01~2022-02-22` = 83 天，远低于门 7 的
    201 天。**所以段 0 对 OI / 主动流 / 大户比率这一族不可用**，能用它的只有
    OKX 原生输入（价格 / basis / funding / 已实现波动）的机制。

    这件事必须在注册前被机器查出来：否则规格闸会放行一个声明了
    `binance_metrics_oi` 的段 0 候选，执行壳再逐点 fail-closed，最后拿到一个
    样本量塌掉的结果 —— 与 M3 同一类"注册即死"。
    """
    lo, hi = _window_bounds(window)
    path = Path(panel_path) if panel_path is not None else DEFAULT_JOIN_PATH
    if not path.exists():
        return {"status": "unavailable", "reason": f"missing {path}"}

    flags = sorted(set(METRICS_READY_FLAGS.values()))
    panel = pd.read_parquet(path, columns=flags)
    ts = pd.DatetimeIndex(panel.index.get_level_values("decision_ts"))
    ccy = panel.index.get_level_values("ccy")
    mask = (ts >= lo) & (ts <= hi)
    if symbols is not None:
        mask &= ccy.isin(sorted(symbols))
    seg = panel[mask]
    if seg.empty:
        return {"status": "empty_in_window", "panel_path": str(path)}
    seg_ts = pd.DatetimeIndex(seg.index.get_level_values("decision_ts"))

    per_family: dict[str, Any] = {}
    for family, flag in sorted(METRICS_READY_FLAGS.items()):
        ready = seg[flag].fillna(False).to_numpy(dtype=bool)
        width = pd.Series(ready, index=seg_ts).groupby(level=0).sum()
        wide_enough = width[width >= min_symbols]
        usable_from = wide_enough.index.min() if len(wide_enough) else None
        if usable_from is None:
            per_family[family] = {
                "ready_share_in_window": round(float(ready.mean()), 6),
                "usable_from": None,
                "usable_days": 0.0,
                "shuffle_decidable": False,
                "blocker": (
                    f"METRICS_NEVER_WIDE_ENOUGH(max_width="
                    f"{int(width.max()) if len(width) else 0}<{min_symbols})"
                ),
            }
            continue
        days = float((hi - usable_from) / pd.Timedelta("1D"))
        bars = int(days * 24)
        shifts = max(0, bars // block_hours - 1)
        per_family[family] = {
            "ready_share_in_window": round(float(ready.mean()), 6),
            "usable_from": str(usable_from),
            "usable_days": round(days, 2),
            "usable_bars": bars,
            "distinct_shifts": shifts,
            "n_permutations_required": n_permutations,
            "shuffle_decidable": bool(shifts >= n_permutations),
            "min_ready_width_required": int(min_symbols),
            "blocker": None if shifts >= n_permutations else (
                f"METRICS_USABLE_SUBWINDOW_TOO_SHORT({days:.0f}d;"
                f"shifts={shifts}<{n_permutations})"
            ),
        }
    return {
        "status": "measured",
        "panel_path": str(path),
        "n_rows_in_window": int(len(seg)),
        "per_family": per_family,
        "families_blocked": sorted(
            f for f, v in per_family.items() if v["blocker"]
        ),
        "note": (
            "Binance Vision metrics daily archives start 2021-12-01 (BTC from "
            "2020-09-01). That is a source boundary, not an import gap - so a "
            "window before it simply cannot carry OI / taker-flow / top-trader "
            "mechanisms, no matter how clean the OKX price corpus is."
        ),
    }


# ----------------------------------------------------------------------
# ③c 语料新鲜度（"定时任务"的替代闸）
# ----------------------------------------------------------------------


def corpus_freshness(
    symbols: list[str],
    *,
    root: str | Path = DATA_DIR,
    now: str | pd.Timestamp | None = None,
    max_lag_days: int = MAX_CORPUS_LAG_DAYS,
) -> dict[str, Any]:
    """语料末端距"现在"多远。**时间相关字段，刻意不进 `passed`。**

    与 `as_of_age_hours` 同一纪律（交接文档 §1.1）：它依赖调用时刻，所以不是可
    复现的判据，只能作可注册性的提示。`now` 可显式传入以便测试与复算。

    看的是**整份语料的末根**而不是窗口切片：窗口切片天然止于窗口右沿，用它算
    新鲜度永远是 0，那就成了一个永远为真的自检。
    """
    now_ts = pd.Timestamp(now) if now is not None else pd.Timestamp.now("UTC")
    if now_ts.tzinfo is not None:
        now_ts = now_ts.tz_convert("UTC").tz_localize(None)

    ends: dict[str, pd.Timestamp] = {}
    for ccy in sorted(symbols):
        path = _folder(ccy, root) / "ohlcv_1h.parquet"
        if not path.exists():
            continue
        idx = pd.DatetimeIndex(_load_frame(path).index)
        if len(idx):
            ends[ccy] = idx.max()
    if not ends:
        return {"status": "unavailable", "reason": "no symbol had OKX ohlcv"}

    newest, oldest = max(ends.values()), min(ends.values())
    worst = min(ends, key=lambda c: ends[c])
    lag_days = float((now_ts - oldest) / pd.Timedelta("1D"))
    return {
        "status": "measured",
        "checked_at": str(now_ts),
        "corpus_end_newest": str(newest),
        "corpus_end_oldest": str(oldest),
        "laggard_symbol": worst,
        "lag_days_worst": round(lag_days, 2),
        "lag_days_newest": round(float((now_ts - newest) / pd.Timedelta("1D")), 2),
        "max_lag_days": int(max_lag_days),
        "is_stale": bool(lag_days > max_lag_days),
        # 超过这个长度，一次 `--max-pages 20` 追不回来（要连跑几次）
        "one_pass_catchup_limit_days": 83,
        "spread_days": round(float((newest - oldest) / pd.Timedelta("1D")), 2),
        "note": (
            "Time-dependent by construction, so it is deliberately kept out of "
            "`passed` (same discipline as as_of_age_hours). It exists because "
            "this machine has no reliable scheduler: the Windows tasks are "
            "disabled, the launcher only runs while its page is open, and the "
            "server's daily perp-refresh keeps the SERVER corpus fresh while "
            "research reads the LOCAL one."
        ),
    }


# ----------------------------------------------------------------------
# ④ 谁在挡这个窗口：规格闸 vs 矿机画像夹取
# ----------------------------------------------------------------------


def spec_gate_admissibility(
    window: tuple[str | pd.Timestamp, str | pd.Timestamp]
) -> dict[str, Any]:
    """规格闸真的拒绝这个窗口吗？用**实际调用**回答，不靠推理。

    段 0 实测结论：规格闸**放行**。挡住它的是 `v2_miner` 渲染数据画像时按
    `earliest_legal_window_start()` 夹的那一次 —— 矿机从来没见过这个窗口。
    两件事的修法完全不同，混为一谈会去改错的地方。

    **两个端点都要逐日试**（v2.32 补：第一版只试了右沿）：窗口比较是**字符串**
    比较，所以带时分秒的空洞边界会让两端各有一个 off-by-one。段 0 是右沿
    （`2022-02-23` 压空洞、`2022-02-22` 不压），段 2 是**左沿** —— 段起点
    `2026-05-18T08:00` 的日期字符串 `2026-05-18` 读作当日 00:00，仍落在空洞里，
    合法起点是**次日** `2026-05-19`。这与 `earliest_legal_window_start` docstring
    里记的是同一个坑，只试一端就会把"我自己传错了日期"报成"规格闸拒绝这个窗口"。

    三个拒绝理由分开报，因为修法完全不同：压空洞（改日期）、越前瞻区（要推进
    `HISTORY_END`，是个需要裁定的决定）、画像夹取（改矿机输入）。
    """
    lo, hi = _window_bounds(window)

    earliest: str | None = None
    cursor = lo.normalize()
    for _ in range(40):
        candidate = str(cursor.date())
        # 起点自己是否落在空洞里：用一天的探针窗口判，与两端耦合无关
        if not _overlaps_gap(candidate, str((cursor + pd.Timedelta(days=1)).date())):
            earliest = candidate
            break
        cursor += pd.Timedelta(days=1)
    start_date = earliest or str(lo.date())

    latest: str | None = None
    cursor = hi.normalize()
    for _ in range(40):
        candidate = str(cursor.date())
        if candidate > start_date and not _overlaps_gap(start_date, candidate):
            latest = candidate
            break
        cursor -= pd.Timedelta(days=1)
    end_date = latest or str(hi.date())

    probe = _spec_gate_probe(start_date, end_date)
    floor = earliest_legal_window_start()
    beyond_history = end_date > HISTORY_END
    return {
        "window_start_ts": str(lo),
        "window_end_ts": str(hi),
        "earliest_admissible_start_date": earliest,
        "latest_admissible_end_date": latest,
        "probed_window": {"start": start_date, "end": end_date},
        "overlaps_registered_gap": _overlaps_gap(start_date, end_date),
        # 越过历史沙盒上界是**独立的**拒绝理由：数据在盘上不等于规格闸许可，
        # 推进 HISTORY_END 是需要留痕的裁定（历史/前瞻分界，审计 §5.3）
        "history_end": HISTORY_END,
        "end_beyond_history_end": bool(beyond_history),
        "spec_gate_errors_on_probe_spec": probe,
        "spec_gate_admits_window": not probe,
        "earliest_legal_window_start": floor,
        # 画像夹取把窗口藏起来 ≠ 规格闸拒绝它
        "miner_profile_hides_window": bool(floor > end_date),
        "note": (
            "Three rejection reasons are reported separately because the fixes "
            "differ: gap overlap (move the date), forward-only zone (advancing "
            "HISTORY_END is a ruling that must leave a trace), miner profile clamp "
            "(change the miner's input). This audit changes none of them."
        ),
    }


def _spec_gate_probe(start_date: str, end_date: str) -> list[str]:
    """把包内冻结的示例规格换上该窗口，看规格闸报什么。载体，不是候选。"""
    from quantbox.research.candidate_spec_v2 import (
        TRIAL_SPEC_OK,
        validate_candidate_spec,
    )

    spec = {
        **TRIAL_SPEC_OK,
        "spec_id": "window_corpus_audit_probe",
        "backtest_window": {"start": start_date, "end": end_date},
    }
    return validate_candidate_spec(spec)


# ----------------------------------------------------------------------
# ⑤ 跨所交叉校验（Binance 只作独立校验语料，不得作价格用）
# ----------------------------------------------------------------------


def cross_venue_cross_check(
    symbols: list[str],
    *,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp],
    root: str | Path = DATA_DIR,
    min_bars: int = 500,
) -> dict[str, Any]:
    """窗口内 OKX vs Binance 一致性，抓 scale / 映射错误（§3.11 ④ 允许的用法）。

    段 0 里 SHIB 是 1000 系合约（Binance `1000SHIBUSDT`，价格是原币 1000 倍），
    所以这道检查在段 0 才第一次真的有对象 —— 长段审计里它也在，但那时的结论
    不覆盖 2021 年。归一在 `cross_venue_price_audit.aligned_bars` 里做，本模块
    不重写。
    """
    from quantbox.data.binance_vision import BINANCE_SYMBOL_MAP
    from quantbox.data.cross_venue_price_audit import (
        CrossVenuePriceAuditError,
        price_agreement,
    )

    lo, hi = _window_bounds(window)
    per_symbol: dict[str, Any] = {}
    for ccy in sorted(symbols):
        try:
            row = price_agreement(ccy, root=root, window=(lo, hi), min_bars=min_bars)
        except CrossVenuePriceAuditError as exc:
            row = {"status": "unavailable", "reason": str(exc)}
        row["binance_scale"] = (BINANCE_SYMBOL_MAP.get(ccy) or {}).get("scale")
        per_symbol[ccy] = row

    measured = [r for r in per_symbol.values() if r.get("status") == "measured"]
    if not measured:
        return {"status": "unavailable", "per_symbol": per_symbol}

    def _med(key: str) -> float | None:
        vals = [m[key] for m in measured if m.get(key) is not None]
        return round(float(np.median(vals)), 6) if vals else None

    corrs = {
        c: r["return_correlation"] for c, r in per_symbol.items()
        if r.get("status") == "measured"
    }
    return {
        "status": "measured",
        "n_measured": len(measured),
        "median_close_rel_diff": _med("close_rel_diff_median"),
        "max_close_rel_diff": round(
            float(max(m["close_rel_diff_max"] for m in measured)), 6
        ),
        "median_return_correlation": _med("return_correlation"),
        "min_return_correlation": round(float(min(corrs.values())), 6),
        "weakest_symbol": min(corrs, key=lambda c: corrs[c]),
        "median_return_err_over_level": _med("return_err_over_level"),
        "thousand_series_symbols": sorted(
            c for c, r in per_symbol.items() if (r.get("binance_scale") or 1) != 1
        ),
        "per_symbol": per_symbol,
        "note": (
            "Binance is an independent cross-check corpus only (plan A, handoff "
            "3.11 4). It must not enter data_inputs as a price source."
        ),
    }


# ----------------------------------------------------------------------
# 聚合
# ----------------------------------------------------------------------


def audit_research_window(
    symbols: list[str],
    *,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp] | None = None,
    n_trials: int,
    label: str = "segment0",
    root: str | Path = DATA_DIR,
    hold_bars: int = DEFAULT_HOLD_BARS,
    cross_check: bool = True,
    now: str | pd.Timestamp | None = None,
    reports_root: str | Path = REPORTS_DIR,
    write_report: bool = True,
) -> dict[str, Any]:
    """一份可注册窗口的语料审计。`window=None` 时取规划器的**第 0 段**。

    `passed` 只回答"这段数据可不可信"。能不能注册要同时看 `gate_feasibility`
    （按机制密度）与 `spec_gate`，这三件事刻意不折叠成一个布尔值。
    """
    if not symbols:
        raise WindowCorpusAuditError("need at least one symbol")
    if window is None:
        segs = segment_windows(symbols, root=root, n_trials=n_trials)
        if not segs:
            raise WindowCorpusAuditError("planner produced no segment")
        window = (segs[0]["start"], segs[0]["end"])
    lo, hi = _window_bounds(window)

    per_symbol = {
        ccy: symbol_window_audit(ccy, window=(lo, hi), root=root)
        for ccy in sorted(symbols)
    }
    measured = {c: r for c, r in per_symbol.items() if r["status"] == "measured"}
    if not measured:
        raise WindowCorpusAuditError(f"no symbol has data inside {lo}~{hi}")
    failed = sorted(c for c, r in measured.items() if not r["passed"])

    width = cross_section_width(symbols, window=(lo, hi), root=root)
    gates = window_gate_feasibility(
        window=(lo, hi),
        bar_counts={c: r["bars"] for c, r in measured.items()},
        n_trials=n_trials,
        hold_bars=hold_bars,
    )
    spec_gate = spec_gate_admissibility((lo, hi))
    metrics = metrics_input_coverage(window=(lo, hi), symbols=sorted(measured))
    freshness = corpus_freshness(sorted(measured), root=root, now=now)
    # 新鲜度只对**还在长大的那一段**有意义：段 0 这类历史窗口右沿早已固定，
    # 拿"语料是否新"去要求它是无意义的。判据 = 窗口右沿就是语料末端。
    at_growing_edge = bool(
        freshness.get("status") == "measured"
        and abs(
            pd.Timestamp(freshness["corpus_end_newest"]) - hi
        ) <= pd.Timedelta("1h")
    )

    # 语料可信度与可注册性**分开记**：折叠成一个布尔值之后，"窗口太短"会读作
    # "数据坏了"，而这两件事一个要等时间、一个要修数据。
    corpus_blockers: list[str] = []
    for ccy in failed:
        for name, chk in measured[ccy]["checks"].items():
            if not chk["passed"]:
                corpus_blockers.append(f"CORPUS_{name.upper()}_FAILED({ccy})")
        if not measured[ccy]["contiguous"]:
            corpus_blockers.append(f"CORPUS_BARS_NOT_CONTIGUOUS({ccy})")
        if not measured[ccy]["mapping_and_specs_present"]:
            corpus_blockers.append(f"CORPUS_SPECS_OR_COSTS_MISSING({ccy})")

    registrability_blockers: list[str] = []
    if not width["width_ok"]:
        registrability_blockers.append(
            f"CROSS_SECTION_TOO_NARROW({width['min_width']}<"
            f"{width['min_width_required']})"
        )
    for scope, res in gates["shuffle_measurability"].items():
        registrability_blockers.extend(f"{scope}:{b}" for b in res["blockers"])
    if not spec_gate["spec_gate_admits_window"]:
        registrability_blockers.append("SPEC_GATE_REJECTS_WINDOW")
    if at_growing_edge and freshness.get("is_stale"):
        registrability_blockers.append(
            f"CORPUS_STALE({freshness['lag_days_worst']}d>"
            f"{freshness['max_lag_days']}d;laggard={freshness['laggard_symbol']})"
        )
    if not gates["viable_for"]:
        need = gates["min_viable_event_density_per_day"]
        registrability_blockers.append(
            f"NO_REGISTERED_EVENT_DENSITY_IS_VIABLE(min_needed={need}/day)"
            if need is not None
            # None 不是"没要求"，是"再密也没用"（门 7 与密度无关）
            else "WINDOW_TOO_SHORT_FOR_ANY_DENSITY(gate_7_unreachable)"
        )

    report: dict[str, Any] = {
        "kind": "v2_research_window_corpus_audit",
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_iso(),
        "label": label,
        "window": {"start": str(lo), "end": str(hi),
                   "days": round(float((hi - lo) / pd.Timedelta("1D")), 2)},
        "n_trials": n_trials,
        "reads_performance": False,
        "n_ledger_consumed": 0,
        "n_symbols_requested": len(symbols),
        "n_symbols_with_data": len(measured),
        "symbols_with_data": sorted(measured),
        "symbols_not_listed_in_window": sorted(
            c for c, r in per_symbol.items() if r["status"] == "not_listed_in_window"
        ),
        "symbols_absent": sorted(
            c for c, r in per_symbol.items() if r["status"] == "absent"
        ),
        "symbols_failed": failed,
        # `passed` **只**回答语料可不可信
        "passed": not corpus_blockers,
        "corpus_blockers": corpus_blockers,
        # 可注册性另算：窗口宽度、门 7 逐币可判定性、规格闸、以及有没有任何
        # 已登记密度能越过门 2
        "registrable": not (corpus_blockers or registrability_blockers),
        "registrability_blockers": registrability_blockers,
        # 披露而非判死：窗口内上市的币在首次结算之前有若干根无 funding 的 bar，
        # 消耗 funding 的机制必须在这些 bar 上 fail-closed（不是插值、不是前值）。
        "funding_lag_at_listing": {
            ccy: {
                "first_bar": r["first_bar"],
                "first_settlement": r["checks"]["funding"]["first"],
                "lag_hours": r["checks"]["funding"]["first_settlement_lag_hours"],
                "bars_without_funding": (
                    r["checks"]["funding"]["bars_before_first_settlement"]
                ),
            }
            for ccy, r in sorted(measured.items())
            if r["checks"]["funding"].get("listed_inside_window")
        },
        "cross_section": width,
        "corpus_freshness": freshness,
        "window_at_growing_edge": at_growing_edge,
        "gate_feasibility": gates,
        "metrics_input_coverage": metrics,
        # 交叉两张表：一个机制族要能用这个窗口，密度必须越过门 2，**且**它的
        # 信息输入在窗口内有足够长的可用子窗口。段 0 实测两条都要看：篮子族死在
        # 密度，OI/流族死在 metrics 只从 2021-12-01 起。
        "families_usable_here": sorted(
            set(gates["viable_for"])
            - set(metrics.get("families_blocked") or [])
        ),
        "spec_gate": spec_gate,
        "per_symbol": per_symbol,
        "note": (
            "Read-only, zero-N: no return, PnL, label or gate result is computed. "
            "`passed` answers only whether the corpus in this window is "
            "trustworthy; `registrable` additionally folds in cross-section width, "
            "per-symbol shuffle decidability and whether any registered event "
            "density clears gate 2 - and even `registrable=True` does not mean the "
            "miner can see the window (see spec_gate.miner_profile_hides_window). "
            "Anomalous bars are disclosed, not rejected: 2021 really had +-67% "
            "hours."
        ),
    }
    if cross_check:
        report["cross_venue_cross_check"] = cross_venue_cross_check(
            sorted(measured), window=(lo, hi), root=root
        )

    if write_report:
        out = Path(reports_root) / "research_window_audit" / (
            f"{label}_{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d')}.json"
        )
        _atomic_write_json(out, report)
        report["report_path"] = str(out)
    return report
