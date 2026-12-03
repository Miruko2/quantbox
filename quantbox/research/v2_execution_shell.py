# -*- coding: utf-8 -*-
"""v2 执行壳：声明式候选规格 → 历史回测（as_of 截断 / 空洞 fail-closed / 5x 成本）。

CRYPTO_RESEARCH_PROGRAM_V2_PROPOSAL.md（v2.0）层②的核心引擎。三条硬纪律：

1. **as_of 截断**：装载即把所有数据截到 <= as_of（历史窗与前瞻窗分离，审计 §5.3）。
   未来 bar 追加不得改变既有回测结果。
2. **funding 空洞 fail-closed**：已登记空洞区间内的 funding 信号样本必须整段剔除，
   不插值、不前向填充（known_gaps.json 的既定语义）。装载器把空洞区间暴露给
   信号引擎，引擎负责在信号时刻上执行剔除。
3. **成本口径**：5x 主力档（用户确认），taker+滑点按 bps 计，funding 按持仓时段
   实际结算累加（不是期均折算——提案 §2.2 门 3 的 funding 持续性要求）。

本模块不联网、不写业务数据；审计制品由调用方（CLI/测试）落盘。
"""
from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.paths import DATA_DIR
from quantbox.research.candidate_spec_v2 import (
    AUDIT_PASSED_SYMBOLS,
    BASKET_HUNTING_GROUNDS,
    CONDITION_VARS,
    FUNDING_GAP_INTERVALS,
    HISTORY_END,
    CandidateSpecError,
    evaluation_consumes_funding,
    spec_uses_validation_channel,
    validate_candidate_spec,
)
from quantbox.research.binance_metrics_m1 import (
    build_m1_signal_frame,
    load_m1_pit_panel,
)
from quantbox.research.binance_metrics_m2 import (
    build_m2_signal_frame,
    load_m2_pit_panel,
)
from quantbox.research.binance_metrics_m3 import (
    build_m3_basket_frame,
    load_m3_pit_panel,
)
from quantbox.research import v2_look_log
from quantbox.research.v2_trial_ledger import trial_id_for_spec

PERP_OKX_DIR = DATA_DIR / "crypto_perp" / "okx"
FUNDING_SETTLEMENT_HOURS = 8


class ExecutionShellError(RuntimeError):
    """装载或回测违反硬约束。fail-closed：调用方不得产出结果。"""


# —— 验证窗口读取授权（2026-09-28，validation_channel_v1）——
#
# HISTORY_END 之后是前瞻专用区，`load_symbol` 对任何越界 as_of 一律拒绝。验证通道
# 需要**恰好一次**越界：对一份已冻结名单里的一个候选，在它的窗口关闭之后读到
# window_end 为止。这个对象就是那一次的许可证：
#
# - **只由** `v2_validation_runner` 铸造，而且是在验证账本里已经写下 window_read
#   条目之后（`read_entry_hash` 指向那一条）--先记账、后读数，崩溃也留痕；
# - 壳自己校验日期（起点不早于 HISTORY_END、终点晚于起点），畸形许可证不能放宽读取；
# - 没有许可证的调用照旧得到历史拒绝，一个字都没变。
#
# Python 里没有真正的私有构造；防的是"顺手一调就读进前瞻区"的事故，不是恶意。
# 守卫测试扫源码，钉住除 runner 与测试外没有第二处构造它。
_AUTH_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_AUTH_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class ForwardReadAuthorization:
    """Permission to read one frozen validation window past HISTORY_END."""

    shortlist_id: str
    trial_id: str
    window_start: str   # YYYY-MM-DD, exclusive, 00:00 UTC; never before HISTORY_END
    window_end: str     # YYYY-MM-DD, inclusive: the bar opening at 00:00 is the last one
    read_entry_hash: str  # the validation-ledger window_read entry this read belongs to


def forward_read_ceiling(authorization: Any) -> pd.Timestamp:
    """The last timestamp an authorization lets the loader keep.  Fail closed."""
    if not isinstance(authorization, ForwardReadAuthorization):
        raise ExecutionShellError("forward reads need a ForwardReadAuthorization")
    fields = (authorization.window_start, authorization.window_end)
    if not all(isinstance(v, str) and _AUTH_DATE_RE.fullmatch(v) for v in fields):
        raise ExecutionShellError("forward-read authorization dates must be YYYY-MM-DD")
    digest = authorization.read_entry_hash
    if not (isinstance(digest, str) and _AUTH_HASH_RE.fullmatch(digest)):
        raise ExecutionShellError("forward-read authorization is not bound to a ledger entry")
    start = pd.Timestamp(authorization.window_start)
    end = pd.Timestamp(authorization.window_end)
    if start < pd.Timestamp(HISTORY_END) or end <= start:
        raise ExecutionShellError(
            f"forward-read window ({authorization.window_start}, {authorization.window_end}] "
            f"must start at or after {HISTORY_END} and end after it starts"
        )
    return end


@dataclass(frozen=True)
class LoadReport:
    symbol: str
    ohlcv_rows: int
    funding_rows: int
    truncated_to: str
    funding_gap_hours_in_window: float
    basis_rows: int = 0          # 门 6 条件变量按需装载的 basis 行数（0 = 未装载）


@dataclass
class SymbolData:
    symbol: str
    ohlcv: pd.DataFrame          # 1h bars, DatetimeIndex dt, cols open/high/low/close/volume
    funding: pd.DataFrame        # 8h settlements, DatetimeIndex, col rate
    gap_intervals: list[tuple[pd.Timestamp, pd.Timestamp]]
    # 门 6 条件变量用的 basis（1h，含 mark_basis_bps）。**只按需装载**：仅当规格
    # 声明了 basis 类条件变量时才读盘--它不参与任何入场判定，不装载时为 None。
    basis: pd.DataFrame | None = None


def _sym_dir(symbol: str) -> Path:
    d = PERP_OKX_DIR / f"{symbol}-USDT-SWAP"
    if not d.is_dir():
        raise ExecutionShellError(f"no data directory for {symbol}: {d}")
    return d


def _load_known_gaps(symbol: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    path = _sym_dir(symbol) / "funding_known_gaps.json"
    if not path.exists():
        return []
    doc = json.loads(path.read_text(encoding="utf-8"))
    out = []
    for g in doc.get("gaps", []):
        out.append((pd.Timestamp(g["after"]), pd.Timestamp(g["before"])))
    return out


def load_symbol(
    symbol: str,
    as_of: str,
    *,
    require_funding: bool,
    require_basis: bool = False,
    forward_read: ForwardReadAuthorization | None = None,
) -> tuple[SymbolData, LoadReport]:
    """按 as_of 截断装载单币 1h OHLCV（与可选 funding）。

    截断在装载层完成：信号引擎与回测器永远看不到 as_of 之后的数据，
    未来追加 bar 不改变既有逻辑结果（A 股 --as-of 纪律的 crypto 版）。

    `forward_read`（2026-09-28）：越过 HISTORY_END 的 as_of 只在给了验证窗口许可证、
    且 as_of 不晚于许可证的 window_end 时放行；其余一律照旧拒绝。
    """
    if symbol not in AUDIT_PASSED_SYMBOLS:
        raise ExecutionShellError(
            f"symbol {symbol} outside audit-passed pool (CRYPTO_DATA_AUDIT_BATCH0 §2)"
        )
    if pd.Timestamp(as_of) > pd.Timestamp(HISTORY_END) and (
        forward_read is None or pd.Timestamp(as_of) > forward_read_ceiling(forward_read)
    ):
        raise ExecutionShellError(
            f"as_of {as_of} invades forward-only zone (>{HISTORY_END})"
        )

    import pyarrow.parquet as pq

    cutoff = pd.Timestamp(as_of)

    ohlcv = pq.read_table(_sym_dir(symbol) / "ohlcv_1h.parquet").to_pandas()
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise ExecutionShellError(f"{symbol}: ohlcv_1h.parquet has no DatetimeIndex")
    ohlcv = ohlcv[ohlcv.index <= cutoff]

    if require_funding:
        funding = pq.read_table(_sym_dir(symbol) / "funding.parquet").to_pandas()
        if not isinstance(funding.index, pd.DatetimeIndex):
            raise ExecutionShellError(f"{symbol}: funding.parquet has no DatetimeIndex")
        funding = funding[funding.index <= cutoff][["rate"]]
    else:
        funding = pd.DataFrame(columns=["rate"])

    basis: pd.DataFrame | None = None
    if require_basis:
        bpath = _sym_dir(symbol) / "basis_1h.parquet"
        if not bpath.exists():
            raise ExecutionShellError(
                f"{symbol}: basis_1h.parquet required by a declared gate-6 condition "
                "variable but missing (fail-closed; do not silently drop the check)"
            )
        basis = pq.read_table(bpath).to_pandas()
        if not isinstance(basis.index, pd.DatetimeIndex):
            raise ExecutionShellError(f"{symbol}: basis_1h.parquet has no DatetimeIndex")
        basis = basis[basis.index <= cutoff]

    gaps = _load_known_gaps(symbol)
    gaps_in_window = [
        (max(gs, ohlcv.index.min()), min(ge, ohlcv.index.max()))
        for gs, ge in gaps
        if gs < ohlcv.index.max() and ge > ohlcv.index.min()
    ]
    gap_hours = sum(max((ge - gs).total_seconds() / 3600.0, 0.0) for gs, ge in gaps_in_window)

    report = LoadReport(
        symbol=symbol,
        ohlcv_rows=len(ohlcv),
        funding_rows=len(funding),
        truncated_to=str(cutoff),
        funding_gap_hours_in_window=round(gap_hours, 1),
        basis_rows=0 if basis is None else len(basis),
    )
    return SymbolData(symbol, ohlcv, funding, gaps_in_window, basis), report


def in_funding_gap(ts: pd.Timestamp, gaps: list[tuple[pd.Timestamp, pd.Timestamp]]) -> bool:
    return any(gs < ts < ge for gs, ge in gaps)


# ————————————————————————————————————————————
# 信号引擎：声明式规则 → 事件序列。
# v1 只实现 funding_extreme_reversion 这一族的参数化模板（批次 1 前的 MVP）：
# 矿机输出的 entry_rule/exit_rule 必须能映射到该模板，映射不了就拒绝——
# 不做自由代码解释（提案 §2.1：LLM 不写回测代码）。
# ————————————————————————————————————————————


def condition_percentile_series(data: SymbolData, var: str) -> pd.Series:
    """声明式条件变量 -> **expanding 分位 ∈ [0,1]** 序列（1h 索引）。

    门 6 形状 2/3/4 的自变量（`candidate_spec_v2.CONDITION_VARS` 是闭集）。

    三条口径，逐条都是有意的：

    1. **无前视**：分位用 `expanding().rank(pct=True)`--t 时刻的分位只由 <=t 的
       样本决定，与 `_rolling_extreme_z` 的 expanding 均值/方差同一纪律。用固定
       全样本分位（`rank(pct=True)` 不加 expanding）会把未来分布泄回过去，
       是最容易犯又最难看出的前视。
    2. **换算成分位而不用原始值**：三个变量量纲互不可比（bps / 标准差 / ADX 点数），
       换算后阈值档 {0.3,0.5,0.7} 对三者含义一致，且矿机不需要知道任何品种的
       原始量级就能声明机制--否则它必然要去猜「BTC 的基差多少 bps 算高」，
       那是在回测上试参数。
    3. **热身期 fail-closed**：`min_periods=30 天`，不足则该点为 NaN -> 事件的
       condition_var 为 None -> 门 6 直接少这几行（不足则报样本太薄出局），
       绝不用「暂且给 0.5」把热身期涂绿。
    """
    ohlcv = data.ohlcv
    min_periods = 24 * 30  # 30 天热身；不足即 NaN，宁缺勿补

    if var == "realized_vol_24h":
        raw = np.log(ohlcv["close"] / ohlcv["close"].shift(1)).rolling(24).std()
    elif var == "adx_14":
        from quantbox.indicators import adx as _adx

        raw = _adx(ohlcv, 14)
    elif var == "abs_mark_basis_bps":
        if data.basis is None or data.basis.empty:
            raise ExecutionShellError(
                f"{data.symbol}: condition variable {var!r} needs basis_1h but it was "
                "not loaded (require_basis) - fail-closed"
            )
        if "mark_basis_bps" not in data.basis.columns:
            raise ExecutionShellError(
                f"{data.symbol}: basis_1h.parquet lacks mark_basis_bps column"
            )
        aligned = data.basis["mark_basis_bps"].reindex(ohlcv.index)
        raw = aligned.abs().rolling(24).mean()
    else:
        raise ExecutionShellError(
            f"condition variable {var!r} not implemented in the execution shell "
            "(candidate_spec_v2.CONDITION_VARS is the closed registry)"
        )

    return raw.expanding(min_periods=min_periods).rank(pct=True)


def _attach_condition(
    events: list[SignalEvent],
    data: SymbolData,
    *,
    var: str,
    tier: float | None,
) -> None:
    """给事件挂上入场时刻的条件变量分位与 regime 布尔（就地修改）。

    取值时刻 = **入场 bar**（`entry_ts`），不是出场，也不是信号确认后的任何
    时点：机制声明说的是「什么条件下这笔交易该更赚」，那个条件必须在下单当时
    就已知。用出场时刻取值 = 用交易结果反过来定义条件，是最隐蔽的一种前视。
    """
    series = condition_percentile_series(data, var)
    for e in events:
        if e.entry_ts not in series.index:
            continue
        val = series.loc[e.entry_ts]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            continue  # 热身期：留 None，门 6 少这一行（不涂绿）
        e.condition_pct = float(val)
        if tier is not None:
            e.regime_flag = bool(float(val) > tier)


def _basket_condition_fields(
    ev: "BasketEvent",
    cond_series: dict[str, pd.Series],
    tier: float | None,
) -> dict[str, Any]:
    """篮子的门 6 条件变量 = 入场时刻**各腿分位的均值**（缺一腿即整篮无效）。

    缺一腿就整篮判无效（而不是拿剩下几腿凑一个均值）：篮子是一个整体持仓，
    用不完整的腿集算出的「条件」不是这一篮真实开仓时的条件，那是个编出来的数。
    宁可这一篮不进门 6（少一行），不要给它一个近似值。
    """
    if not cond_series:
        return {"condition_var": None, "regime_var": None}
    vals: list[float] = []
    for leg in ev.legs:
        s = cond_series.get(leg.symbol)
        if s is None or ev.entry_ts not in s.index:
            return {"condition_var": None, "regime_var": None}
        v = s.loc[ev.entry_ts]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return {"condition_var": None, "regime_var": None}
        vals.append(float(v))
    mean_pct = sum(vals) / len(vals)
    return {
        "condition_var": round(mean_pct, 4),
        "regime_var": (bool(mean_pct > tier) if tier is not None else None),
    }


def declared_condition(spec: dict[str, Any]) -> tuple[str | None, float | None]:
    """从规格里取出门 6 声明的 (条件变量, 阈值档)。形状 1 -> (None, None)。"""
    fp = spec.get("falsifiable_prediction") or {}
    params = fp.get("parameters") or {}
    var = params.get("var")
    tier = params.get("threshold_tier")
    return (var, float(tier) if tier is not None else None)


@dataclass
class SignalEvent:
    symbol: str
    entry_ts: pd.Timestamp      # 信号确认后的第一根可交易 bar 开盘（下一根 1h open）
    direction: int              # +1 / -1
    entry_price: float
    exit_ts: pd.Timestamp | None = None
    exit_price: float | None = None
    exit_reason: str = ""
    funding_paid: float = 0.0   # 持仓期间累计 funding（含杠杆前的每单位费率）
    entry_z: float | None = None  # 入场时刻的累计 funding 极端度 z（层②门 6 交互项的自变量）
    skipped_gap: bool = False   # 信号落在空洞内被剔除（fail-closed 语义）
    # 门 6 形状 2/3/4：入场时刻声明条件变量的 expanding 分位，与其 regime 布尔。
    # 只用于机制检验，**不参与任何入场/出场判定**（否则就是换了个信号家族）。
    condition_pct: float | None = None
    regime_flag: bool | None = None


def _rolling_extreme_z(funding: pd.DataFrame, window: int, k: int) -> pd.Series:
    """过去 window 期 funding 的累计和，相对自身 expanding 历史分布的极端度。

    仅用 <=t 的历史（expanding min_period 之后逐期扩展）——无前视。
    z>0 表示正 funding 极端正（多头拥挤），z<0 表示负极端。
    """
    cum = funding["rate"].rolling(window).sum()
    mean = cum.expanding(min_periods=window * 4).mean()
    std = cum.expanding(min_periods=window * 4).std()
    return (cum - mean) / std


def generate_funding_reversion_signals(
    data: SymbolData,
    *,
    k_periods: int,
    z_threshold: float,
    z_neutral: float,
    max_hold_hours: int,
    leverage: float,
) -> list[SignalEvent]:
    """funding 极端反转模板：连续 k 期同向累计 funding 进入历史极端 → 反向开仓。

    出场：z 回落至 |z|<z_neutral 或 max_hold_hours 时间止损。
    信号确认时刻 = funding 结算时刻；入场 = 下一根 1h bar 开盘（结算信息已公开，
    开盘可成交——与实时雷达同一语义）。
    """
    if data.funding.empty:
        raise ExecutionShellError(f"{data.symbol}: funding required but empty")

    z = _rolling_extreme_z(data.funding, window=k_periods, k=k_periods)
    ohlcv = data.ohlcv

    events: list[SignalEvent] = []
    position: SignalEvent | None = None

    funding_ts = list(data.funding.index)
    for i, ts in enumerate(funding_ts):
        zi = z.loc[ts]
        if position is not None:
            # 出场检查优先：z 回中性带 → 下一根 bar 开盘平仓
            if not (isinstance(zi, float) and math.isnan(zi)) and abs(zi) < z_neutral:
                nxt = ohlcv.index.searchsorted(ts, side="right")
                if nxt < len(ohlcv):
                    position.exit_ts = ohlcv.index[nxt]
                    position.exit_price = float(ohlcv.iloc[nxt]["open"])
                    position.exit_reason = "z_neutral"
                    events.append(position)
                    position = None
                continue
            if ts - position.entry_ts >= pd.Timedelta(hours=max_hold_hours):
                bar = ohlcv.asof(ts)
                position.exit_ts = ts
                position.exit_price = float(bar["close"])
                position.exit_reason = "time_stop"
                events.append(position)
                position = None
            continue

        if isinstance(zi, float) and math.isnan(zi):
            continue
        # 入场条件：|z| 越过阈值，方向与 funding 极端相反（正极端 → 做空）
        if abs(zi) < z_threshold:
            continue
        if in_funding_gap(ts, data.gap_intervals):
            continue  # 空洞附近无可信 funding → fail-closed 剔除，不产生信号
        nxt = ohlcv.index.searchsorted(ts, side="right")
        if nxt >= len(ohlcv):
            continue
        bar = ohlcv.iloc[nxt]
        position = SignalEvent(
            symbol=data.symbol,
            entry_ts=ohlcv.index[nxt],
            direction=-1 if zi > 0 else 1,
            entry_price=float(bar["open"]),
            entry_z=float(zi),
        )

    if position is not None:  # 窗口结束时未平仓：按最后收盘价标记（诚实标注）
        position.exit_ts = ohlcv.index[-1]
        position.exit_price = float(ohlcv.iloc[-1]["close"])
        position.exit_reason = "window_end"
        events.append(position)

    return events


def _original_exit(
    event: SignalEvent, data: SymbolData
) -> tuple[pd.Timestamp, float] | None:
    """反事实辅助：在「无止损」世界里，事件按信号引擎原规则走完的退出点。

    从止损成交点之后继续原引擎的出场逻辑：z 回中性带（下一根 bar 开盘）或
    时间止损（原 entry + max_hold_hours 收盘）。funding 反转模板专用--
    通过 entry_z 与原 entry_ts 重算。窗口内找不到则返回 None（数据耗尽）。
    """
    if event.entry_z is None or data.funding.empty:
        return None
    ohlcv = data.ohlcv
    z = _rolling_extreme_z(data.funding, window=6, k=6)  # 与模板默认一致
    entry_pos = int(ohlcv.index.searchsorted(event.entry_ts))
    if entry_pos >= len(ohlcv):
        return None
    max_hold = pd.Timedelta(hours=72)
    funding_ts = [ts for ts in data.funding.index if ts > event.exit_ts]
    for ts in funding_ts:
        zi = z.loc[ts] if ts in z.index else float("nan")
        nxt = ohlcv.index.searchsorted(ts, side="right")
        if not (isinstance(zi, float) and math.isnan(zi)) and abs(zi) < 0.5:
            if nxt < len(ohlcv):
                return ohlcv.index[nxt], float(ohlcv.iloc[nxt]["open"])
        if ts - event.entry_ts >= max_hold:
            bar = ohlcv.asof(ts)
            return ts, float(bar["close"])
    # 都没触发：按窗口尾收盘
    return ohlcv.index[-1], float(ohlcv.iloc[-1]["close"])


def settle_funding(event: SignalEvent, data: SymbolData) -> float:
    """把持仓期间的 8h funding 结算累进事件（对手方收付，含方向符号）。

    反向持仓收 funding：做多正 funding 付费（-rate），做空正 funding 收费（+rate）。
    """
    if data.funding.empty:
        return 0.0
    mask = (data.funding.index > event.entry_ts) & (data.funding.index <= (event.exit_ts or data.ohlcv.index[-1]))
    rates = data.funding.loc[mask, "rate"]
    # 持仓方向与 funding 极端相反：极端正 funding 时做空（收 funding）
    return float(sum(-event.direction * r for r in rates))


# ————————————————————————————————————————————
# 止损执行层（提案 §3.3：止损是高杠杆的前置条件）。
# 语义沿用 look_004 / protective_stops 的冻结口径：
#   - 盘内插针触及止损价 -> 按止损价成交（stop_wick）；
#   - 开盘跳空越过止损价（但未越强平价）-> 按开盘价成交（stop_gap）；
#   - 开盘直接越过强平价 -> 真强平（gap_liquidation），按开盘价成交并计入
#     REJECT_LIQUIDATION——止损不是免死金牌。
# 声明了 stop_fraction 的规格，信号生成后必须过这一层；未声明 = 裸奔路径
# （层②门 3 会按放大冲击判死，见 v2_survival_gates）。
# ————————————————————————————————————————————


@dataclass(frozen=True)
class StopExecutionConfig:
    liquidation_buffer: float = 0.004  # 与 BacktestConfig 默认一致（OKX 档近似）


def apply_stop_execution(
    events: list[SignalEvent],
    symbol_data: SymbolData,
    *,
    leverage: float,
    stop_fraction: float,
    config: StopExecutionConfig | None = None,
) -> None:
    """就地执行止损：截断事件的持仓路径（entry 之后逐 bar 扫描）。

    在信号生成之后、funding 结算之前调用——截短 exit_ts 后 settle_funding
    自动只结算真实持仓期内的费率。
    """
    config = config or StopExecutionConfig()
    if stop_fraction not in (0.5, 1.0):
        raise ExecutionShellError(
            f"stop_fraction {stop_fraction} outside structural tiers "
            "(0.5/1.0 only, no grid search - proposal §2.2 gate 3)"
        )
    liq_dist = 1.0 / leverage - config.liquidation_buffer
    if liq_dist <= 0:
        raise ExecutionShellError(
            f"leverage {leverage} leaves no liquidation distance"
        )
    stop_dist = stop_fraction * liq_dist
    ohlcv = symbol_data.ohlcv

    for e in events:
        if e.exit_ts is None or e.entry_price <= 0:
            continue
        start = int(ohlcv.index.searchsorted(e.entry_ts))
        end = int(ohlcv.index.searchsorted(e.exit_ts))
        if e.direction > 0:
            stop_price = e.entry_price * (1.0 - stop_dist)
            liq_price = e.entry_price * (1.0 - liq_dist)
            for i in range(start, end + 1):
                bar = ohlcv.iloc[i]
                op, lo = float(bar["open"]), float(bar["low"])
                if op <= liq_price:
                    e.exit_ts, e.exit_price = ohlcv.index[i], op
                    e.exit_reason = "gap_liquidation"
                    break
                if op <= stop_price:
                    e.exit_ts, e.exit_price = ohlcv.index[i], op
                    e.exit_reason = "stop_gap"
                    break
                if lo <= stop_price:
                    e.exit_ts, e.exit_price = ohlcv.index[i], stop_price
                    e.exit_reason = "stop_wick"
                    break
        else:
            stop_price = e.entry_price * (1.0 + stop_dist)
            liq_price = e.entry_price * (1.0 + liq_dist)
            for i in range(start, end + 1):
                bar = ohlcv.iloc[i]
                op, hi = float(bar["open"]), float(bar["high"])
                if op >= liq_price:
                    e.exit_ts, e.exit_price = ohlcv.index[i], op
                    e.exit_reason = "gap_liquidation"
                    break
                if op >= stop_price:
                    e.exit_ts, e.exit_price = ohlcv.index[i], op
                    e.exit_reason = "stop_gap"
                    break
                if hi >= stop_price:
                    e.exit_ts, e.exit_price = ohlcv.index[i], stop_price
                    e.exit_reason = "stop_wick"
                    break


def apply_unstopped_liquidation_execution(
    events: list[SignalEvent],
    symbol_data: SymbolData,
    *,
    leverage: float,
    liquidation_buffer: float = 0.004,
) -> None:
    """给无止损固定持有事件执行真实路径强平；M1 不靠期末价掩盖盘中爆仓。"""
    liq_dist = 1.0 / leverage - liquidation_buffer
    if liq_dist <= 0:
        raise ExecutionShellError(
            f"leverage {leverage} leaves no liquidation distance"
        )
    ohlcv = symbol_data.ohlcv
    for event in events:
        if event.exit_ts is None or event.entry_price <= 0:
            continue
        start = int(ohlcv.index.searchsorted(event.entry_ts))
        end = int(ohlcv.index.searchsorted(event.exit_ts))
        if start >= len(ohlcv) or end >= len(ohlcv):
            raise ExecutionShellError(
                f"{event.symbol}: liquidation scan falls outside loaded OHLCV"
            )
        if event.direction > 0:
            liq_price = event.entry_price * (1.0 - liq_dist)
            for i in range(start, end + 1):
                bar = ohlcv.iloc[i]
                if float(bar["open"]) <= liq_price:
                    event.exit_ts = ohlcv.index[i]
                    event.exit_price = float(bar["open"])
                    event.exit_reason = "gap_liquidation"
                    break
                if float(bar["low"]) <= liq_price:
                    event.exit_ts = ohlcv.index[i]
                    event.exit_price = liq_price
                    event.exit_reason = "wick_liquidation"
                    break
        else:
            liq_price = event.entry_price * (1.0 + liq_dist)
            for i in range(start, end + 1):
                bar = ohlcv.iloc[i]
                if float(bar["open"]) >= liq_price:
                    event.exit_ts = ohlcv.index[i]
                    event.exit_price = float(bar["open"])
                    event.exit_reason = "gap_liquidation"
                    break
                if float(bar["high"]) >= liq_price:
                    event.exit_ts = ohlcv.index[i]
                    event.exit_price = liq_price
                    event.exit_reason = "wick_liquidation"
                    break


def m1_signal_rows_to_events(
    symbol: str,
    rows: pd.DataFrame,
    data: SymbolData,
    *,
    leverage: float,
) -> list[SignalEvent]:
    """把 M1 的零收益信号时点映射到统一执行事件，并结算真实路径强平/funding。"""
    events: list[SignalEvent] = []
    for _decision_ts, row in rows.iterrows():
        entry_ts = pd.Timestamp(row["entry_bar_open_ts"])
        exit_ts = pd.Timestamp(row["exit_bar_open_ts"])
        entry_pos = int(data.ohlcv.index.searchsorted(entry_ts))
        exit_pos = int(data.ohlcv.index.searchsorted(exit_ts))
        if (
            entry_pos >= len(data.ohlcv)
            or exit_pos >= len(data.ohlcv)
            or data.ohlcv.index[entry_pos] != entry_ts
            or data.ohlcv.index[exit_pos] != exit_ts
        ):
            raise ExecutionShellError(
                f"{symbol}: M1 entry/exit bar missing at {entry_ts}/{exit_ts}"
            )
        events.append(SignalEvent(
            symbol=symbol,
            entry_ts=entry_ts,
            direction=int(row["direction"]),
            entry_price=float(data.ohlcv.iloc[entry_pos]["open"]),
            exit_ts=exit_ts,
            exit_price=float(data.ohlcv.iloc[exit_pos]["open"]),
            exit_reason="fixed_24h",
            condition_pct=float(row["oi_contraction_prior_pct"]),
        ))
    apply_unstopped_liquidation_execution(events, data, leverage=leverage)
    for event in events:
        event.funding_paid = settle_funding(event, data)
    return events


def m2_signal_rows_to_events(
    symbol: str,
    rows: pd.DataFrame,
    data: SymbolData,
    *,
    leverage: float,
) -> list[SignalEvent]:
    """把 M2 点时信号映射到固定 8h 执行事件；正式/无 OI 反事实共用。"""
    events: list[SignalEvent] = []
    for _decision_ts, row in rows.iterrows():
        entry_ts = pd.Timestamp(row["entry_bar_open_ts"])
        exit_ts = pd.Timestamp(row["exit_bar_open_ts"])
        entry_pos = int(data.ohlcv.index.searchsorted(entry_ts))
        exit_pos = int(data.ohlcv.index.searchsorted(exit_ts))
        if (
            entry_pos >= len(data.ohlcv)
            or exit_pos >= len(data.ohlcv)
            or data.ohlcv.index[entry_pos] != entry_ts
            or data.ohlcv.index[exit_pos] != exit_ts
        ):
            raise ExecutionShellError(
                f"{symbol}: M2 entry/exit bar missing at {entry_ts}/{exit_ts}"
            )
        events.append(SignalEvent(
            symbol=symbol,
            entry_ts=entry_ts,
            direction=int(row["direction"]),
            entry_price=float(data.ohlcv.iloc[entry_pos]["open"]),
            exit_ts=exit_ts,
            exit_price=float(data.ohlcv.iloc[exit_pos]["open"]),
            exit_reason="fixed_8h",
        ))
    apply_unstopped_liquidation_execution(events, data, leverage=leverage)
    for event in events:
        event.funding_paid = settle_funding(event, data)
    return events


@dataclass
class BacktestConfig:
    leverage: float = 5.0            # 5x 主力档（提案 §6.1 用户确认）
    taker_bps: float = 5.0
    slippage_bps: float = 5.0
    liquidation_buffer: float = 0.004  # 维持保证金率 0.4%（OKX 档近似）
    min_trades: int = 60              # 审计口径：独立事件 ≥60（提案层②门 5）
    # 成本模型 v3（2026-09-28）：逐币滑点（bps/边）替换 v2.27 档位表。空 = 历史口径。
    # 只由 `backtest_config_for_spec` 从规格声明的冻结实测快照填入，不是调参入口；
    # 用不可变 tuple 而不是 dict，配置才能按值比较、不会被共享可变默认值串改。
    slippage_overrides: tuple[tuple[str, float], ...] = ()


@dataclass
class BacktestResult:
    spec_id: str
    n_events: int
    avg_gross_return: float          # 单事件平均毛收益（相对本金，含杠杆）
    avg_net_return: float            # 扣 taker×2 + 滑点×2 + funding 后
    median_net_return: float
    positive_rate: float
    max_drawdown_on_margin: float    # 相对保证金口径的最大回撤
    liquidation_events: int          # 强平 = 硬 REJECT（look_004 门）
    edge_over_cost_ratio: float      # 毛edge/总成本（提案层②门 1：>=3）
    per_event: list[dict[str, Any]] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)


# —— 逐币滑点档（v2.27，用户 2026-08-18 裁定「成本口径可以改」）——
#
# 为什么要改：固定 5bps 施加到所有币，而截面模板**专挑最被拉伸的币**，那正是盘口
# 最薄的标的与时刻 —— 对该族系统性低估成本（提案 §26 复核里自留的攻击面）。
# 反方向同样成立：BTC/ETH 那几条腿的真实 taker 滑点明显低于 5bps。
#
# 三条口径，每条都是为了让它是「口径纠错」而不是「让候选过关的旋钮」：
# ① **锚定**：池子里的中位币档位恰好是 5.0bps（不动）。所以这是**重新分配**，
#    不是全体打折。deep 只有 BTC/ETH 两个，thin 有 4 个。
# ② **只给档位不给自由数值**（与截面模板「结构档位」同一纪律）。自由滑点值 =
#    可以逐币微调直到过门，那是拟合成本假设。
# ③ **双向**：大盘降到 2.5，薄盘升到 10。只往有利方向调是作弊。
#
# 阈值用**绝对**成交额而不是相对池子的分位：相对分位会让「往池子里加一个币」改变
# 其它币的档位（扩池时刚踩过的同一类隐性耦合）。绝对阈值下档位只由该币自己决定。
# 依据 = 长窗口（2022-02-27~2025-09-06）内小时美元成交额**中位数**，实测见
# CRYPTO_DATA_AUDIT_BATCH0.md §8。
#
# **诚实边界**：语料只有 1h OHLCV，没有逐笔也没有盘口全史，所以任何逐币滑点都是
# **代理量**，不是实测冲击成本。档位刻意做粗（3 档），就是不假装精度。
SLIPPAGE_TIER_BPS = {"deep": 2.5, "normal": 5.0, "thin": 10.0}
SLIPPAGE_TIER_DEEP_MUSD_PER_HOUR = 20.0   # 中位小时成交额 >= 此值 -> deep
SLIPPAGE_TIER_THIN_MUSD_PER_HOUR = 1.0    # 中位小时成交额 < 此值 -> thin
# 冻结的逐币档位。**加币时必须同步**（有守卫测试钉住它恰好覆盖白名单），
# 且新币的档位应由上面两个阈值算出来，不是手填。
SYMBOL_SLIPPAGE_TIER = {
    "BTC": "deep", "ETH": "deep",
    "AAVE": "normal", "ADA": "normal", "ARB": "normal", "AVAX": "normal",
    "BCH": "normal", "BNB": "normal", "CRV": "normal", "DOGE": "normal",
    "DOT": "normal", "ETC": "normal", "FIL": "normal", "HYPE": "normal",
    "KAITO": "normal", "LINK": "normal", "LTC": "normal", "NEAR": "normal",
    "PEPE": "normal", "SHIB": "normal", "SOL": "normal", "SUI": "normal",
    "UNI": "normal", "WLD": "normal", "XRP": "normal",
    "HMSTR": "thin", "PARTI": "thin", "VIRTUAL": "thin", "XLM": "thin",
}


def slippage_bps_for(symbol: str | None, config: BacktestConfig) -> float:
    """该币的滑点档（bps）。symbol 为 None 时退回配置里的平档值。

    未登记的币 **fail-closed 取最薄档**而不是中间档：白名单加币时忘了同步档位表，
    后果应当是成本被高估（候选更难过门），不能是被低估（候选凭空变好看）。
    """
    if symbol is None:
        return config.slippage_bps
    if config.slippage_overrides:
        # 实测快照必须给每条腿定价（规格闸已验）；漏币不回落到任何档位，否则
        # 两套成本口径会在同一次评估里混用。
        for priced, bps in config.slippage_overrides:
            if priced == symbol:
                return bps
        raise ExecutionShellError(f"{symbol} is not priced by the declared cost snapshot")
    tier = SYMBOL_SLIPPAGE_TIER.get(symbol)
    if tier is None:
        return SLIPPAGE_TIER_BPS["thin"]
    return SLIPPAGE_TIER_BPS[tier]


def backtest_config_for_spec(spec: dict[str, Any]) -> BacktestConfig:
    """规格声明的成本口径。未声明 `cost_assumption.model` = 历史冻结口径（逐位不变）。"""
    cost = spec.get("cost_assumption")
    if not isinstance(cost, dict) or cost.get("model") is None:
        return BacktestConfig()
    from quantbox.research.cost_model_v3 import MODEL_ID, backtest_config_kwargs

    if cost.get("model") != MODEL_ID:
        raise ExecutionShellError(f"unknown cost model {cost.get('model')!r}")
    return BacktestConfig(**backtest_config_kwargs(cost))


def resolve_backtest_config(
    spec: dict[str, Any], config: BacktestConfig | None
) -> BacktestConfig:
    """调用方给的配置 vs 规格声明的成本口径。

    历史规格照旧：给了就用、没给用默认。声明了实测快照的规格：没给就从快照建；
    给了必须与快照建出的**逐字段相等**--否则一个显式配置就能悄悄换掉声明过的
    成本口径，而审计制品里仍写着那个快照。
    """
    declared = backtest_config_for_spec(spec)
    if config is None:
        return declared
    if declared.slippage_overrides and config != declared:
        raise ExecutionShellError(
            "spec declares a measured cost snapshot; an explicit backtest_config that "
            "differs from it would silently change the declared cost basis"
        )
    return config


def describe_cost_model(spec: dict[str, Any]) -> dict[str, Any]:
    """审计制品里的成本口径披露（只看规格声明，零计算）。"""
    cost = spec.get("cost_assumption")
    model = cost.get("model") if isinstance(cost, dict) else None
    if model is None:
        return {"model": "frozen_tiers_v2.27", "snapshot_id": None, "snapshot_sha256": None}
    return {
        "model": model,
        "snapshot_id": cost.get("snapshot_id"),
        "snapshot_sha256": cost.get("snapshot_sha256"),
    }


def _avg_realized_cost(
    per_event: list[dict[str, Any]], leverage: float, config: BacktestConfig
) -> float:
    """门 1 的分母 = **逐事件实际扣掉的成本**的均值（取正值）。

    直接读 `cost_margin_ret` 而不是重算，是为了让门 1 与结算**物理上同源**：
    逐币档位下不同事件的成本不同，任何"重算一个代表值"的做法都会与实际扣的钱
    产生偏差，而门 1 正是拿它做分母判生死的。
    """
    if not per_event:
        return round_trip_cost(leverage, config)
    return sum(abs(float(p["cost_margin_ret"])) for p in per_event) / len(per_event)


def round_trip_cost(
    leverage: float, config: BacktestConfig, symbol: str | None = None
) -> float:
    """单事件往返成本（保证金口径）：taker + 滑点各一进一出，按杠杆放大。

    `symbol` 给了就用该币的滑点档（见 `slippage_bps_for`）；不给则用平档值
    —— 后者只保留给「没有单一标的」的聚合场景，篮子的正确做法是逐腿算再取均值
    （见 `basket_round_trip_cost`），不是拿平档值糊过去。
    """
    slip = slippage_bps_for(symbol, config)
    return 2.0 * (config.taker_bps + slip) / 10_000.0 * leverage


def basket_round_trip_cost(
    symbols: list[str], leverage: float, config: BacktestConfig
) -> float:
    """篮子往返成本 = 各腿成本的**均值**（= 按名义加权，各腿名义相等）。

    保持「成本不随腿数放大」这条不变式：总名义恒为 leverage x 保证金，等分到
    2k 条腿，所以组合成本是各腿满杠杆成本的均值（与 `settle_basket` 对毛收益
    取均值同一个算术）。逐币档位下各腿成本不再相同，均值才是对的聚合。
    """
    if not symbols:
        raise ExecutionShellError("basket cost needs at least one leg symbol")
    return sum(round_trip_cost(leverage, config, s) for s in symbols) / len(symbols)


@dataclass(frozen=True)
class EventPnL:
    """单事件保证金口径损益分解。net = gross + funding - cost。"""

    gross_margin_ret: float
    funding_margin_ret: float
    cost_margin_ret: float
    net_margin_ret: float
    liquidated: bool


def settle_event(
    event: SignalEvent,
    data: SymbolData,
    leverage: float,
    config: BacktestConfig,
) -> EventPnL:
    """单事件结算的唯一公式来源：回测器与层②门 6/7 共用，禁止各自另算。

    强平判定（逐仓近似）：保证金口径逆向亏损触及 1 - leverage*buffer 即强平
    （look_004 的 REJECT_LIQUIDATION 语义）。
    """
    price_ret = (event.exit_price - event.entry_price) / event.entry_price
    gross = price_ret * event.direction * leverage
    funding_component = event.funding_paid * leverage
    cost = round_trip_cost(leverage, config, event.symbol)
    net = gross + funding_component - cost

    adverse = max(0.0, -min(price_ret * event.direction, 0.0)) * leverage
    liquidated = adverse >= 1.0 - leverage * config.liquidation_buffer

    return EventPnL(
        gross_margin_ret=round(gross, 6),
        funding_margin_ret=round(funding_component, 6),
        cost_margin_ret=round(-cost, 6),
        net_margin_ret=round(net, 6),
        liquidated=liquidated,
    )


@dataclass
class PreparedBacktest:
    """run_backtest 与层②门 6/7 共享的中间产物（同一条装载->信号路径）。"""

    events: list[SignalEvent]
    symbol_data: dict[str, SymbolData]  # 已按回测窗口过滤
    load_reports: list[LoadReport]
    leverage: float
    # 截面模板产出的篮子事件（单币模板下为空）。样本单位是篮子而不是腿。
    baskets: list[BasketEvent] = field(default_factory=list)
    # 信号层的零收益审计（M1 使用）；不参与结算，只随正式制品披露输入计数。
    preparation_audit: dict[str, Any] = field(default_factory=dict)
    # 门 6 专用反事实事件（M2 = 只移除 oi24>0 后的完整策略事件序列）。
    mechanism_events: list[SignalEvent] = field(default_factory=list)


def spec_data_requirements(spec: dict[str, Any]) -> dict[str, bool]:
    """评估 `spec` 除 ohlcv 外还要装哪些文件（壳与验证 runner 的语料检查共用一个判据）。"""
    cond_var, _ = declared_condition(spec)
    return {
        "funding": evaluation_consumes_funding(spec),
        "basis": spec["hunting_ground"] == "cross_sectional_structure" or (
            cond_var is not None
            and CONDITION_VARS.get(cond_var, {}).get("data") == "basis_1h"
        ),
    }


def prepare_backtest_inputs(spec: dict[str, Any], *, as_of: str) -> PreparedBacktest:
    """规格 -> 装载（as_of 截断）-> 信号 -> funding 结算。fail-closed。

    抽出为独立入口的原因：层②门 6/7（v2_layer2_gates）必须在**同一份**事件与
    数据上检验，不允许第二条装载路径算出第二个"真相"。
    """
    errors = validate_candidate_spec(spec)
    if errors:
        raise CandidateSpecError("; ".join(errors))
    return _prepare_inputs(
        spec, as_of=as_of, window=spec["backtest_window"], forward_read=None
    )


def prepare_validation_window_inputs(
    spec: dict[str, Any],
    *,
    forward_read: ForwardReadAuthorization,
) -> tuple[PreparedBacktest, dict[str, Any]]:
    """验证通道 v1：冻结规格从发现期起点**连续**跑到 window_end，只留窗内入场的事件。

    为什么连续跑而不是只跑窗口：各模板的热身与 expanding 归一化都从装载的第一根
    bar 重新开始（basis z / 波动 z 热身 60 天，funding z 至少 4k 期），只跑 90 天
    窗口既会丢掉大半个窗口，又会用一套和发现期不同的归一化。从发现期起点连续跑，
    正是"注册时就上线的同一个策略"在窗口里会做的事；网格相位、仓位占用也随之一致。

    归属规则：window_start < entry_ts <= window_end。入场在窗口前、平仓在窗口内的
    事件属于沙盒，不计入；到 window_end 仍未平仓的按壳原有 `window_end` 语义在最后
    收盘价标记并计入（与发现期窗口末端同一口径），数量在返回的归属审计里披露。

    同一条 `_prepare_inputs` 路径，不存在第二套装载或信号代码。
    """
    errors = validate_candidate_spec(spec)
    if errors:
        raise CandidateSpecError("; ".join(errors))
    if not spec_uses_validation_channel(spec):
        raise ExecutionShellError(
            "forward reads are only for specs that declare validation_channel_v1"
        )
    ceiling = forward_read_ceiling(forward_read)
    floor = pd.Timestamp(forward_read.window_start)
    data_start = str(spec["backtest_window"]["start"])
    if pd.Timestamp(data_start) >= floor:
        raise ExecutionShellError(
            "the frozen discovery window must start before the validation window"
        )
    prepared = _prepare_inputs(
        spec,
        as_of=forward_read.window_end,
        window={"start": data_start, "end": forward_read.window_end},
        forward_read=forward_read,
    )

    def _inside(ts: Any) -> bool:
        stamp = pd.Timestamp(ts)
        return bool(floor < stamp <= ceiling)

    generated = {"events": len(prepared.events), "baskets": len(prepared.baskets)}
    prepared.events = [e for e in prepared.events if _inside(e.entry_ts)]
    prepared.baskets = [b for b in prepared.baskets if _inside(b.entry_ts)]
    prepared.mechanism_events = [e for e in prepared.mechanism_events if _inside(e.entry_ts)]
    kept = prepared.baskets or prepared.events
    membership = {
        "rule": (
            "window_start < entry_ts <= window_end; signals run continuously from the "
            "frozen backtest_window.start"
        ),
        "data_start": data_start,
        "data_end": forward_read.window_end,
        "window_start": forward_read.window_start,
        "window_end": forward_read.window_end,
        "sample_unit": "basket" if prepared.baskets or generated["baskets"] else "event",
        "generated_over_data_span": generated,
        "in_window": len(kept),
        "open_at_window_end": sum(
            1 for item in kept if getattr(item, "exit_reason", "") == "window_end"
        ),
    }
    return prepared, membership


def _prepare_inputs(
    spec: dict[str, Any],
    *,
    as_of: str,
    window: dict[str, Any],
    forward_read: ForwardReadAuthorization | None,
) -> PreparedBacktest:
    """装载 -> 信号 -> funding 结算的唯一实现（调用方负责规格闸）。"""
    leverage = float(spec["entry_rule"].get("leverage", BacktestConfig().leverage))
    if leverage > 20:
        raise ExecutionShellError("leverage above hard cap 20x (proposal §3)")

    er = spec["entry_rule"]
    # 与规格闸的空洞校验共用同一判据（v2.16）：谁装 funding、谁的窗口就不许压
    # 空洞。两处若各自判断，就会出现「装了 funding 但没校验窗口」的静默 0 结算。
    needs_funding = evaluation_consumes_funding(spec)

    # 门 6 声明的条件变量（形状 2/3/4）。注意它**不进** data_inputs：条件变量
    # 不改变任何一笔成交，只作为机制检验的自变量；把它写进 data_inputs 会让
    # 「同一模板 + 不同条件变量」看起来像不同的信号家族。
    cond_var, cond_tier = declared_condition(spec)
    is_basket = spec["hunting_ground"] in BASKET_HUNTING_GROUNDS
    # basis 装载只属于模板二（它的排序键就是 basis）；模板三（异常波动截面）
    # 的排序键来自 ohlcv，装载 basis 属于浪费。门 6 声明 basis 类条件变量时
    # 任何模板都要装（fail-closed，见 load_symbol）。
    needs_basis = spec_data_requirements(spec)["basis"]
    # 注：**funding 是成本，不是可选项**（截面模板的信号输入里没有 funding，但
    # 永续持仓必然逐 8h 结算资金费）。这一条现在住在
    # `evaluation_consumes_funding` 里，与规格闸的空洞校验同一判据——v2.16 之前
    # 这里是本地写死 `needs_funding = True`、规格闸另按 data_inputs 判断，
    # 于是「装了 funding 却没校验窗口」，窗口压空洞时成本静默按 0 算。
    # 两处同源由 `test_funding_predicate_is_shared_by_gate_and_shell` 钉住。

    all_events: list[SignalEvent] = []
    load_reports: list[LoadReport] = []
    symbol_data: dict[str, SymbolData] = {}
    m1_build = None
    m2_build = None
    m3_build = None
    if spec["hunting_ground"] == "oi_deleveraging_reversal":
        m1_panel = load_m1_pit_panel(as_of=as_of, symbols=spec["symbols"])
        m1_build = build_m1_signal_frame(m1_panel, spec=spec)
    elif spec["hunting_ground"] == "oi_taker_flow_continuation":
        m2_panel = load_m2_pit_panel(as_of=as_of, symbols=spec["symbols"])
        m2_build = build_m2_signal_frame(m2_panel, spec=spec)
    elif spec["hunting_ground"] == "large_trader_tilt_sectional":
        m3_panel = load_m3_pit_panel(as_of=as_of, symbols=spec["symbols"])
        m3_build = build_m3_basket_frame(m3_panel, spec=spec)
    mechanism_events: list[SignalEvent] = []

    for sym in spec["symbols"]:
        load_kwargs: dict[str, Any] = {
            "require_funding": needs_funding, "require_basis": needs_basis,
        }
        # 只在验证窗口读取时才传许可证：历史路径的调用形状逐字不变（测试里的
        # 假 load_symbol 就是按这个形状写的）。
        if forward_read is not None:
            load_kwargs["forward_read"] = forward_read
        data, report = load_symbol(sym, as_of, **load_kwargs)
        load_reports.append(report)
        w = window
        data.ohlcv = data.ohlcv[
            (data.ohlcv.index >= pd.Timestamp(w["start"]))
            & (data.ohlcv.index <= pd.Timestamp(w["end"]))
        ]
        if needs_funding:
            data.funding = data.funding[
                (data.funding.index >= pd.Timestamp(w["start"]))
                & (data.funding.index <= pd.Timestamp(w["end"]))
            ]
        if needs_basis and data.basis is not None:
            data.basis = data.basis[
                (data.basis.index >= pd.Timestamp(w["start"]))
                & (data.basis.index <= pd.Timestamp(w["end"]))
            ]
        symbol_data[sym] = data
        if is_basket:
            continue  # 篮子模板要看齐全部币，信号在装载循环之后统一生成
        if spec["hunting_ground"] == "funding_extreme_reversion":
            events = generate_funding_reversion_signals(
                data,
                k_periods=int(er.get("k_periods", 6)),
                z_threshold=float(er.get("z_threshold", 2.0)),
                z_neutral=float(er.get("z_neutral", 0.5)),
                max_hold_hours=int(er.get("max_hold_hours", 72)),
                leverage=leverage,
            )
            stop_fraction = er.get("stop_fraction")
            if stop_fraction is not None:
                apply_stop_execution(
                    events, data,
                    leverage=leverage, stop_fraction=float(stop_fraction),
                )
            for e in events:
                e.funding_paid = settle_funding(e, data)
            if cond_var is not None:
                _attach_condition(events, data, var=cond_var, tier=cond_tier)
            all_events.extend(events)
        elif spec["hunting_ground"] == "oi_deleveraging_reversal":
            if m1_build is None:
                raise ExecutionShellError("M1 signal build missing")
            try:
                rows = m1_build.signals.xs(sym, level="ccy")
            except KeyError:
                rows = m1_build.signals.iloc[0:0]
            events = m1_signal_rows_to_events(
                sym, rows, data, leverage=leverage,
            )
            all_events.extend(events)
        elif spec["hunting_ground"] == "oi_taker_flow_continuation":
            if m2_build is None:
                raise ExecutionShellError("M2 signal build missing")
            try:
                rows = m2_build.signals.xs(sym, level="ccy")
            except KeyError:
                rows = m2_build.signals.iloc[0:0]
            try:
                without_oi_rows = m2_build.without_oi_growth_signals.xs(
                    sym, level="ccy"
                )
            except KeyError:
                without_oi_rows = m2_build.without_oi_growth_signals.iloc[0:0]
            all_events.extend(m2_signal_rows_to_events(
                sym, rows, data, leverage=leverage,
            ))
            mechanism_events.extend(m2_signal_rows_to_events(
                sym, without_oi_rows, data, leverage=leverage,
            ))
        else:
            raise ExecutionShellError(
                f"hunting_ground {spec['hunting_ground']!r} has no signal template yet "
                "(MVP: funding_extreme_reversion only; others land with their own templates)"
            )

    baskets: list[BasketEvent] = []
    if is_basket:
        # 显式分支（不写 else 兜底生成）：守卫测试
        # test_implemented_templates_match_the_execution_shell 要求每个已登记
        # 模板在壳里出现字面量，漏写分支 = 注册了但跑不了 = 白烧一次 N。
        if spec["hunting_ground"] == "cross_sectional_structure":
            baskets = generate_basis_dispersion_signals(
                symbol_data,
                rebalance_hours=int(er.get("rebalance_hours", 24)),
                basket_size=int(er.get("basket_size", 2)),
                entry_dispersion_pct=float(er.get("entry_dispersion_pct", 0.0) or 0.0),
            )
        elif spec["hunting_ground"] == "cross_sectional_abnormal_vol":
            baskets = generate_abnormal_vol_signals(
                symbol_data,
                rebalance_hours=int(er.get("rebalance_hours", 24)),
                basket_size=int(er.get("basket_size", 2)),
                entry_dispersion_pct=float(er.get("entry_dispersion_pct", 0.0) or 0.0),
            )
        elif spec["hunting_ground"] == "large_trader_tilt_sectional":
            if m3_build is None:
                raise ExecutionShellError("M3 signal build missing")
            baskets = m3_signal_rows_to_baskets(
                m3_build.basket_legs, symbol_data,
            )
        else:
            raise ExecutionShellError(
                f"basket hunting ground {spec['hunting_ground']!r} has no "
                "signal generator (registry and shell are out of sync)"
            )
        # 无条件调用：裸奔路径也要检测组合层强平并记录 MAE（见该函数 docstring）
        stop_fraction = er.get("stop_fraction")
        apply_basket_stop_execution(
            baskets, symbol_data,
            leverage=leverage,
            stop_fraction=float(stop_fraction) if stop_fraction is not None else None,
        )
        # funding 逐腿结算必须在止损截断**之后**：截短了持仓期，费率也该少结算
        for ev in baskets:
            for leg in ev.legs:
                proxy = SignalEvent(
                    symbol=leg.symbol, entry_ts=ev.entry_ts, direction=leg.direction,
                    entry_price=leg.entry_price, exit_ts=ev.exit_ts,
                    exit_price=leg.exit_price,
                )
                leg.funding_paid = settle_funding(proxy, symbol_data[leg.symbol])

    if not all_events and not baskets:
        raise ExecutionShellError(
            "no signal events generated (window/parameters produced nothing) - "
            "refuse to emit empty backtest"
        )
    return PreparedBacktest(
        all_events,
        symbol_data,
        load_reports,
        leverage,
        baskets=baskets,
        preparation_audit=(
            m1_build.audit if m1_build is not None
            else m2_build.audit if m2_build is not None
            else m3_build.audit if m3_build is not None
            else {}
        ),
        mechanism_events=mechanism_events,
    )


def _record_history_look(
    spec: dict[str, Any], *, as_of: str, prepared: PreparedBacktest
) -> None:
    """Append a look-log entry when this backtest reads the real corpus's history.

    Forward reads (as_of past HISTORY_END, only possible under a ForwardReadAuthorization)
    are recorded by the validation ledger before the read and are not duplicated; synthetic
    corpora (tests, pipeline calibration) are outside the real data tree and not recorded.
    """
    if pd.Timestamp(str(as_of)) > pd.Timestamp(HISTORY_END):
        return
    if not v2_look_log.corpus_is_real(PERP_OKX_DIR):
        return
    v2_look_log.record_look(
        spec=spec,
        trial_id=trial_id_for_spec(spec),
        as_of=str(as_of),
        n_candidate_events=len(prepared.baskets) if prepared.baskets else len(prepared.events),
        sample_unit="basket" if prepared.baskets else "event",
        corpus_root=PERP_OKX_DIR,
    )


def run_backtest(
    spec: dict[str, Any],
    *,
    as_of: str,
    config: BacktestConfig | None = None,
    prepared: PreparedBacktest | None = None,
) -> tuple[BacktestResult, list[LoadReport]]:
    """执行壳入口：规格 -> 装载 -> 信号 -> 结算。全部 fail-closed。

    `prepared` 可传入 prepare_backtest_inputs 的产物（层②门复用同一路径）；
    缺省时自行装载，行为与历史版本完全一致。

    真实语料上的历史回测在结算之前先写 look log（`v2_look_log`，2026-09-28）；
    写不进去就不回测。
    """
    if prepared is None:
        prepared = prepare_backtest_inputs(spec, as_of=as_of)
    # 装载在前：规格闸（含成本声明校验）先以 CandidateSpecError 拒掉坏规格。
    config = resolve_backtest_config(spec, config)
    # Look log (2026-09-28): recorded before any return exists; no record, no backtest.
    _record_history_look(spec, as_of=as_of, prepared=prepared)
    leverage = prepared.leverage

    per_event: list[dict[str, Any]] = []
    liq = 0

    # 篮子的门 6 条件变量：**各腿分位的均值**（v2.15）。
    # 不补这一段的后果实测过：篮子的 condition_var 恒 None -> 声明形状 2/3/4 的
    # 截面候选在门 6 拿到 0 行 -> 报「样本太薄」出局。那正是刚给 funding 模板修掉
    # 的「形状不可达」问题在篮子路径上重演一次（提案 §21.1）。
    # 取均值而不是取某一条腿：篮子是一个整体持仓，「这一篮是在什么条件下开的」
    # 只能由全篮的条件状态回答。
    basket_cond_var, basket_cond_tier = declared_condition(spec)
    cond_series: dict[str, pd.Series] = {}
    if prepared.baskets and basket_cond_var is not None:
        for sym, data in prepared.symbol_data.items():
            cond_series[sym] = condition_percentile_series(data, basket_cond_var)

    for ev in prepared.baskets:
        pnl = settle_basket(ev, prepared.symbol_data, leverage, config)
        if pnl.liquidated:
            liq += 1
        cond_vals = [
            l.rank_z for l in ev.legs if l.rank_z is not None  # noqa: E741
        ]
        per_event.append({
            # 篮子的 symbol 是聚合标签；逐腿身份在 legs 里（门 4 的暴露矩阵按腿展开）
            "symbol": f"BASKET_{len(ev.legs)}L",
            "legs": [{"symbol": l.symbol, "direction": l.direction} for l in ev.legs],  # noqa: E741
            "entry_ts": str(ev.entry_ts),
            "exit_ts": str(ev.exit_ts),
            "direction": 1,          # 篮子本身是市场中性的，方向对篮子无意义
            "gross_margin_ret": pnl.gross_margin_ret,
            "funding_margin_ret": pnl.funding_margin_ret,
            "cost_margin_ret": pnl.cost_margin_ret,
            "net_margin_ret": pnl.net_margin_ret,
            "counterfactual_net_margin_ret": None,
            "exit_reason": ev.exit_reason,
            "liquidated": pnl.liquidated,
            "worst_joint_adverse": ev.worst_joint_adverse,
            # 门 6 形状 1 的自变量：篮子的排序键强度 = 各腿 |rank z| 均值
            # （模板二 = |basis z| 张力；模板三 = |vol z| 异常波动度）
            "entry_abs_z": (
                round(ev.signal_strength, 4)
                if ev.signal_strength is not None
                else round(sum(abs(z) for z in cond_vals) / len(cond_vals), 4)
                if cond_vals else None
            ),
            **_basket_condition_fields(
                ev, cond_series, basket_cond_tier,
            ),
        })

    for e in prepared.events:
        if e.exit_price is None:
            continue
        pnl = settle_event(e, prepared.symbol_data[e.symbol], leverage, config)
        # 止损执行层判定的跳空强平（gap_liquidation）直接计入：它就是真强平，
        # 不依赖 settle_event 从价格反推（两层 config 的 buffer 可能不同）。
        liquidated = pnl.liquidated or e.exit_reason in {
            "gap_liquidation", "wick_liquidation",
        }
        if liquidated:
            liq += 1

        # 反事实分解（评审 Q3）：被止损打掉的事件，补算「若不止损、按信号引擎
        # 原退出规则走完」的净收益。门保持严格不变；该字段告诉矿机「怎么修」
        # 而不是只报「死了」--大多数反事实为正 = 止损档埋在品种噪声带内。
        counterfactual_net: float | None = None
        if e.exit_reason in ("stop_wick", "stop_gap"):
            orig = _original_exit(e, prepared.symbol_data[e.symbol])
            if orig is not None:
                orig_event = copy.copy(e)
                orig_event.exit_ts, orig_event.exit_price = orig
                orig_event.exit_reason = "counterfactual_no_stop"
                orig_event.funding_paid = settle_funding(
                    orig_event, prepared.symbol_data[e.symbol]
                )
                counterfactual_net = settle_event(
                    orig_event, prepared.symbol_data[e.symbol], leverage, config
                ).net_margin_ret

        per_event.append(
            {
                "symbol": e.symbol,
                "entry_ts": str(e.entry_ts),
                "exit_ts": str(e.exit_ts),
                "direction": e.direction,
                "gross_margin_ret": pnl.gross_margin_ret,
                "funding_margin_ret": pnl.funding_margin_ret,
                "cost_margin_ret": pnl.cost_margin_ret,
                "net_margin_ret": pnl.net_margin_ret,
                "counterfactual_net_margin_ret": (
                    round(counterfactual_net, 6) if counterfactual_net is not None else None
                ),
                "exit_reason": e.exit_reason,
                "liquidated": liquidated,
                "entry_abs_z": round(abs(e.entry_z), 4) if e.entry_z is not None else None,
                # 门 6 形状 2/3/4 的自变量（形状 1 下恒为 None）
                "condition_var": (
                    round(e.condition_pct, 4) if e.condition_pct is not None else None
                ),
                "regime_var": e.regime_flag,
            }
        )

    nets = [p["net_margin_ret"] for p in per_event]
    grosses = [p["gross_margin_ret"] + p["funding_margin_ret"] for p in per_event]

    equity = pd.Series(nets).cumsum()
    peak = equity.cummax()
    max_dd = float((peak - equity).max()) if len(equity) else 0.0

    avg_gross = sum(grosses) / len(grosses)
    avg_net = sum(nets) / len(nets)
    # 门 1 的分母必须与**逐事件实际结算**用的成本一致（v2.27 逐币档位起）。
    # 用平档值会造出第二个真相：结算按逐币扣、门 1 按平档比，于是同一个候选的
    # edge/cost 和它自己的 net 互相说不上话。
    cost_abs = _avg_realized_cost(per_event, leverage, config)

    blockers: list[str] = []
    if len(per_event) < config.min_trades:
        blockers.append(
            f"fewer_than_{config.min_trades}_independent_events({len(per_event)})"
        )
    if liq > 0:
        blockers.append("REJECT_LIQUIDATION")
    if cost_abs > 0 and avg_gross / cost_abs < 3.0:
        blockers.append(
            f"edge_over_cost_below_3x({avg_gross / cost_abs:.2f})"
        )

    result = BacktestResult(
        spec_id=spec["spec_id"],
        n_events=len(per_event),
        avg_gross_return=round(avg_gross, 6),
        avg_net_return=round(avg_net, 6),
        median_net_return=round(float(pd.Series(nets).median()), 6),
        positive_rate=round(sum(1 for n in nets if n > 0) / len(nets), 4),
        max_drawdown_on_margin=round(max_dd, 6),
        liquidation_events=liq,
        edge_over_cost_ratio=round(avg_gross / cost_abs, 2) if cost_abs else float("inf"),
        per_event=per_event,
        blockers=blockers,
    )
    return result, prepared.load_reports


def result_to_audit_json(
    spec: dict[str, Any],
    result: BacktestResult,
    load_reports: list[LoadReport],
    *,
    code_commit: str,
) -> dict[str, Any]:
    """审计制品（调用方落盘）。绑定规格 id、装载报告、结果与代码提交。"""
    return {
        "kind": "v2_execution_shell_backtest",
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec_id": spec["spec_id"],
        "hunting_ground": spec["hunting_ground"],
        "symbols": spec["symbols"],
        "backtest_window": spec["backtest_window"],
        "leverage": spec["entry_rule"].get("leverage"),
        "stop_fraction": spec["entry_rule"].get("stop_fraction"),
        "code_commit": code_commit,
        "load_reports": [r.__dict__ for r in load_reports],
        "summary": {
            "n_events": result.n_events,
            "avg_gross_margin_ret": result.avg_gross_return,
            "avg_net_margin_ret": result.avg_net_return,
            "median_net_margin_ret": result.median_net_return,
            "positive_rate": result.positive_rate,
            "max_drawdown_on_margin": result.max_drawdown_on_margin,
            "liquidation_events": result.liquidation_events,
            "edge_over_cost_ratio": result.edge_over_cost_ratio,
        },
        "blockers": result.blockers,
        "per_event": result.per_event,
        "eligible_for_parameter_selection": False,
        "eligible_for_validation": False,
        "eligible_for_holdout": False,
        "eligible_for_promotion": False,
    }


def backtest_funding_reversion_smoke() -> tuple[BacktestResult, list[LoadReport]]:
    """批次 0/1 冒烟入口：trial 规格（BTC/ETH/SOL，段A 窗口）跑真实本地数据。"""
    from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK

    spec = copy.deepcopy(TRIAL_SPEC_OK)
    return run_backtest(spec, as_of=HISTORY_END)


# ————————————————————————————————————————————
# 猎场 2 模板：跨币 basis 张力截面（v2.15）
#
# 为什么是这块地（两批实测指路，提案 §22.1）：批次 1/2 共 5 个真实回测里，
# 门 7 全部触发--funding 极端度**作为择时信号**在 k 2~6 / z 2.0~4.0 下都不携带
# 信息（随机打乱入场时点结果一样好）。这不是参数问题，调参数救不回来。唯一的
# 正 edge（+1.56）出现在山寨币组，指向截面而非单币择时。
#
# 为什么不踩已死家族（§18.2 / rejection_ledger）：
#   - look_002 = 1d 截面**价格动量**、look_004 = 8 周截面**价格反转**
#     -> 排序键是价格收益；
#   - look_003 = 1d 截面 **funding carry** -> 排序键是 funding 费率水平，且无择时；
#   - 6 个 ref6* 全是**单币 BTC**（含 basis），23 个 swing 全是单币波段。
#   本模板排序键 = **各币自身 basis 的 expanding-z**，v1/v2 至今无人用过截面 basis
#   （§18.2 明文，且额度已裁定为新家族占新 look 额度）。
#
# 一条要害设计：排序用**各币自己历史的 z**，不是原始 bps 水平。原始基差水平在
# 币间有系统性差异（币种结构决定），按水平排序等于押一个静态选币赌注、几年下来
# 就是固定的多空名单；按自身历史 z 排序才是真正的「相对张力偏离」。这也是它与
# look_003 的机制分界：carry 赚的是费率水平，本模板赚的是相对张力的回归。
# ————————————————————————————————————————————

CROSS_SECTIONAL_MIN_UNIVERSE = 6   # 每次调仓至少需要的有效币数（冻结，非矿机参数）
REBALANCE_HOURS_TIERS: tuple[int, ...] = (24, 48, 72, 168)  # 168h 档：成本再摊 2.3 倍（v2.22）
BASKET_SIZE_TIERS: tuple[int, ...] = (1, 2, 3)   # 每边腿数
BASIS_Z_WARMUP_BARS = 24 * 60      # basis z 热身 60 天；不足即无效，不涂绿
# 异常波动截面（v2.21）：波动度量窗与 z 热身都是冻结常量、不是矿机旋钮——
# 与 stop_fraction 同一纪律：多一个自由窗口 = 多一格可以在回测上搜的参数。
VOL_LOOKBACK_BARS = 24 * 7         # 已实现波动 = 过去 7 天（168 根 1h）对数收益的 std
VOL_Z_WARMUP_BARS = 24 * 60        # vol z 热身 60 天（与 basis z 同一口径）


@dataclass
class BasketLeg:
    symbol: str
    direction: int                 # +1 多 / -1 空
    entry_price: float
    exit_price: float | None = None
    funding_paid: float = 0.0
    # 该腿**排序键**的 z 值（门 6 形状 1 的强度变量 `entry_abs_z` 由此聚合）。
    # v2.21 前字段名叫 basis_z；改名是因为排序键不止一种——模板二 = basis 的
    # expanding-z，模板三（异常波动截面）= 7 天已实现波动的 expanding-z。
    rank_z: float | None = None


@dataclass
class BasketEvent:
    """一次调仓 = 一个独立事件（门 5 的样本单位是篮子，不是腿--look_003 教训）。"""

    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp | None
    legs: list[BasketLeg]
    exit_reason: str = ""
    # **只披露的上界**：各腿同时走到各自盘内不利极值。1h OHLC 无法确定腿间盘内
    # 时序，所以这不是走过的路径点，是上界。实测能是真实水位的数倍
    # （2025-10-10 21:00 瀑布：各币 low -53%~-67% 而 close 只 -11%~-17%）。
    worst_joint_adverse: float = 0.0
    # **判定用的水位**（v2.16）：逐小时**同时刻收盘**的组合路径最差点。与本函数
    # 的强平/止损判定同一条路径--让 MAE 与强平判定用同一把尺（原先 MAE 用上界、
    # 强平用收盘路径，两者矛盾）。
    worst_close_path_adverse: float = 0.0
    # Preregistered gate-6 strength. Legacy baskets fall back to mean |rank_z|;
    # M3 stores long-mean tilt minus short-mean tilt to remain shift-invariant.
    signal_strength: float | None = None


def m3_signal_rows_to_baskets(
    rows: pd.DataFrame,
    symbol_data: dict[str, SymbolData],
) -> list[BasketEvent]:
    """Map zero-return M3 legs to fixed 24h execution inside the formal shell."""
    if not isinstance(rows.index, pd.MultiIndex) or list(rows.index.names) != [
        "decision_ts", "ccy",
    ]:
        raise ExecutionShellError("M3 signal rows must use decision_ts × ccy index")
    baskets: list[BasketEvent] = []
    for _decision_ts, group in rows.groupby(level="decision_ts", sort=True):
        entries = pd.DatetimeIndex(group["entry_bar_open_ts"].unique())
        exits = pd.DatetimeIndex(group["exit_bar_open_ts"].unique())
        strengths = pd.to_numeric(group["basket_tilt_spread"], errors="coerce").unique()
        if len(entries) != 1 or len(exits) != 1 or len(strengths) != 1:
            raise ExecutionShellError("M3 basket has inconsistent timestamps or strength")
        entry_ts, exit_ts = entries[0], exits[0]
        legs: list[BasketLeg] = []
        for (_ts, ccy), row in group.iterrows():
            symbol = str(ccy)
            if symbol not in symbol_data:
                raise ExecutionShellError(f"M3 basket references unloaded symbol {symbol}")
            ohlcv = symbol_data[symbol].ohlcv
            entry_pos = int(ohlcv.index.searchsorted(entry_ts))
            exit_pos = int(ohlcv.index.searchsorted(exit_ts))
            if (
                entry_pos >= len(ohlcv)
                or exit_pos >= len(ohlcv)
                or ohlcv.index[entry_pos] != entry_ts
                or ohlcv.index[exit_pos] != exit_ts
            ):
                raise ExecutionShellError(
                    f"{symbol}: M3 entry/exit bar missing at {entry_ts}/{exit_ts}"
                )
            legs.append(BasketLeg(
                symbol=symbol,
                direction=int(row["direction"]),
                entry_price=float(ohlcv.iloc[entry_pos]["open"]),
                exit_price=float(ohlcv.iloc[exit_pos]["open"]),
                rank_z=float(row["large_trader_tilt"]),
            ))
        if len(legs) != 6 or sum(leg.direction for leg in legs) != 0:
            raise ExecutionShellError("M3 basket must contain exactly 3 long + 3 short legs")
        baskets.append(BasketEvent(
            entry_ts=entry_ts,
            exit_ts=exit_ts,
            legs=legs,
            exit_reason="fixed_24h_rebalance",
            signal_strength=float(strengths[0]),
        ))
    return baskets


def basis_zscore_series(data: SymbolData) -> pd.Series:
    """各币自身 basis 的 expanding-z（1h 索引，只用 <=t 的历史，无前视）。

    与 `_rolling_extreme_z`（funding 模板）同一纪律：expanding 均值/方差，
    热身不足留 NaN。用**有符号** mark_basis_bps：z 高 = 合约相对指数偏贵
    （多头在付溢价），z 低 = 偏贱（空头拥挤）。
    """
    if data.basis is None or data.basis.empty:
        raise ExecutionShellError(
            f"{data.symbol}: cross-sectional basis template requires basis_1h"
        )
    if "mark_basis_bps" not in data.basis.columns:
        raise ExecutionShellError(f"{data.symbol}: basis_1h lacks mark_basis_bps")
    s = data.basis["mark_basis_bps"].reindex(data.ohlcv.index)
    mean = s.expanding(min_periods=BASIS_Z_WARMUP_BARS).mean()
    std = s.expanding(min_periods=BASIS_Z_WARMUP_BARS).std()
    return (s - mean) / std


# —— 事件驱动入场（v2.28）——
#
# 问题：两个篮子模板都是**按时钟换仓**的——每 H 小时不管此刻截面张力大不小，一律
# 建篮子。而 funding 单币模板有 `z_threshold`，只在够极端时才入场。两个模板在这一点
# 上不对称，而截面这边从未试过。后果是相当一部分篮子建在温和张力上，把平均毛利
# 稀释了（门 1 的分子），同时照付一次完整往返成本（分母）。
#
# 判据 = **被交易的那个价差本身**（空腿 z 均值 - 多腿 z 均值），因为它正是策略要
# 变现的量，不是某个旁证统计量。
#
# 阈值用**自身历史的 expanding 分位**而不是绝对 z 值，两个理由：
# ① PIT 安全（与 `condition_percentile_series` 同一纪律，只用 <=t 的分布）；
# ② 价差的分布随币集宽度变化（截面越宽两端分位越极端），绝对阈值会让「换币集」
#    暗中改变入场频率，而那是个自由旋钮。
# 只给档位：0.0 = 关闭（逐位等价于旧行为，所以既有判决仍可复现）、0.5、0.75。
ENTRY_DISPERSION_PCT_TIERS = (0.0, 0.5, 0.75)
# 分位校准的热身：不足这么多个历史调仓点就**不入场**（fail-closed）。
# 用未校准的阈值入场 = 阈值在早期形同不存在，会让「同一规格的前半段与后半段
# 按两套规则交易」。代价是牺牲开头若干个事件，如实记在审计里。
ENTRY_DISPERSION_WARMUP_POINTS = 20


class _DispersionGate:
    """截面价差的 expanding 分位闸。**两个篮子模板共用同一个实现**。

    为什么不各写一份：v2.16 的教训——装载与校验各写一份判据，就漂移出过一条
    免费通道。这里同理，入场闸只能有一个真相。
    """

    def __init__(self, pct: float) -> None:
        if pct not in ENTRY_DISPERSION_PCT_TIERS:
            raise ExecutionShellError(
                f"entry_dispersion_pct {pct} outside structural tiers "
                f"{ENTRY_DISPERSION_PCT_TIERS}"
            )
        self.pct = float(pct)
        self._past: list[float] = []
        self.skipped_warmup = 0
        self.skipped_below = 0

    def admits(self, spread: float) -> bool:
        """本次调仓是否入场。**先判后记**——当期价差不能参与自己的阈值。"""
        if self.pct <= 0.0:
            self._past.append(spread)
            return True
        if len(self._past) < ENTRY_DISPERSION_WARMUP_POINTS:
            self._past.append(spread)
            self.skipped_warmup += 1
            return False
        threshold = float(np.quantile(np.asarray(self._past), self.pct))
        self._past.append(spread)
        if spread < threshold:
            self.skipped_below += 1
            return False
        return True


def _traded_spread(longs: list[tuple[float, str]],
                   shorts: list[tuple[float, str]]) -> float:
    """被交易的价差 = 空腿 z 均值 - 多腿 z 均值（按构造恒 >= 0）。"""
    return (sum(z for z, _ in shorts) / len(shorts)
            - sum(z for z, _ in longs) / len(longs))


def generate_basis_dispersion_signals(
    symbol_data: dict[str, SymbolData],
    *,
    rebalance_hours: int,
    basket_size: int,
    entry_dispersion_pct: float = 0.0,
) -> list[BasketEvent]:
    """截面 basis 张力回归：z 最低的做多、最高的做空，持有到下一次调仓。

    非重叠篮子（持有期 = 调仓间隔）是有意的：重叠篮子的事件互相包含同一段行情，
    门 5 的「独立调仓事件 >= 60」就成了自欺（look_003 正是在这里翻车的）。

    `entry_dispersion_pct`（v2.28）：只在截面价差处于自身历史高分位时入场。
    0.0 = 关闭，与旧行为**逐位等价**。跳过的调仓不产生事件，也不付成本。
    """
    if basket_size not in BASKET_SIZE_TIERS:
        raise ExecutionShellError(
            f"basket_size {basket_size} outside structural tiers {BASKET_SIZE_TIERS}"
        )
    if rebalance_hours not in REBALANCE_HOURS_TIERS:
        raise ExecutionShellError(
            f"rebalance_hours {rebalance_hours} outside structural tiers "
            f"{REBALANCE_HOURS_TIERS}"
        )

    zs = {sym: basis_zscore_series(d) for sym, d in symbol_data.items()}
    # 共同时间轴：所有币都有 bar 的时刻（缺 bar 的币当次不参与，见下方 dropna）
    index = None
    for d in symbol_data.values():
        index = d.ohlcv.index if index is None else index.union(d.ohlcv.index)
    if index is None or len(index) == 0:
        return []

    # funding 空洞里的调仓一律剔除（v2.16 补，与单币路径同一 fail-closed）。
    # 为什么篮子也要：篮子的 funding 由 `settle_funding` 结算，而它在空洞里
    # mask 选不到行 -> **静默返回 0** -> 那一次调仓白拿零资金费成本。规格闸现在
    # 已按 `evaluation_consumes_funding` 拦住整段压空洞的窗口，这一层是纵深防御
    # ——窗口只与空洞**部分**相交时（规格闸拦不住「切开」的合法窗口里残留的边界
    # bar），逐次调仓这一层才拦得住。
    all_gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for d in symbol_data.values():
        all_gaps.extend(d.gap_intervals)

    grid = index[:: max(1, int(rebalance_hours))]
    gate = _DispersionGate(entry_dispersion_pct)
    events: list[BasketEvent] = []
    for i in range(len(grid) - 1):
        t, t_next = grid[i], grid[i + 1]
        if in_funding_gap(t, all_gaps) or in_funding_gap(t_next, all_gaps):
            continue
        ranked: list[tuple[float, str]] = []
        for sym, z in zs.items():
            if t not in z.index or t not in symbol_data[sym].ohlcv.index:
                continue
            zv = z.loc[t]
            if zv is None or (isinstance(zv, float) and math.isnan(zv)):
                continue
            ranked.append((float(zv), sym))
        if len(ranked) < CROSS_SECTIONAL_MIN_UNIVERSE or len(ranked) < 2 * basket_size:
            continue  # 有效币数不够 -> 跳过本次调仓（fail-closed，不凑数）
        ranked.sort()
        longs = ranked[:basket_size]        # z 最低：合约偏贱，空头拥挤 -> 做多
        shorts = ranked[-basket_size:]      # z 最高：合约偏贵，多头付溢价 -> 做空
        # 入场闸放在**选腿之后**：判据是实际要交易的那个价差，不是旁证统计量
        if not gate.admits(_traded_spread(longs, shorts)):
            continue

        legs: list[BasketLeg] = []
        ok = True
        for zv, sym in longs + shorts:
            ohlcv = symbol_data[sym].ohlcv
            if t not in ohlcv.index or t_next not in ohlcv.index:
                ok = False
                break
            legs.append(BasketLeg(
                symbol=sym,
                direction=1 if (zv, sym) in longs else -1,
                entry_price=float(ohlcv.loc[t, "open"]),
                exit_price=float(ohlcv.loc[t_next, "open"]),
                rank_z=zv,
            ))
        if not ok or len(legs) != 2 * basket_size:
            continue
        events.append(BasketEvent(entry_ts=t, exit_ts=t_next, legs=legs,
                                  exit_reason="rebalance"))
    return events


def vol_zscore_series(data: SymbolData) -> pd.Series:
    """各币 7 天已实现波动相对**自身历史**的 expanding-z（1h 索引，PIT 安全）。

    与 `basis_zscore_series` 同一纪律：expanding 均值/方差、热身不足留 NaN。
    **为什么必须 z 而不是原始 vol 水平**（与 basis 模板同一条要害）：原始波动
    水平在币间有系统性差异（BTC 常年 ~2%，山寨常年 ~8%），按水平排序等于押
    一个静态选币名单（几年下来多空名单几乎不变）；按自身历史 z 排序才是
    「异常安静 / 异常躁动」的相对偏离。选地探针实测：水平排序与 14d 价格动量
    排序的平均 Spearman 仅 +0.09，z 排序的信息源与全部已死家族不同。
    """
    ret = np.log(data.ohlcv["close"]).diff()
    vol = ret.rolling(VOL_LOOKBACK_BARS).std()
    mean = vol.expanding(min_periods=VOL_Z_WARMUP_BARS).mean()
    std = vol.expanding(min_periods=VOL_Z_WARMUP_BARS).std()
    return (vol - mean) / std


def generate_abnormal_vol_signals(
    symbol_data: dict[str, SymbolData],
    *,
    rebalance_hours: int,
    basket_size: int,
    entry_dispersion_pct: float = 0.0,
) -> list[BasketEvent]:
    """异常波动截面：vol-z 最低的做多（异常安静）、最高的做空（异常躁动），
    持有到下一次调仓。方向是模板**冻结**的（低波动/安静腿的风险溢价方向），
    矿机可声明的是档位与机制检验，不是多空方向。

    结构与 `generate_basis_dispersion_signals` 逐条同构（非重叠篮子 / 空洞
    剔除 / 有效币下界 / 腿完整性），只有排序键不同——同构是有意的：篮子口径
    的门 3/6/7 对两个模板是同一套判定，不该因为模板不同而长出第二套语义。
    """
    if basket_size not in BASKET_SIZE_TIERS:
        raise ExecutionShellError(
            f"basket_size {basket_size} outside structural tiers {BASKET_SIZE_TIERS}"
        )
    if rebalance_hours not in REBALANCE_HOURS_TIERS:
        raise ExecutionShellError(
            f"rebalance_hours {rebalance_hours} outside structural tiers "
            f"{REBALANCE_HOURS_TIERS}"
        )

    zs = {sym: vol_zscore_series(d) for sym, d in symbol_data.items()}
    index = None
    for d in symbol_data.values():
        index = d.ohlcv.index if index is None else index.union(d.ohlcv.index)
    if index is None or len(index) == 0:
        return []

    all_gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for d in symbol_data.values():
        all_gaps.extend(d.gap_intervals)

    grid = index[:: max(1, int(rebalance_hours))]
    gate = _DispersionGate(entry_dispersion_pct)
    events: list[BasketEvent] = []
    for i in range(len(grid) - 1):
        t, t_next = grid[i], grid[i + 1]
        if in_funding_gap(t, all_gaps) or in_funding_gap(t_next, all_gaps):
            continue
        ranked: list[tuple[float, str]] = []
        for sym, z in zs.items():
            if t not in z.index or t not in symbol_data[sym].ohlcv.index:
                continue
            zv = z.loc[t]
            if zv is None or (isinstance(zv, float) and math.isnan(zv)):
                continue
            ranked.append((float(zv), sym))
        if len(ranked) < CROSS_SECTIONAL_MIN_UNIVERSE or len(ranked) < 2 * basket_size:
            continue  # 有效币数不够 -> 跳过本次调仓（fail-closed，不凑数）
        ranked.sort()
        longs = ranked[:basket_size]        # vol-z 最低：异常安静 -> 做多
        shorts = ranked[-basket_size:]      # vol-z 最高：异常躁动 -> 做空
        # 与模板二共用同一个入场闸（同一实现，不是第二份判据）
        if not gate.admits(_traded_spread(longs, shorts)):
            continue

        legs: list[BasketLeg] = []
        ok = True
        for zv, sym in longs + shorts:
            ohlcv = symbol_data[sym].ohlcv
            if t not in ohlcv.index or t_next not in ohlcv.index:
                ok = False
                break
            legs.append(BasketLeg(
                symbol=sym,
                direction=1 if (zv, sym) in longs else -1,
                entry_price=float(ohlcv.loc[t, "open"]),
                exit_price=float(ohlcv.loc[t_next, "open"]),
                rank_z=zv,
            ))
        if not ok or len(legs) != 2 * basket_size:
            continue
        events.append(BasketEvent(entry_ts=t, exit_ts=t_next, legs=legs,
                                  exit_reason="rebalance"))
    return events


def _basket_mean_adverse(
    legs: list[BasketLeg], symbol_data: dict[str, SymbolData], ts: pd.Timestamp,
    *, field_by_dir: tuple[str, str],
) -> float | None:
    """给定时刻的组合有向收益均值。field_by_dir = (多头取的价字段, 空头取的价字段)。"""
    vals = []
    for leg in legs:
        ohlcv = symbol_data[leg.symbol].ohlcv
        if ts not in ohlcv.index:
            return None
        col = field_by_dir[0] if leg.direction > 0 else field_by_dir[1]
        px = float(ohlcv.loc[ts, col])
        vals.append((px - leg.entry_price) / leg.entry_price * leg.direction)
    return sum(vals) / len(vals) if vals else None


def apply_basket_stop_execution(
    events: list[BasketEvent],
    symbol_data: dict[str, SymbolData],
    *,
    leverage: float,
    stop_fraction: float | None,
    config: StopExecutionConfig | None = None,
) -> None:
    """组合层止损/强平 + MAE 记录（就地修改）。

    `stop_fraction=None`（裸奔路径）时**仍然要走这条路**：强平检测与
    `worst_joint_adverse`（组合 MAE 的口径）与止损无关。原实现只在声明止损时调用，
    后果实测过：裸奔篮子的 `worst_joint_adverse` 恒为 0 -> 门 3 的 MAE 平凡通过，
    且组合层强平从未被检测（`liquidated` 恒 False）--两个门同时被静默关掉。

    阈值不需要新常数：组合保证金亏损 = leverage x (-组合有向收益均值)，
    触及 `1 - leverage*buffer` 即强平，等价于均值空间里的同一个
    `liq_dist = 1/leverage - buffer`、`stop_dist = stop_fraction * liq_dist`。

    **一处诚实近似**：篮子的盘内真实路径**无法**从各腿 OHLC 复原（各腿的极值
    不同时发生）。所以止损/强平判定走**逐小时收盘**的组合路径（同时点、不假设
    跨腿极值共现），另把「全腿同时走到各自不利极值」的组合亏损
    （`worst_joint_adverse`）如实记进事件供门 3 的尾部分析使用。
    两个方向都不静默：不用最坏情形冒充成交（那会系统性误杀篮子并压低 PnL），
    也不把它藏起来（那会低估尾部）。
    """
    config = config or StopExecutionConfig()
    if stop_fraction is not None and stop_fraction not in (0.5, 1.0):
        raise ExecutionShellError(
            f"stop_fraction {stop_fraction} outside structural tiers (0.5/1.0)"
        )
    liq_dist = 1.0 / leverage - config.liquidation_buffer
    if liq_dist <= 0:
        raise ExecutionShellError(f"leverage {leverage} leaves no liquidation distance")
    stop_dist = stop_fraction * liq_dist if stop_fraction is not None else None

    for ev in events:
        if ev.exit_ts is None:
            continue
        any_ohlcv = symbol_data[ev.legs[0].symbol].ohlcv
        start = int(any_ohlcv.index.searchsorted(ev.entry_ts, side="right"))
        end = int(any_ohlcv.index.searchsorted(ev.exit_ts))

        worst = 0.0
        worst_close = 0.0
        for i in range(start, end + 1):
            ts = any_ohlcv.index[i]
            # 上界（只披露）：多头取 low、空头取 high。**各腿极值不同时发生**，
            # 所以它不是路径点；v2.16 起判定不用它，见 BasketEvent 的字段注释。
            wc = _basket_mean_adverse(
                ev.legs, symbol_data, ts, field_by_dir=("low", "high")
            )
            if wc is not None:
                worst = min(worst, wc)
            m = _basket_mean_adverse(
                ev.legs, symbol_data, ts, field_by_dir=("close", "close")
            )
            if m is None:
                continue
            worst_close = min(worst_close, m)   # 判定用水位：同时刻收盘路径
            if -m >= liq_dist:
                _truncate_basket(ev, symbol_data, ts, "gap_liquidation")
                break
            if stop_dist is not None and -m >= stop_dist:
                _truncate_basket(ev, symbol_data, ts, "stop_close")
                break
        ev.worst_joint_adverse = round(worst, 6)
        ev.worst_close_path_adverse = round(worst_close, 6)


def _truncate_basket(
    ev: BasketEvent, symbol_data: dict[str, SymbolData], ts: pd.Timestamp, reason: str
) -> None:
    """把篮子的退出时点截断到 ts（各腿按该 bar 收盘平掉）。"""
    for leg in ev.legs:
        ohlcv = symbol_data[leg.symbol].ohlcv
        if ts in ohlcv.index:
            leg.exit_price = float(ohlcv.loc[ts, "close"])
    ev.exit_ts = ts
    ev.exit_reason = reason


def settle_basket(
    ev: BasketEvent,
    symbol_data: dict[str, SymbolData],
    leverage: float,
    config: BacktestConfig,
) -> EventPnL:
    """篮子结算 = 各腿按满杠杆走 `settle_event` 后取**均值**。

    为什么均值就是对的（这一条决定了成本口径，值得写清）：市场中性篮子的总名义
    = leverage x 保证金，等分到 2k 条腿，所以每腿名义 = leverage x 保证金 /(2k)。
    - 毛收益：组合 = leverage x mean(各腿 price_ret x 方向) = mean(各腿满杠杆毛收益)；
    - **往返成本不随腿数放大**：成本正比于总名义，而总名义固定为 leverage x 保证金，
      所以篮子成本 = 单币同杠杆成本（各腿满杠杆成本相同，取均值恰好保号）；
    - funding 同理按名义摊分 -> 取均值。
    于是复用唯一的结算公式 `settle_event`，不另造第二个真相（§9 纪律）。

    强平不取各腿的逐仓判定（那是按满杠杆算单腿，会系统性高估篮子风险），
    而由 `apply_basket_stop_execution` 在**组合**层判定后写进 exit_reason。
    """
    if not ev.legs or ev.exit_ts is None:
        raise ExecutionShellError("basket event incomplete (no legs or no exit)")
    pnls = []
    for leg in ev.legs:
        if leg.exit_price is None:
            raise ExecutionShellError(f"basket leg {leg.symbol} has no exit price")
        proxy = SignalEvent(
            symbol=leg.symbol, entry_ts=ev.entry_ts, direction=leg.direction,
            entry_price=leg.entry_price, exit_ts=ev.exit_ts,
            exit_price=leg.exit_price, funding_paid=leg.funding_paid,
        )
        pnls.append(settle_event(proxy, symbol_data[leg.symbol], leverage, config))

    n = len(pnls)
    gross = sum(p.gross_margin_ret for p in pnls) / n
    funding = sum(p.funding_margin_ret for p in pnls) / n
    # 逐币档位下各腿成本不同 -> 取均值（= 按名义加权，各腿名义相等）。
    # 注意**不能**复用上面 pnls 里各腿的 cost 再平均后又乘 n：那会重复计成本。
    cost = -basket_round_trip_cost([lg.symbol for lg in ev.legs], leverage, config)
    return EventPnL(
        gross_margin_ret=round(gross, 6),
        funding_margin_ret=round(funding, 6),
        cost_margin_ret=round(cost, 6),
        net_margin_ret=round(gross + funding + cost, 6),
        liquidated=(ev.exit_reason == "gap_liquidation"),
    )
