"""Crypto 5-20x 波段回测框架（bar 驱动，2-3 天持有，止盈止损+杠杆成本模型）。

设计目标
--------
1. 与 REF-6 carry/reversal 家族**正交**：后者是**结算区间**驱动（8h 收 funding），
   本框架是 **1h bar 驱动**（持仓 48-72 bar），收益来自方向波段而非 funding 收费。
2. 复用全套防过拟合体系：
   - 家族预注册（family_id + 不可改写 hypothesis + forbid 清单）
   - train-only 内 OOS（fit_frac=0.70，fit 段冻结阈值后 OOS 不调）
   - 多窗口稳健性诊断（multiwindow_windows 切不重叠历史窗）
   - 双倍成本压力门槛（不是2x交易杠杆）
   - 触及已登记资金费空洞的交易 fail-closed，价格K线保持连续
3. 5-20x 杠杆硬约束（来自用户需求）：
   - 每笔止损价距必须小于保守强平距离的一半，否则 fail-closed
   - funding 只按持仓实际跨过的结算时间累加，支持基础/双倍成本压力两档
   - 单笔保证金占账户权益默认 ≤ 10%，名义敞口 = leverage × size_frac
   - 5x/10x/20x 分别独立执行止损安全校验，杠杆不是 alpha

成本模型
--------
- maker/taker 费率从 ``costs.json`` 取（与 funding_carry_probe 同源），开平各计一半。
- 1x 名义 vs 2x 压力两档（``round_trip_taker_cost_bps_ex_funding`` 已含费+滑点）。
- funding 成本按持仓实际跨过的结算时间戳 × 当期 rate × side × 名义计算（side=-1 做空且 rate>0
  时收取，即 funding_pnl = side * (-rate)，与 carry 家族一致）。
- **杠杆放大名义敞口**：leverage=10x 时 10% 账户保证金 = 100% 名义敞口，
  所以**杠杆放大所有 PnL/成本/funding**。本框架统一按"名义敞口倍数 = leverage * size_frac"
  放大 PnL 和成本，size_frac 固定 0.10（10% 账户），leverage 是策略参数不是 alpha。

出场逻辑（无前视，bar close 信号后下一 bar 开盘入场）
-----------------------------------------------------
信号在 bar[t] close 确认 -> bar[t+1] open 入场 -> 持有至以下任一触发：
  - 止损：bar 内 low(long)/high(short) 触及 stop_price
  - 止盈：bar 内 high(long)/low(short) 触及 tp_price
  - 最大持有 bar 数到期：bar[t+1+max_hold-1] close 平仓
  - 切片结束：强制平仓
止盈/止损同 bar 触发时保守按止损优先（悲观假设）。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from quantbox.data.perpetual import dataset_dir
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.research.harness import (
    DEFAULT_EMBARGO_DAYS,
    DEFAULT_HOLDOUT_MONTHS,
    DEFAULT_VAL_MONTHS,
    compute_splits,
    data_fingerprint,
    multiwindow_windows,
)
from quantbox.research.history_sandbox import clamp_to_history_sandbox

PROTOCOL_VERSION = 1
GAP_EXCLUDE_START = pd.Timestamp("2025-09-07 16:00:00")
GAP_EXCLUDE_END = pd.Timestamp("2026-04-07 08:00:00")


# ---------------------------------------------------------------------------
# 数据加载
# ---------------------------------------------------------------------------


def _inst_id(symbol: str) -> str:
    """BTC/USDT -> BTC-USDT-SWAP 文件夹名。"""
    base, quote = symbol.split("/")
    return f"{base}-{quote}-SWAP"


def load_swing_data(
    symbol: str = "BTC/USDT",
    *,
    exchange_id: str = "okx",
    timeframe: str = "1h",
    root: Path | str = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """加载 1h OHLCV + funding，统一 naive UTC，返回 (ohlcv, funding, known_gaps)。

    ohlcv: open/high/low/close/volume，DatetimeIndex naive UTC。
    funding: rate 列，DatetimeIndex naive UTC（已合并 CDN+API）。
    known_gaps: 来自 funding_known_gaps.json。
    """
    root = Path(root)
    folder = dataset_dir(root, exchange_id, _inst_id(symbol))
    ohlcv = pd.read_parquet(folder / f"ohlcv_{timeframe}.parquet")
    funding = pd.read_parquet(folder / "funding.parquet")
    for df in (ohlcv, funding):
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("索引必须是 DatetimeIndex")
        if df.index.tz is not None:
            df.index = df.index.tz_convert("UTC").tz_localize(None)
    ohlcv = ohlcv[["open", "high", "low", "close", "volume"]].sort_index()
    funding = funding[["rate"]].sort_index()
    # 历史沙盒边界：语料现在长过 HISTORY_END，而本模块的窗口锚在语料末端
    # （`split_train_oos` 的 `data_end = ohlcv.index.max()`），不截断就会把
    # 前瞻专用区读进 fit/oos/holdout。截断在**装载层**完成，与 v2 执行壳同一
    # 语义；空洞检测放在截断之后，才与回测真正看到的 funding 序列同源。
    ohlcv = clamp_to_history_sandbox(ohlcv, name=f"{symbol} ohlcv_{timeframe}")
    funding = clamp_to_history_sandbox(funding, name=f"{symbol} funding")
    gaps_path = folder / "funding_known_gaps.json"
    known_gaps: list[dict] = []
    if gaps_path.exists():
        payload = json.loads(gaps_path.read_text(encoding="utf-8"))
        known_gaps = payload.get("gaps") or []
    # 5.13.2 点3：回测数据质量闸必须识别**检测出的** unexpected gap，不能只读手工
    # funding_known_gaps.json。从实际 funding 序列检测所有 >24h 结算空洞（与 audit 同
    # 语义），与手工登记空洞合并返回；backtest 对二者都 fail-closed——即使某个空洞
    # 未登记（unexpected），持仓区间与之重叠时仍会被拒绝，不会静默按 0 funding 计费。
    detected_gaps = detect_funding_gaps(funding)
    all_gaps = _merge_gap_intervals(known_gaps, detected_gaps)
    return ohlcv, funding, all_gaps


def exclude_gap_bars(
    ohlcv: pd.DataFrame,
    *,
    gap_start: pd.Timestamp = GAP_EXCLUDE_START,
    gap_end: pd.Timestamp = GAP_EXCLUDE_END,
) -> pd.DataFrame:
    """旧口径兼容函数；新探针保留连续K线并逐笔拒绝触及 funding 空洞的交易。"""
    return ohlcv[(ohlcv.index <= gap_start) | (ohlcv.index >= gap_end)].copy()


class UnsafeStopError(ValueError):
    """策略止损价距超过当前杠杆的保守安全上限。"""


def _utc_naive(value: object) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("UTC").tz_localize(None)
    return ts


def detect_funding_gaps(
    funding: pd.DataFrame | None,
    *,
    threshold_hours: float = 24.0,
) -> list[dict]:
    """从实际 funding 序列检测 >threshold_hours 的结算空洞。

    与 ``audit_dataset`` 的 funding 空洞判定同语义（相邻结算间隔 >24h 即空洞），
    但**不依赖**手工 ``funding_known_gaps.json``。用于回测数据质量闸的 fail-closed：
    无论空洞是否已登记，只要 funding 序列里真实存在，就返回它，避免静默按 0 funding
    计费（见 5.13.2 点3）。返回 [{after, before, hours, source}]。
    """
    if funding is None or len(funding) < 2:
        return []
    idx = funding.index
    if not isinstance(idx, pd.DatetimeIndex):
        return []
    diffs = idx.to_series().diff().dropna().dt.total_seconds().div(3600)
    gaps: list[dict] = []
    for ts, hours in diffs.items():
        if float(hours) <= threshold_hours:
            continue
        pos = idx.get_loc(ts)
        prev_ts = idx[pos - 1]
        gaps.append({
            "after": str(prev_ts),
            "before": str(ts),
            "hours": float(hours),
            "source": "detected_from_series",
        })
    return gaps


def _merge_gap_intervals(*gap_lists: list[dict]) -> list[dict]:
    """合并多份空洞列表并按 (after, before) 去重（秒级）。

    用于把手工登记空洞与从序列检测出的空洞合并成回测要规避的区间集合。
    """
    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for gaps in gap_lists:
        for gap in gaps or []:
            after = gap.get("after")
            before = gap.get("before")
            if after is None or before is None:
                continue
            key = (str(_utc_naive(after)), str(_utc_naive(before)))
            if key in seen:
                continue
            seen.add(key)
            merged.append(gap)
    return merged


def interval_overlaps_known_funding_gap(
    start: pd.Timestamp,
    end: pd.Timestamp,
    known_gaps: list[dict] | None,
) -> bool:
    """持仓区间是否触及无法核算实际 funding 的已知或检测出的空洞。"""
    if not known_gaps:
        return False
    start = _utc_naive(start)
    end = _utc_naive(end)
    for gap in known_gaps:
        after = gap.get("after")
        before = gap.get("before")
        if after is None or before is None:
            continue
        gap_start = _utc_naive(after)
        gap_end = _utc_naive(before)
        if start < gap_end and end > gap_start:
            return True
    return False


def load_costs(
    symbol: str = "BTC/USDT",
    *,
    exchange_id: str = "okx",
    root: Path | str = DATA_DIR,
) -> dict:
    """读取 costs.json，返回 {'base': {...}, '2x': {...}}。"""
    folder = dataset_dir(Path(root), exchange_id, _inst_id(symbol))
    return json.loads((folder / "costs.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 杠杆成本模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeverageModel:
    """杠杆成本放大模型。leverage 是风险层不是 alpha。

    - size_frac: 单笔账户保证金占比（默认 0.10 = 10% 账户）。
    - leverage: 杠杆倍数（5-20）。名义敞口倍数 = leverage * size_frac。
    - rt_cost: 往返 taker 成本（含费+滑点，不含 funding），已按 bps/10000 归一化。
    - funding_mult: funding 成本放大倍数（1x=1.0, 2x=2.0，与 costs.json 一致）。
    - liq_distance: 估计强平价距（BTC 逐仓 ~0.5*1/leverage，保守按 0.6/leverage）。
    """

    leverage: float = 10.0
    size_frac: float = 0.10
    rt_cost_1x: float = 0.002  # 20bp
    rt_cost_2x: float = 0.004  # 40bp
    funding_mult_1x: float = 1.0
    funding_mult_2x: float = 2.0
    liq_distance: float = 0.06  # 6% 默认（leverage=10 -> 0.6/10=6%）

    @classmethod
    def from_costs(
        cls,
        costs: dict,
        *,
        leverage: float = 10.0,
        size_frac: float = 0.10,
    ) -> "LeverageModel":
        rt1 = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
        rt2 = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
        fm1 = float(costs["base"]["funding_multiplier"])
        fm2 = float(costs["2x"]["funding_multiplier"])
        # 逐仓强平价距保守估计：0.6/leverage（OKX BTC 维持保证金率约 0.5%）
        liq = 0.6 / max(leverage, 1.0)
        return cls(
            leverage=leverage,
            size_frac=size_frac,
            rt_cost_1x=rt1,
            rt_cost_2x=rt2,
            funding_mult_1x=fm1,
            funding_mult_2x=fm2,
            liq_distance=liq,
        )

    def exposure_mult(self) -> float:
        """名义敞口倍数 = leverage * size_frac。"""
        return float(self.leverage) * float(self.size_frac)

    def stop_distance_cap(self) -> float:
        """止损价距上限 = liq_distance * 0.5（止损须远小于强平距离）。"""
        return float(self.liq_distance) * 0.5

    def check_stop_safe(self, stop_distance: float) -> bool:
        """止损价距是否安全（远小于强平距离）。"""
        return 0.0 < stop_distance <= self.stop_distance_cap()


def stop_safety_report(
    signals: pd.DataFrame,
    cfg: "SwingConfig",
    lev: LeverageModel,
) -> dict:
    """逐笔检查动态/默认止损，不能用一个默认值掩盖不安全交易。"""
    if signals.empty:
        distances = pd.Series(dtype=float)
    elif "stop_distance" in signals.columns:
        distances = pd.to_numeric(signals["stop_distance"], errors="coerce")
    else:
        distances = pd.Series([cfg.stop_distance] * len(signals), dtype=float)
    invalid = (~np.isfinite(distances)) | (distances <= 0.0)
    unsafe = invalid | (distances > lev.stop_distance_cap())
    return {
        "passed": bool(not unsafe.any()),
        "n_signals": int(len(distances)),
        "n_unsafe": int(unsafe.sum()),
        "max_stop_distance": float(distances.max()) if len(distances) else None,
        "stop_distance_cap": float(lev.stop_distance_cap()),
    }


# ---------------------------------------------------------------------------
# 信号 -> 仓位 + 出场
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SwingConfig:
    """波段策略通用配置（子类信号在 fit 段冻结阈值后写入此结构）。"""

    max_hold_bars: int = 72  # 2-3 天 * 24h
    stop_distance: float = 0.03  # 原始止损价距（3%），实际=stop_distance（杠杆已在敞口里）
    take_profit_distance: float = 0.06  # 原始止盈价距（6%），2:1 风险回报


def _exit_one_position(
    ohlcv: pd.DataFrame,
    entry_idx: int,
    side: int,
    *,
    stop_price: float,
    tp_price: float,
    max_hold_bars: int,
    end_idx: int | None = None,
) -> dict:
    """模拟单笔仓位出场（无前视：entry_idx 下一 bar 开盘入场）。

    返回 {entry_bar, exit_bar, side, entry_price, exit_price, hold_bars,
          exit_reason, max_favorable, max_adverse, funding_periods}。
    entry_idx 是信号 bar 索引（ohlcv 行号），入场在 entry_idx+1 的 open。
    止损/止盈用入场后 bar 的 intrabar high/low 判定，同 bar 触发保守按止损优先。
    """
    n = len(ohlcv)
    open_bar = entry_idx + 1
    last_bar = open_bar + max_hold_bars - 1
    if end_idx is not None:
        last_bar = min(last_bar, end_idx)
    if open_bar >= n:
        return {
            "entry_bar": int(entry_idx), "exit_bar": -1, "side": int(side),
            "entry_price": float("nan"), "exit_price": float("nan"),
            "hold_bars": 0, "exit_reason": "no_entry_bar",
            "max_favorable": 0.0, "max_adverse": 0.0, "funding_periods": 0,
        }
    entry_price = float(ohlcv["open"].iloc[open_bar])
    exit_price = float("nan")
    exit_bar = -1
    exit_reason = "max_hold"
    max_fav = 0.0
    max_adv = 0.0
    for b in range(open_bar, min(last_bar + 1, n)):
        op = float(ohlcv["open"].iloc[b])
        hi = float(ohlcv["high"].iloc[b])
        lo = float(ohlcv["low"].iloc[b])
        cl = float(ohlcv["close"].iloc[b])
        if side == 1:  # 多头
            fav = hi / entry_price - 1.0
            adv = lo / entry_price - 1.0
            max_fav = max(max_fav, fav)
            max_adv = min(max_adv, adv)
            stop_hit = lo <= stop_price
            tp_hit = hi >= tp_price
            if op <= stop_price:
                exit_price = op
                exit_reason = "stop_gap"
                exit_bar = b
                break
            elif stop_hit and tp_hit:
                exit_price = stop_price
                exit_reason = "stop"
                exit_bar = b
                break
            elif stop_hit:
                exit_price = stop_price
                exit_reason = "stop"
                exit_bar = b
                break
            elif tp_hit:
                exit_price = tp_price
                exit_reason = "take_profit"
                exit_bar = b
                break
            elif b == last_bar:
                exit_price = cl
                exit_reason = "max_hold"
                exit_bar = b
                break
        else:  # 空头
            fav = entry_price / lo - 1.0 if lo > 0 else 0.0
            adv = entry_price / hi - 1.0 if hi > 0 else 0.0
            max_fav = max(max_fav, fav)
            max_adv = min(max_adv, adv)
            stop_hit = hi >= stop_price
            tp_hit = lo <= tp_price
            if op >= stop_price:
                exit_price = op
                exit_reason = "stop_gap"
                exit_bar = b
                break
            elif stop_hit and tp_hit:
                exit_price = stop_price
                exit_reason = "stop"
                exit_bar = b
                break
            elif stop_hit:
                exit_price = stop_price
                exit_reason = "stop"
                exit_bar = b
                break
            elif tp_hit:
                exit_price = tp_price
                exit_reason = "take_profit"
                exit_bar = b
                break
            elif b == last_bar:
                exit_price = cl
                exit_reason = "max_hold"
                exit_bar = b
                break
    if exit_bar < 0:
        # 走到这里说明 last_bar 越界但没平仓，强制用最后一根 close
        exit_bar = n - 1
        exit_price = float(ohlcv["close"].iloc[exit_bar])
        exit_reason = "slice_end"
    hold_bars = exit_bar - open_bar + 1
    return {
        "entry_bar": int(entry_idx), "exit_bar": int(exit_bar), "side": int(side),
        "entry_price": float(entry_price), "exit_price": float(exit_price),
        "hold_bars": int(hold_bars), "exit_reason": exit_reason,
        "max_favorable": float(max_fav), "max_adverse": float(max_adv),
        # 实际结算次数由 backtest_signals 按 funding 时间戳回填。
        "funding_periods": 0,
    }


def backtest_signals(
    ohlcv: pd.DataFrame,
    signals: pd.DataFrame,
    *,
    lev: LeverageModel,
    cfg: SwingConfig,
    funding: pd.DataFrame | None = None,
    cost_tier: str = "2x",  # "1x" or "2x"
    known_funding_gaps: list[dict] | None = None,
) -> pd.DataFrame:
    """对信号 bar 序列跑回测，返回每笔交易记录。

    signals: DataFrame 含 'entry_bar'（ohlcv 行号）和 'side'（+1/-1）。
    cost_tier: '1x' 基础成本 / '2x' 压力成本（含 funding_mult=2）。
    返回 trades DataFrame，含 price_pnl/cost/funding_pnl/net_pnl/scaled_net_pnl。
    """
    columns = [
            "entry_bar", "exit_bar", "side", "entry_price", "exit_price",
            "entry_ts", "exit_ts",
            "hold_bars", "exit_reason", "max_favorable", "max_adverse",
            "funding_periods", "price_pnl", "cost", "funding_pnl", "net_pnl",
            "scaled_net_pnl",
        ]
    if signals.empty:
        empty = pd.DataFrame(columns=columns)
        empty.attrs.update({"skipped_overlapping_signals": 0, "skipped_funding_gap_signals": 0})
        return empty
    safety = stop_safety_report(signals, cfg, lev)
    if not safety["passed"]:
        raise UnsafeStopError(
            f"{safety['n_unsafe']}笔止损超过{lev.leverage:g}x安全上限"
            f" {safety['stop_distance_cap']:.6f}"
        )
    rt_cost = lev.rt_cost_1x if cost_tier == "1x" else lev.rt_cost_2x
    funding_mult = lev.funding_mult_1x if cost_tier == "1x" else lev.funding_mult_2x
    exposure = lev.exposure_mult()
    n = len(ohlcv)
    rows = []
    last_exit_bar = -1
    skipped_overlap = 0
    skipped_gap = 0
    ordered_signals = signals.sort_values("entry_bar", kind="stable")
    for s in ordered_signals.itertuples(index=False):
        entry_idx = int(s.entry_bar)
        side = int(s.side)
        if entry_idx < 0 or entry_idx >= n - 1:
            continue
        open_bar = entry_idx + 1
        if open_bar <= last_exit_bar:
            skipped_overlap += 1
            continue
        # 信号在 bar close 产生，真实可成交锚点是下一根 bar open。
        entry_price = float(ohlcv["open"].iloc[open_bar])
        # 支持每笔自定义止损/止盈距离（ATR自适应）；否则用 cfg 默认
        sd = float(getattr(s, "stop_distance", cfg.stop_distance))
        td = float(getattr(s, "take_profit_distance", cfg.take_profit_distance))
        if side == 1:
            stop_price = entry_price * (1.0 - sd)
            tp_price = entry_price * (1.0 + td)
        else:
            stop_price = entry_price * (1.0 + sd)
            tp_price = entry_price * (1.0 - td)
        rec = _exit_one_position(
            ohlcv, entry_idx, side,
            stop_price=stop_price, tp_price=tp_price,
            max_hold_bars=cfg.max_hold_bars,
        )
        if rec["exit_bar"] < 0 or not math.isfinite(rec["entry_price"]):
            continue
        open_ts = ohlcv.index[open_bar]
        exit_ts = ohlcv.index[rec["exit_bar"]]
        if interval_overlaps_known_funding_gap(open_ts, exit_ts, known_funding_gaps):
            skipped_gap += 1
            continue
        # price_pnl: 按方向计算价格收益（名义 1x）
        if side == 1:
            price_pnl = rec["exit_price"] / rec["entry_price"] - 1.0
        else:
            price_pnl = rec["entry_price"] / rec["exit_price"] - 1.0 if rec["exit_price"] > 0 else 0.0
        # funding_pnl: 只对持仓期间真实存在的结算时间戳逐条累加。
        funding_pnl = 0.0
        if funding is not None:
            mask = (funding.index > open_ts) & (funding.index <= exit_ts)
            settled = funding.loc[mask, "rate"]
            rec["funding_periods"] = int(len(settled))
            if len(settled) > 0:
                # side * (-rate) 求和（多头 rate>0 付钱 -> 负，空头 rate>0 收钱 -> 正）
                funding_pnl = float((side * (-settled)).sum())
        # cost: 往返 taker（已含费+滑点），funding 放大倍数单独应用
        cost = rt_cost
        net_pnl = price_pnl + funding_pnl * funding_mult - cost
        # scaled: 杠杆放大（名义敞口倍数）
        scaled_net = net_pnl * exposure
        rec.update({
            "entry_ts": open_ts,
            "exit_ts": exit_ts,
            "price_pnl": float(price_pnl),
            "cost": float(cost),
            "funding_pnl": float(funding_pnl * funding_mult),
            "net_pnl": float(net_pnl),
            "scaled_net_pnl": float(scaled_net),
        })
        rows.append(rec)
        last_exit_bar = int(rec["exit_bar"])
    result = pd.DataFrame(rows, columns=columns)
    result.attrs.update({
        "skipped_overlapping_signals": int(skipped_overlap),
        "skipped_funding_gap_signals": int(skipped_gap),
    })
    return result


# ---------------------------------------------------------------------------
# 汇总 + verdict
# ---------------------------------------------------------------------------


def _sharpe(net: pd.Series, *, annualize: bool = True) -> float | None:
    """按交易笔数夏普。小样本(n<10)不年化（避免小std被放大器放大成天文数字）。

    年化因子：假设交易约 3 次/日（与 carry 家族结算频率一致），用 sqrt(3*365)≈33。
    但 n<10 时直接返回 raw sharpe（mean/std），不做年化，避免误导。
    """
    x = net.astype(float).dropna()
    if len(x) < 3 or float(x.std(ddof=1)) == 0.0:
        return None
    raw = float(x.mean() / x.std(ddof=1))
    if not annualize or len(x) < 10:
        return raw  # 小样本不年化
    return raw * math.sqrt(3 * 365)


def closed_trade_equity_curve(
    trades: pd.DataFrame,
    *,
    scaled: bool = True,
    initial_equity: float = 1.0,
) -> list[dict]:
    """按平仓时间复利生成账户净值；单仓约束下不存在重复占用权益。"""
    if trades.empty:
        return []
    col = "scaled_net_pnl" if scaled else "net_pnl"
    order_col = "exit_ts" if "exit_ts" in trades.columns else (
        "exit_bar" if "exit_bar" in trades.columns else None
    )
    equity = float(initial_equity)
    curve: list[dict] = []
    ordered = trades.sort_values(order_col, kind="stable") if order_col else trades
    for sequence, row in enumerate(ordered.itertuples(index=False)):
        ret = float(getattr(row, col))
        equity *= 1.0 + ret
        if equity <= 0.0:
            equity = 0.0
        time_value = getattr(row, order_col) if order_col else sequence
        curve.append({"time": str(time_value), "equity": float(equity), "return": ret})
    return curve


def _curve_metrics(curve: list[dict], *, initial_equity: float = 1.0) -> tuple[float, float, bool]:
    if not curve:
        return 0.0, 0.0, False
    values = pd.Series([initial_equity] + [float(x["equity"]) for x in curve], dtype=float)
    peaks = values.cummax()
    drawdowns = values / peaks.replace(0.0, np.nan) - 1.0
    return float(values.iloc[-1] / initial_equity - 1.0), float(drawdowns.min()), bool(values.iloc[-1] <= 0.0)


def summarize_trades(trades: pd.DataFrame) -> dict:
    if trades.empty:
        return {
            "n_trades": 0, "total_net": 0.0, "sharpe": None,
            "mean_net": None, "hit_rate": None, "avg_hold_bars": None,
            "stop_rate": None, "tp_rate": None, "max_hold_rate": None,
            "funding_sum": 0.0, "cost_sum": 0.0, "price_sum": 0.0,
            "scaled_total_net": 0.0, "scaled_sharpe": None,
            "scaled_mean_net": None, "scaled_hit_rate": None,
            "scaled_max_drawdown": None, "max_drawdown": None,
            "total_return_compounded": 0.0, "scaled_total_return_compounded": 0.0,
            "ruined": False, "scaled_ruined": False,
            "skipped_overlapping_signals": int(trades.attrs.get("skipped_overlapping_signals", 0)),
            "skipped_funding_gap_signals": int(trades.attrs.get("skipped_funding_gap_signals", 0)),
        }
    net = trades["net_pnl"]
    scaled = trades["scaled_net_pnl"]
    n = len(trades)
    nominal_curve = closed_trade_equity_curve(trades, scaled=False)
    scaled_curve = closed_trade_equity_curve(trades, scaled=True)
    compounded, max_dd, ruined = _curve_metrics(nominal_curve)
    compounded_s, max_dd_s, ruined_s = _curve_metrics(scaled_curve)
    return {
        "n_trades": int(n),
        "total_net": float(net.sum()),
        "sharpe": _sharpe(net),
        "mean_net": float(net.mean()),
        "hit_rate": float((net > 0).mean()),
        "avg_hold_bars": float(trades["hold_bars"].mean()),
        "stop_rate": float(trades["exit_reason"].astype(str).str.startswith("stop").mean()),
        "tp_rate": float((trades["exit_reason"] == "take_profit").mean()),
        "max_hold_rate": float((trades["exit_reason"] == "max_hold").mean()),
        "funding_sum": float(trades["funding_pnl"].sum()),
        "cost_sum": float(trades["cost"].sum()),
        "price_sum": float(trades["price_pnl"].sum()),
        "scaled_total_net": float(scaled.sum()),
        "scaled_sharpe": _sharpe(scaled),
        "scaled_mean_net": float(scaled.mean()),
        "scaled_hit_rate": float((scaled > 0).mean()),
        "scaled_max_drawdown": max_dd_s,
        "max_drawdown": max_dd,
        "total_return_compounded": compounded,
        "scaled_total_return_compounded": compounded_s,
        "ruined": ruined,
        "scaled_ruined": ruined_s,
        "skipped_overlapping_signals": int(trades.attrs.get("skipped_overlapping_signals", 0)),
        "skipped_funding_gap_signals": int(trades.attrs.get("skipped_funding_gap_signals", 0)),
    }


def verdict_leverage_gate(
    metrics: dict,
    *,
    use_scaled: bool = True,
    min_trades: int = 0,
) -> tuple[str, str]:
    """杠杆口径硬门槛：复利账户收益>0、sharpe>0且样本达标才 needs_validation。

    use_scaled=True（默认）：用杠杆放大后账户收益（scaled_net_pnl）判。
    use_scaled=False：退回名义1x口径（向后兼容旧 carry 家族逻辑）。
    门槛：账户净收益>0 且 夏普>0。夏普 n<10 不年化（raw mean/std）。
    """
    if use_scaled:
        tn = metrics.get("scaled_total_return_compounded", metrics.get("scaled_total_net"))
        sh = metrics.get("scaled_sharpe")
        label = "杠杆放大后账户"
    else:
        tn = metrics.get("total_return_compounded", metrics.get("total_net"))
        sh = metrics.get("sharpe")
        label = "名义1x"
    n_trades = int(metrics.get("n_trades", 0))
    if n_trades < int(min_trades):
        return "reject", f"样本不足: n_trades={n_trades} < min_trades={int(min_trades)}"
    if metrics.get("scaled_ruined" if use_scaled else "ruined"):
        return "reject", f"{label}净值归零"
    if tn is None or sh is None:
        return "reject", f"无可用交易或{label}夏普不可计算"
    if tn > 0 and sh > 0:
        return "needs_validation", f"train-OOS {label} compounded_return={tn:.6f}>0 且 sharpe={sh:.4f}>0"
    if tn <= 0:
        return "reject", f"train-OOS {label} total_net={tn:.6f}<=0"
    return "reject", f"train-OOS {label} sharpe={sh:.4f}<=0"


def verdict_2x_gate(metrics_2x: dict) -> tuple[str, str]:
    """向后兼容：旧 2x 名义门槛（已弃用，新代码用 verdict_leverage_gate）。"""
    tn = metrics_2x.get("total_net")
    sh = metrics_2x.get("sharpe")
    if tn is None or sh is None:
        return "reject", "无可用交易或夏普不可计算"
    if tn > 0 and sh > 0:
        return "needs_validation", f"train-OOS 2x成本后 total_net={tn:.6f}>0 且 sharpe={sh:.4f}>0"
    if tn <= 0:
        return "reject", f"train-OOS 2x成本 total_net={tn:.6f}<=0"
    return "reject", f"train-OOS 2x成本 sharpe={sh:.4f}<=0"


# ---------------------------------------------------------------------------
# 通用 train-only 探针骨架
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SwingFamilyBase:
    """所有波段家族共享的基础字段（子类扩展信号参数）。"""

    family_id: str
    symbol: str = "BTC/USDT"
    exchange_id: str = "okx"
    timeframe: str = "1h"
    months: int = 36
    fit_frac: float = 0.70
    leverage: float = 10.0
    size_frac: float = 0.10
    max_hold_bars: int = 72
    stop_distance: float = 0.03
    take_profit_distance: float = 0.06
    hypothesis: str = ""
    forbid: tuple[str, ...] = ()
    primary_rule: str = ""


def split_train_oos(
    ohlcv: pd.DataFrame,
    *,
    months: int = 36,
    fit_frac: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """用 harness compute_splits 切 train 窗口，再内部 fit_frac 切 fit/oos。"""
    # 纵深防御：`load_swing_data` 已经截过，所以正常路径下这是零成本 no-op（不
    # 警告）。留在这里是因为 `ohlcv` 是**参数**——调用方可能递进来一份自己读的
    # 原始语料，而 `data_end` 直接锚在它末端。
    ohlcv = clamp_to_history_sandbox(ohlcv, name="split_train_oos ohlcv")
    data_end = ohlcv.index.max()
    splits = compute_splits(
        months=months,
        holdout_months=DEFAULT_HOLDOUT_MONTHS,
        val_months=DEFAULT_VAL_MONTHS,
        embargo_days=DEFAULT_EMBARGO_DAYS,
        end=data_end,
    )
    train_start, train_end = splits["train"]
    train = ohlcv[(ohlcv.index >= train_start) & (ohlcv.index <= train_end)].copy()
    if len(train) < 500:
        raise RuntimeError(f"train bar 过少: {len(train)}")
    cut = int(len(train) * fit_frac)
    cut = min(max(cut, 200), len(train) - 200)
    fit = train.iloc[:cut].copy()
    oos = train.iloc[cut:].copy()
    return fit, oos, train_start, train_end


def multiwindow_split(
    ohlcv: pd.DataFrame,
    *,
    n_windows: int = 6,
    fit_frac: float = 0.70,
) -> list[tuple[int, pd.DataFrame, pd.DataFrame, pd.Timestamp, pd.Timestamp]]:
    """切 n_windows 个不重叠历史窗，每窗内部 fit_frac 切 fit/oos。"""
    # 同 `split_train_oos`：装载层已截，这里兜住"调用方自带原始语料"那条路径。
    ohlcv = clamp_to_history_sandbox(ohlcv, name="multiwindow_split ohlcv")
    data_end = ohlcv.index.max()
    windows = multiwindow_windows(
        data_end, n_windows,
        holdout_months=DEFAULT_HOLDOUT_MONTHS,
        val_months=DEFAULT_VAL_MONTHS,
        embargo_days=DEFAULT_EMBARGO_DAYS,
    )
    out = []
    for i, (anchor, (val_start, val_end)) in enumerate(windows):
        win = ohlcv[(ohlcv.index >= val_start) & (ohlcv.index <= val_end)].copy()
        if len(win) < 200:
            out.append((i, win, pd.DataFrame(), val_start, val_end))
            continue
        cut = int(len(win) * fit_frac)
        cut = min(max(cut, 100), len(win) - 100)
        fit = win.iloc[:cut].copy()
        oos = win.iloc[cut:].copy()
        out.append((i, fit, oos, val_start, val_end))
    return out
