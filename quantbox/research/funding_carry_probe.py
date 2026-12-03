"""REF-6 / REF-6B train-only：OKX 永续资金费 carry 诊断（单腿、固定规则、排除已知空洞）。

不做币种/阈值网格；不消费 validation/holdout；不对资金费空洞插值。
动态杠杆不作为 alpha，探针杠杆固定 1x 名义。

REF-6（已 REJECT）：低 vol + 每结算翻转。
REF-6B（正交新家族）：无 vol 闸门；仓位=-sign(funding)，符号不变则跨结算持有，
仅在换仓时计单边/往返成本（针对 REF-6 费用主导失败机制，非同家族调参）。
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

FAMILY_ID = "ref6-okx-btc-funding-sign-carry-v1"
FAMILY_ID_HOLD_FLIP = "ref6b-okx-btc-funding-hold-sign-flip-v1"
FAMILY_ID_EXTREME_REVERSAL = "ref6c-okx-btc-funding-extreme-reversal-v1"
FAMILY_ID_BASIS_REVERSAL = "ref6d-okx-btc-basis-extreme-reversal-v1"
FAMILY_ID_BASIS_MOMENTUM = "ref6e-okx-btc-basis-momentum-asymmetric-v1"
FAMILY_ID_JOINT = "ref6f-okx-btc-basis-joint-reversal-v1"
PROTOCOL_VERSION = 1
GAP_EXCLUDE_START = pd.Timestamp("2025-09-07 16:00:00")
GAP_EXCLUDE_END = pd.Timestamp("2026-04-07 08:00:00")  # 半开区间右端：不含该结算点本身作为区间起点


@dataclass(frozen=True)
class Ref6Protocol:
    family_id: str = FAMILY_ID
    protocol_version: int = PROTOCOL_VERSION
    symbol: str = "BTC/USDT"
    exchange_id: str = "okx"
    timeframe: str = "1h"
    months: int = 36
    fit_frac: float = 0.70
    vol_lookback_bars: int = 720  # 30d * 24h
    leverage: float = 1.0
    primary_rule: str = "sign_carry_low_vol_only"
    hypothesis: str = (
        "OKX BTC 永续：在刚结算的实际资金费方向上持有反向单腿仓位可赚资金费；"
        "但拥挤期价格冲击会吃掉收益。预注册规则=仅在低波动 regime（fit 段 mark 实现波动率"
        "低于中位数）按 -sign(funding) 持有到下一结算；高波动空仓。杠杆固定1x，不作 alpha。"
        "已登记 CDN→API 资金费空洞整段排除，禁止插值/常数回填冒充结算。"
    )
    forbid: tuple[str, ...] = (
        "validation/holdout 调阈值",
        "币种×周期网格",
        "空洞插值或常数funding回填当真实结算",
        "把动态杠杆包装成alpha",
        "复活 donchian/walk-forward/ADX 旧参数搜索",
        "把本家族改成 hold-until-sign-flip 冒充新试验（须走 REF-6B）",
    )


@dataclass(frozen=True)
class Ref6bProtocol:
    """正交家族：持有至资金费符号翻转（降低换手），非 REF-6 改持有期复活。"""

    family_id: str = FAMILY_ID_HOLD_FLIP
    protocol_version: int = PROTOCOL_VERSION
    symbol: str = "BTC/USDT"
    exchange_id: str = "okx"
    timeframe: str = "1h"
    months: int = 36
    fit_frac: float = 0.70
    vol_lookback_bars: int = 720  # 仅用于 annotate；本家族主规则不用 vol 闸门
    leverage: float = 1.0
    primary_rule: str = "hold_until_funding_sign_flip"
    hypothesis: str = (
        "REF-6 每结算翻转被 taker 往返成本压垮；正交机制假设：资金费符号具有持续性，"
        "按 -sign(realized funding) 建仓后，符号不变则跨结算继续持有并逐期收取资金费，"
        "仅在符号翻转（或切片结束强制平仓）时支付换仓成本。无低波动闸门（避免与 REF-6 "
        "叠加成双改参）。杠杆固定1x。已登记资金费空洞整段排除，禁止插值。"
    )
    forbid: tuple[str, ...] = (
        "validation/holdout 调阈值/最短持有期",
        "币种×周期网格",
        "加回低vol闸门当作同一试验调参",
        "空洞插值或常数funding回填当真实结算",
        "把动态杠杆包装成alpha",
        "复活 donchian/walk-forward/ADX 旧参数搜索",
    )


@dataclass(frozen=True)
class Ref6cProtocol:
    """正交家族：funding 极端值反转信号（价格 alpha，非 carry 收费）。

    与 REF-6/6B 的本质区别：前者是 carry 收费型（每结算持仓收 funding，被 taker
    成本压垮）；本家族是反转信号型--funding 极端值代表拥挤交易，预测价格向
    -sign(funding) 方向反转。只在 funding 极端时入场，固定持有 1 结算区间，
    赚价格反转而非 funding 费用。阈值在 fit 段固定后冻结，不在 OOS 调。
    """

    family_id: str = FAMILY_ID_EXTREME_REVERSAL
    protocol_version: int = PROTOCOL_VERSION
    symbol: str = "BTC/USDT"
    exchange_id: str = "okx"
    timeframe: str = "1h"
    months: int = 36
    fit_frac: float = 0.70
    vol_lookback_bars: int = 720  # 仅用于 annotate 一致性；本家族不用 vol 闸门
    leverage: float = 1.0
    lower_quantile: float = 0.10  # funding <= q10 -> 做多（空头拥挤反转）
    upper_quantile: float = 0.90  # funding >= q90 -> 做空（多头拥挤反转）
    hold_intervals: int = 1  # 固定持有 1 结算区间，不搜索
    primary_rule: str = "funding_extreme_reversal_fixed_hold"
    hypothesis: str = (
        "REF-6/6B 证伪单腿 carry 收费（funding 中位 0.5bp << taker 往返 40bp@2x）。"
        "正交机制假设：funding 极端值是拥挤交易信号，预测价格向 -sign(funding) 反转。"
        "在 fit 段固定 funding 的 q10/q90 分位数作阈值，OOS 段仅当 funding<=q10 做多或"
        ">=q90 做空，固定持有 1 结算区间后平仓，赚价格反转而非 funding 费用。"
        "阈值与持有期在 fit 段冻结后不调；无低 vol 闸门（避免与 REF-6 叠加成双改参）；"
        "杠杆固定1x。已登记资金费空洞整段排除，禁止插值。"
    )
    forbid: tuple[str, ...] = (
        "validation/holdout 调阈值/持有期/分位数",
        "币种×周期网格",
        "加低vol闸门（那是 REF-6 家族域）",
        "把持有期改成持有至符号翻转（那是 REF-6B 家族域）",
        "把阈值降到 0/全样本（那是 REF-6 sign-carry 家族域）",
        "空洞插值或常数funding回填当真实结算",
        "把动态杠杆包装成alpha",
        "复活 donchian/walk-forward/ADX 旧参数搜索",
    )


@dataclass(frozen=True)
class Ref6dProtocol:
    """正交家族：basis（基差）极端值反转信号（不同数据维度，与 REF-6/6B/6C 纯 funding 正交）。

    basis = contract_close - index_close（永续相对现货指数的即时溢价/折价，bps）。
    经济假设：basis 极端值代表即时拥挤（比 funding 周期结算更敏感），预测价格向
    -sign(basis) 反转。与 funding 中度相关(0.57)但不冗余。只读诊断显示 basis 极端值
    反转 t>2（REF-6C funding 信号仅 t=1.34），先验强于 funding。固定持有1区间，
    阈值在 fit 段冻结后不调。
    """

    family_id: str = FAMILY_ID_BASIS_REVERSAL
    protocol_version: int = PROTOCOL_VERSION
    symbol: str = "BTC/USDT"
    exchange_id: str = "okx"
    timeframe: str = "1h"
    months: int = 36
    fit_frac: float = 0.70
    vol_lookback_bars: int = 720
    leverage: float = 1.0
    lower_quantile: float = 0.10  # basis <= q10 -> 做多（折价反弹）
    upper_quantile: float = 0.90  # basis >= q90 -> 做空（溢价回落）
    hold_intervals: int = 1
    primary_rule: str = "basis_extreme_reversal_fixed_hold"
    hypothesis: str = (
        "REF-6/6B/6C 纯 funding 信号被成本压垮或不跨窗稳健。正交数据维度 basis（永续-指数"
        "即时价差）更敏感反映拥挤；假设 basis 极端值预测价格向 -sign(basis) 反转。fit段"
        "冻结 basis q10/q90 分位数阈值，OOS 仅 basis<=q10 做多或 >=q90 做空，固定持有1结算"
        "区间，赚价格反转。阈值与持有期冻结后不调；无 vol 闸；杠杆1x；排除资金费空洞。"
    )
    forbid: tuple[str, ...] = (
        "validation/holdout 调阈值/持有期/分位数",
        "币种×周期网格",
        "把信号源换回 funding（那是 REF-6C 家族域）",
        "加 vol 闸门",
        "空洞插值或常数basis回填",
        "把动态杠杆包装成alpha",
        "复活 donchian/walk-forward/ADX 旧参数搜索",
    )


@dataclass(frozen=True)
class Ref6eProtocol:
    """正交家族：basis 动量（delta of basis）单侧反转信号。

    诊断发现 basis 动量不对称：basis 加速正（溢价扩大，delta>q90）时 -sign 做空
    赚反转 +78bp/t=2.32；但 basis 加速负（折价扩大，delta<q10）时 -sign 做多
    反而亏 -42.6bp（恐慌延续非反转）。故只做溢价加速单侧（做空），不做双侧。
    与 funding 水平/动量几乎完全正交（corr<0.1），与 basis 水平中度相关(0.51)。
    经济逻辑：溢价加速扩大=多头拥挤加剧=反转回落；折价加速扩大=恐慌趋势延续。
    """

    family_id: str = FAMILY_ID_BASIS_MOMENTUM
    protocol_version: int = PROTOCOL_VERSION
    symbol: str = "BTC/USDT"
    exchange_id: str = "okx"
    timeframe: str = "1h"
    months: int = 36
    fit_frac: float = 0.70
    vol_lookback_bars: int = 720
    leverage: float = 1.0
    upper_quantile: float = 0.90  # basis_delta >= q90 -> 做空（溢价加速反转）
    # 下侧不入场（不对称诊断支撑）；lower_threshold 在 probe 里设 -1e9
    hold_intervals: int = 1
    primary_rule: str = "basis_momentum_asymmetric_short_only"
    hypothesis: str = (
        "basis 动量（delta）不对称：溢价加速扩大（delta>q90）预测反转回落，做空获利；"
        "折价加速扩大（delta<q10）是恐慌趋势延续，做多亏损。故只做溢价加速单侧做空。"
        "与funding水平/动量正交(corr<0.1)。fit段冻结delta q90阈值，OOS仅delta>=q90做空，"
        "固定持有1区间。无vol闸；杠杆1x；排除空洞。"
    )
    forbid: tuple[str, ...] = (
        "validation/holdout 调阈值/持有期/分位数",
        "加回下侧做多（诊断证伪方向，非调参可复活）",
        "信号源换回 funding 或 basis 水平（那是 REF-6C/6D 家族域）",
        "加 vol 闸门",
        "空洞插值",
        "把动态杠杆包装成alpha",
        "复活 donchian/walk-forward/ADX 旧参数搜索",
    )


@dataclass(frozen=True)
class Ref6fProtocol:
    """正交家族：basis 水平+动量联合反转信号（双重确认）。

    REF-6D（basis水平）和 REF-6E（basis动量）单独均多窗口不稳健。本家族假设：
    两者同向极端（basis溢价且加速上升）是更强的拥挤确认，过滤单维假信号。
    诊断先验：bb>q75 & bd>q75 做空 h=1 mean=+105bp t=+2.24 n=25。
    定位：REF-6D/6E 的联合构造，非全新机制；forbid 写明不与单维混参。
    """

    family_id: str = FAMILY_ID_JOINT
    protocol_version: int = PROTOCOL_VERSION
    symbol: str = "BTC/USDT"
    exchange_id: str = "okx"
    timeframe: str = "1h"
    months: int = 36
    fit_frac: float = 0.70
    vol_lookback_bars: int = 720
    leverage: float = 1.0
    level_quantile: float = 0.75  # basis_bps >= q75
    delta_quantile: float = 0.75  # basis_delta >= q75
    hold_intervals: int = 1
    primary_rule: str = "basis_level_plus_momentum_joint_short"
    hypothesis: str = (
        "basis水平高(溢价)且basis动量正(加速上升)双重确认多头拥挤，做空反转。"
        "比单维(REF-6D水平/REF-6E动量)过滤假信号。fit段冻结basis_bps和basis_delta的q75阈值，"
        "OOS仅两者同时>=q75做空，固定持有1区间。无vol闸；杠杆1x；排除空洞。"
    )
    forbid: tuple[str, ...] = (
        "validation/holdout 调阈值/持有期/分位数",
        "去掉联合条件退化为单维（那是REF-6D/6E家族域）",
        "加vol闸门",
        "空洞插值",
        "把动态杠杆包装成alpha",
        "复活 donchian/walk-forward/ADX 旧参数搜索",
    )


def _inst_id(symbol: str) -> str:
    return symbol.split(":", 1)[0].replace("/", "-") + "-SWAP"


def _load_mark_funding(folder: Path, timeframe: str) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    mark_path = folder / f"mark_{timeframe}.parquet"
    funding_path = folder / "funding.parquet"
    if not mark_path.exists() or not funding_path.exists():
        raise FileNotFoundError(f"缺少 mark/funding: {folder}")
    mark = pd.read_parquet(mark_path)
    funding = pd.read_parquet(funding_path)
    if not isinstance(mark.index, pd.DatetimeIndex) or not isinstance(funding.index, pd.DatetimeIndex):
        raise ValueError("mark/funding 索引必须是 DatetimeIndex")
    if mark.index.tz is not None:
        mark.index = mark.index.tz_convert("UTC").tz_localize(None)
    if funding.index.tz is not None:
        funding.index = funding.index.tz_convert("UTC").tz_localize(None)
    if "close" not in mark.columns or "rate" not in funding.columns:
        raise ValueError("mark 需 close，funding 需 rate")
    gaps_path = folder / "funding_known_gaps.json"
    known_gaps: list[dict] = []
    if gaps_path.exists():
        payload = json.loads(gaps_path.read_text(encoding="utf-8"))
        known_gaps = payload.get("gaps") or []
    # 历史沙盒边界：本模块 9 个探针全部经过这里，而它们的窗口锚在 `mark.index.max()`
    # 上（`data_end = mark.index.max()` 共 8 处）。不在装载层截断，前瞻专用区就会
    # 进入 fit/oos/holdout 的绩效计算。单点截断 = 8 个调用点一次性被覆盖。
    mark_out = clamp_to_history_sandbox(
        mark[["close"]].rename(columns={"close": "mark_close"}).sort_index(),
        name=f"{folder.name} mark_{timeframe}",
    )
    funding_out = clamp_to_history_sandbox(
        funding[["rate"]].sort_index(), name=f"{folder.name} funding",
    )
    return mark_out, funding_out, known_gaps


def load_perp_mark_and_funding(
    symbol: str = "BTC/USDT",
    *,
    exchange_id: str = "okx",
    timeframe: str = "1h",
    root: Path | str = DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    folder = dataset_dir(root, exchange_id, _inst_id(symbol))
    return _load_mark_funding(folder, timeframe)

def exclude_known_funding_gap(
    funding: pd.DataFrame,
    *,
    gap_start: pd.Timestamp = GAP_EXCLUDE_START,
    gap_end: pd.Timestamp = GAP_EXCLUDE_END,
) -> pd.DataFrame:
    """剔除空洞内部结算点；保留空洞两端观测供分段，但不生成跨越空洞的持仓区间。"""
    out = funding[(funding.index <= gap_start) | (funding.index >= gap_end)].copy()
    return out.sort_index()


def load_perp_basis(
    symbol: str = "BTC/USDT",
    *,
    exchange_id: str = "okx",
    timeframe: str = "1h",
    root: Path | str = DATA_DIR,
) -> pd.DataFrame:
    """加载 basis parquet，返回含 contract_basis_bps 的 Series（naive UTC）。"""
    folder = dataset_dir(root, exchange_id, _inst_id(symbol))
    path = folder / f"basis_{timeframe}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"缺少 basis: {path}")
    df = pd.read_parquet(path)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("basis 索引必须是 DatetimeIndex")
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    if "contract_basis_bps" not in df.columns:
        raise ValueError("basis 缺 contract_basis_bps 列")
    # basis 与 mark/funding 必须截在同一条边界上，否则 REF-6E/6F 的 annotate 会拿
    # 边界外的 basis 去标注边界内的区间（口径不同源）。
    return clamp_to_history_sandbox(
        df[["contract_basis_bps"]]
        .rename(columns={"contract_basis_bps": "basis_bps"})
        .sort_index(),
        name=f"{folder.name} basis_{timeframe}",
    )


def annotate_intervals_with_basis(
    intervals: pd.DataFrame,
    basis: pd.DataFrame,
) -> pd.DataFrame:
    """给结算区间附 basis（用 start 时点最近已知 basis，无前视）。"""
    if intervals.empty:
        return intervals.copy()
    out = intervals.sort_values("start").reset_index(drop=True)
    basis_bps = []
    for t in out["start"]:
        idx = basis.index[basis.index <= t]
        if len(idx) == 0:
            basis_bps.append(float("nan"))
        else:
            basis_bps.append(float(basis.loc[idx[-1], "basis_bps"]))
    out["basis_bps"] = basis_bps
    return out.dropna(subset=["basis_bps"]).reset_index(drop=True)


def _realized_vol(mark_close: pd.Series, lookback: int) -> pd.Series:
    logret = np.log(mark_close / mark_close.shift(1))
    return logret.rolling(lookback, min_periods=max(24, lookback // 4)).std() * math.sqrt(lookback)


def build_settlement_intervals(funding: pd.DataFrame) -> pd.DataFrame:
    """相邻结算构成区间；若跨度>24h则丢弃该区间（已知空洞或异常间断）。"""
    idx = funding.index.sort_values()
    rows = []
    for i in range(len(idx) - 1):
        t0, t1 = idx[i], idx[i + 1]
        hours = (t1 - t0).total_seconds() / 3600.0
        if hours > 24.0 + 1e-9:
            continue
        rows.append({
            "start": t0,
            "end": t1,
            "funding_rate": float(funding.loc[t0, "rate"]),
            "hours": hours,
        })
    return pd.DataFrame(rows)


def annotate_intervals(
    intervals: pd.DataFrame,
    mark: pd.DataFrame,
    *,
    vol_lookback_bars: int,
) -> pd.DataFrame:
    if intervals.empty:
        return intervals.copy()
    vol = _realized_vol(mark["mark_close"], vol_lookback_bars)
    mark_close = mark["mark_close"]
    rows = []
    for row in intervals.itertuples(index=False):
        start, end = row.start, row.end
        # 价格用结算时点及之前最近 mark（无前视）
        px0_idx = mark_close.index[mark_close.index <= start]
        px1_idx = mark_close.index[mark_close.index <= end]
        if len(px0_idx) == 0 or len(px1_idx) == 0:
            continue
        px0 = float(mark_close.loc[px0_idx[-1]])
        px1 = float(mark_close.loc[px1_idx[-1]])
        if not (math.isfinite(px0) and math.isfinite(px1) and px0 > 0):
            continue
        v_idx = vol.index[vol.index <= start]
        if len(v_idx) == 0 or not math.isfinite(float(vol.loc[v_idx[-1]])):
            continue
        rows.append({
            "start": start,
            "end": end,
            "funding_rate": float(row.funding_rate),
            "hours": float(row.hours),
            "px0": px0,
            "px1": px1,
            "gross_price_ret": px1 / px0 - 1.0,
            "vol": float(vol.loc[v_idx[-1]]),
        })
    return pd.DataFrame(rows)


def apply_sign_carry_rule(
    intervals: pd.DataFrame,
    *,
    vol_median: float,
    low_vol_only: bool,
    round_trip_cost: float,
) -> pd.DataFrame:
    """side=-sign(funding)：资金费为正时做空收取资金费。"""
    out = intervals.copy()
    if out.empty:
        return out
    rate = out["funding_rate"].astype(float)
    side = -np.sign(rate.replace(0.0, np.nan))
    side = side.fillna(0.0)
    if low_vol_only:
        active = (out["vol"] <= float(vol_median)) & (side != 0.0)
    else:
        active = side != 0.0
    out["side"] = np.where(active, side, 0.0)
    out["active"] = out["side"] != 0.0
    # 多头支付正资金费：funding_pnl = side * (-rate)；空头 side=-1 且 rate>0 → +rate
    out["funding_pnl"] = np.where(out["active"], out["side"] * (-rate), 0.0)
    out["price_pnl"] = np.where(out["active"], out["side"] * out["gross_price_ret"], 0.0)
    out["cost"] = np.where(out["active"], float(round_trip_cost), 0.0)
    out["net_pnl"] = out["funding_pnl"] + out["price_pnl"] - out["cost"]
    return out


def apply_hold_until_sign_flip_rule(
    intervals: pd.DataFrame,
    *,
    round_trip_cost: float,
    force_flat_at_end: bool = True,
) -> pd.DataFrame:
    """跨结算持有：仓位=-sign(funding)，符号不变不换仓；仅换仓计成本。

    成本：开/平各 0.5*round_trip；反向翻转=1.0*round_trip。
    rate==0 时不触发换仓（维持原仓），该期 funding_pnl=0。
    切片末若仍持仓且 force_flat_at_end，追加 0.5*round_trip 平仓成本（记在最后一行）。
    """
    out = intervals.copy()
    if out.empty:
        return out
    out = out.sort_values("start").reset_index(drop=True)
    n = len(out)
    sides = np.zeros(n, dtype=float)
    costs = np.zeros(n, dtype=float)
    funding_pnls = np.zeros(n, dtype=float)
    price_pnls = np.zeros(n, dtype=float)
    flips = np.zeros(n, dtype=bool)

    pos = 0.0
    half = 0.5 * float(round_trip_cost)
    full = float(round_trip_cost)
    for i, row in enumerate(out.itertuples(index=False)):
        rate = float(row.funding_rate)
        if rate == 0.0 or not math.isfinite(rate):
            desired = pos
        else:
            desired = float(-np.sign(rate))
        cost = 0.0
        if desired != pos:
            if pos == 0.0 or desired == 0.0:
                cost = half
            else:
                cost = full
            flips[i] = True
            pos = desired
        sides[i] = pos
        costs[i] = cost
        if pos != 0.0:
            funding_pnls[i] = pos * (-rate)
            price_pnls[i] = pos * float(row.gross_price_ret)

    if force_flat_at_end and pos != 0.0:
        costs[-1] += half
        pos = 0.0

    out["side"] = sides
    out["active"] = sides != 0.0
    out["flipped"] = flips
    out["funding_pnl"] = funding_pnls
    out["price_pnl"] = price_pnls
    out["cost"] = costs
    out["net_pnl"] = out["funding_pnl"] + out["price_pnl"] - out["cost"]
    return out


def apply_extreme_reversal_rule(
    intervals: pd.DataFrame,
    *,
    lower_threshold: float,
    upper_threshold: float,
    hold_intervals: int,
    round_trip_cost: float,
    signal_column: str = "funding_rate",
) -> pd.DataFrame:
    """极端值反转：signal<=lower 做多、>=upper 做空，固定持有 hold_intervals 区间。

    signal_column 指定入场信号列（默认 funding_rate；REF-6D 用 basis_bps）。
    与 sign-carry 的区别：只在信号极端时入场（非全样本），固定持有期后平仓
    （非持有到下结算或符号翻转），收益来源是价格反转而非 funding 费用。
    funding_pnl 始终按 funding_rate 算（持仓期间实际资金费），但主判据是 net_pnl。

    入场时计开仓 0.5*round_trip；持有 N 区间后计平仓 0.5*round_trip。每个区间记录
    该区间持仓的 funding/price 盈亏；成本只在开仓和平仓区间计。
    """
    out = intervals.copy()
    if out.empty:
        return out
    if signal_column not in out.columns:
        raise ValueError(f"信号列 {signal_column} 不存在于 intervals")
    out = out.sort_values("start").reset_index(drop=True)
    n = len(out)
    sides = np.zeros(n, dtype=float)
    costs = np.zeros(n, dtype=float)
    funding_pnls = np.zeros(n, dtype=float)
    price_pnls = np.zeros(n, dtype=float)

    half = 0.5 * float(round_trip_cost)
    hold = int(hold_intervals)
    if hold < 1:
        hold = 1
    pos = 0.0
    remaining = 0  # 剩余持有区间数（含当前）
    for i in range(n):
        signal = float(out.iloc[i][signal_column])
        rate = float(out.iloc[i]["funding_rate"]) if "funding_rate" in out.columns else 0.0
        gross_ret = float(out.iloc[i]["gross_price_ret"])
        # 若上一笔持仓到期，平仓
        if pos != 0.0 and remaining <= 0:
            costs[i] += half
            pos = 0.0
        # 无持仓时判断是否入场（用信号列）
        if pos == 0.0 and math.isfinite(signal) and signal != 0.0:
            if signal <= float(lower_threshold):
                pos = 1.0
                costs[i] += half
                remaining = hold
            elif signal >= float(upper_threshold):
                pos = -1.0
                costs[i] += half
                remaining = hold
        sides[i] = pos
        if pos != 0.0:
            funding_pnls[i] = pos * (-rate)
            price_pnls[i] = pos * gross_ret
            remaining -= 1
    # 切片末若仍持仓，平仓成本记末行
    if pos != 0.0:
        costs[-1] += half
        pos = 0.0

    out["side"] = sides
    out["active"] = sides != 0.0
    out["funding_pnl"] = funding_pnls
    out["price_pnl"] = price_pnls
    out["cost"] = costs
    out["net_pnl"] = out["funding_pnl"] + out["price_pnl"] - out["cost"]
    return out


def apply_joint_reversal_rule(
    intervals: pd.DataFrame,
    *,
    level_column: str,
    delta_column: str,
    level_threshold: float,
    delta_threshold: float,
    hold_intervals: int,
    round_trip_cost: float,
) -> pd.DataFrame:
    """联合反转：level>=thr 且 delta>=thr 时做空（双重确认拥挤），固定持有。

    只做空（上侧联合），不做多（诊断显示下侧不显著）。funding_pnl 按 funding_rate 算。
    """
    out = intervals.copy()
    if out.empty:
        return out
    for col in (level_column, delta_column, "funding_rate", "gross_price_ret"):
        if col not in out.columns:
            raise ValueError(f"缺少列 {col}")
    out = out.sort_values("start").reset_index(drop=True)
    n = len(out)
    sides = np.zeros(n, dtype=float)
    costs = np.zeros(n, dtype=float)
    funding_pnls = np.zeros(n, dtype=float)
    price_pnls = np.zeros(n, dtype=float)
    half = 0.5 * float(round_trip_cost)
    hold = max(1, int(hold_intervals))
    pos = 0.0
    remaining = 0
    for i in range(n):
        level = float(out.iloc[i][level_column])
        delta = float(out.iloc[i][delta_column])
        rate = float(out.iloc[i]["funding_rate"])
        gross_ret = float(out.iloc[i]["gross_price_ret"])
        if pos != 0.0 and remaining <= 0:
            costs[i] += half
            pos = 0.0
        if pos == 0.0 and math.isfinite(level) and math.isfinite(delta) and level != 0.0 and delta != 0.0:
            if level >= float(level_threshold) and delta >= float(delta_threshold):
                pos = -1.0
                costs[i] += half
                remaining = hold
        sides[i] = pos
        if pos != 0.0:
            funding_pnls[i] = pos * (-rate)
            price_pnls[i] = pos * gross_ret
            remaining -= 1
    if pos != 0.0:
        costs[-1] += half
        pos = 0.0
    out["side"] = sides
    out["active"] = sides != 0.0
    out["funding_pnl"] = funding_pnls
    out["price_pnl"] = price_pnls
    out["cost"] = costs
    out["net_pnl"] = out["funding_pnl"] + out["price_pnl"] - out["cost"]
    return out


def _sharpe(net: pd.Series) -> float | None:
    x = net.astype(float).dropna()
    if len(x) < 3 or float(x.std(ddof=1)) == 0.0:
        return None
    # 按结算事件夏普，再年化约按 3 次/日 * 365
    return float(x.mean() / x.std(ddof=1) * math.sqrt(3 * 365))


def summarize_rule(pnl: pd.DataFrame) -> dict:
    if pnl.empty:
        return {
            "n_intervals": 0, "n_active": 0, "active_rate": 0.0,
            "mean_net": None, "total_net": 0.0, "sharpe": None,
            "funding_sum": 0.0, "price_sum": 0.0, "cost_sum": 0.0,
            "hit_rate": None,
        }
    active = pnl.loc[pnl["active"]]
    net = active["net_pnl"] if len(active) else pd.Series(dtype=float)
    return {
        "n_intervals": int(len(pnl)),
        "n_active": int(len(active)),
        "active_rate": float(len(active) / len(pnl)),
        "mean_net": float(net.mean()) if len(net) else None,
        "total_net": float(net.sum()) if len(net) else 0.0,
        "sharpe": _sharpe(net) if len(net) else None,
        "funding_sum": float(active["funding_pnl"].sum()) if len(active) else 0.0,
        "price_sum": float(active["price_pnl"].sum()) if len(active) else 0.0,
        "cost_sum": float(active["cost"].sum()) if len(active) else 0.0,
        "hit_rate": float((net > 0).mean()) if len(net) else None,
    }


def run_ref6_train_only_probe(
    *,
    root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    protocol: Ref6Protocol | None = None,
) -> dict:
    protocol = protocol or Ref6Protocol()
    root = Path(root)
    reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    mark, funding_raw, known_gaps = load_perp_mark_and_funding(
        protocol.symbol, exchange_id=protocol.exchange_id,
        timeframe=protocol.timeframe, root=root,
    )
    funding = exclude_known_funding_gap(funding_raw)
    intervals = build_settlement_intervals(funding)
    annotated = annotate_intervals(
        intervals, mark, vol_lookback_bars=protocol.vol_lookback_bars,
    )
    if annotated.empty:
        raise RuntimeError("无可用结算区间（检查 mark/funding 覆盖）")

    data_end = mark.index.max()
    splits = compute_splits(
        months=protocol.months,
        holdout_months=DEFAULT_HOLDOUT_MONTHS,
        val_months=DEFAULT_VAL_MONTHS,
        embargo_days=DEFAULT_EMBARGO_DAYS,
        end=data_end,
    )
    train_start, train_end = splits["train"]
    train_ann = annotated[(annotated["start"] >= train_start) & (annotated["start"] <= train_end)]
    if len(train_ann) < 50:
        raise RuntimeError(f"train 结算区间过少: {len(train_ann)}")

    cut = int(len(train_ann) * protocol.fit_frac)
    cut = min(max(cut, 20), len(train_ann) - 20)
    fit = train_ann.iloc[:cut].copy()
    oos = train_ann.iloc[cut:].copy()
    vol_median = float(fit["vol"].median())

    folder = dataset_dir(root, protocol.exchange_id, _inst_id(protocol.symbol))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    rt_base = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    rt_2x = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0

    fit_rule = apply_sign_carry_rule(fit, vol_median=vol_median, low_vol_only=True, round_trip_cost=rt_base)
    oos_base = apply_sign_carry_rule(oos, vol_median=vol_median, low_vol_only=True, round_trip_cost=rt_base)
    oos_2x = apply_sign_carry_rule(oos, vol_median=vol_median, low_vol_only=True, round_trip_cost=rt_2x)
    # 诊断对照（不参与主结论选参）：全程 sign-carry
    oos_all_regimes = apply_sign_carry_rule(oos, vol_median=vol_median, low_vol_only=False, round_trip_cost=rt_base)

    primary = summarize_rule(oos_2x)
    # 预注册硬门槛：2x成本后 OOS 总净收益>0 且夏普>0，否则 REJECT（仍不碰 validation）
    verdict = "reject"
    reason = "train-OOS 2x成本后未同时满足 total_net>0 且 sharpe>0"
    if primary["total_net"] is not None and primary["sharpe"] is not None:
        if primary["total_net"] > 0 and primary["sharpe"] > 0:
            verdict = "needs_validation"
            reason = "train-OOS 2x成本后净收益与夏普均为正；可进入预注册 validation（仍排除空洞）"
        elif primary["total_net"] <= 0:
            reason = f"train-OOS 2x成本 total_net={primary['total_net']:.6f}<=0"
        else:
            reason = f"train-OOS 2x成本 sharpe={primary['sharpe']:.4f}<=0"

    fp = data_fingerprint(
        "crypto_strategy",
        {"kind": "crypto_strategy", "timeframe": protocol.timeframe},
        root=root,
    )
    prereg = {
        "schema_version": PROTOCOL_VERSION,
        "family_id": protocol.family_id,
        "protocol": asdict(protocol),
        "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "data_fingerprint": fp,
        "known_gaps_file": [g for g in known_gaps],
        "gap_exclude": {
            "start": str(GAP_EXCLUDE_START),
            "end": str(GAP_EXCLUDE_END),
            "policy": "drop_intervals_spanning_gt_24h_and_exclude_interior_settlements",
        },
        "fit_frozen": {
            "vol_median": vol_median,
            "fit_intervals": int(len(fit)),
            "oos_intervals": int(len(oos)),
            "train_window": [str(train_start), str(train_end)],
            "round_trip_cost_base": rt_base,
            "round_trip_cost_2x": rt_2x,
        },
    }
    prereg_path = exp_dir / "ref6_funding_carry_prereg.json"
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    result = {
        "family_id": protocol.family_id,
        "verdict": verdict,
        "reason": reason,
        "split": "train-only-inner-oos",
        "windows": {
            "harness_train": [str(train_start), str(train_end)],
            "fit": [str(fit["start"].iloc[0]), str(fit["start"].iloc[-1])],
            "oos": [str(oos["start"].iloc[0]), str(oos["start"].iloc[-1])],
        },
        "fit_vol_median": vol_median,
        "metrics": {
            "fit_base": summarize_rule(fit_rule),
            "oos_base": summarize_rule(oos_base),
            "oos_2x_primary": primary,
            "oos_all_regimes_base_diagnostic": summarize_rule(oos_all_regimes),
        },
        "data_fingerprint": fp,
        "prereg_path": str(prereg_path),
        "n_funding_raw": int(len(funding_raw)),
        "n_funding_after_gap_exclude": int(len(funding)),
        "n_intervals_annotated": int(len(annotated)),
        "n_intervals_used": int(len(intervals)),
    }
    probe_path = exp_dir / "ref6_funding_carry_train_probe.json"
    probe_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["probe_path"] = str(probe_path)
    return result


def run_ref6b_train_only_probe(
    *,
    root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    protocol: Ref6bProtocol | None = None,
) -> dict:
    protocol = protocol or Ref6bProtocol()
    root = Path(root)
    reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    mark, funding_raw, known_gaps = load_perp_mark_and_funding(
        protocol.symbol, exchange_id=protocol.exchange_id,
        timeframe=protocol.timeframe, root=root,
    )
    funding = exclude_known_funding_gap(funding_raw)
    intervals = build_settlement_intervals(funding)
    annotated = annotate_intervals(
        intervals, mark, vol_lookback_bars=protocol.vol_lookback_bars,
    )
    if annotated.empty:
        raise RuntimeError("无可用结算区间（检查 mark/funding 覆盖）")

    data_end = mark.index.max()
    splits = compute_splits(
        months=protocol.months,
        holdout_months=DEFAULT_HOLDOUT_MONTHS,
        val_months=DEFAULT_VAL_MONTHS,
        embargo_days=DEFAULT_EMBARGO_DAYS,
        end=data_end,
    )
    train_start, train_end = splits["train"]
    train_ann = annotated[(annotated["start"] >= train_start) & (annotated["start"] <= train_end)]
    if len(train_ann) < 50:
        raise RuntimeError(f"train 结算区间过少: {len(train_ann)}")

    cut = int(len(train_ann) * protocol.fit_frac)
    cut = min(max(cut, 20), len(train_ann) - 20)
    fit = train_ann.iloc[:cut].copy()
    oos = train_ann.iloc[cut:].copy()

    folder = dataset_dir(root, protocol.exchange_id, _inst_id(protocol.symbol))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    rt_base = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    rt_2x = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0

    fit_rule = apply_hold_until_sign_flip_rule(fit, round_trip_cost=rt_base)
    oos_base = apply_hold_until_sign_flip_rule(oos, round_trip_cost=rt_base)
    oos_2x = apply_hold_until_sign_flip_rule(oos, round_trip_cost=rt_2x)
    # 诊断：每结算翻转（无 vol 闸）— 不参与选参，只对照换手是否下降
    oos_flip_every = apply_sign_carry_rule(
        oos, vol_median=0.0, low_vol_only=False, round_trip_cost=rt_base,
    )

    primary = summarize_rule(oos_2x)
    n_flips = int(oos_2x["flipped"].sum()) if "flipped" in oos_2x.columns else None
    verdict = "reject"
    reason = "train-OOS 2x成本后未同时满足 total_net>0 且 sharpe>0"
    if primary["total_net"] is not None and primary["sharpe"] is not None:
        if primary["total_net"] > 0 and primary["sharpe"] > 0:
            verdict = "needs_validation"
            reason = "train-OOS 2x成本后净收益与夏普均为正；可进入预注册 validation（仍排除空洞）"
        elif primary["total_net"] <= 0:
            reason = f"train-OOS 2x成本 total_net={primary['total_net']:.6f}<=0"
        else:
            reason = f"train-OOS 2x成本 sharpe={primary['sharpe']:.4f}<=0"

    fp = data_fingerprint(
        "crypto_strategy",
        {"kind": "crypto_strategy", "timeframe": protocol.timeframe},
        root=root,
    )
    prereg = {
        "schema_version": PROTOCOL_VERSION,
        "family_id": protocol.family_id,
        "orthogonal_to": FAMILY_ID,
        "protocol": asdict(protocol),
        "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "data_fingerprint": fp,
        "known_gaps_file": [g for g in known_gaps],
        "gap_exclude": {
            "start": str(GAP_EXCLUDE_START),
            "end": str(GAP_EXCLUDE_END),
            "policy": "drop_intervals_spanning_gt_24h_and_exclude_interior_settlements",
        },
        "fit_frozen": {
            "fit_intervals": int(len(fit)),
            "oos_intervals": int(len(oos)),
            "train_window": [str(train_start), str(train_end)],
            "round_trip_cost_base": rt_base,
            "round_trip_cost_2x": rt_2x,
            "cost_policy": "half_rt_open_or_flat; full_rt_reverse; half_rt_force_flat_at_slice_end",
            "vol_gate": False,
        },
    }
    prereg_path = exp_dir / "ref6b_funding_hold_flip_prereg.json"
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    result = {
        "family_id": protocol.family_id,
        "orthogonal_to": FAMILY_ID,
        "verdict": verdict,
        "reason": reason,
        "split": "train-only-inner-oos",
        "windows": {
            "harness_train": [str(train_start), str(train_end)],
            "fit": [str(fit["start"].iloc[0]), str(fit["start"].iloc[-1])],
            "oos": [str(oos["start"].iloc[0]), str(oos["start"].iloc[-1])],
        },
        "oos_n_position_changes": n_flips,
        "metrics": {
            "fit_base": summarize_rule(fit_rule),
            "oos_base": summarize_rule(oos_base),
            "oos_2x_primary": primary,
            "oos_flip_every_settlement_base_diagnostic": summarize_rule(oos_flip_every),
        },
        "data_fingerprint": fp,
        "prereg_path": str(prereg_path),
        "n_funding_raw": int(len(funding_raw)),
        "n_funding_after_gap_exclude": int(len(funding)),
        "n_intervals_annotated": int(len(annotated)),
        "n_intervals_used": int(len(intervals)),
    }
    probe_path = exp_dir / "ref6b_funding_hold_flip_train_probe.json"
    probe_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["probe_path"] = str(probe_path)
    return result


def run_ref6c_train_only_probe(
    *,
    root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    protocol: Ref6cProtocol | None = None,
) -> dict:
    """REF-6C：funding 极端值反转信号（价格 alpha，非 carry 收费）train-only 探针。"""
    protocol = protocol or Ref6cProtocol()
    root = Path(root)
    reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    mark, funding_raw, known_gaps = load_perp_mark_and_funding(
        protocol.symbol, exchange_id=protocol.exchange_id,
        timeframe=protocol.timeframe, root=root,
    )
    funding = exclude_known_funding_gap(funding_raw)
    intervals = build_settlement_intervals(funding)
    annotated = annotate_intervals(
        intervals, mark, vol_lookback_bars=protocol.vol_lookback_bars,
    )
    if annotated.empty:
        raise RuntimeError("无可用结算区间（检查 mark/funding 覆盖）")

    data_end = mark.index.max()
    splits = compute_splits(
        months=protocol.months,
        holdout_months=DEFAULT_HOLDOUT_MONTHS,
        val_months=DEFAULT_VAL_MONTHS,
        embargo_days=DEFAULT_EMBARGO_DAYS,
        end=data_end,
    )
    train_start, train_end = splits["train"]
    train_ann = annotated[(annotated["start"] >= train_start) & (annotated["start"] <= train_end)]
    if len(train_ann) < 50:
        raise RuntimeError(f"train 结算区间过少: {len(train_ann)}")

    cut = int(len(train_ann) * protocol.fit_frac)
    cut = min(max(cut, 20), len(train_ann) - 20)
    fit = train_ann.iloc[:cut].copy()
    oos = train_ann.iloc[cut:].copy()

    # 阈值在 fit 段固定后冻结，不在 OOS 调
    fit_rate = fit["funding_rate"].astype(float)
    lower_thr = float(fit_rate.quantile(protocol.lower_quantile))
    upper_thr = float(fit_rate.quantile(protocol.upper_quantile))

    folder = dataset_dir(root, protocol.exchange_id, _inst_id(protocol.symbol))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    rt_base = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    rt_2x = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0

    fit_rule = apply_extreme_reversal_rule(
        fit, lower_threshold=lower_thr, upper_threshold=upper_thr,
        hold_intervals=protocol.hold_intervals, round_trip_cost=rt_base,
    )
    oos_base = apply_extreme_reversal_rule(
        oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
        hold_intervals=protocol.hold_intervals, round_trip_cost=rt_base,
    )
    oos_2x = apply_extreme_reversal_rule(
        oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
        hold_intervals=protocol.hold_intervals, round_trip_cost=rt_2x,
    )
    # 诊断对照：全样本 sign-carry（REF-6 式），不参与选参，只对照反转信号是否优于收费
    oos_sign_carry_diag = apply_sign_carry_rule(
        oos, vol_median=0.0, low_vol_only=False, round_trip_cost=rt_base,
    )

    primary = summarize_rule(oos_2x)
    verdict = "reject"
    reason = "train-OOS 2x成本后未同时满足 total_net>0 且 sharpe>0"
    if primary["total_net"] is not None and primary["sharpe"] is not None:
        if primary["total_net"] > 0 and primary["sharpe"] > 0:
            verdict = "needs_validation"
            reason = "train-OOS 2x成本后净收益与夏普均为正；可进入预注册 validation（仍排除空洞）"
        elif primary["total_net"] <= 0:
            reason = f"train-OOS 2x成本 total_net={primary['total_net']:.6f}<=0"
        else:
            reason = f"train-OOS 2x成本 sharpe={primary['sharpe']:.4f}<=0"

    fp = data_fingerprint(
        "crypto_strategy",
        {"kind": "crypto_strategy", "timeframe": protocol.timeframe},
        root=root,
    )
    prereg = {
        "schema_version": PROTOCOL_VERSION,
        "family_id": protocol.family_id,
        "orthogonal_to": (FAMILY_ID, FAMILY_ID_HOLD_FLIP),
        "protocol": asdict(protocol),
        "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "data_fingerprint": fp,
        "known_gaps_file": [g for g in known_gaps],
        "gap_exclude": {
            "start": str(GAP_EXCLUDE_START),
            "end": str(GAP_EXCLUDE_END),
            "policy": "drop_intervals_spanning_gt_24h_and_exclude_interior_settlements",
        },
        "fit_frozen": {
            "fit_intervals": int(len(fit)),
            "oos_intervals": int(len(oos)),
            "train_window": [str(train_start), str(train_end)],
            "round_trip_cost_base": rt_base,
            "round_trip_cost_2x": rt_2x,
            "lower_threshold": lower_thr,
            "upper_threshold": upper_thr,
            "lower_quantile": protocol.lower_quantile,
            "upper_quantile": protocol.upper_quantile,
            "hold_intervals": protocol.hold_intervals,
            "cost_policy": "half_rt_open; half_rt_close_after_hold_intervals",
            "vol_gate": False,
            "alpha_source": "price_reversal_not_funding_carry",
        },
    }
    prereg_path = exp_dir / "ref6c_funding_extreme_reversal_prereg.json"
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    result = {
        "family_id": protocol.family_id,
        "orthogonal_to": (FAMILY_ID, FAMILY_ID_HOLD_FLIP),
        "verdict": verdict,
        "reason": reason,
        "split": "train-only-inner-oos",
        "windows": {
            "harness_train": [str(train_start), str(train_end)],
            "fit": [str(fit["start"].iloc[0]), str(fit["start"].iloc[-1])],
            "oos": [str(oos["start"].iloc[0]), str(oos["start"].iloc[-1])],
        },
        "fit_frozen_thresholds": {"lower": lower_thr, "upper": upper_thr},
        "metrics": {
            "fit_base": summarize_rule(fit_rule),
            "oos_base": summarize_rule(oos_base),
            "oos_2x_primary": primary,
            "oos_sign_carry_base_diagnostic": summarize_rule(oos_sign_carry_diag),
        },
        "data_fingerprint": fp,
        "prereg_path": str(prereg_path),
        "n_funding_raw": int(len(funding_raw)),
        "n_funding_after_gap_exclude": int(len(funding)),
        "n_intervals_annotated": int(len(annotated)),
        "n_intervals_used": int(len(intervals)),
    }
    probe_path = exp_dir / "ref6c_funding_extreme_reversal_train_probe.json"
    probe_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["probe_path"] = str(probe_path)
    return result


def run_ref6c_multiwindow_diagnostic(
    *,
    n_windows: int = 6,
    root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    protocol: Ref6cProtocol | None = None,
) -> dict:
    """REF-6C 多窗口稳健性诊断（纯诊断，不改 verdict、不进 validation、不调参）。

    用 multiwindow_windows 切 n_windows 个不重叠历史窗口，每个窗内按 fit_frac
    切 fit/oos，阈值在每窗 fit 段独立冻结后跑 oos。汇总每窗 1x/2x sharpe、
    total_net、active_rate，看反转信号是否跨 regime 稳健。不消费 holdout。
    """
    protocol = protocol or Ref6cProtocol()
    root = Path(root)
    reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    mark, funding_raw, known_gaps = load_perp_mark_and_funding(
        protocol.symbol, exchange_id=protocol.exchange_id,
        timeframe=protocol.timeframe, root=root,
    )
    funding = exclude_known_funding_gap(funding_raw)
    intervals = build_settlement_intervals(funding)
    annotated = annotate_intervals(
        intervals, mark, vol_lookback_bars=protocol.vol_lookback_bars,
    )
    if annotated.empty:
        raise RuntimeError("无可用结算区间（检查 mark/funding 覆盖）")

    folder = dataset_dir(root, protocol.exchange_id, _inst_id(protocol.symbol))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    rt_base = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    rt_2x = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0

    data_end = mark.index.max()
    windows = multiwindow_windows(
        data_end, n_windows,
        holdout_months=DEFAULT_HOLDOUT_MONTHS,
        val_months=DEFAULT_VAL_MONTHS,
        embargo_days=DEFAULT_EMBARGO_DAYS,
    )

    per_window: list[dict] = []
    for i, (anchor, (val_start, val_end)) in enumerate(windows):
        win_ann = annotated[
            (annotated["start"] >= val_start) & (annotated["start"] <= val_end)
        ].copy()
        if len(win_ann) < 60:
            per_window.append({
                "window_index": i, "anchor": str(anchor),
                "val_window": [str(val_start), str(val_end)],
                "status": "skipped_too_few_intervals", "n_intervals": int(len(win_ann)),
            })
            continue
        cut = int(len(win_ann) * protocol.fit_frac)
        cut = min(max(cut, 20), len(win_ann) - 20)
        fit = win_ann.iloc[:cut].copy()
        oos = win_ann.iloc[cut:].copy()
        fit_rate = fit["funding_rate"].astype(float)
        lower_thr = float(fit_rate.quantile(protocol.lower_quantile))
        upper_thr = float(fit_rate.quantile(protocol.upper_quantile))
        oos_base = apply_extreme_reversal_rule(
            oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
            hold_intervals=protocol.hold_intervals, round_trip_cost=rt_base,
        )
        oos_2x = apply_extreme_reversal_rule(
            oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
            hold_intervals=protocol.hold_intervals, round_trip_cost=rt_2x,
        )
        per_window.append({
            "window_index": i, "anchor": str(anchor),
            "val_window": [str(val_start), str(val_end)],
            "status": "ok",
            "n_fit": int(len(fit)), "n_oos": int(len(oos)),
            "lower_threshold": lower_thr, "upper_threshold": upper_thr,
            "oos_1x": summarize_rule(oos_base),
            "oos_2x": summarize_rule(oos_2x),
        })

    # 跨窗聚合（只对 status=ok 的窗）
    ok_windows = [w for w in per_window if w.get("status") == "ok"]
    aggregation = {
        "n_windows_requested": n_windows,
        "n_windows_ok": len(ok_windows),
        "n_windows_skipped": n_windows - len(ok_windows),
    }
    if ok_windows:
        sharpe_1x = [w["oos_1x"]["sharpe"] for w in ok_windows if w["oos_1x"]["sharpe"] is not None]
        sharpe_2x = [w["oos_2x"]["sharpe"] for w in ok_windows if w["oos_2x"]["sharpe"] is not None]
        net_1x = [w["oos_1x"]["total_net"] for w in ok_windows if w["oos_1x"]["total_net"] is not None]
        net_2x = [w["oos_2x"]["total_net"] for w in ok_windows if w["oos_2x"]["total_net"] is not None]
        aggregation.update({
            "sharpe_1x_positive_windows": int(sum(1 for s in sharpe_1x if s > 0)),
            "sharpe_1x_mean": float(np.mean(sharpe_1x)) if sharpe_1x else None,
            "sharpe_1x_min": float(np.min(sharpe_1x)) if sharpe_1x else None,
            "sharpe_1x_max": float(np.max(sharpe_1x)) if sharpe_1x else None,
            "sharpe_2x_positive_windows": int(sum(1 for s in sharpe_2x if s > 0)),
            "net_1x_positive_windows": int(sum(1 for n in net_1x if n > 0)),
            "net_2x_positive_windows": int(sum(1 for n in net_2x if n > 0)),
            "net_1x_mean": float(np.mean(net_1x)) if net_1x else None,
            "net_2x_mean": float(np.mean(net_2x)) if net_2x else None,
        })

    fp = data_fingerprint(
        "crypto_strategy",
        {"kind": "crypto_strategy", "timeframe": protocol.timeframe},
        root=root,
    )
    result = {
        "family_id": protocol.family_id,
        "diagnostic": "multiwindow_robustness_pure_diagnostic",
        "disclaimer": "纯诊断，不改REF-6C的2x REJECT verdict，不进validation/holdout，不调参",
        "n_windows": n_windows,
        "aggregation": aggregation,
        "per_window": per_window,
        "data_fingerprint": fp,
        "round_trip_cost_base": rt_base,
        "round_trip_cost_2x": rt_2x,
    }
    diag_path = exp_dir / "ref6c_multiwindow_diagnostic.json"
    diag_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["diag_path"] = str(diag_path)
    return result


def run_ref6d_train_only_probe(
    *,
    root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    protocol: Ref6dProtocol | None = None,
) -> dict:
    """REF-6D：basis 极端值反转信号 train-only 探针（不同数据维度，与 REF-6C 正交）。"""
    protocol = protocol or Ref6dProtocol()
    root = Path(root)
    reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    mark, funding_raw, known_gaps = load_perp_mark_and_funding(
        protocol.symbol, exchange_id=protocol.exchange_id,
        timeframe=protocol.timeframe, root=root,
    )
    basis = load_perp_basis(
        protocol.symbol, exchange_id=protocol.exchange_id,
        timeframe=protocol.timeframe, root=root,
    )
    funding = exclude_known_funding_gap(funding_raw)
    intervals = build_settlement_intervals(funding)
    annotated = annotate_intervals(intervals, mark, vol_lookback_bars=protocol.vol_lookback_bars)
    annotated = annotate_intervals_with_basis(annotated, basis)
    if annotated.empty:
        raise RuntimeError("无可用结算区间（检查 mark/funding/basis 覆盖）")

    data_end = mark.index.max()
    splits = compute_splits(
        months=protocol.months,
        holdout_months=DEFAULT_HOLDOUT_MONTHS,
        val_months=DEFAULT_VAL_MONTHS,
        embargo_days=DEFAULT_EMBARGO_DAYS,
        end=data_end,
    )
    train_start, train_end = splits["train"]
    train_ann = annotated[(annotated["start"] >= train_start) & (annotated["start"] <= train_end)]
    if len(train_ann) < 50:
        raise RuntimeError(f"train 结算区间过少: {len(train_ann)}")

    cut = int(len(train_ann) * protocol.fit_frac)
    cut = min(max(cut, 20), len(train_ann) - 20)
    fit = train_ann.iloc[:cut].copy()
    oos = train_ann.iloc[cut:].copy()

    fit_basis = fit["basis_bps"].astype(float)
    lower_thr = float(fit_basis.quantile(protocol.lower_quantile))
    upper_thr = float(fit_basis.quantile(protocol.upper_quantile))

    folder = dataset_dir(root, protocol.exchange_id, _inst_id(protocol.symbol))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    rt_base = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    rt_2x = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0

    fit_rule = apply_extreme_reversal_rule(
        fit, lower_threshold=lower_thr, upper_threshold=upper_thr,
        hold_intervals=protocol.hold_intervals, round_trip_cost=rt_base,
        signal_column="basis_bps",
    )
    oos_base = apply_extreme_reversal_rule(
        oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
        hold_intervals=protocol.hold_intervals, round_trip_cost=rt_base,
        signal_column="basis_bps",
    )
    oos_2x = apply_extreme_reversal_rule(
        oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
        hold_intervals=protocol.hold_intervals, round_trip_cost=rt_2x,
        signal_column="basis_bps",
    )

    primary = summarize_rule(oos_2x)
    verdict = "reject"
    reason = "train-OOS 2x成本后未同时满足 total_net>0 且 sharpe>0"
    if primary["total_net"] is not None and primary["sharpe"] is not None:
        if primary["total_net"] > 0 and primary["sharpe"] > 0:
            verdict = "needs_validation"
            reason = "train-OOS 2x成本后净收益与夏普均为正；可进入预注册 validation（仍排除空洞）"
        elif primary["total_net"] <= 0:
            reason = f"train-OOS 2x成本 total_net={primary['total_net']:.6f}<=0"
        else:
            reason = f"train-OOS 2x成本 sharpe={primary['sharpe']:.4f}<=0"

    fp = data_fingerprint(
        "crypto_strategy",
        {"kind": "crypto_strategy", "timeframe": protocol.timeframe},
        root=root,
    )
    prereg = {
        "schema_version": PROTOCOL_VERSION,
        "family_id": protocol.family_id,
        "orthogonal_to": (FAMILY_ID, FAMILY_ID_HOLD_FLIP, FAMILY_ID_EXTREME_REVERSAL),
        "protocol": asdict(protocol),
        "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "data_fingerprint": fp,
        "known_gaps_file": [g for g in known_gaps],
        "gap_exclude": {
            "start": str(GAP_EXCLUDE_START),
            "end": str(GAP_EXCLUDE_END),
            "policy": "drop_intervals_spanning_gt_24h_and_exclude_interior_settlements",
        },
        "fit_frozen": {
            "fit_intervals": int(len(fit)),
            "oos_intervals": int(len(oos)),
            "train_window": [str(train_start), str(train_end)],
            "round_trip_cost_base": rt_base,
            "round_trip_cost_2x": rt_2x,
            "lower_threshold_bps": lower_thr,
            "upper_threshold_bps": upper_thr,
            "lower_quantile": protocol.lower_quantile,
            "upper_quantile": protocol.upper_quantile,
            "hold_intervals": protocol.hold_intervals,
            "signal_column": "basis_bps",
            "alpha_source": "basis_extreme_reversal_not_funding",
        },
    }
    prereg_path = exp_dir / "ref6d_basis_extreme_reversal_prereg.json"
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    result = {
        "family_id": protocol.family_id,
        "orthogonal_to": (FAMILY_ID, FAMILY_ID_HOLD_FLIP, FAMILY_ID_EXTREME_REVERSAL),
        "verdict": verdict,
        "reason": reason,
        "split": "train-only-inner-oos",
        "windows": {
            "harness_train": [str(train_start), str(train_end)],
            "fit": [str(fit["start"].iloc[0]), str(fit["start"].iloc[-1])],
            "oos": [str(oos["start"].iloc[0]), str(oos["start"].iloc[-1])],
        },
        "fit_frozen_thresholds_bps": {"lower": lower_thr, "upper": upper_thr},
        "metrics": {
            "fit_base": summarize_rule(fit_rule),
            "oos_base": summarize_rule(oos_base),
            "oos_2x_primary": primary,
        },
        "data_fingerprint": fp,
        "prereg_path": str(prereg_path),
        "n_intervals_annotated": int(len(annotated)),
    }
    probe_path = exp_dir / "ref6d_basis_extreme_reversal_train_probe.json"
    probe_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["probe_path"] = str(probe_path)
    return result


def run_ref6d_multiwindow_diagnostic(
    *,
    n_windows: int = 6,
    root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    protocol: Ref6dProtocol | None = None,
) -> dict:
    """REF-6D 多窗口稳健性诊断（纯诊断，不改 verdict、不进 validation、不调参）。

    REF-6C 教训：单窗 t>2 可能是单 regime 运气，必须多窗口验证。
    """
    protocol = protocol or Ref6dProtocol()
    root = Path(root)
    reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    mark, funding_raw, known_gaps = load_perp_mark_and_funding(
        protocol.symbol, exchange_id=protocol.exchange_id,
        timeframe=protocol.timeframe, root=root,
    )
    basis = load_perp_basis(
        protocol.symbol, exchange_id=protocol.exchange_id,
        timeframe=protocol.timeframe, root=root,
    )
    funding = exclude_known_funding_gap(funding_raw)
    intervals = build_settlement_intervals(funding)
    annotated = annotate_intervals(intervals, mark, vol_lookback_bars=protocol.vol_lookback_bars)
    annotated = annotate_intervals_with_basis(annotated, basis)
    if annotated.empty:
        raise RuntimeError("无可用结算区间")

    folder = dataset_dir(root, protocol.exchange_id, _inst_id(protocol.symbol))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    rt_base = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    rt_2x = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0

    data_end = mark.index.max()
    windows = multiwindow_windows(
        data_end, n_windows,
        holdout_months=DEFAULT_HOLDOUT_MONTHS,
        val_months=DEFAULT_VAL_MONTHS,
        embargo_days=DEFAULT_EMBARGO_DAYS,
    )

    per_window: list[dict] = []
    for i, (anchor, (val_start, val_end)) in enumerate(windows):
        win_ann = annotated[
            (annotated["start"] >= val_start) & (annotated["start"] <= val_end)
        ].copy()
        if len(win_ann) < 60:
            per_window.append({
                "window_index": i, "anchor": str(anchor),
                "val_window": [str(val_start), str(val_end)],
                "status": "skipped_too_few_intervals", "n_intervals": int(len(win_ann)),
            })
            continue
        cut = int(len(win_ann) * protocol.fit_frac)
        cut = min(max(cut, 20), len(win_ann) - 20)
        fit = win_ann.iloc[:cut].copy()
        oos = win_ann.iloc[cut:].copy()
        fit_basis = fit["basis_bps"].astype(float)
        lower_thr = float(fit_basis.quantile(protocol.lower_quantile))
        upper_thr = float(fit_basis.quantile(protocol.upper_quantile))
        oos_base = apply_extreme_reversal_rule(
            oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
            hold_intervals=protocol.hold_intervals, round_trip_cost=rt_base,
            signal_column="basis_bps",
        )
        oos_2x = apply_extreme_reversal_rule(
            oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
            hold_intervals=protocol.hold_intervals, round_trip_cost=rt_2x,
            signal_column="basis_bps",
        )
        per_window.append({
            "window_index": i, "anchor": str(anchor),
            "val_window": [str(val_start), str(val_end)],
            "status": "ok",
            "n_fit": int(len(fit)), "n_oos": int(len(oos)),
            "lower_threshold_bps": lower_thr, "upper_threshold_bps": upper_thr,
            "oos_1x": summarize_rule(oos_base),
            "oos_2x": summarize_rule(oos_2x),
        })

    ok_windows = [w for w in per_window if w.get("status") == "ok"]
    aggregation = {
        "n_windows_requested": n_windows,
        "n_windows_ok": len(ok_windows),
        "n_windows_skipped": n_windows - len(ok_windows),
    }
    if ok_windows:
        sharpe_1x = [w["oos_1x"]["sharpe"] for w in ok_windows if w["oos_1x"]["sharpe"] is not None]
        net_1x = [w["oos_1x"]["total_net"] for w in ok_windows if w["oos_1x"]["total_net"] is not None]
        aggregation.update({
            "sharpe_1x_positive_windows": int(sum(1 for s in sharpe_1x if s > 0)),
            "sharpe_1x_mean": float(np.mean(sharpe_1x)) if sharpe_1x else None,
            "sharpe_1x_min": float(np.min(sharpe_1x)) if sharpe_1x else None,
            "sharpe_1x_max": float(np.max(sharpe_1x)) if sharpe_1x else None,
            "net_1x_positive_windows": int(sum(1 for n in net_1x if n > 0)),
            "net_1x_mean": float(np.mean(net_1x)) if net_1x else None,
        })

    fp = data_fingerprint(
        "crypto_strategy",
        {"kind": "crypto_strategy", "timeframe": protocol.timeframe},
        root=root,
    )
    result = {
        "family_id": protocol.family_id,
        "diagnostic": "multiwindow_robustness_pure_diagnostic",
        "disclaimer": "纯诊断，不改REF-6D verdict，不进validation/holdout，不调参",
        "n_windows": n_windows,
        "aggregation": aggregation,
        "per_window": per_window,
        "data_fingerprint": fp,
    }
    diag_path = exp_dir / "ref6d_multiwindow_diagnostic.json"
    diag_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["diag_path"] = str(diag_path)
    return result


def _annotate_with_basis_delta(annotated: pd.DataFrame) -> pd.DataFrame:
    """在已附 basis_bps 的 annotated 上加 basis_delta 列（一阶差分），丢弃首行 NaN。"""
    out = annotated.sort_values("start").reset_index(drop=True)
    out["basis_delta"] = out["basis_bps"].diff()
    return out.dropna(subset=["basis_delta"]).reset_index(drop=True)


def run_ref6e_train_only_probe(
    *,
    root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR,
    protocol: Ref6eProtocol | None = None,
) -> dict:
    """REF-6E：basis 动量单侧（溢价加速做空）反转信号 train-only 探针。"""
    protocol = protocol or Ref6eProtocol()
    root = Path(root)
    reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)

    mark, funding_raw, known_gaps = load_perp_mark_and_funding(
        protocol.symbol, exchange_id=protocol.exchange_id,
        timeframe=protocol.timeframe, root=root,
    )
    basis = load_perp_basis(protocol.symbol, exchange_id=protocol.exchange_id, timeframe=protocol.timeframe, root=root)
    funding = exclude_known_funding_gap(funding_raw)
    intervals = build_settlement_intervals(funding)
    annotated = annotate_intervals(intervals, mark, vol_lookback_bars=protocol.vol_lookback_bars)
    annotated = annotate_intervals_with_basis(annotated, basis)
    annotated = _annotate_with_basis_delta(annotated)
    if annotated.empty:
        raise RuntimeError("无可用结算区间（检查 mark/funding/basis 覆盖）")

    data_end = mark.index.max()
    splits = compute_splits(months=protocol.months, holdout_months=DEFAULT_HOLDOUT_MONTHS,
                            val_months=DEFAULT_VAL_MONTHS, embargo_days=DEFAULT_EMBARGO_DAYS, end=data_end)
    train_start, train_end = splits["train"]
    train_ann = annotated[(annotated["start"] >= train_start) & (annotated["start"] <= train_end)]
    if len(train_ann) < 50:
        raise RuntimeError(f"train 结算区间过少: {len(train_ann)}")
    cut = int(len(train_ann) * protocol.fit_frac)
    cut = min(max(cut, 20), len(train_ann) - 20)
    fit = train_ann.iloc[:cut].copy()
    oos = train_ann.iloc[cut:].copy()

    upper_thr = float(fit["basis_delta"].astype(float).quantile(protocol.upper_quantile))
    lower_thr = -1e18  # 下侧不入场（不对称诊断支撑）

    folder = dataset_dir(root, protocol.exchange_id, _inst_id(protocol.symbol))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    rt_base = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    rt_2x = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0

    fit_rule = apply_extreme_reversal_rule(
        fit, lower_threshold=lower_thr, upper_threshold=upper_thr,
        hold_intervals=protocol.hold_intervals, round_trip_cost=rt_base, signal_column="basis_delta")
    oos_base = apply_extreme_reversal_rule(
        oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
        hold_intervals=protocol.hold_intervals, round_trip_cost=rt_base, signal_column="basis_delta")
    oos_2x = apply_extreme_reversal_rule(
        oos, lower_threshold=lower_thr, upper_threshold=upper_thr,
        hold_intervals=protocol.hold_intervals, round_trip_cost=rt_2x, signal_column="basis_delta")

    primary = summarize_rule(oos_2x)
    verdict = "reject"
    reason = "train-OOS 2x成本后未同时满足 total_net>0 且 sharpe>0"
    if primary["total_net"] is not None and primary["sharpe"] is not None:
        if primary["total_net"] > 0 and primary["sharpe"] > 0:
            verdict = "needs_validation"
            reason = "train-OOS 2x成本后净收益与夏普均为正"
        elif primary["total_net"] <= 0:
            reason = f"train-OOS 2x成本 total_net={primary['total_net']:.6f}<=0"
        else:
            reason = f"train-OOS 2x成本 sharpe={primary['sharpe']:.4f}<=0"

    fp = data_fingerprint("crypto_strategy", {"kind": "crypto_strategy", "timeframe": protocol.timeframe}, root=root)
    prereg = {
        "schema_version": PROTOCOL_VERSION, "family_id": protocol.family_id,
        "orthogonal_to": (FAMILY_ID, FAMILY_ID_HOLD_FLIP, FAMILY_ID_EXTREME_REVERSAL, FAMILY_ID_BASIS_REVERSAL),
        "protocol": asdict(protocol), "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "data_fingerprint": fp, "known_gaps_file": [g for g in known_gaps],
        "gap_exclude": {"start": str(GAP_EXCLUDE_START), "end": str(GAP_EXCLUDE_END),
                        "policy": "drop_intervals_spanning_gt_24h_and_exclude_interior_settlements"},
        "fit_frozen": {"fit_intervals": int(len(fit)), "oos_intervals": int(len(oos)),
                       "train_window": [str(train_start), str(train_end)],
                       "round_trip_cost_base": rt_base, "round_trip_cost_2x": rt_2x,
                       "upper_threshold_delta_bps": upper_thr, "lower_threshold": "neg_inf_no_long_side",
                       "upper_quantile": protocol.upper_quantile, "hold_intervals": protocol.hold_intervals,
                       "signal_column": "basis_delta", "alpha_source": "basis_momentum_asymmetric_short_only"},
    }
    prereg_path = exp_dir / "ref6e_basis_momentum_prereg.json"
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    result = {
        "family_id": protocol.family_id,
        "orthogonal_to": (FAMILY_ID, FAMILY_ID_HOLD_FLIP, FAMILY_ID_EXTREME_REVERSAL, FAMILY_ID_BASIS_REVERSAL),
        "verdict": verdict, "reason": reason, "split": "train-only-inner-oos",
        "windows": {"harness_train": [str(train_start), str(train_end)],
                    "fit": [str(fit["start"].iloc[0]), str(fit["start"].iloc[-1])],
                    "oos": [str(oos["start"].iloc[0]), str(oos["start"].iloc[-1])]},
        "fit_frozen_upper_threshold_bps": upper_thr,
        "metrics": {"fit_base": summarize_rule(fit_rule), "oos_base": summarize_rule(oos_base),
                    "oos_2x_primary": primary},
        "data_fingerprint": fp, "prereg_path": str(prereg_path),
        "n_intervals_annotated": int(len(annotated)),
    }
    probe_path = exp_dir / "ref6e_basis_momentum_train_probe.json"
    probe_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["probe_path"] = str(probe_path)
    return result


def run_ref6e_multiwindow_diagnostic(
    *, n_windows: int = 6, root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR, protocol: Ref6eProtocol | None = None,
) -> dict:
    """REF-6E 多窗口稳健性诊断（纯诊断，不改 verdict、不进 validation、不调参）。"""
    protocol = protocol or Ref6eProtocol()
    root = Path(root); reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"; exp_dir.mkdir(parents=True, exist_ok=True)

    mark, funding_raw, known_gaps = load_perp_mark_and_funding(
        protocol.symbol, exchange_id=protocol.exchange_id, timeframe=protocol.timeframe, root=root)
    basis = load_perp_basis(protocol.symbol, exchange_id=protocol.exchange_id, timeframe=protocol.timeframe, root=root)
    funding = exclude_known_funding_gap(funding_raw)
    intervals = build_settlement_intervals(funding)
    annotated = annotate_intervals(intervals, mark, vol_lookback_bars=protocol.vol_lookback_bars)
    annotated = annotate_intervals_with_basis(annotated, basis)
    annotated = _annotate_with_basis_delta(annotated)
    if annotated.empty:
        raise RuntimeError("无可用结算区间")

    folder = dataset_dir(root, protocol.exchange_id, _inst_id(protocol.symbol))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    rt_base = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    rt_2x = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0

    data_end = mark.index.max()
    windows = multiwindow_windows(data_end, n_windows, holdout_months=DEFAULT_HOLDOUT_MONTHS,
                                  val_months=DEFAULT_VAL_MONTHS, embargo_days=DEFAULT_EMBARGO_DAYS)
    per_window: list[dict] = []
    for i, (anchor, (val_start, val_end)) in enumerate(windows):
        win_ann = annotated[(annotated["start"] >= val_start) & (annotated["start"] <= val_end)].copy()
        if len(win_ann) < 60:
            per_window.append({"window_index": i, "anchor": str(anchor), "val_window": [str(val_start), str(val_end)],
                               "status": "skipped_too_few_intervals", "n_intervals": int(len(win_ann))})
            continue
        cut = int(len(win_ann) * protocol.fit_frac); cut = min(max(cut, 20), len(win_ann) - 20)
        fit = win_ann.iloc[:cut].copy(); oos = win_ann.iloc[cut:].copy()
        upper_thr = float(fit["basis_delta"].astype(float).quantile(protocol.upper_quantile))
        oos_base = apply_extreme_reversal_rule(oos, lower_threshold=-1e18, upper_threshold=upper_thr,
                                               hold_intervals=protocol.hold_intervals, round_trip_cost=rt_base,
                                               signal_column="basis_delta")
        oos_2x = apply_extreme_reversal_rule(oos, lower_threshold=-1e18, upper_threshold=upper_thr,
                                             hold_intervals=protocol.hold_intervals, round_trip_cost=rt_2x,
                                             signal_column="basis_delta")
        per_window.append({"window_index": i, "anchor": str(anchor), "val_window": [str(val_start), str(val_end)],
                           "status": "ok", "n_fit": int(len(fit)), "n_oos": int(len(oos)),
                           "upper_threshold_delta_bps": upper_thr,
                           "oos_1x": summarize_rule(oos_base), "oos_2x": summarize_rule(oos_2x)})

    ok_windows = [w for w in per_window if w.get("status") == "ok"]
    aggregation = {"n_windows_requested": n_windows, "n_windows_ok": len(ok_windows),
                   "n_windows_skipped": n_windows - len(ok_windows)}
    if ok_windows:
        sharpe_1x = [w["oos_1x"]["sharpe"] for w in ok_windows if w["oos_1x"]["sharpe"] is not None]
        net_1x = [w["oos_1x"]["total_net"] for w in ok_windows if w["oos_1x"]["total_net"] is not None]
        aggregation.update({
            "sharpe_1x_positive_windows": int(sum(1 for s in sharpe_1x if s > 0)),
            "sharpe_1x_mean": float(np.mean(sharpe_1x)) if sharpe_1x else None,
            "sharpe_1x_min": float(np.min(sharpe_1x)) if sharpe_1x else None,
            "sharpe_1x_max": float(np.max(sharpe_1x)) if sharpe_1x else None,
            "net_1x_positive_windows": int(sum(1 for n in net_1x if n > 0)),
            "net_1x_mean": float(np.mean(net_1x)) if net_1x else None,
        })

    fp = data_fingerprint("crypto_strategy", {"kind": "crypto_strategy", "timeframe": protocol.timeframe}, root=root)
    result = {"family_id": protocol.family_id, "diagnostic": "multiwindow_robustness_pure_diagnostic",
              "disclaimer": "纯诊断，不改REF-6E verdict，不进validation/holdout，不调参",
              "n_windows": n_windows, "aggregation": aggregation, "per_window": per_window, "data_fingerprint": fp}
    diag_path = exp_dir / "ref6e_multiwindow_diagnostic.json"
    diag_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["diag_path"] = str(diag_path)
    return result


def _prepare_ref6f_annotated(protocol, root):
    """REF-6F 共用数据准备：加载 mark/funding/basis，附 basis_delta。"""
    mark, funding_raw, known_gaps = load_perp_mark_and_funding(
        protocol.symbol, exchange_id=protocol.exchange_id, timeframe=protocol.timeframe, root=root)
    basis = load_perp_basis(protocol.symbol, exchange_id=protocol.exchange_id, timeframe=protocol.timeframe, root=root)
    funding = exclude_known_funding_gap(funding_raw)
    intervals = build_settlement_intervals(funding)
    annotated = annotate_intervals(intervals, mark, vol_lookback_bars=protocol.vol_lookback_bars)
    annotated = annotate_intervals_with_basis(annotated, basis)
    annotated = _annotate_with_basis_delta(annotated)
    if annotated.empty:
        raise RuntimeError("无可用结算区间")
    folder = dataset_dir(root, protocol.exchange_id, _inst_id(protocol.symbol))
    costs = json.loads((folder / "costs.json").read_text(encoding="utf-8"))
    rt_base = float(costs["base"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    rt_2x = float(costs["2x"]["round_trip_taker_cost_bps_ex_funding"]) / 10_000.0
    return mark, annotated, known_gaps, rt_base, rt_2x


def run_ref6f_train_only_probe(
    *, root: Path | str = DATA_DIR, reports_dir: Path | str = REPORTS_DIR,
    protocol: Ref6fProtocol | None = None,
) -> dict:
    """REF-6F：basis水平+动量联合做空反转信号 train-only 探针。"""
    protocol = protocol or Ref6fProtocol()
    root = Path(root); reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"; exp_dir.mkdir(parents=True, exist_ok=True)
    mark, annotated, known_gaps, rt_base, rt_2x = _prepare_ref6f_annotated(protocol, root)
    data_end = mark.index.max()
    splits = compute_splits(months=protocol.months, holdout_months=DEFAULT_HOLDOUT_MONTHS,
                            val_months=DEFAULT_VAL_MONTHS, embargo_days=DEFAULT_EMBARGO_DAYS, end=data_end)
    train_start, train_end = splits["train"]
    train_ann = annotated[(annotated["start"] >= train_start) & (annotated["start"] <= train_end)]
    if len(train_ann) < 50:
        raise RuntimeError(f"train 结算区间过少: {len(train_ann)}")
    cut = int(len(train_ann) * protocol.fit_frac); cut = min(max(cut, 20), len(train_ann) - 20)
    fit = train_ann.iloc[:cut].copy(); oos = train_ann.iloc[cut:].copy()
    level_thr = float(fit["basis_bps"].astype(float).quantile(protocol.level_quantile))
    delta_thr = float(fit["basis_delta"].astype(float).quantile(protocol.delta_quantile))
    kw = dict(level_column="basis_bps", delta_column="basis_delta", level_threshold=level_thr,
              delta_threshold=delta_thr, hold_intervals=protocol.hold_intervals)
    fit_rule = apply_joint_reversal_rule(fit, round_trip_cost=rt_base, **kw)
    oos_base = apply_joint_reversal_rule(oos, round_trip_cost=rt_base, **kw)
    oos_2x = apply_joint_reversal_rule(oos, round_trip_cost=rt_2x, **kw)
    primary = summarize_rule(oos_2x)
    verdict = "reject"; reason = "train-OOS 2x成本后未同时满足 total_net>0 且 sharpe>0"
    if primary["total_net"] is not None and primary["sharpe"] is not None:
        if primary["total_net"] > 0 and primary["sharpe"] > 0:
            verdict = "needs_validation"; reason = "train-OOS 2x成本后净收益与夏普均为正"
        elif primary["total_net"] <= 0:
            reason = f"train-OOS 2x成本 total_net={primary['total_net']:.6f}<=0"
        else:
            reason = f"train-OOS 2x成本 sharpe={primary['sharpe']:.4f}<=0"
    fp = data_fingerprint("crypto_strategy", {"kind": "crypto_strategy", "timeframe": protocol.timeframe}, root=root)
    prereg = {"schema_version": PROTOCOL_VERSION, "family_id": protocol.family_id,
              "orthogonal_to": (FAMILY_ID_BASIS_REVERSAL, FAMILY_ID_BASIS_MOMENTUM),
              "protocol": asdict(protocol), "frozen_at": pd.Timestamp.now(tz="UTC").isoformat(),
              "data_fingerprint": fp, "known_gaps_file": [g for g in known_gaps],
              "gap_exclude": {"start": str(GAP_EXCLUDE_START), "end": str(GAP_EXCLUDE_END),
                              "policy": "drop_intervals_spanning_gt_24h_and_exclude_interior_settlements"},
              "fit_frozen": {"fit_intervals": int(len(fit)), "oos_intervals": int(len(oos)),
                             "train_window": [str(train_start), str(train_end)],
                             "round_trip_cost_base": rt_base, "round_trip_cost_2x": rt_2x,
                             "level_threshold_bps": level_thr, "delta_threshold_bps": delta_thr,
                             "level_quantile": protocol.level_quantile, "delta_quantile": protocol.delta_quantile,
                             "hold_intervals": protocol.hold_intervals,
                             "alpha_source": "basis_level_plus_momentum_joint_short"}}
    prereg_path = exp_dir / "ref6f_basis_joint_prereg.json"
    prereg_path.write_text(json.dumps(prereg, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result = {"family_id": protocol.family_id,
              "orthogonal_to": (FAMILY_ID_BASIS_REVERSAL, FAMILY_ID_BASIS_MOMENTUM),
              "verdict": verdict, "reason": reason, "split": "train-only-inner-oos",
              "windows": {"harness_train": [str(train_start), str(train_end)],
                          "fit": [str(fit["start"].iloc[0]), str(fit["start"].iloc[-1])],
                          "oos": [str(oos["start"].iloc[0]), str(oos["start"].iloc[-1])]},
              "fit_frozen_thresholds_bps": {"level": level_thr, "delta": delta_thr},
              "metrics": {"fit_base": summarize_rule(fit_rule), "oos_base": summarize_rule(oos_base),
                          "oos_2x_primary": primary},
              "data_fingerprint": fp, "prereg_path": str(prereg_path),
              "n_intervals_annotated": int(len(annotated))}
    probe_path = exp_dir / "ref6f_basis_joint_train_probe.json"
    probe_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["probe_path"] = str(probe_path)
    return result


def run_ref6f_multiwindow_diagnostic(
    *, n_windows: int = 6, root: Path | str = DATA_DIR,
    reports_dir: Path | str = REPORTS_DIR, protocol: Ref6fProtocol | None = None,
) -> dict:
    """REF-6F 多窗口稳健性诊断（纯诊断，不改 verdict、不进 validation、不调参）。"""
    protocol = protocol or Ref6fProtocol()
    root = Path(root); reports_dir = Path(reports_dir)
    exp_dir = reports_dir / "experiments"; exp_dir.mkdir(parents=True, exist_ok=True)
    mark, annotated, known_gaps, rt_base, rt_2x = _prepare_ref6f_annotated(protocol, root)
    data_end = mark.index.max()
    windows = multiwindow_windows(data_end, n_windows, holdout_months=DEFAULT_HOLDOUT_MONTHS,
                                  val_months=DEFAULT_VAL_MONTHS, embargo_days=DEFAULT_EMBARGO_DAYS)
    per_window: list[dict] = []
    for i, (anchor, (val_start, val_end)) in enumerate(windows):
        win_ann = annotated[(annotated["start"] >= val_start) & (annotated["start"] <= val_end)].copy()
        if len(win_ann) < 60:
            per_window.append({"window_index": i, "anchor": str(anchor), "val_window": [str(val_start), str(val_end)],
                               "status": "skipped_too_few_intervals", "n_intervals": int(len(win_ann))})
            continue
        cut = int(len(win_ann) * protocol.fit_frac); cut = min(max(cut, 20), len(win_ann) - 20)
        fit = win_ann.iloc[:cut].copy(); oos = win_ann.iloc[cut:].copy()
        level_thr = float(fit["basis_bps"].astype(float).quantile(protocol.level_quantile))
        delta_thr = float(fit["basis_delta"].astype(float).quantile(protocol.delta_quantile))
        kw = dict(level_column="basis_bps", delta_column="basis_delta", level_threshold=level_thr,
                  delta_threshold=delta_thr, hold_intervals=protocol.hold_intervals)
        oos_base = apply_joint_reversal_rule(oos, round_trip_cost=rt_base, **kw)
        oos_2x = apply_joint_reversal_rule(oos, round_trip_cost=rt_2x, **kw)
        per_window.append({"window_index": i, "anchor": str(anchor), "val_window": [str(val_start), str(val_end)],
                           "status": "ok", "n_fit": int(len(fit)), "n_oos": int(len(oos)),
                           "level_threshold_bps": level_thr, "delta_threshold_bps": delta_thr,
                           "oos_1x": summarize_rule(oos_base), "oos_2x": summarize_rule(oos_2x)})
    ok_windows = [w for w in per_window if w.get("status") == "ok"]
    aggregation = {"n_windows_requested": n_windows, "n_windows_ok": len(ok_windows),
                   "n_windows_skipped": n_windows - len(ok_windows)}
    if ok_windows:
        sharpe_1x = [w["oos_1x"]["sharpe"] for w in ok_windows if w["oos_1x"]["sharpe"] is not None]
        net_1x = [w["oos_1x"]["total_net"] for w in ok_windows if w["oos_1x"]["total_net"] is not None]
        aggregation.update({
            "sharpe_1x_positive_windows": int(sum(1 for s in sharpe_1x if s > 0)),
            "sharpe_1x_mean": float(np.mean(sharpe_1x)) if sharpe_1x else None,
            "sharpe_1x_min": float(np.min(sharpe_1x)) if sharpe_1x else None,
            "sharpe_1x_max": float(np.max(sharpe_1x)) if sharpe_1x else None,
            "net_1x_positive_windows": int(sum(1 for n in net_1x if n > 0)),
            "net_1x_mean": float(np.mean(net_1x)) if net_1x else None,
        })
    fp = data_fingerprint("crypto_strategy", {"kind": "crypto_strategy", "timeframe": protocol.timeframe}, root=root)
    result = {"family_id": protocol.family_id, "diagnostic": "multiwindow_robustness_pure_diagnostic",
              "disclaimer": "纯诊断，不改REF-6F verdict，不进validation/holdout，不调参",
              "n_windows": n_windows, "aggregation": aggregation, "per_window": per_window, "data_fingerprint": fp}
    diag_path = exp_dir / "ref6f_multiwindow_diagnostic.json"
    diag_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    result["diag_path"] = str(diag_path)
    return result


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="REF-6 / REF-6B~F funding/basis train-only probe")
    parser.add_argument(
        "--family",
        choices=("ref6", "ref6b", "ref6c", "ref6c-multiwindow", "ref6d", "ref6d-multiwindow",
                 "ref6e", "ref6e-multiwindow", "ref6f", "ref6f-multiwindow"),
        default="ref6d",
        help="ref6/ref6b=已证伪carry；ref6c=funding反转；ref6d=basis反转(默认)；ref6e=basis动量单侧；ref6f=basis水平+动量联合做空",
    )
    parser.add_argument("--n-windows", type=int, default=6, help="多窗口诊断窗口数(默认6)")
    args = parser.parse_args()
    if args.family == "ref6":
        result = run_ref6_train_only_probe()
    elif args.family == "ref6b":
        result = run_ref6b_train_only_probe()
    elif args.family == "ref6c-multiwindow":
        result = run_ref6c_multiwindow_diagnostic(n_windows=args.n_windows)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    elif args.family == "ref6d":
        result = run_ref6d_train_only_probe()
    elif args.family == "ref6d-multiwindow":
        result = run_ref6d_multiwindow_diagnostic(n_windows=args.n_windows)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    elif args.family == "ref6e":
        result = run_ref6e_train_only_probe()
    elif args.family == "ref6e-multiwindow":
        result = run_ref6e_multiwindow_diagnostic(n_windows=args.n_windows)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    elif args.family == "ref6f":
        result = run_ref6f_train_only_probe()
    elif args.family == "ref6f-multiwindow":
        result = run_ref6f_multiwindow_diagnostic(n_windows=args.n_windows)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        return 0
    else:
        result = run_ref6c_train_only_probe()
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    return 0 if result["verdict"] in {"needs_validation", "reject"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
