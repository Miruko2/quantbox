"""通用组合风控、逆波动率定仓、相关 Beta 限额与自适应退出引擎（纯计算、零 N、不下单）。

针对 QuantBox 历史痛点设计的下一代执行与风控层（独立于冻结中的 M1 协议与历史账本）：
1. **解决参数自相矛盾**（修复 `RISK_LAYER_V1_PREREG_DRAFT.md` §3.2 中“同时持仓 ≤12”与
   “保证金 ≤10%”打架的隐患）：`PortfolioOverlayConfig.__post_init__` 强校验所有约束的
   数学自洽性，矛盾配置一律 fail-closed 拒绝构造。
2. **解决 29 币同日共跌的 Beta 堆叠**（2026-11-29 模拟盘峰值已达 29 笔并发 / 29% 保证金）：
   同 bar 多信号并发时按信号强度确定性排序择优（Top-K），依次经过宏观事件停手窗、
   日亏/周亏熔断、总保证金上限、最大并发数、同方向上限、滚动 30d 相关性簇上限七道闸门，
   每笔拦截都记录明确原因，绝不静默丢弃。
3. **逆波动率定仓 + 安全杠杆上限**：用横截面中位波动率锚定 `median_vol / vol_i` 并设上下帽，
   避免高波动山寨币吞噬账户风险预算。
4. **自适应退出与灾难止损**（替代“死拿固定 N 小时无止损”）：
   - 硬止损距离严格小于强平距离（默认 ≤ 0.75 × liq_distance），跳空穿透按开盘价诚实成交；
   - 支持可选的波动率追踪止盈（盈利达到激活阈值后启动回撤追踪）；
   - 同一根 K 线同时触及止损与止盈时，严格按保守顺序先判止损。

安全边界：纯函数/状态机，不联网、不读密钥、不改任何冻结协议或研究账本。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence


class OverlayConfigError(ValueError):
    """风控配置存在非法数值或约束互斥（fail-closed）。"""


@dataclass(frozen=True)
class PortfolioOverlayConfig:
    """自洽的组合级风控与执行配置（冻结协议型，不可按 OOS 收益网格搜索）。"""

    # 杠杆与单笔风险预算（以账户权益比例计）
    leverage: float = 2.0
    base_margin_pct: float = 0.015          # 典型单笔保证金占权益 1.5%
    min_scale: float = 0.50                 # 逆波动率定仓下帽
    max_scale: float = 1.50                 # 逆波动率定仓上帽

    # 组合级并发与敞口上限（强校验自洽）
    max_concurrent_positions: int = 8
    max_same_direction_positions: int = 6
    max_total_margin_pct: float = 0.15      # 总保证金占用 ≤ 15%
    max_cluster_positions: int = 3          # 同高相关簇（ρ ≥ corr_threshold）最多 3 笔
    corr_threshold: float = 0.80

    # 账户级熔断
    daily_loss_limit_pct: float = 0.015     # 日亏 -1.5% 停手（次日 UTC 00:00 自动恢复）
    weekly_loss_limit_pct: float = 0.040    # 周亏 -4.0% 停手（须人工复核恢复）

    # 灾难止损与自适应追踪止盈（标的收益空间）
    maintenance_margin_rate: float = 0.005  # 保守维持保证金率 0.5%
    enable_catastrophe_stop: bool = True
    catastrophe_stop_liq_fraction: float = 0.75  # 止损距 = 0.75 * 强平距（5x 下约 14.7%）
    enable_trailing_take_profit: bool = False
    trail_activate_atr_mult: float = 2.0
    trail_distance_atr_mult: float = 1.0

    def __post_init__(self) -> None:
        pos_fields = (
            "leverage",
            "base_margin_pct",
            "min_scale",
            "max_scale",
            "max_total_margin_pct",
            "corr_threshold",
            "daily_loss_limit_pct",
            "weekly_loss_limit_pct",
            "maintenance_margin_rate",
            "catastrophe_stop_liq_fraction",
            "trail_activate_atr_mult",
            "trail_distance_atr_mult",
        )
        for name in pos_fields:
            val = getattr(self, name)
            if not (isinstance(val, (int, float)) and math.isfinite(val) and val > 0.0):
                raise OverlayConfigError(f"{name}={val} 必须是有限正数")

        if self.leverage > 10.0:
            raise OverlayConfigError(f"leverage={self.leverage} 超过安全上限 10.0")
        if self.min_scale > 1.0 or self.max_scale < 1.0 or self.min_scale > self.max_scale:
            raise OverlayConfigError("必须满足 0 < min_scale <= 1.0 <= max_scale")
        if not (0.0 < self.corr_threshold <= 1.0):
            raise OverlayConfigError("corr_threshold 必须在 (0, 1]")
        if not (0.0 < self.catastrophe_stop_liq_fraction < 1.0):
            raise OverlayConfigError("catastrophe_stop_liq_fraction 必须严格落在 (0, 1) 内")

        if self.max_concurrent_positions < 1:
            raise OverlayConfigError("max_concurrent_positions 必须 >= 1")
        if self.max_same_direction_positions < 1 or (
            self.max_same_direction_positions > self.max_concurrent_positions
        ):
            raise OverlayConfigError(
                "max_same_direction_positions 必须满足 1 <= max_same_direction <= max_concurrent"
            )
        if self.max_cluster_positions < 1 or (
            self.max_cluster_positions > self.max_same_direction_positions
        ):
            raise OverlayConfigError(
                "max_cluster_positions 必须满足 1 <= max_cluster <= max_same_direction"
            )

        # 修复 RISK_LAYER_V1_PREREG_DRAFT §3.2 矛盾：
        # 最小单笔保证金 * 最大并发数不得大于总保证金上限（否则 max_concurrent 永远不可达）
        min_margin_pct = self.base_margin_pct * self.min_scale
        if min_margin_pct * self.max_concurrent_positions > self.max_total_margin_pct + 1e-12:
            raise OverlayConfigError(
                f"约束自相矛盾：最小单笔保证金({min_margin_pct:.4f}) × 最大并发数"
                f"({self.max_concurrent_positions}) = {min_margin_pct * self.max_concurrent_positions:.4f} "
                f"> max_total_margin_pct({self.max_total_margin_pct:.4f})"
            )
        # 单笔最大保证金不得超过总保证金上限
        max_margin_pct = self.base_margin_pct * self.max_scale
        if max_margin_pct > self.max_total_margin_pct + 1e-12:
            raise OverlayConfigError(
                f"单笔最大保证金({max_margin_pct:.4f}) 超过 max_total_margin_pct({self.max_total_margin_pct:.4f})"
            )
        if self.daily_loss_limit_pct >= self.weekly_loss_limit_pct:
            raise OverlayConfigError("daily_loss_limit_pct 必须严格小于 weekly_loss_limit_pct")
        if self.weekly_loss_limit_pct > 0.20:
            raise OverlayConfigError("weekly_loss_limit_pct 超过安全上限 20%")

    @property
    def liq_distance_pct(self) -> float:
        """近似逐仓强平距离（标的收益空间）：1/leverage - maintenance_margin_rate。"""
        return max(1.0 / self.leverage - self.maintenance_margin_rate, 0.01)

    @property
    def catastrophe_stop_distance_pct(self) -> float:
        """结构性硬止损距离（严格落在强平价之内）。"""
        return self.liq_distance_pct * self.catastrophe_stop_liq_fraction


@dataclass(frozen=True)
class MacroBlackoutWindow:
    """事前公开的宏观事件停手窗（如 FOMC / CPI，不看行情事后反推）。"""

    label: str
    start_utc: datetime
    end_utc: datetime

    def contains(self, ts_utc: datetime) -> bool:
        t = ts_utc if ts_utc.tzinfo is not None else ts_utc.replace(tzinfo=timezone.utc)
        s = self.start_utc if self.start_utc.tzinfo is not None else self.start_utc.replace(tzinfo=timezone.utc)
        e = self.end_utc if self.end_utc.tzinfo is not None else self.end_utc.replace(tzinfo=timezone.utc)
        return s <= t <= e


@dataclass(frozen=True)
class CandidateEntry:
    symbol: str
    side: int                    # +1 多, -1 空
    signal_strength: float       # 同 bar 并发择优排序键（越大越优先）
    asset_vol: float             # 点时已知的标的波动率（如 20h ATR% 或 60d 年化波动率）
    entry_ts: datetime


@dataclass(frozen=True)
class OpenPosition:
    symbol: str
    side: int
    margin_usdt: float
    notional_usdt: float
    entry_ts: datetime


@dataclass(frozen=True)
class SizedEntry:
    symbol: str
    side: int
    margin_usdt: float
    notional_usdt: float
    vol_scale: float
    signal_strength: float
    entry_ts: datetime


@dataclass(frozen=True)
class SkippedEntry:
    symbol: str
    side: int
    gate: str
    reason: str
    signal_strength: float
    entry_ts: datetime


def compute_inverse_vol_margin(
    equity: float,
    asset_vol: float,
    median_vol: float,
    cfg: PortfolioOverlayConfig,
) -> tuple[float, float]:
    """逆波动率定仓：返回 (margin_usdt, applied_scale)。"""
    if not (math.isfinite(equity) and equity > 0.0):
        raise OverlayConfigError(f"账户权益非法: {equity}")
    if not (math.isfinite(asset_vol) and asset_vol > 0.0):
        raise OverlayConfigError(f"asset_vol 非法: {asset_vol}")
    if not (math.isfinite(median_vol) and median_vol > 0.0):
        raise OverlayConfigError(f"median_vol 非法: {median_vol}")

    raw_scale = median_vol / asset_vol
    scale = min(max(raw_scale, cfg.min_scale), cfg.max_scale)
    margin = equity * cfg.base_margin_pct * scale
    return margin, scale


@dataclass
class PortfolioOverlayState:
    """可重放的组合风控状态机（纯内存，零外部副作用）。"""

    equity: float
    day_key: str = ""
    day_start_equity: float = 0.0
    day_realized_pnl: float = 0.0
    week_key: str = ""
    week_start_equity: float = 0.0
    week_realized_pnl: float = 0.0
    weekly_halt_locked: bool = False
    open_positions: list[OpenPosition] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not (math.isfinite(self.equity) and self.equity > 0.0):
            raise OverlayConfigError(f"初始权益非法: {self.equity}")
        if self.day_start_equity <= 0.0:
            self.day_start_equity = self.equity
        if self.week_start_equity <= 0.0:
            self.week_start_equity = self.equity

    def advance_clock(self, ts_utc: datetime) -> None:
        t = ts_utc if ts_utc.tzinfo is not None else ts_utc.replace(tzinfo=timezone.utc)
        d_key = t.strftime("%Y-%m-%d")
        iso = t.isocalendar()
        w_key = f"{iso.year}-W{iso.week:02d}"
        if d_key != self.day_key:
            self.day_key = d_key
            self.day_start_equity = self.equity
            self.day_realized_pnl = 0.0
        if w_key != self.week_key:
            self.week_key = w_key
            self.week_start_equity = self.equity
            self.week_realized_pnl = 0.0
            # 周停手锁不自动解开，必须显式人工调用 reset_weekly_halt()

    def record_realized_pnl(self, pnl_usdt: float, ts_utc: datetime, cfg: PortfolioOverlayConfig) -> None:
        self.advance_clock(ts_utc)
        self.equity = max(0.0, self.equity + float(pnl_usdt))
        self.day_realized_pnl += float(pnl_usdt)
        self.week_realized_pnl += float(pnl_usdt)
        if self.week_start_equity > 0.0 and (
            self.week_realized_pnl / self.week_start_equity <= -cfg.weekly_loss_limit_pct
        ):
            self.weekly_halt_locked = True

    def reset_weekly_halt(self) -> None:
        """人工复核后显式解除周熔断锁。"""
        self.weekly_halt_locked = False
        self.week_start_equity = self.equity
        self.week_realized_pnl = 0.0


def _pair_corr(corr_matrix: dict[tuple[str, str], float] | None, a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not corr_matrix:
        return 0.0
    if (a, b) in corr_matrix:
        return float(corr_matrix[(a, b)])
    if (b, a) in corr_matrix:
        return float(corr_matrix[(b, a)])
    return 0.0


def select_and_size_entries(
    candidates: Sequence[CandidateEntry],
    state: PortfolioOverlayState,
    cfg: PortfolioOverlayConfig,
    *,
    median_vol: float,
    corr_matrix: dict[tuple[str, str], float] | None = None,
    blackout_windows: Iterable[MacroBlackoutWindow] = (),
) -> tuple[list[SizedEntry], list[SkippedEntry]]:
    """对同 bar 并发候选按信号强度确定性排序、逆波动率定仓并逐道过七重组合闸门。"""
    if not candidates:
        return [], []

    ordered = sorted(
        candidates,
        key=lambda c: (-float(c.signal_strength), str(c.symbol), int(c.side)),
    )
    windows = tuple(blackout_windows)
    accepted: list[SizedEntry] = []
    skipped: list[SkippedEntry] = []

    # 拷贝当前在手仓位用于本轮原子累加校验
    active = list(state.open_positions)

    for cand in ordered:
        state.advance_clock(cand.entry_ts)
        if cand.side not in (1, -1):
            skipped.append(
                SkippedEntry(cand.symbol, cand.side, "invalid_side", "方向必须为 +1/-1", cand.signal_strength, cand.entry_ts)
            )
            continue

        # 闸门 1：事前宏观事件停手窗
        hit_window = next((w for w in windows if w.contains(cand.entry_ts)), None)
        if hit_window is not None:
            skipped.append(
                SkippedEntry(
                    cand.symbol, cand.side, "macro_blackout",
                    f"处于宏观停手窗 {hit_window.label}", cand.signal_strength, cand.entry_ts,
                )
            )
            continue

        # 闸门 2：周熔断锁（需人工复核）
        if state.weekly_halt_locked:
            skipped.append(
                SkippedEntry(
                    cand.symbol, cand.side, "weekly_loss_halt",
                    "触发周亏损熔断锁，等待人工复核", cand.signal_strength, cand.entry_ts,
                )
            )
            continue

        # 闸门 3：日亏损停手
        if state.day_start_equity > 0.0 and (
            state.day_realized_pnl / state.day_start_equity <= -cfg.daily_loss_limit_pct
        ):
            skipped.append(
                SkippedEntry(
                    cand.symbol, cand.side, "daily_loss_halt",
                    f"当日已实现亏损触及 -{cfg.daily_loss_limit_pct:.1%}", cand.signal_strength, cand.entry_ts,
                )
            )
            continue

        # 闸门 4：同币不重复持仓
        if any(p.symbol == cand.symbol for p in active):
            skipped.append(
                SkippedEntry(
                    cand.symbol, cand.side, "duplicate_symbol",
                    "该标的已有在手仓位", cand.signal_strength, cand.entry_ts,
                )
            )
            continue

        # 闸门 5：最大并发笔数
        if len(active) >= cfg.max_concurrent_positions:
            skipped.append(
                SkippedEntry(
                    cand.symbol, cand.side, "max_concurrent_positions",
                    f"在手仓位已达上限 {cfg.max_concurrent_positions}", cand.signal_strength, cand.entry_ts,
                )
            )
            continue

        # 闸门 6：同方向仓位上限（限制同向 Beta 堆叠）
        same_dir_count = sum(1 for p in active if p.side == cand.side)
        if same_dir_count >= cfg.max_same_direction_positions:
            skipped.append(
                SkippedEntry(
                    cand.symbol, cand.side, "max_same_direction",
                    f"同向仓位已达上限 {cfg.max_same_direction_positions}", cand.signal_strength, cand.entry_ts,
                )
            )
            continue

        # 闸门 7：相关性簇上限（与当前同向在手仓位 ρ ≥ corr_threshold 的数量）
        corr_peers = sum(
            1
            for p in active
            if p.side == cand.side and _pair_corr(corr_matrix, p.symbol, cand.symbol) >= cfg.corr_threshold
        )
        if corr_peers >= cfg.max_cluster_positions:
            skipped.append(
                SkippedEntry(
                    cand.symbol, cand.side, "correlation_cluster_cap",
                    f"高相关同向簇(ρ>={cfg.corr_threshold:.2f})已达上限 {cfg.max_cluster_positions}",
                    cand.signal_strength, cand.entry_ts,
                )
            )
            continue

        # 逆波动率定仓 + 总保证金上限检查
        margin_usdt, scale = compute_inverse_vol_margin(
            state.day_start_equity, cand.asset_vol, median_vol, cfg
        )
        used_margin = sum(p.margin_usdt for p in active)
        margin_cap = state.day_start_equity * cfg.max_total_margin_pct
        if used_margin + margin_usdt > margin_cap + 1e-9:
            skipped.append(
                SkippedEntry(
                    cand.symbol, cand.side, "max_total_margin",
                    f"保证金将达 {used_margin + margin_usdt:.2f} > 上限 {margin_cap:.2f}",
                    cand.signal_strength, cand.entry_ts,
                )
            )
            continue

        notional = margin_usdt * cfg.leverage
        sized = SizedEntry(
            symbol=cand.symbol,
            side=cand.side,
            margin_usdt=round(margin_usdt, 4),
            notional_usdt=round(notional, 4),
            vol_scale=round(scale, 4),
            signal_strength=cand.signal_strength,
            entry_ts=cand.entry_ts,
        )
        accepted.append(sized)
        active.append(
            OpenPosition(
                symbol=cand.symbol,
                side=cand.side,
                margin_usdt=margin_usdt,
                notional_usdt=notional,
                entry_ts=cand.entry_ts,
            )
        )

    state.open_positions = active
    return accepted, skipped


@dataclass(frozen=True)
class ExitResult:
    exit_bar_index: int
    exit_price: float
    exit_reason: str              # catastrophe_stop | gap_catastrophe_stop | trailing_take_profit | wick_liquidation | gap_liquidation | time_exit
    gross_asset_ret: float
    net_margin_ret: float
    liquidated: bool
    peak_favorable_ret: float
    worst_adverse_ret: float


def evaluate_adaptive_exit(
    *,
    entry_price: float,
    side: int,
    bars: Sequence[dict[str, float]],
    cfg: PortfolioOverlayConfig,
    atr_pct: float = 0.02,
    round_trip_cost_bps: float = 15.6,
    funding_cost_notional: float = 0.0,
) -> ExitResult:
    """逐 bar 严格保守路径模拟（灾难硬止损 + 可选追踪止盈 + 真实强平 + 定时退出）。

    同 bar 判定优先级（保守，绝不乐观）：
    1. 开盘跳空穿强平 -> `gap_liquidation`；
    2. 开盘跳空穿硬止损 -> `gap_catastrophe_stop`（按开盘价成交）；
    3. 盘中插针穿强平 -> `wick_liquidation`；
    4. 盘中触及硬止损 -> `catastrophe_stop`；
    5. 盘中触及已激活的追踪止盈 -> `trailing_take_profit`；
    6. 最后一根 bar 结束仍未触发 -> 按末 bar 收盘价 `time_exit`。
    """
    if entry_price <= 0.0 or side not in (1, -1) or not bars:
        raise OverlayConfigError("evaluate_adaptive_exit 输入参数非法")

    liq_dist = cfg.liq_distance_pct
    stop_dist = cfg.catastrophe_stop_distance_pct

    liq_price = entry_price * (1.0 - liq_dist) if side == 1 else entry_price * (1.0 + liq_dist)
    stop_price = entry_price * (1.0 - stop_dist) if side == 1 else entry_price * (1.0 + stop_dist)

    peak_fav = 0.0
    worst_adv = 0.0
    trail_active = False
    trail_price: float | None = None

    def _finish(idx: int, px: float, reason: str, liquidated: bool) -> ExitResult:
        if liquidated:
            gross_ret = -liq_dist
            net_m_ret = -1.0
        else:
            gross_ret = side * (px / entry_price - 1.0)
            cost_notional = round_trip_cost_bps / 10000.0 + float(funding_cost_notional)
            net_m_ret = max(-1.0, cfg.leverage * (gross_ret - cost_notional))
        return ExitResult(
            exit_bar_index=idx,
            exit_price=round(px, 8),
            exit_reason=reason,
            gross_asset_ret=round(gross_ret, 6),
            net_margin_ret=round(net_m_ret, 6),
            liquidated=liquidated,
            peak_favorable_ret=round(peak_fav, 6),
            worst_adverse_ret=round(worst_adv, 6),
        )

    for i, bar in enumerate(bars):
        o = float(bar["open"])
        h = float(bar["high"])
        l = float(bar["low"])
        c = float(bar["close"])

        # 更新极值统计
        fav_now = side * ((h if side == 1 else l) / entry_price - 1.0)
        adv_now = side * ((l if side == 1 else h) / entry_price - 1.0)
        peak_fav = max(peak_fav, fav_now)
        worst_adv = min(worst_adv, adv_now)

        # 1. 开盘跳空强平
        if (side == 1 and o <= liq_price) or (side == -1 and o >= liq_price):
            return _finish(i, o, "gap_liquidation", True)

        # 2. 开盘跳空穿硬止损
        if cfg.enable_catastrophe_stop:
            if (side == 1 and o <= stop_price) or (side == -1 and o >= stop_price):
                return _finish(i, o, "gap_catastrophe_stop", False)

        # 3. 盘中强平
        if (side == 1 and l <= liq_price) or (side == -1 and h >= liq_price):
            return _finish(i, liq_price, "wick_liquidation", True)

        # 4. 盘中硬止损
        if cfg.enable_catastrophe_stop:
            if (side == 1 and l <= stop_price) or (side == -1 and h >= stop_price):
                return _finish(i, stop_price, "catastrophe_stop", False)

        # 5. 已激活的追踪止盈检查（仅用上一根 bar 结束时已锁定的止盈价，防同 bar 偷看高点再回落）
        if cfg.enable_trailing_take_profit and trail_active and trail_price is not None:
            if (side == 1 and l <= trail_price) or (side == -1 and h >= trail_price):
                exec_px = min(o, trail_price) if side == 1 else max(o, trail_price)
                return _finish(i, exec_px, "trailing_take_profit", False)

        # bar 收盘后更新追踪止盈位供下一根 bar 使用（严格因果）
        if cfg.enable_trailing_take_profit:
            close_fav = side * (c / entry_price - 1.0)
            if close_fav >= cfg.trail_activate_atr_mult * atr_pct:
                trail_active = True
            if trail_active:
                candidate_trail = (
                    c * (1.0 - cfg.trail_distance_atr_mult * atr_pct)
                    if side == 1
                    else c * (1.0 + cfg.trail_distance_atr_mult * atr_pct)
                )
                if trail_price is None:
                    trail_price = candidate_trail
                else:
                    trail_price = max(trail_price, candidate_trail) if side == 1 else min(trail_price, candidate_trail)

    last_close = float(bars[-1]["close"])
    return _finish(len(bars) - 1, last_close, "time_exit", False)
