"""下单前风控管道(借鉴 OpenAlice services/uta 的 guard pipeline 设计)。

每笔订单在提交给 Broker 前依次通过所有 guard 检查,
任何一个返回拒绝理由则该订单被拦截, 策略本身永远不直接接触账户。
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from quantbox.core.models import Fill, Order, OrderSide
from quantbox.paths import ROOT


@dataclass
class GuardContext:
    """guard 可见的账户视图, 由运行引擎组装。"""

    order: Order
    ref_price: float
    equity: float
    cash: float
    position_qty: float  # 当前该标的持仓数量
    position_value: float  # 当前该标的持仓市值
    gross_position_value: float = 0.0  # 全账户名义敞口
    leverage: float = 1.0


class Guard(ABC):
    name: str = "guard"

    @abstractmethod
    def check(self, ctx: GuardContext) -> str | None:
        """返回 None 表示放行, 返回字符串表示拒绝理由。"""

    def on_fill(self, symbol: str) -> None:  # noqa: B027
        """订单成交后的回调(用于冷却计时等)。"""


class MaxPositionGuard(Guard):
    """单标的名义仓位不得超过总权益的指定倍数(多空双向, 平仓单不拦)。"""

    name = "max-position"

    def __init__(self, max_pct_of_equity: float = 0.35) -> None:
        self.max_pct = max_pct_of_equity

    def check(self, ctx: GuardContext) -> str | None:
        if ctx.equity <= 0:
            return None
        # 计算该订单会把敞口放大多少(先平反向仓, 剩余才是新增敞口)
        signed = ctx.order.qty if ctx.order.side == OrderSide.BUY else -ctx.order.qty
        if ctx.position_qty * signed < 0:
            opening = max(abs(signed) - abs(ctx.position_qty), 0.0)
        else:
            opening = abs(signed)
        if opening <= 0:
            return None  # 纯平仓/减仓, 放行
        projected = (abs(ctx.position_qty) + opening) * ctx.ref_price
        pct = projected / ctx.equity
        if pct > self.max_pct:
            return f"{ctx.order.symbol} 名义仓位将达权益的 {pct:.0%} (上限 {self.max_pct:.0%})"
        return None


class CooldownGuard(Guard):
    """同一标的两次成交之间的最小间隔, 防止策略bug导致疯狂下单。"""

    name = "cooldown"

    def __init__(self, min_interval_sec: float = 300.0) -> None:
        self.min_interval = min_interval_sec
        self._last_fill: dict[str, float] = {}

    def check(self, ctx: GuardContext) -> str | None:
        if ctx.order.reduce_only:
            return None
        last = self._last_fill.get(ctx.order.symbol)
        if last is not None:
            elapsed = time.time() - last
            if elapsed < self.min_interval:
                return f"{ctx.order.symbol} 冷却中, 还需 {self.min_interval - elapsed:.0f}s"
        return None

    def on_fill(self, symbol: str) -> None:
        self._last_fill[symbol] = time.time()


class SymbolWhitelistGuard(Guard):
    """只允许交易白名单内的标的。"""

    name = "whitelist"

    def __init__(self, symbols: list[str]) -> None:
        self.allowed = set(symbols)

    def check(self, ctx: GuardContext) -> str | None:
        if ctx.order.symbol not in self.allowed:
            return f"{ctx.order.symbol} 不在交易白名单 {sorted(self.allowed)}"
        return None


class MaxGrossExposureGuard(Guard):
    """限制全账户总名义敞口；只减仓订单永远放行。"""

    name = "max-gross-exposure"

    def __init__(self, max_multiple: float = 2.0) -> None:
        self.max_multiple = float(max_multiple)

    def check(self, ctx: GuardContext) -> str | None:
        if ctx.order.reduce_only or ctx.equity <= 0:
            return None
        signed = ctx.order.qty if ctx.order.side == OrderSide.BUY else -ctx.order.qty
        projected_qty = ctx.position_qty + signed
        current_value = abs(ctx.position_qty) * ctx.ref_price
        projected_value = abs(projected_qty) * ctx.ref_price
        projected_gross = max(ctx.gross_position_value - current_value + projected_value, 0.0)
        multiple = projected_gross / ctx.equity
        if multiple > self.max_multiple:
            return f"总名义敞口将达权益的 {multiple:.2f}x (上限 {self.max_multiple:.2f}x)"
        return None


class DailyLossGuard(Guard):
    """按UTC自然日记录起始权益；达到日亏损阈值后只准减仓。"""

    name = "daily-loss"

    def __init__(self, max_loss_pct: float = 0.03) -> None:
        self.max_loss_pct = float(max_loss_pct)
        self._day = None
        self._start_equity = 0.0

    def check(self, ctx: GuardContext) -> str | None:
        if ctx.order.reduce_only:
            return None
        day = datetime.now(timezone.utc).date()
        if self._day != day:
            self._day = day
            self._start_equity = max(ctx.equity, 0.0)
        if self._start_equity <= 0:
            return "日初权益无效，禁止新增仓位"
        loss = 1.0 - ctx.equity / self._start_equity
        if loss >= self.max_loss_pct:
            return f"当日亏损 {loss:.2%} 已达上限 {self.max_loss_pct:.2%}，只允许平仓"
        return None


class PauseFileGuard(Guard):
    """存在暂停文件时禁止开仓；删除文件即可恢复，减仓不受影响。"""

    name = "pause-file"

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def check(self, ctx: GuardContext) -> str | None:
        if not ctx.order.reduce_only and self.path.exists():
            return f"检测到暂停文件 {self.path.name}，只允许平仓"
        return None


class LiquidationDistanceGuard(Guard):
    """开仓后预估维持保证金缓冲过近则拒绝；减仓永远放行。"""

    name = "liq-distance"

    def __init__(self, min_buffer: float = 0.03, maint_rate: float = 0.005) -> None:
        self.min_buffer = float(min_buffer)
        self.maint_rate = float(maint_rate)

    def check(self, ctx: GuardContext) -> str | None:
        if ctx.order.reduce_only or ctx.ref_price <= 0:
            return None
        signed = ctx.order.qty if ctx.order.side == OrderSide.BUY else -ctx.order.qty
        projected_qty = ctx.position_qty + signed
        if abs(projected_qty) <= 1e-12:
            return None
        # 逐仓保证金由该仓名义/杠杆决定，不能把账户其余现金当成该仓保证金。
        if ctx.leverage <= 1:
            return None
        buffer = 1.0 / ctx.leverage - self.maint_rate
        if buffer < self.min_buffer:
            return (
                f"{ctx.order.symbol} 预估强平缓冲 {buffer:.2%} "
                f"低于下限 {self.min_buffer:.2%}，拒绝开仓"
            )
        return None


class AbnormalPriceGuard(Guard):
    """相对最近收盘跳动过大时禁止新开仓，防错价/插针误触发。"""

    name = "abnormal-price"

    def __init__(self, max_jump_pct: float = 0.03) -> None:
        self.max_jump_pct = float(max_jump_pct)
        self._last_close: dict[str, float] = {}

    def observe(self, symbol: str, close: float) -> None:
        if close > 0:
            self._last_close[symbol] = float(close)

    def check(self, ctx: GuardContext) -> str | None:
        if ctx.order.reduce_only or ctx.ref_price <= 0:
            return None
        prev = self._last_close.get(ctx.order.symbol)
        if prev is None or prev <= 0:
            self._last_close[ctx.order.symbol] = ctx.ref_price
            return None
        jump = abs(ctx.ref_price / prev - 1.0)
        if jump > self.max_jump_pct:
            return (
                f"{ctx.order.symbol} 价格跳动 {jump:.2%} 超过 "
                f"{self.max_jump_pct:.2%}，拒绝开仓"
            )
        return None


class ConsecutiveLossGuard(Guard):
    """连续亏损平仓达到阈值后暂停开仓，直到手动清零或跨UTC日重置。"""

    name = "consecutive-loss"

    def __init__(self, max_consecutive: int = 3) -> None:
        self.max_consecutive = int(max_consecutive)
        self._losses = 0
        self._day = None

    def check(self, ctx: GuardContext) -> str | None:
        day = datetime.now(timezone.utc).date()
        if self._day != day:
            self._day = day
            self._losses = 0
        if ctx.order.reduce_only:
            return None
        if self._losses >= self.max_consecutive:
            return f"连续亏损平仓 {self._losses} 次，已暂停开仓"
        return None

    def note_fill(self, fill: Fill, *, was_reduce_only: bool) -> None:
        """只按该笔平仓的已实现净盈亏计数，不用会受手续费/其他仓波动影响的总权益差。"""
        if not was_reduce_only or fill.realized_pnl is None:
            return
        if fill.realized_pnl < -1e-9:
            self._losses += 1
        elif fill.realized_pnl > 1e-9:
            self._losses = 0


def default_guards(symbols: list[str], max_position_pct: float = 0.6) -> list[Guard]:
    return [
        SymbolWhitelistGuard(symbols),
        MaxPositionGuard(max_position_pct),
        CooldownGuard(min_interval_sec=300),
    ]


def default_futures_guards(
    symbols: list[str],
    *,
    leverage: float,
    max_gross_multiple: float = 2.0,
    max_daily_loss_pct: float = 0.03,
    min_liq_buffer: float = 0.03,
    max_price_jump_pct: float = 0.03,
    max_consecutive_losses: int = 3,
    pause_file: str | Path | None = None,
) -> list[Guard]:
    """高杠杆Demo默认风控；杠杆只提高保证金效率，不放大到满杠杆敞口。"""
    per_symbol_cap = min(max(0.36 * float(leverage), 0.6), max_gross_multiple)
    pause_path = Path(pause_file) if pause_file is not None else ROOT / "TRADING_PAUSE"
    return [
        SymbolWhitelistGuard(symbols),
        PauseFileGuard(pause_path),
        DailyLossGuard(max_daily_loss_pct),
        ConsecutiveLossGuard(max_consecutive_losses),
        LiquidationDistanceGuard(min_buffer=min_liq_buffer),
        AbnormalPriceGuard(max_jump_pct=max_price_jump_pct),
        MaxGrossExposureGuard(max_gross_multiple),
        MaxPositionGuard(per_symbol_cap),
        CooldownGuard(min_interval_sec=300),
    ]
