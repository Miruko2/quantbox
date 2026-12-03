"""基础数据模型: Bar / Order / Fill / Position"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum


class Market(str, Enum):
    CRYPTO = "crypto"
    ASHARE = "ashare"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(str, Enum):
    PENDING = "pending"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    REJECTED = "rejected"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class Bar:
    symbol: str
    dt: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float


_order_ids = itertools.count(1)


@dataclass
class Order:
    symbol: str
    side: OrderSide
    qty: float
    id: int = field(default_factory=lambda: next(_order_ids))
    created_at: datetime | None = None
    status: OrderStatus = OrderStatus.PENDING
    note: str = ""
    reduce_only: bool = False  # 期货: 只减仓, 防止平仓单在强平后反向开仓


@dataclass
class Fill:
    order_id: int
    symbol: str
    side: OrderSide
    qty: float
    price: float
    commission: float
    dt: datetime
    realized_pnl: float | None = None  # 平仓净盈亏；开仓/未知时为None


@dataclass
class Position:
    """持仓。A股需要 T+1: 当日买入的数量记入 bought_today, 当日不可卖。"""

    symbol: str
    qty: float = 0.0
    avg_price: float = 0.0
    bought_today: float = 0.0
    today: date | None = None

    def sellable(self, on: date, t_plus_1: bool) -> float:
        if not t_plus_1:
            return self.qty
        if self.today == on:
            return self.qty - self.bought_today
        return self.qty

    def apply_fill(self, fill: Fill, t_plus_1: bool = False) -> float:
        """更新持仓, 返回本次实现盈亏(卖出时)。"""
        d = fill.dt.date()
        if t_plus_1 and self.today != d:
            self.today = d
            self.bought_today = 0.0

        if fill.side == OrderSide.BUY:
            total_cost = self.avg_price * self.qty + fill.price * fill.qty
            self.qty += fill.qty
            self.avg_price = total_cost / self.qty if self.qty > 0 else 0.0
            if t_plus_1:
                self.bought_today += fill.qty
            return 0.0

        realized = (fill.price - self.avg_price) * fill.qty - fill.commission
        self.qty -= fill.qty
        if self.qty <= 1e-12:
            self.qty = 0.0
            self.avg_price = 0.0
        return realized
