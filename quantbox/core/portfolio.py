"""组合账户: 现金 + 持仓 + 权益曲线"""

from __future__ import annotations

from datetime import datetime

from quantbox.core.models import Fill, OrderSide, Position


class Portfolio:
    def __init__(self, initial_cash: float, t_plus_1: bool = False) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.t_plus_1 = t_plus_1
        self.positions: dict[str, Position] = {}
        self.fills: list[Fill] = []
        self.realized_pnl = 0.0
        self.equity_curve: list[tuple[datetime, float]] = []

    def position(self, symbol: str) -> Position:
        if symbol not in self.positions:
            self.positions[symbol] = Position(symbol)
        return self.positions[symbol]

    def apply_fill(self, fill: Fill) -> None:
        pos = self.position(fill.symbol)
        if fill.side == OrderSide.BUY:
            self.cash -= fill.qty * fill.price + fill.commission
        else:
            self.cash += fill.qty * fill.price - fill.commission
        self.realized_pnl += pos.apply_fill(fill, self.t_plus_1)
        self.fills.append(fill)

    def market_value(self, prices: dict[str, float]) -> float:
        value = 0.0
        for symbol, pos in self.positions.items():
            if pos.qty > 0:
                value += pos.qty * prices.get(symbol, pos.avg_price)
        return value

    def equity(self, prices: dict[str, float]) -> float:
        return self.cash + self.market_value(prices)

    def record_equity(self, dt: datetime, prices: dict[str, float]) -> None:
        self.equity_curve.append((dt, self.equity(prices)))

    def held_symbols(self) -> list[str]:
        return [s for s, p in self.positions.items() if p.qty > 0]
