"""永续合约(期货)组合账户: 逐仓保证金、双向持仓、强平、资金费率。

模型简化说明(研究用途, 偏保守):
- 逐仓模式: 每个标的的保证金独立, 强平只损失该仓位的保证金
- 强平条件: 保证金 + 浮动盈亏 <= 维持保证金率 * 名义价值, 强平后保证金归零
- 资金费率: 对多空双向按名义价值收取(实际市场空头有时收钱, 这里一律当成本, 保守)
- 开仓即锁定 名义价值/杠杆 的保证金, 手续费从现金扣
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime

from quantbox.core.models import Fill, OrderSide
from quantbox.config import get_config

# 期货默认参数: 维持保证金率0.5%(主流币中等仓位档), 资金费率0.03%/天(约0.01%/8h)
# E2: 值收敛到 config.py, 支持 quantbox_config.json 覆盖; 这里保留模块常量名供 backtest/broker import
_fut = get_config().futures
DEFAULT_MAINT_RATE = _fut.maint_rate
DEFAULT_FUNDING_PER_DAY = _fut.funding_per_day


@dataclass
class FuturesPosition:
    symbol: str
    qty: float = 0.0  # 有符号: 正=多头, 负=空头
    entry: float = 0.0  # 平均开仓价
    margin: float = 0.0  # 锁定保证金

    def upnl(self, price: float) -> float:
        return (price - self.entry) * self.qty

    def notional(self, price: float) -> float:
        return abs(self.qty) * price


class FuturesPortfolio:
    """与 Portfolio 同形接口(position/equity/record_equity/held_symbols), 期货语义。"""

    t_plus_1 = False

    def __init__(self, initial_cash: float, leverage: float) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.leverage = leverage
        self.positions: dict[str, FuturesPosition] = {}
        self.fills: list[Fill] = []
        self.realized_pnl = 0.0
        self.total_funding = 0.0
        self.equity_curve: list[tuple[datetime, float]] = []
        self.closed_trades: list[dict] = []
        self.liquidation_count = 0
        self.busted = False  # 权益归零后整个账户停摆

    # ---------------- 查询 ----------------

    def position(self, symbol: str) -> FuturesPosition:
        if symbol not in self.positions:
            self.positions[symbol] = FuturesPosition(symbol)
        return self.positions[symbol]

    def held_symbols(self) -> list[str]:
        return [s for s, p in self.positions.items() if abs(p.qty) > 1e-12]

    def market_value(self, prices: dict[str, float]) -> float:
        """期货语义下返回 Σ(保证金+浮盈), 即持仓占用的权益。"""
        total = 0.0
        for s, p in self.positions.items():
            if abs(p.qty) > 1e-12:
                total += p.margin + p.upnl(prices.get(s, p.entry))
        return total

    def equity(self, prices: dict[str, float]) -> float:
        return max(self.cash + self.market_value(prices), 0.0)

    def record_equity(self, dt: datetime, prices: dict[str, float]) -> None:
        self.equity_curve.append((dt, self.equity(prices)))

    # ---------------- 成交 ----------------

    def open_remainder(self, symbol: str, side: OrderSide, qty: float) -> float:
        """该订单中属于'新开仓'的部分(先平反向仓, 剩余才开新仓)。"""
        pos = self.position(symbol)
        signed = qty if side == OrderSide.BUY else -qty
        if pos.qty * signed < 0:
            return max(abs(signed) - abs(pos.qty), 0.0)
        return abs(signed)

    def apply_fill(self, fill: Fill, note: str = "") -> float:
        """按 先平仓→再开仓 处理, 返回本次实现盈亏(不含手续费)。"""
        pos = self.position(fill.symbol)
        signed = fill.qty if fill.side == OrderSide.BUY else -fill.qty
        realized = 0.0

        # 1) 平掉反向敞口
        if pos.qty * signed < 0:
            close_qty = min(abs(signed), abs(pos.qty))
            direction = math.copysign(1.0, pos.qty)
            pnl = (fill.price - pos.entry) * close_qty * direction
            frac = close_qty / abs(pos.qty)
            released = pos.margin * frac
            self.cash += released + pnl
            pos.margin -= released
            pos.qty -= direction * close_qty
            realized += pnl
            self.closed_trades.append(
                {
                    "symbol": fill.symbol,
                    "exit_dt": fill.dt,
                    "qty": close_qty,
                    "avg_cost": pos.entry,
                    "exit_price": fill.price,
                    "pnl": pnl - fill.commission,
                    "pnl_pct": (fill.price / pos.entry - 1) * direction if pos.entry > 0 else 0.0,
                    "note": note,
                }
            )
            if abs(pos.qty) < 1e-12:
                pos.qty = 0.0
                pos.entry = 0.0
                # 数值残余的保证金归还
                self.cash += pos.margin
                pos.margin = 0.0
            remainder = abs(signed) - close_qty
        else:
            remainder = abs(signed)

        # 2) 开新仓(或加仓)
        if remainder > 1e-12:
            add_margin = remainder * fill.price / self.leverage
            self.cash -= add_margin
            if abs(pos.qty) < 1e-12:
                pos.entry = fill.price
            else:
                pos.entry = (pos.entry * abs(pos.qty) + fill.price * remainder) / (
                    abs(pos.qty) + remainder
                )
            pos.qty += math.copysign(remainder, signed)
            pos.margin += add_margin

        self.cash -= fill.commission
        self.realized_pnl += realized - fill.commission
        self.fills.append(fill)
        return realized

    # ---------------- 每bar结算 ----------------

    def charge_funding(self, prices: dict[str, float], rate_per_bar: float) -> float:
        """按名义价值对所有持仓收资金费, 返回本次费用。"""
        if rate_per_bar <= 0:
            return 0.0
        fee = 0.0
        for s, p in self.positions.items():
            if abs(p.qty) > 1e-12 and s in prices:
                fee += p.notional(prices[s]) * rate_per_bar
        self.cash -= fee
        self.total_funding += fee
        return fee

    def check_liquidations(
        self, prices: dict[str, float], maint_rate: float, dt: datetime
    ) -> list[str]:
        """逐仓强平检查, 返回被强平的标的列表。"""
        liquidated = []
        for s, p in self.positions.items():
            if abs(p.qty) < 1e-12 or s not in prices:
                continue
            px = prices[s]
            if p.margin + p.upnl(px) <= maint_rate * p.notional(px):
                # 保证金全部损失(简化: 忽略强平残值)
                self.closed_trades.append(
                    {
                        "symbol": s,
                        "exit_dt": dt,
                        "qty": abs(p.qty),
                        "avg_cost": p.entry,
                        "exit_price": px,
                        "pnl": -p.margin,
                        "pnl_pct": (px / p.entry - 1) * math.copysign(1, p.qty) if p.entry > 0 else 0.0,
                        "note": "强平",
                    }
                )
                self.realized_pnl -= p.margin
                self.liquidation_count += 1
                p.qty = 0.0
                p.entry = 0.0
                p.margin = 0.0
                liquidated.append(s)

        # 全账户爆仓检查
        if self.equity(prices) <= 0 and not self.busted:
            for s, p in self.positions.items():
                p.qty = 0.0
                p.margin = 0.0
                p.entry = 0.0
            self.cash = 0.0
            self.busted = True
        return liquidated

    # ---------------- 序列化(实时模拟盘持久化用) ----------------

    def to_state(self) -> dict:
        return {
            "cash": self.cash,
            "leverage": self.leverage,
            "realized_pnl": self.realized_pnl,
            "total_funding": self.total_funding,
            "liquidation_count": self.liquidation_count,
            "busted": self.busted,
            "positions": {
                s: {"qty": p.qty, "entry": p.entry, "margin": p.margin}
                for s, p in self.positions.items()
                if abs(p.qty) > 1e-12
            },
        }

    def restore_state(self, state: dict) -> None:
        self.cash = float(state.get("cash", self.cash))
        self.realized_pnl = float(state.get("realized_pnl", 0.0))
        self.total_funding = float(state.get("total_funding", 0.0))
        self.liquidation_count = int(state.get("liquidation_count", 0))
        self.busted = bool(state.get("busted", False))
        self.positions = {}
        for s, p in state.get("positions", {}).items():
            self.positions[s] = FuturesPosition(
                symbol=s,
                qty=float(p["qty"]),
                entry=float(p["entry"]),
                margin=float(p["margin"]),
            )
