"""实盘/模拟盘经纪商抽象。

- PaperBroker: 现货模拟成交(用交易所最新价), 状态持久化到json, 零风险验证策略
- FuturesPaperBroker: 永续合约模拟盘(双向持仓/逐仓保证金/资金费/强平), 与回测引擎共用FuturesPortfolio
- CcxtBroker: 真实下单(市价单, 现货), 需要API key, 默认关闭、需显式启用
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path

import ccxt

from quantbox.core.fees import CRYPTO_FEES, FeeModel
from quantbox.core.futures import (
    DEFAULT_FUNDING_PER_DAY,
    DEFAULT_MAINT_RATE,
    FuturesPortfolio,
)
from quantbox.core.models import Fill, Order, OrderSide, OrderStatus
from quantbox.paths import ROOT


class Broker(ABC):
    #: 期货语义标记: position_qty返回带符号数量, 支持做空与保证金
    is_futures: bool = False

    @abstractmethod
    def submit(self, order: Order, ref_price: float) -> Fill | None: ...

    @abstractmethod
    def cash(self) -> float: ...

    @abstractmethod
    def position_qty(self, symbol: str) -> float: ...


class PaperBroker(Broker):
    """模拟盘: 按参考价+滑点立即成交, 账户状态存json文件。"""

    def __init__(
        self,
        state_file: str | Path | None = None,
        initial_cash: float = 10_000.0,
        fees: FeeModel = CRYPTO_FEES,
    ) -> None:
        self.state_file = Path(state_file) if state_file is not None else ROOT / "paper_account.json"
        self.fees = fees
        if self.state_file.exists():
            state = json.loads(self.state_file.read_text(encoding="utf-8"))
            self._cash = state["cash"]
            self._positions = state["positions"]
            self._history = state.get("history", [])
        else:
            self._cash = initial_cash
            self._positions = {}
            self._history = []

    def _save(self) -> None:
        self.state_file.write_text(
            json.dumps(
                {"cash": self._cash, "positions": self._positions, "history": self._history},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def cash(self) -> float:
        return self._cash

    def position_qty(self, symbol: str) -> float:
        return self._positions.get(symbol, 0.0)

    def submit(self, order: Order, ref_price: float) -> Fill | None:
        price = self.fees.slipped_price(ref_price, order.side)
        commission = self.fees.commission(order.qty, price, order.side)

        if order.side == OrderSide.BUY:
            cost = order.qty * price + commission
            if cost > self._cash:
                order.status = OrderStatus.REJECTED
                return None
            self._cash -= cost
            self._positions[order.symbol] = self._positions.get(order.symbol, 0.0) + order.qty
        else:
            held = self._positions.get(order.symbol, 0.0)
            if order.qty > held + 1e-9:
                order.qty = held
            if order.qty <= 0:
                order.status = OrderStatus.REJECTED
                return None
            self._cash += order.qty * price - commission
            self._positions[order.symbol] = held - order.qty
            if self._positions[order.symbol] <= 1e-12:
                del self._positions[order.symbol]

        order.status = OrderStatus.FILLED
        fill = Fill(
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            qty=order.qty,
            price=price,
            commission=commission,
            dt=datetime.now(timezone.utc),
        )
        self._history.append(
            {
                "dt": fill.dt.isoformat(),
                "symbol": fill.symbol,
                "side": fill.side.value,
                "qty": fill.qty,
                "price": fill.price,
                "commission": fill.commission,
                "note": order.note,
            }
        )
        self._save()
        return fill


class FuturesPaperBroker(Broker):
    """永续合约模拟盘: 双向持仓、逐仓保证金、资金费率、强平。

    与回测引擎共用 FuturesPortfolio 记账逻辑, 保证模拟盘行为与回测对齐。
    资金费按实际流逝时间计提(每次mark时结算), 强平在每轮mark时检查
    (粒度=运行周期, bar内插针无法捕捉——与回测的收盘强平检查一致)。
    """

    is_futures = True

    def __init__(
        self,
        state_file: str | Path | None = None,
        initial_cash: float = 10_000.0,
        leverage: float = 10.0,
        fees: FeeModel = CRYPTO_FEES,
        funding_per_day: float = DEFAULT_FUNDING_PER_DAY,
        maint_rate: float = DEFAULT_MAINT_RATE,
    ) -> None:
        self.state_file = Path(state_file) if state_file is not None else ROOT / "paper_futures_account.json"
        self.fees = fees
        self.funding_per_day = funding_per_day
        self.maint_rate = maint_rate
        self.portfolio = FuturesPortfolio(initial_cash, leverage)
        self._history: list[dict] = []
        self._last_funding = datetime.now(timezone.utc)

        if self.state_file.exists():
            state = json.loads(self.state_file.read_text(encoding="utf-8"))
            self.portfolio.restore_state(state)
            self._history = state.get("history", [])
            ts = state.get("last_funding_ts")
            if ts:
                self._last_funding = datetime.fromisoformat(ts)
        else:
            self._save()

    def _save(self) -> None:
        state = {
            "mode": "futures",
            **self.portfolio.to_state(),
            "last_funding_ts": self._last_funding.isoformat(),
            "history": self._history,
        }
        self.state_file.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    # ---------------- Broker接口 ----------------

    def cash(self) -> float:
        return self.portfolio.cash

    def position_qty(self, symbol: str) -> float:
        return self.portfolio.position(symbol).qty

    def equity(self, prices: dict[str, float]) -> float:
        return self.portfolio.equity(prices)

    def submit(self, order: Order, ref_price: float) -> Fill | None:
        pf = self.portfolio
        if pf.busted:
            order.status = OrderStatus.REJECTED
            return None
        price = self.fees.slipped_price(ref_price, order.side)
        pos = pf.position(order.symbol)

        if order.reduce_only:
            closable = abs(pos.qty)
            if closable < 1e-12:
                order.status = OrderStatus.CANCELLED
                return None
            order.qty = min(order.qty, closable)

        # 新开仓部分的保证金检查(纯平仓单跳过)
        open_rem = pf.open_remainder(order.symbol, order.side, order.qty)
        if open_rem > 0:
            need = open_rem * price / pf.leverage + self.fees.commission(
                order.qty, price, order.side
            )
            if need > pf.cash:
                order.status = OrderStatus.REJECTED
                return None

        commission = self.fees.commission(order.qty, price, order.side)
        fill = Fill(
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            qty=order.qty,
            price=price,
            commission=commission,
            dt=datetime.now(timezone.utc),
        )
        realized = pf.apply_fill(fill, note=order.note)
        closed_qty = max(order.qty - open_rem, 0.0)
        if closed_qty > 1e-12:
            fill.realized_pnl = realized - commission
        order.status = OrderStatus.FILLED
        self._history.append(
            {
                "dt": fill.dt.isoformat(),
                "symbol": fill.symbol,
                "side": fill.side.value,
                "qty": fill.qty,
                "price": fill.price,
                "commission": fill.commission,
                "realized": realized,
                "note": order.note,
            }
        )
        self._save()
        return fill

    def mark(self, prices: dict[str, float]) -> dict:
        """每轮结算: 按流逝时间计提资金费 + 强平检查。返回结算摘要。"""
        now = datetime.now(timezone.utc)
        elapsed_days = max((now - self._last_funding).total_seconds() / 86400.0, 0.0)
        funding = self.portfolio.charge_funding(prices, self.funding_per_day * elapsed_days)
        self._last_funding = now
        liquidated = self.portfolio.check_liquidations(prices, self.maint_rate, now)
        for sym in liquidated:
            self._history.append(
                {
                    "dt": now.isoformat(),
                    "symbol": sym,
                    "side": "liquidation",
                    "qty": 0.0,
                    "price": prices.get(sym, 0.0),
                    "commission": 0.0,
                    "realized": 0.0,
                    "note": "强平: 保证金归零",
                }
            )
        self._save()
        return {"funding": funding, "liquidated": liquidated, "busted": self.portfolio.busted}


class CcxtBroker(Broker):
    """真实交易所下单(市价单)。需要在配置里显式提供API key。"""

    def __init__(self, exchange_id: str, api_key: str, secret: str, **extra) -> None:
        cls = getattr(ccxt, exchange_id)
        self.exchange: ccxt.Exchange = cls(
            {"apiKey": api_key, "secret": secret, "enableRateLimit": True, **extra}
        )
        # 与行情侧一致: 境外交易所在代理网络下需走系统代理, 否则下单/查余额直接 NetworkError
        # (显式传 proxies=... 时以之为准, 否则自动探测系统代理)
        from quantbox.data.crypto import _system_proxies

        proxies = extra.get("proxies")
        proxies = proxies if proxies is not None else _system_proxies()
        if proxies:
            self.exchange.proxies = proxies
        self._balance_cache: dict | None = None

    def _balance(self) -> dict:
        if self._balance_cache is None:
            self._balance_cache = self.exchange.fetch_balance()
        return self._balance_cache

    def cash(self) -> float:
        return float(self._balance().get("free", {}).get("USDT", 0.0))

    def position_qty(self, symbol: str) -> float:
        base = symbol.split("/")[0]
        return float(self._balance().get("free", {}).get(base, 0.0))

    def submit(self, order: Order, ref_price: float) -> Fill | None:
        """市价单下单。

        现货市价买单的 amount 语义在各交易所不统一(OKX 等要求以计价币金额下单,
        即 amount=cost 而非基础币数量), 直接把 base 数量当 amount 传会买错量。
        这里对买单显式走"按成交额下单"路径(create_market_buy_order_with_cost),
        交易所不支持时回退到"关闭 requiresPrice 校验 + 传 cost"; 卖单 amount=base 数量无歧义。
        """
        self._balance_cache = None  # 下单后余额失效(无论成功失败)
        if order.side == OrderSide.BUY:
            cost = order.qty * ref_price  # 计价币(USDT)金额
            if self.exchange.has.get("createMarketBuyOrderWithCost"):
                result = self.exchange.create_market_buy_order_with_cost(order.symbol, cost)
            else:
                # 交易所要求市价买单以计价币金额传 amount: 关闭 requiresPrice 校验后 amount=cost
                result = self.exchange.create_order(
                    order.symbol, "market", "buy", cost,
                    params={"createMarketBuyOrderRequiresPrice": False},
                )
        else:
            result = self.exchange.create_market_order(order.symbol, "sell", order.qty)

        order.status = OrderStatus.FILLED
        price = float(result.get("average") or result.get("price") or ref_price)
        fee_info = result.get("fee") or {}
        # 买单成交数量以交易所回报为准(filled 是基础币数量); 回报缺失时用 cost/price 估算
        filled = result.get("filled")
        if filled is None:
            filled = (cost / price) if order.side == OrderSide.BUY and price > 0 else order.qty
        return Fill(
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            qty=float(filled),
            price=price,
            commission=float(fee_info.get("cost") or 0.0),
            dt=datetime.now(timezone.utc),
        )
