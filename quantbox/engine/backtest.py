"""事件驱动回测引擎(逐bar)。

设计要点:
- 订单在信号bar的下一根bar开盘价成交(避免未来函数), 最后一根bar的订单按收盘价成交
- A股规则: T+1、涨跌停不可成交、100股整手
- 加密货币杠杆(leverage>1时启用期货模式): 双向持仓、逐仓保证金、
  每bar按名义仓位收资金费率, 仓位保证金+浮盈跌破维持保证金触发强平
- 回测与实盘共用 Strategy/Context 接口
"""

from __future__ import annotations

import math
from datetime import datetime

import numpy as np
import pandas as pd

from quantbox.core.fees import FeeModel, default_fees
from quantbox.core.futures import DEFAULT_FUNDING_PER_DAY, DEFAULT_MAINT_RATE, FuturesPortfolio
from quantbox.core.models import Bar, Fill, Market, Order, OrderSide, OrderStatus
from quantbox.core.portfolio import Portfolio
from quantbox.core.strategy import Strategy
from quantbox.engine.metrics import BacktestResult, compute_metrics

# A股主板涨跌停阈值(创业板/科创板20%, 这里保守用10%判断"无法成交")
LIMIT_PCT = 0.098


class BacktestEngine:
    def __init__(
        self,
        data: dict[str, pd.DataFrame],
        strategy: Strategy,
        market: Market,
        initial_cash: float = 100_000.0,
        fees: FeeModel | None = None,
        verbose: bool = False,
        leverage: float = 1.0,
        maint_rate: float = DEFAULT_MAINT_RATE,
        funding_per_day: float = DEFAULT_FUNDING_PER_DAY,
        use_real_funding: bool = True,
        funding_multiplier: float = 1.0,
    ) -> None:
        """data: symbol -> DataFrame(index=DatetimeIndex, columns=[open,high,low,close,volume])

        leverage>1 且 market=crypto 时启用期货模式: 双向持仓、逐仓保证金、强平、资金费率。

        use_real_funding: 期货模式是否联网拉真实资金费率历史(默认 True)。设 False 则
        对所有 bar 用常数 funding_per_day(确定性 + 无网络依赖), 供研究/参数扫描/qeval
        评估快速复现使用(真实费率精度是后续验证细节, 不影响策略 edge 判定)。

        funding_multiplier: 资金费成本压力倍数；base=1，2x/5x成本压力与手续费、滑点同步放大。
        """
        if not data:
            raise ValueError("回测数据为空")
        self.data = {s: df.sort_index() for s, df in data.items()}
        self.strategy = strategy
        self.market = market
        self.fees = fees or default_fees(market)
        self.futures = market == Market.CRYPTO and leverage > 1
        self._leverage = leverage if self.futures else 1.0
        self.maint_rate = maint_rate
        if funding_multiplier <= 0:
            raise ValueError("funding_multiplier 必须>0")
        self._funding_multiplier = float(funding_multiplier)
        if self.futures:
            self.portfolio = FuturesPortfolio(initial_cash, self._leverage)
        else:
            self.portfolio = Portfolio(initial_cash, t_plus_1=(market == Market.ASHARE))
        self.verbose = verbose
        self.logs: list[str] = []

        # 统一时间轴(所有symbol时间戳的并集)
        self.timeline: pd.DatetimeIndex = (
            pd.DatetimeIndex(sorted(set().union(*[df.index for df in self.data.values()])))
        )
        self._cursor: int = -1  # 当前bar在timeline中的位置
        self._pending: list[Order] = []
        self._prev_close: dict[str, float] = {}
        self._stops: dict[str, float] = {}  # symbol -> 保护性止损价(bar内触发)

        # 位置索引预计算(把逐bar的datetime查找变成O(1)数组访问, 参数扫描时提速关键)
        # _row_count[s][i] = symbol s 在 timeline[i] 及之前的bar数量
        tl = self.timeline.values
        self._row_count: dict[str, "np.ndarray"] = {}
        self._has_bar: dict[str, "np.ndarray"] = {}
        self._closes: dict[str, "np.ndarray"] = {}
        for s, df in self.data.items():
            rc = np.searchsorted(df.index.values, tl, side="right")
            self._row_count[s] = rc
            self._has_bar[s] = np.diff(rc, prepend=0) > 0
            self._closes[s] = df["close"].to_numpy()

        # 资金费率按bar间隔折算
        if self.futures and len(self.timeline) > 2:
            gap_days = (self.timeline[1:] - self.timeline[:-1]).median().total_seconds() / 86400
            self.funding_per_bar = funding_per_day * gap_days * self._funding_multiplier
        else:
            self.funding_per_bar = 0.0
        # C1: 真实资金费率(按symbol预计算每根bar的累积费率, 无数据回退常数)
        self._funding_per_bar_real: dict[str, np.ndarray | None] = {}
        self._funding_source: dict[str, str] = {}
        if self.futures and use_real_funding:
            self._load_real_funding(funding_per_day)
        # use_real_funding=False: _funding_per_bar_real 留空 -> 充电时全部回退常数 funding_per_bar

    def _load_real_funding(self, fallback_per_day: float) -> None:
        """C1: 按 symbol 加载真实资金费率历史, 预计算每根 bar 的累积费率。

        对每根 bar i, 累积费率 = (timeline[i-1], timeline[i]] 区间内所有结算时点费率之和。
        无数据的 symbol 回退常数 funding_per_bar, 并标记 source=fallback。
        部分覆盖(有费率历史但某些 bar 落在历史外/空洞)的 bar 也回退常数,
        并把该 symbol 标 mixed(避免冒充全 real 高估/低估资金成本)。
        """
        from quantbox.data.crypto import fetch_funding_history

        gap_days = (self.timeline[1:] - self.timeline[:-1]).median().total_seconds() / 86400
        fallback_per_bar = fallback_per_day * gap_days * self._funding_multiplier
        for sym in self.data:
            try:
                fund = fetch_funding_history(sym)
            except Exception:  # noqa: BLE001 联网失败/不支持
                fund = pd.DataFrame()
            if fund is None or fund.empty:
                self._funding_per_bar_real[sym] = None
                self._funding_source[sym] = "fallback"
                continue
            # 计算每根 bar 的累积费率: (prev, curr] 区间内的结算费率之和
            rates = fund["rate"].sort_index()
            per_bar = np.zeros(len(self.timeline))
            used_fallback = False  # 是否有 bar 因无结算落入而回退常数
            # i=0 无"上一根"边界(且通常 warmup 期无仓位), 按 0 计; 从 i=1 起按 (prev, curr] 求和
            for i in range(1, len(self.timeline)):
                lo, hi = self.timeline[i - 1], self.timeline[i]
                mask = (rates.index > lo) & (rates.index <= hi)
                if mask.any():
                    per_bar[i] = float(rates[mask].sum()) * self._funding_multiplier
                else:
                    # 该 bar 区间无结算(落在费率历史之外或空洞): 回退常数, 不静默归零
                    per_bar[i] = fallback_per_bar
                    used_fallback = True
            self._funding_per_bar_real[sym] = per_bar
            # 全区间都有真实结算→real; 有任一 bar 回退常数→mixed
            self._funding_source[sym] = "mixed" if used_fallback else "real"

    @property
    def leverage(self) -> float:
        return self._leverage

    # ---------------- Context 接口实现 ----------------

    @property
    def now(self) -> datetime:
        return self.timeline[self._cursor].to_pydatetime()

    def history(self, symbol: str, n: int) -> pd.DataFrame:
        k = int(self._row_count[symbol][self._cursor])
        return self.data[symbol].iloc[max(0, k - n) : k]

    def price(self, symbol: str) -> float:
        k = int(self._row_count[symbol][self._cursor])
        if k == 0:
            raise KeyError(f"{symbol} 在 {self.timeline[self._cursor]} 之前无数据")
        return float(self._closes[symbol][k - 1])

    def buy(self, symbol: str, qty: float, note: str = "") -> Order | None:
        qty = self._round_qty(qty)
        if qty <= 0:
            return None
        order = Order(symbol=symbol, side=OrderSide.BUY, qty=qty, created_at=self.now, note=note)
        self._pending.append(order)
        return order

    def sell(self, symbol: str, qty: float, note: str = "") -> Order | None:
        if self.futures:
            # 期货: 卖出即做空/减多, 不做持仓clamp
            qty = self._round_qty(qty)
        else:
            pos = self.portfolio.position(symbol)
            sellable = pos.sellable(self.now.date(), self.portfolio.t_plus_1)
            qty = min(self._round_qty(qty), sellable)
        if qty <= 0:
            return None
        order = Order(symbol=symbol, side=OrderSide.SELL, qty=qty, created_at=self.now, note=note)
        self._pending.append(order)
        return order

    def buy_value(self, symbol: str, value: float, note: str = "") -> Order | None:
        px = self.price(symbol)
        if px <= 0:
            return None
        return self.buy(symbol, value / px, note=note)

    def open_with_natural_stop(
        self,
        symbol: str,
        side: int,
        natural_stop_price: float,
        natural_stop_source: str,
        note: str = "",
        cluster: str | None = None,
    ) -> Order | None:
        """Backtest counterpart of the live StopPlan entry: same natural-stop risk sizing."""
        del cluster  # cluster is enforced by the live account guard; backtest opens one leg here.
        if not self.futures:
            raise RuntimeError("open_with_natural_stop 仅用于期货风险管理路径")
        if side not in (1, -1):
            raise ValueError("side 必须为 +1/-1")
        if not natural_stop_source:
            raise ValueError("natural_stop_source 必须非空")
        px = self.price(symbol)
        distance = (px - natural_stop_price) / px if side == 1 else (natural_stop_price - px) / px
        if not (distance > 0):
            raise ValueError("自然止损必须位于持仓方向的亏损侧")
        from quantbox.risk.risk_budget import (
            RiskBudgetConfig,
            assert_leverage_supported_by_stop,
            size_position,
        )

        cfg = RiskBudgetConfig()
        assert_leverage_supported_by_stop(distance, self._leverage)
        prices = {s: self.price(s) for s in self.data if int(self._row_count[s][self._cursor]) > 0}
        equity = self.portfolio.equity(prices)
        sizing = size_position(
            equity=equity,
            risk_budget_pct=cfg.risk_per_leg_pct,
            natural_stop_distance=distance,
            stressed_slippage=max(self.fees.slippage_bps / 10_000.0, 0.001),
            fees=max(self.fees.commission_rate, 0.0005),
            leverage=self._leverage,
            price=px,
            max_margin_pct=cfg.max_per_symbol_margin_pct,
        )
        if sizing.qty is None or sizing.qty <= 0:
            return None
        self.set_stop(symbol, natural_stop_price)
        if side == 1:
            return self.buy(symbol, sizing.qty, note=note)
        return self.sell(symbol, sizing.qty, note=note)

    def close_position(self, symbol: str, note: str = "") -> Order | None:
        pos = self.portfolio.position(symbol)
        if abs(pos.qty) < 1e-12:
            return None
        if pos.qty > 0:
            order = self.sell(symbol, pos.qty, note=note)
        else:
            order = self.buy(symbol, -pos.qty, note=note)
        if order is not None:
            order.reduce_only = True
        return order

    def set_stop(self, symbol: str, price: float | None) -> None:
        if price is None:
            self._stops.pop(symbol, None)
        else:
            self._stops[symbol] = float(price)

    def log(self, msg: str) -> None:
        line = f"[{self.now:%Y-%m-%d %H:%M}] {msg}"
        self.logs.append(line)
        if self.verbose:
            print(line)

    # ---------------- 撮合 ----------------

    def _round_qty(self, qty: float) -> float:
        if self.market == Market.ASHARE:
            return float(int(qty // 100) * 100)  # 整手
        return math.floor(qty * 1e6) / 1e6

    def _limit_blocked(self, symbol: str, exec_price: float, side: OrderSide) -> bool:
        """A股涨跌停判断: 以执行价相对前收盘的涨跌幅近似。涨停无法买入, 跌停无法卖出。"""
        if self.market != Market.ASHARE:
            return False
        prev = self._prev_close.get(symbol)
        if prev is None or prev <= 0:
            return False
        change = exec_price / prev - 1
        if side == OrderSide.BUY and change >= LIMIT_PCT:
            return True
        if side == OrderSide.SELL and change <= -LIMIT_PCT:
            return True
        return False

    def _execute(self, order: Order, exec_price: float, dt: datetime) -> None:
        if self.futures:
            self._execute_futures(order, exec_price, dt)
        else:
            self._execute_spot(order, exec_price, dt)

    def _execute_spot(self, order: Order, exec_price: float, dt: datetime) -> None:
        price = self.fees.slipped_price(exec_price, order.side)

        if self._limit_blocked(order.symbol, exec_price, order.side):
            order.status = OrderStatus.REJECTED
            self.log(f"拒单(涨跌停) {order.side.value} {order.symbol} x{order.qty:g}")
            return

        if order.side == OrderSide.BUY:
            cost = order.qty * price + self.fees.commission(order.qty, price, order.side)
            if cost > self.portfolio.cash:
                # 现金不足时按可用现金缩量
                affordable = self.portfolio.cash / (price * (1 + self.fees.commission_rate + 0.001))
                order.qty = self._round_qty(affordable)
                if order.qty <= 0:
                    order.status = OrderStatus.REJECTED
                    return

        commission = self.fees.commission(order.qty, price, order.side)
        fill = Fill(
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            qty=order.qty,
            price=price,
            commission=commission,
            dt=dt,
        )
        self.portfolio.apply_fill(fill)
        order.status = OrderStatus.FILLED
        self.log(
            f"成交 {order.side.value} {order.symbol} x{order.qty:g} @ {price:.4f}"
            f" 手续费{commission:.2f} {order.note}"
        )

    def _execute_futures(self, order: Order, exec_price: float, dt: datetime) -> None:
        pf: FuturesPortfolio = self.portfolio
        if pf.busted:
            order.status = OrderStatus.REJECTED
            return
        price = self.fees.slipped_price(exec_price, order.side)
        pos = pf.position(order.symbol)

        # reduce_only: 只允许平掉现有敞口(防止强平后平仓单反向开仓)
        if order.reduce_only:
            closable = abs(pos.qty)
            if closable < 1e-12:
                order.status = OrderStatus.CANCELLED
                return
            order.qty = min(order.qty, closable)

        # 保证金充足性检查: 只对新开仓部分要求保证金
        open_rem = pf.open_remainder(order.symbol, order.side, order.qty)
        if open_rem > 0:
            need = open_rem * price / self._leverage + self.fees.commission(open_rem, price, order.side)
            if need > pf.cash:
                affordable_notional = max(pf.cash, 0.0) / (1 / self._leverage + self.fees.commission_rate + 0.0005)
                affordable_qty = self._round_qty(affordable_notional / price)
                close_part = order.qty - open_rem
                order.qty = close_part + affordable_qty
                if order.qty <= 0:
                    order.status = OrderStatus.REJECTED
                    self.log(f"拒单(保证金不足) {order.side.value} {order.symbol}")
                    return

        commission = self.fees.commission(order.qty, price, order.side)
        fill = Fill(
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            qty=order.qty,
            price=price,
            commission=commission,
            dt=dt,
        )
        realized = pf.apply_fill(fill, note=order.note)
        order.status = OrderStatus.FILLED
        direction = "开多/加多" if order.side == OrderSide.BUY else "开空/减多"
        pnl_txt = f" 实现盈亏{realized:+.2f}" if abs(realized) > 1e-9 else ""
        self.log(
            f"成交 {order.side.value}({direction}) {order.symbol} x{order.qty:g} @ {price:.4f}"
            f" 手续费{commission:.2f}{pnl_txt} {order.note}"
        )

    def _check_stops(self, ts: pd.Timestamp, i: int) -> None:
        if not self._stops:
            return
        for symbol in list(self._stops):
            if not self._has_bar[symbol][i]:
                continue
            pos = self.portfolio.position(symbol)
            qty = float(pos.qty)
            if abs(qty) < 1e-12:
                self._stops.pop(symbol, None)
                continue
            stop = self._stops[symbol]
            row = self.data[symbol].iloc[int(self._row_count[symbol][i]) - 1]
            o, hi, lo = float(row["open"]), float(row["high"]), float(row["low"])

            exec_px = None
            if qty > 0 and lo <= stop:
                exec_px = o if o <= stop else stop  # 跳空低开按开盘价
            elif qty < 0 and hi >= stop:
                exec_px = o if o >= stop else stop

            if exec_px is None:
                continue

            close_qty = abs(qty)
            if not self.futures and qty > 0:
                close_qty = pos.sellable(ts.date(), self.portfolio.t_plus_1)
                if close_qty <= 0:
                    continue
            order = Order(
                symbol=symbol,
                side=OrderSide.SELL if qty > 0 else OrderSide.BUY,
                qty=close_qty,
                created_at=ts.to_pydatetime(),
                note="保护止损(bar内)",
            )
            order.reduce_only = True
            self._execute(order, exec_px, ts.to_pydatetime())
            self._stops.pop(symbol, None)

    def _fill_pending(self, ts: pd.Timestamp, price_field: str) -> None:
        """用当前bar的 price_field(open/close) 撮合上一bar产生的订单"""
        still_pending: list[Order] = []
        for order in self._pending:
            df = self.data.get(order.symbol)
            if df is None or ts not in df.index:
                still_pending.append(order)  # 该symbol今天停牌/无bar, 顺延
                continue
            exec_price = float(df.loc[ts, price_field])
            self._execute(order, exec_price, ts.to_pydatetime())
        self._pending = still_pending

    # ---------------- 主循环 ----------------

    def run(self) -> BacktestResult:
        self.strategy.on_start(self)
        warmup = self.strategy.warmup_bars

        for i, ts in enumerate(self.timeline):
            self._cursor = i

            # 1) 先用今天的开盘价撮合昨日订单
            self._fill_pending(ts, "open")

            # 1.5) bar内保护性止损: low/high穿越止损价即按止损价(跳空按开盘价)平仓,
            #      在收盘强平检查之前执行, 这是高杠杆下避免强平的关键
            self._check_stops(ts, i)

            # 2) 取出今天有bar的symbol(位置索引O(1)判断)
            bars: dict[str, pd.Series] = {}
            for symbol, df in self.data.items():
                if self._has_bar[symbol][i]:
                    bars[symbol] = df.iloc[int(self._row_count[symbol][i]) - 1]

            # 3) 调用策略(度过warmup期后)
            if i + 1 > warmup and bars:
                self.strategy.on_bar(self, bars)

            # 4) 记录权益与前收盘
            prices = {}
            for symbol in self.data:
                k = int(self._row_count[symbol][i])
                if k > 0:
                    prices[symbol] = float(self._closes[symbol][k - 1])
            for symbol, bar in bars.items():
                self._prev_close[symbol] = float(bar["close"])

            # 5) 期货结算: 资金费率(C1: 按symbol取真实费率, 无数据回退常数) + 强平检查
            if self.futures:
                for sym, price in prices.items():
                    real_rates = self._funding_per_bar_real.get(sym)
                    if real_rates is not None and i < len(real_rates):
                        self.portfolio.charge_funding({sym: price}, real_rates[i])
                # 无真实费率的symbol用常数补
                no_real = {sym: p for sym, p in prices.items() if self._funding_per_bar_real.get(sym) is None}
                if no_real:
                    self.portfolio.charge_funding(no_real, self.funding_per_bar)
                liquidated = self.portfolio.check_liquidations(
                    prices, self.maint_rate, ts.to_pydatetime()
                )
                for sym in liquidated:
                    self.log(f"[强平] {sym} @ {prices.get(sym, 0):.4f} 保证金归零")
                if self.portfolio.busted:
                    self.log("[爆仓] 账户权益归零, 回测终止交易")

            self.portfolio.record_equity(ts.to_pydatetime(), prices)

        # 收尾: 剩余挂单按最后收盘价成交
        if self._pending:
            self._fill_pending(self.timeline[-1], "close")

        self.strategy.on_stop(self)

        trades_df = None
        if self.futures:
            trades_df = pd.DataFrame(self.portfolio.closed_trades)
        result = compute_metrics(self.portfolio, self.market, self.logs, trades=trades_df)
        result.metrics["leverage"] = self._leverage
        result.metrics["liquidations"] = float(
            getattr(self.portfolio, "liquidation_count", 0)
        )
        result.metrics["funding_paid"] = float(getattr(self.portfolio, "total_funding", 0.0))
        # C1: 标注资金费率来源(real/fallback/none)
        if self.futures:
            sources = set(self._funding_source.values())
            if sources == {"real"}:
                result.metrics["funding_source"] = "real"
            elif sources == {"fallback"}:
                result.metrics["funding_source"] = "fallback"
            elif sources:
                result.metrics["funding_source"] = "mixed"
            else:
                result.metrics["funding_source"] = "none"
        return result
