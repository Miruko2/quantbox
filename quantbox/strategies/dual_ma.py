"""双均线策略: 金叉全仓买入, 死叉清仓。最简单的基准策略。

params:
    fast: 快线周期(默认20)
    slow: 慢线周期(默认60)
    position_pct: 单标的仓位占总权益比例(默认0.95)
"""

from __future__ import annotations

import pandas as pd

from quantbox import indicators as ind
from quantbox.core.strategy import Context, Strategy


class DualMAStrategy(Strategy):
    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self.fast = int(self.params.get("fast", 20))
        self.slow = int(self.params.get("slow", 60))
        self.position_pct = float(self.params.get("position_pct", 0.95))
        self.warmup_bars = self.slow + 2

    def on_bar(self, ctx: Context, bars: dict[str, pd.Series]) -> None:
        n_symbols = len(bars)
        for symbol in bars:
            hist = ctx.history(symbol, self.slow + 2)
            if len(hist) < self.slow + 2:
                continue
            fast_ma = ind.sma(hist["close"], self.fast)
            slow_ma = ind.sma(hist["close"], self.slow)

            golden = fast_ma.iloc[-1] > slow_ma.iloc[-1] and fast_ma.iloc[-2] <= slow_ma.iloc[-2]
            dead = fast_ma.iloc[-1] < slow_ma.iloc[-1] and fast_ma.iloc[-2] >= slow_ma.iloc[-2]

            pos = ctx.portfolio.position(symbol)
            if golden and pos.qty == 0:
                prices = {s: ctx.price(s) for s in bars}
                equity = ctx.portfolio.equity(prices)
                budget = equity * self.position_pct * ctx.leverage / n_symbols
                if ctx.leverage <= 1:
                    budget = min(budget, ctx.portfolio.cash)
                ctx.buy_value(symbol, budget, note=f"金叉 MA{self.fast}>MA{self.slow}")
            elif dead and pos.qty > 0:
                ctx.close_position(symbol, note=f"死叉 MA{self.fast}<MA{self.slow}")
