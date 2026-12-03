"""RSI 均值回归(Larry Connors RSI-2 风格, 公开经典策略)。

只在长期上升趋势中接短期超卖回调, 长期趋势过滤是关键:
- 过滤: 收盘 > SMA(ma_filter) 才允许买入
- 入场: RSI(rsi_n) < buy_below
- 出场: RSI > exit_above 或 跌破长期均线

适合现货和A股(长多逻辑), 也可用于期货模式(仍只做多)。

params:
    rsi_n: RSI周期(默认2, Connors原版)
    buy_below: 超卖阈值(默认15)
    exit_above: 出场阈值(默认65)
    ma_filter: 长期均线过滤(默认200)
    position_pct: 单标的仓位比例(默认0.25)
"""

from __future__ import annotations

import pandas as pd

from quantbox import indicators as ind
from quantbox.core.strategy import Context, Strategy


class RsiReversionStrategy(Strategy):
    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self.rsi_n = int(self.params.get("rsi_n", 2))
        self.buy_below = float(self.params.get("buy_below", 15))
        self.exit_above = float(self.params.get("exit_above", 65))
        self.ma_filter = int(self.params.get("ma_filter", 200))
        self.position_pct = float(self.params.get("position_pct", 0.25))
        self.warmup_bars = self.ma_filter + 5

    def on_bar(self, ctx: Context, bars: dict[str, pd.Series]) -> None:
        for symbol in bars:
            hist = ctx.history(symbol, self.warmup_bars)
            if len(hist) < self.ma_filter + 2:
                continue
            close = hist["close"]
            px = float(close.iloc[-1])
            ma = float(ind.sma(close, self.ma_filter).iloc[-1])
            r = float(ind.rsi(close, self.rsi_n).iloc[-1])
            pos = ctx.portfolio.position(symbol)

            if pos.qty > 1e-12:
                if r > self.exit_above:
                    ctx.close_position(symbol, note=f"RSI={r:.0f}>{self.exit_above:.0f} 回归出场")
                elif px < ma:
                    ctx.close_position(symbol, note=f"跌破MA{self.ma_filter} 趋势破坏")
            else:
                if px > ma and r < self.buy_below:
                    prices = {s: ctx.price(s) for s in bars}
                    equity = ctx.portfolio.equity(prices)
                    notional = equity * self.position_pct * ctx.leverage
                    ctx.buy_value(symbol, notional, note=f"RSI({self.rsi_n})={r:.0f} 超卖买入")
