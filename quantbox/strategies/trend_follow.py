"""趋势跟踪策略(适合A股个股/ETF, 也可用于加密货币)。

逻辑(入场严、出场快, 适配A股T+1):
- 入场: 收盘价站上MA60 且 MA20>MA60 且 突破近N日新高
- 出场: 跌破MA20 或 距离入场后最高点回撤超过 trailing_stop

params:
    breakout_n: 突破回看天数(默认55, 海龟风格)
    trailing_stop: 移动止损回撤比例(默认0.12)
    position_pct: 单标的仓位比例(默认0.3)
"""

from __future__ import annotations

import pandas as pd

from quantbox import indicators as ind
from quantbox.core.strategy import Context, Strategy


class TrendFollowStrategy(Strategy):
    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self.breakout_n = int(self.params.get("breakout_n", 55))
        self.trailing_stop = float(self.params.get("trailing_stop", 0.12))
        self.position_pct = float(self.params.get("position_pct", 0.3))
        self.warmup_bars = max(65, self.breakout_n + 2)
        self._high_since_entry: dict[str, float] = {}

    def on_bar(self, ctx: Context, bars: dict[str, pd.Series]) -> None:
        for symbol, bar in bars.items():
            hist = ctx.history(symbol, self.warmup_bars)
            if len(hist) < self.warmup_bars:
                continue
            close = hist["close"]
            px = float(close.iloc[-1])
            ma20 = float(ind.sma(close, 20).iloc[-1])
            ma60 = float(ind.sma(close, 60).iloc[-1])
            pos = ctx.portfolio.position(symbol)

            if pos.qty > 0:
                # 更新入场后最高价, 检查出场
                self._high_since_entry[symbol] = max(
                    self._high_since_entry.get(symbol, px), float(bar["high"])
                )
                peak = self._high_since_entry[symbol]
                if px < ma20:
                    ctx.close_position(symbol, note="跌破MA20")
                    self._high_since_entry.pop(symbol, None)
                elif px < peak * (1 - self.trailing_stop):
                    ctx.close_position(symbol, note=f"移动止损(峰值回撤{self.trailing_stop:.0%})")
                    self._high_since_entry.pop(symbol, None)
            else:
                # 入场条件
                breakout_high = float(close.iloc[-self.breakout_n - 1 : -1].max())
                if px > ma60 and ma20 > ma60 and px >= breakout_high:
                    prices = {s: ctx.price(s) for s in bars}
                    equity = ctx.portfolio.equity(prices)
                    budget = equity * self.position_pct * ctx.leverage
                    if ctx.leverage <= 1:
                        budget = min(budget, ctx.portfolio.cash)
                    order = ctx.buy_value(symbol, budget, note=f"突破{self.breakout_n}日新高")
                    if order is not None:
                        self._high_since_entry[symbol] = px
