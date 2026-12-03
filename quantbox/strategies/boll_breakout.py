"""布林带挤压突破(Squeeze Breakout, 公开经典策略)。

逻辑: 波动收缩(带宽处于近期低位) 后的放量突破往往开启新趋势。
- 挤压判定: 当前带宽 <= 过去 squeeze_n 根带宽的 squeeze_q 分位
- 入场: 挤压状态下收盘突破上轨 → 做多; 跌破下轨 → 做空(期货)
- 出场: 回落到中轨(多) / 回升到中轨(空)

params:
    n: 布林周期(默认20)
    k: 标准差倍数(默认2.0)
    squeeze_n: 带宽回看窗口(默认60)
    squeeze_q: 挤压分位阈值(默认0.3)
    position_pct: 单标的保证金占权益比例(默认0.15)
    allow_short: 是否做空(默认True, 仅期货生效)
"""

from __future__ import annotations

import pandas as pd

from quantbox import indicators as ind
from quantbox.core.strategy import Context, Strategy


class BollBreakoutStrategy(Strategy):
    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self.n = int(self.params.get("n", 20))
        self.k = float(self.params.get("k", 2.0))
        self.squeeze_n = int(self.params.get("squeeze_n", 60))
        self.squeeze_q = float(self.params.get("squeeze_q", 0.3))
        self.position_pct = float(self.params.get("position_pct", 0.15))
        self.allow_short = bool(self.params.get("allow_short", True))
        self.warmup_bars = self.n + self.squeeze_n + 5

    def on_bar(self, ctx: Context, bars: dict[str, pd.Series]) -> None:
        can_short = self.allow_short and ctx.leverage > 1

        for symbol in bars:
            hist = ctx.history(symbol, self.warmup_bars)
            if len(hist) < self.warmup_bars - 2:
                continue
            close = hist["close"]
            px = float(close.iloc[-1])
            upper, mid, lower = ind.bollinger(close, self.n, self.k)
            up, m, lo = float(upper.iloc[-1]), float(mid.iloc[-1]), float(lower.iloc[-1])
            pos = ctx.portfolio.position(symbol)

            # ---- 出场: 回到中轨 ----
            if pos.qty > 1e-12:
                if px < m:
                    ctx.close_position(symbol, note="回落中轨, 多头出场")
                continue
            if pos.qty < -1e-12:
                if px > m:
                    ctx.close_position(symbol, note="回升中轨, 空头出场")
                continue

            # ---- 入场: 必须处于挤压后的突破 ----
            bw = ind.bandwidth(close, self.n, self.k)
            recent = bw.iloc[-self.squeeze_n - 1 : -1].dropna()
            if len(recent) < self.squeeze_n // 2:
                continue
            threshold = float(recent.quantile(self.squeeze_q))
            was_squeezed = float(bw.iloc[-2]) <= threshold
            if not was_squeezed:
                continue

            prices = {s: ctx.price(s) for s in bars}
            equity = ctx.portfolio.equity(prices)
            notional = equity * self.position_pct * ctx.leverage
            if notional <= 0:
                continue

            if px > up:
                ctx.buy(symbol, notional / px, note="挤压后突破上轨做多")
            elif can_short and px < lo:
                ctx.sell(symbol, notional / px, note="挤压后跌破下轨做空")
