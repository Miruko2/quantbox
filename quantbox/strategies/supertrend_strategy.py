"""SuperTrend 趋势跟随(公开经典策略, Olivier Seban提出)。

- SuperTrend方向翻多 → 平空开多
- 翻空 → 平多开空(期货模式), 现货则只平多

params:
    period: ATR周期(默认10)
    mult: ATR倍数(默认3.0)
    sizing: "risk"=ATR风险仓位(默认) / "notional"=固定名义比例
    risk_pct: 单笔风险占权益比例(默认0.01) [sizing=risk, 止损距离≈mult*ATR]
    position_pct: 单标的名义上限系数(默认0.3)
    allow_short: 是否做空(默认True, 仅期货生效)
"""

from __future__ import annotations

import pandas as pd

from quantbox import indicators as ind
from quantbox.core.strategy import Context, Strategy

# 计算窗口: 足够让通道棘轮收敛
_WINDOW = 160


class SuperTrendStrategy(Strategy):
    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self.period = int(self.params.get("period", 10))
        self.mult = float(self.params.get("mult", 3.0))
        self.sizing = str(self.params.get("sizing", "risk"))
        self.risk_pct = float(self.params.get("risk_pct", 0.01))
        self.position_pct = float(self.params.get("position_pct", 0.3))
        self.allow_short = bool(self.params.get("allow_short", True))
        self.warmup_bars = _WINDOW
        self._stop: dict[str, float] = {}  # 棘轮追踪止损: 多头只上移, 空头只下移

    def on_bar(self, ctx: Context, bars: dict[str, pd.Series]) -> None:
        can_short = self.allow_short and ctx.leverage > 1

        for symbol in bars:
            hist = ctx.history(symbol, _WINDOW)
            if len(hist) < _WINDOW:
                continue
            st = ind.supertrend(hist, self.period, self.mult)
            direction = float(st.iloc[-1])
            prev_direction = float(st.iloc[-2])

            # 持仓期间每bar更新棘轮追踪止损(bar内触发, 高杠杆下抢在强平前离场)
            pos_now = ctx.portfolio.position(symbol)
            if abs(pos_now.qty) > 1e-12:
                px_now = float(hist["close"].iloc[-1])
                trail = self.mult * float(ind.atr(hist, self.period).iloc[-1])
                if pos_now.qty > 0:
                    new_stop = max(self._stop.get(symbol, px_now - trail), px_now - trail)
                else:
                    new_stop = min(self._stop.get(symbol, px_now + trail), px_now + trail)
                self._stop[symbol] = new_stop
                ctx.set_stop(symbol, new_stop)
            else:
                self._stop.pop(symbol, None)

            if direction == prev_direction:
                continue  # 方向未翻转

            px = float(hist["close"].iloc[-1])
            pos = ctx.portfolio.position(symbol)
            prices = {s: ctx.price(s) for s in bars}
            equity = ctx.portfolio.equity(prices)
            if px <= 0 or equity <= 0:
                continue
            dist = self.mult * float(ind.atr(hist, self.period).iloc[-1])
            if ctx.leverage > 1 and dist > 0:
                # 强平缓冲: 止损(翻转)距离放不进强平距离就不开仓
                liq_dist = 1.0 / ctx.leverage - 0.005
                if dist / px * 1.3 > liq_dist:
                    continue
            max_qty = equity * self.position_pct * ctx.leverage / px
            if self.sizing == "risk":
                qty = min(equity * self.risk_pct / dist, max_qty) if dist > 0 else 0.0
            else:
                qty = max_qty

            if direction > 0:  # 翻多
                if pos.qty < -1e-12:
                    ctx.close_position(symbol, note="SuperTrend翻多, 平空")
                    ctx.set_stop(symbol, None)
                    self._stop.pop(symbol, None)
                if pos.qty <= 1e-12 and qty > 0:
                    order = ctx.buy(symbol, qty, note=f"SuperTrend({self.period},{self.mult})做多")
                    if order is not None:
                        self._stop[symbol] = px - dist
                        ctx.set_stop(symbol, px - dist)
            else:  # 翻空
                if pos.qty > 1e-12:
                    ctx.close_position(symbol, note="SuperTrend翻空, 平多")
                    ctx.set_stop(symbol, None)
                    self._stop.pop(symbol, None)
                if can_short and pos.qty >= -1e-12 and qty > 0:
                    order = ctx.sell(symbol, qty, note=f"SuperTrend({self.period},{self.mult})做空")
                    if order is not None:
                        self._stop[symbol] = px + dist
                        ctx.set_stop(symbol, px + dist)
