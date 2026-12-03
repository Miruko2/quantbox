"""唐奇安通道突破(海龟交易法则风格, 公开经典策略)。

参考: Richard Dennis 海龟实验(1983), 规则完全公开。
- 入场: 收盘突破前 entry_n 根K线最高收盘 → 做多; 跌破最低收盘 → 做空(期货模式)
- 出场: 反向突破 exit_n 通道, 或 ATR移动止损
- 可选 ADX 过滤: 只在趋势市(ADX>=adx_min)入场, 减少震荡市来回止损

params:
    entry_n: 入场通道周期(默认55)
    exit_n: 出场通道周期(默认20)
    atr_n: ATR周期(默认14)
    atr_stop: ATR止损倍数(默认3.0)
    adx_min: ADX过滤阈值, 0=关闭(默认0)
    sizing: 仓位算法 "risk"=ATR风险仓位(默认) / "notional"=固定名义比例
    risk_pct: 单笔风险占权益比例(默认0.01, 即止损打到亏1%权益) [sizing=risk]
    position_pct: 单标的名义上限系数, 名义<=权益*该值*杠杆(默认0.3); sizing=notional时为直接仓位比例
    allow_short: 是否做空(默认True, 仅期货模式生效)

海龟原版即用ATR风险仓位(unit sizing): 高杠杆下名义仓位由波动率决定而非杠杆,
杠杆只提升保证金效率, 这是5-20x账户不爆仓的关键。
"""

from __future__ import annotations

import pandas as pd

from quantbox import indicators as ind
from quantbox.core.strategy import Context, Strategy


class DonchianStrategy(Strategy):
    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self.entry_n = int(self.params.get("entry_n", 55))
        self.exit_n = int(self.params.get("exit_n", 20))
        self.atr_n = int(self.params.get("atr_n", 14))
        self.atr_stop = float(self.params.get("atr_stop", 3.0))
        self.adx_min = float(self.params.get("adx_min", 0))
        self.sizing = str(self.params.get("sizing", "risk"))
        self.risk_pct = float(self.params.get("risk_pct", 0.01))
        self.position_pct = float(self.params.get("position_pct", 0.3))
        self.allow_short = bool(self.params.get("allow_short", True))
        # 显式 opt-in；研究旧基线默认不变。perp-demo 只为该模式开放运行时 StopPlan。
        self.risk_managed_entry = bool(self.params.get("risk_managed_entry", False))
        self.warmup_bars = max(self.entry_n, 30) + 2
        self._stop: dict[str, float] = {}  # symbol -> 移动止损价

    def _entry_qty(self, ctx: Context, bars: dict, px: float, atr_val: float) -> float:
        """ATR风险仓位: 止损距离亏损=risk_pct*权益; 名义上限=权益*position_pct*杠杆。

        强平缓冲: 逐仓强平距离≈1/杠杆-维持保证金率; 若止损距离*1.3超过强平距离,
        说明该杠杆下止损形同虚设(先强平后止损), 放弃该次入场。
        """
        prices = {s: ctx.price(s) for s in bars}
        equity = ctx.portfolio.equity(prices)
        if equity <= 0 or px <= 0:
            return 0.0
        if ctx.leverage > 1:
            liq_dist = 1.0 / ctx.leverage - 0.005
            stop_dist_pct = self.atr_stop * atr_val / px
            if stop_dist_pct * 1.3 > liq_dist:
                return 0.0
        max_qty = equity * self.position_pct * ctx.leverage / px
        if self.sizing == "risk":
            dist = self.atr_stop * atr_val
            if dist <= 0:
                return 0.0
            return min(equity * self.risk_pct / dist, max_qty)
        return max_qty

    def on_bar(self, ctx: Context, bars: dict[str, pd.Series]) -> None:
        can_short = self.allow_short and ctx.leverage > 1

        for symbol, bar in bars.items():
            hist = ctx.history(symbol, self.warmup_bars + 5)
            if len(hist) < self.warmup_bars:
                continue
            close = hist["close"]
            px = float(close.iloc[-1])
            pos = ctx.portfolio.position(symbol)
            qty = pos.qty

            entry_up, entry_dn = ind.donchian(close, self.entry_n)
            exit_up, exit_dn = ind.donchian(close, self.exit_n)
            atr_val = float(ind.atr(hist, self.atr_n).iloc[-1])

            # ---- 持多仓: 移动止损上移(bar内由引擎触发) + 通道出场 ----
            if qty > 1e-12:
                self._stop[symbol] = max(
                    self._stop.get(symbol, px - self.atr_stop * atr_val),
                    px - self.atr_stop * atr_val,
                )
                ctx.set_stop(symbol, self._stop[symbol])
                if px < float(exit_dn.iloc[-1]):
                    ctx.close_position(symbol, note=f"多头出场(跌破{self.exit_n}通道)")
                    ctx.set_stop(symbol, None)
                    self._stop.pop(symbol, None)
                continue

            # ---- 持空仓: 移动止损下移 + 通道出场 ----
            if qty < -1e-12:
                self._stop[symbol] = min(
                    self._stop.get(symbol, px + self.atr_stop * atr_val),
                    px + self.atr_stop * atr_val,
                )
                ctx.set_stop(symbol, self._stop[symbol])
                if px > float(exit_up.iloc[-1]):
                    ctx.close_position(symbol, note=f"空头出场(突破{self.exit_n}通道)")
                    ctx.set_stop(symbol, None)
                    self._stop.pop(symbol, None)
                continue

            # ---- 空仓: 检查入场 ----
            if self.adx_min > 0:
                adx_val = float(ind.adx(hist, 14).iloc[-1])
                if adx_val < self.adx_min:
                    continue

            if px > float(entry_up.iloc[-1]):
                natural_stop = px - self.atr_stop * atr_val
                if self.risk_managed_entry:
                    order = ctx.open_with_natural_stop(
                        symbol,
                        1,
                        natural_stop,
                        f"donchian_atr:{self.atr_n}x{self.atr_stop:g}",
                        note=f"突破{self.entry_n}通道做多",
                    )
                else:
                    qty = self._entry_qty(ctx, bars, px, atr_val)
                    order = ctx.buy(symbol, qty, note=f"突破{self.entry_n}通道做多") if qty > 0 else None
                if order is not None:
                    self._stop[symbol] = natural_stop
                    if not self.risk_managed_entry:
                        ctx.set_stop(symbol, self._stop[symbol])
            elif can_short and px < float(entry_dn.iloc[-1]):
                natural_stop = px + self.atr_stop * atr_val
                if self.risk_managed_entry:
                    order = ctx.open_with_natural_stop(
                        symbol,
                        -1,
                        natural_stop,
                        f"donchian_atr:{self.atr_n}x{self.atr_stop:g}",
                        note=f"跌破{self.entry_n}通道做空",
                    )
                else:
                    qty = self._entry_qty(ctx, bars, px, atr_val)
                    order = ctx.sell(symbol, qty, note=f"跌破{self.entry_n}通道做空") if qty > 0 else None
                if order is not None:
                    self._stop[symbol] = natural_stop
                    if not self.risk_managed_entry:
                        ctx.set_stop(symbol, self._stop[symbol])
