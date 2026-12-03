"""Regime 自适应多策略切换(趋势市→突破跟随, 震荡市→均值回归)。

设计动机(见 AI_SELF_IMPROVE_LOG.md 轮次12): 单一固定参数策略无法跨 regime——
趋势策略需要趋势(震荡市被双向止损打脸), 均值回归需要震荡(趋势市被反向趋势碾压)。
本策略用 ADX 判定当前市况, 按市况路由到对应子逻辑, 呼应 A股唯一被验证有效的
改进(regime 择时闸门)。regime 感知是本系统里被反复验证的有效思路。

判定(逐 symbol 各自判, 用自身 ADX——币种走势分化, 全池统一 regime 反而失真):
    ADX >= adx_trend  → 趋势市: 唐奇安通道突破(期货可做空跟随下行趋势)
    ADX <= adx_range  → 震荡市: 由 range_mode 决定——"flat"=空仓(默认, 类比 A股
                        regime 闸门, 避开震荡市双向止损的血亏); "reversion"=RSI 均值回归
    介于两者之间       → 过渡区: 不新开仓(只管理已有持仓)

为什么震荡市默认空仓(range_mode=flat): 轮次12 证实趋势策略在震荡市被双向打脸,
而 RSI 均值回归在高频下被成本啃噬(train 实测 805 笔/佣金爆炸/夏普-1.24)。A股唯一
被验证有效的改进恰是"弱市空仓"的 regime 闸门。故主假设 = 趋势跟随 + 非趋势空仓,
把 RSI 回归降级为需在 train 证明其净贡献才启用的可选项(reversion)。

纪律(防过拟合): 所有阈值/子策略参数用文献缺省值(ADX>25 趋势 / <20 震荡 = Wilder 原义;
RSI-2 = Connors 原版; 唐奇安 20/10 = 海龟短周期), 只在 train 窗口做健全性检查,
validation 只确认一次, 绝不在 validation 上调参(轮次9 p-hacking 教训)。

持仓归属: 每个持仓记录开仓时的 mode, 出场永远按开仓 mode 的规则(趋势用通道/ATR止损,
震荡用 RSI 回归), 与切换后的当前 regime 无关——避免 regime 抖动导致刚开就平。
新开仓才受当前 regime 闸门约束。

params:
    adx_n: ADX 周期(默认14)
    adx_trend: 趋势市阈值, ADX>=此值判趋势(默认25, Wilder)
    adx_range: 震荡市阈值, ADX<=此值判震荡(默认20, Wilder)
    # 趋势子(唐奇安)
    entry_n: 入场通道周期(默认20)
    exit_n: 出场通道周期(默认10)
    atr_n: ATR 周期(默认14)
    atr_stop: ATR 移动止损倍数(默认3.0)
    risk_pct: 单笔风险占权益比例(默认0.01)
    trend_pos_pct: 趋势仓名义上限系数(默认0.3)
    # 震荡子(RSI 均值回归)
    rsi_n: RSI 周期(默认2, Connors)
    rsi_buy: 超卖买入阈值(默认10)
    rsi_exit: 多头回归出场阈值(默认70)
    rsi_sell: 超买做空阈值(默认90, 仅期货)
    rsi_cover: 空头回补阈值(默认30, 仅期货)
    range_pos_pct: 震荡仓名义比例(默认0.25)
    allow_short: 是否做空(默认True, 仅期货模式 leverage>1 生效)
"""

from __future__ import annotations

import pandas as pd

from quantbox import indicators as ind
from quantbox.core.strategy import Context, Strategy


class RegimeAdaptiveStrategy(Strategy):
    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self.adx_n = int(self.params.get("adx_n", 14))
        self.adx_trend = float(self.params.get("adx_trend", 25))
        self.adx_range = float(self.params.get("adx_range", 20))
        # 趋势子(唐奇安)
        self.entry_n = int(self.params.get("entry_n", 20))
        self.exit_n = int(self.params.get("exit_n", 10))
        self.atr_n = int(self.params.get("atr_n", 14))
        self.atr_stop = float(self.params.get("atr_stop", 3.0))
        self.risk_pct = float(self.params.get("risk_pct", 0.01))
        self.trend_pos_pct = float(self.params.get("trend_pos_pct", 0.3))
        # 震荡子(RSI 均值回归)
        self.rsi_n = int(self.params.get("rsi_n", 2))
        self.rsi_buy = float(self.params.get("rsi_buy", 10))
        self.rsi_exit = float(self.params.get("rsi_exit", 70))
        self.rsi_sell = float(self.params.get("rsi_sell", 90))
        self.rsi_cover = float(self.params.get("rsi_cover", 30))
        self.range_pos_pct = float(self.params.get("range_pos_pct", 0.25))
        self.range_mode = str(self.params.get("range_mode", "flat"))  # "flat" | "reversion"
        self.allow_short = bool(self.params.get("allow_short", True))

        self.warmup_bars = max(self.entry_n, self.adx_n, self.atr_n, 30) + 5
        self._stop: dict[str, float] = {}   # symbol -> 移动止损价(仅趋势仓)
        self._mode: dict[str, str] = {}      # symbol -> 开仓 mode "trend"|"range"

    def _risk_qty(self, ctx: Context, bars: dict, px: float, atr_val: float) -> float:
        """ATR 风险仓位(海龟 unit sizing): 止损打到亏 risk_pct*权益;
        名义上限=权益*trend_pos_pct*杠杆。高杠杆下若止损距离超过强平缓冲则放弃入场。"""
        prices = {s: ctx.price(s) for s in bars}
        equity = ctx.portfolio.equity(prices)
        if equity <= 0 or px <= 0 or atr_val <= 0:
            return 0.0
        if ctx.leverage > 1:
            liq_dist = 1.0 / ctx.leverage - 0.005
            stop_dist_pct = self.atr_stop * atr_val / px
            if stop_dist_pct * 1.3 > liq_dist:
                return 0.0
        max_qty = equity * self.trend_pos_pct * ctx.leverage / px
        dist = self.atr_stop * atr_val
        if dist <= 0:
            return 0.0
        return min(equity * self.risk_pct / dist, max_qty)

    def _manage_trend(self, ctx: Context, symbol: str, close: pd.Series,
                      px: float, atr_val: float, qty: float) -> None:
        """趋势仓管理: ATR 移动止损(引擎 bar 内触发) + 反向通道出场。"""
        exit_up, exit_dn = ind.donchian(close, self.exit_n)
        if qty > 0:
            self._stop[symbol] = max(
                self._stop.get(symbol, px - self.atr_stop * atr_val),
                px - self.atr_stop * atr_val,
            )
            ctx.set_stop(symbol, self._stop[symbol])
            if px < float(exit_dn.iloc[-1]):
                ctx.close_position(symbol, note=f"趋势多头出场(跌破{self.exit_n}通道)")
                self._cleanup(ctx, symbol)
        else:
            self._stop[symbol] = min(
                self._stop.get(symbol, px + self.atr_stop * atr_val),
                px + self.atr_stop * atr_val,
            )
            ctx.set_stop(symbol, self._stop[symbol])
            if px > float(exit_up.iloc[-1]):
                ctx.close_position(symbol, note=f"趋势空头出场(突破{self.exit_n}通道)")
                self._cleanup(ctx, symbol)

    def _manage_range(self, ctx: Context, symbol: str, close: pd.Series, qty: float) -> None:
        """震荡仓管理: RSI 回归到中性区即出场。"""
        r = float(ind.rsi(close, self.rsi_n).iloc[-1])
        if qty > 0 and r > self.rsi_exit:
            ctx.close_position(symbol, note=f"震荡多头回归出场(RSI={r:.0f})")
            self._cleanup(ctx, symbol)
        elif qty < 0 and r < self.rsi_cover:
            ctx.close_position(symbol, note=f"震荡空头回补(RSI={r:.0f})")
            self._cleanup(ctx, symbol)

    def _cleanup(self, ctx: Context, symbol: str) -> None:
        ctx.set_stop(symbol, None)
        self._stop.pop(symbol, None)
        self._mode.pop(symbol, None)

    def on_bar(self, ctx: Context, bars: dict[str, pd.Series]) -> None:
        can_short = self.allow_short and ctx.leverage > 1

        for symbol in bars:
            hist = ctx.history(symbol, self.warmup_bars + 5)
            if len(hist) < self.warmup_bars:
                continue
            close = hist["close"]
            px = float(close.iloc[-1])
            pos = ctx.portfolio.position(symbol)
            qty = pos.qty

            # ATR 惰性计算(仅趋势相关分支需要, 避免震荡/过渡空仓时的无谓开销;
            # pandas ewm 每 bar 调用开销大, 逐 symbol×bar 累积可观)
            _atr_cache: list[float | None] = [None]

            def _atr() -> float:
                if _atr_cache[0] is None:
                    _atr_cache[0] = float(ind.atr(hist, self.atr_n).iloc[-1])
                return _atr_cache[0]

            # ---- 已有持仓: 按开仓 mode 的规则管理出场(与当前 regime 无关) ----
            if abs(qty) > 1e-12:
                mode = self._mode.get(symbol, "trend")
                if mode == "trend":
                    self._manage_trend(ctx, symbol, close, px, _atr(), qty)
                else:
                    self._manage_range(ctx, symbol, close, qty)
                continue

            # ---- 空仓: 按当前 regime 决定是否/如何开仓 ----
            adx_val = float(ind.adx(hist, self.adx_n).iloc[-1])

            if adx_val >= self.adx_trend:
                # 趋势市 → 唐奇安通道突破
                atr_val = _atr()
                entry_up, entry_dn = ind.donchian(close, self.entry_n)
                qty_new = self._risk_qty(ctx, bars, px, atr_val)
                if qty_new <= 0:
                    continue
                if px > float(entry_up.iloc[-1]):
                    order = ctx.buy(symbol, qty_new, note=f"趋势市突破{self.entry_n}通道做多")
                    if order is not None:
                        self._stop[symbol] = px - self.atr_stop * atr_val
                        ctx.set_stop(symbol, self._stop[symbol])
                        self._mode[symbol] = "trend"
                elif can_short and px < float(entry_dn.iloc[-1]):
                    order = ctx.sell(symbol, qty_new, note=f"趋势市跌破{self.entry_n}通道做空")
                    if order is not None:
                        self._stop[symbol] = px + self.atr_stop * atr_val
                        ctx.set_stop(symbol, self._stop[symbol])
                        self._mode[symbol] = "trend"

            elif adx_val <= self.adx_range and self.range_mode == "reversion":
                # 震荡市 → RSI 均值回归(仅 range_mode=reversion 时启用)
                r = float(ind.rsi(close, self.rsi_n).iloc[-1])
                prices = {s: ctx.price(s) for s in bars}
                equity = ctx.portfolio.equity(prices)
                if equity <= 0 or px <= 0:
                    continue
                notional = equity * self.range_pos_pct * ctx.leverage
                if r < self.rsi_buy:
                    order = ctx.buy_value(symbol, notional, note=f"震荡市超卖买入(RSI={r:.0f})")
                    if order is not None:
                        self._mode[symbol] = "range"
                elif can_short and r > self.rsi_sell:
                    order = ctx.sell(symbol, notional / px, note=f"震荡市超买做空(RSI={r:.0f})")
                    if order is not None:
                        self._mode[symbol] = "range"
            # else: 过渡区(adx_range < ADX < adx_trend), 不新开仓
