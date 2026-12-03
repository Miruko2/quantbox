"""动量轮动策略(适合加密货币多币种, 也可用于A股股票池)。

逻辑:
- 每 rebalance_every 根bar调仓一次
- 按 lookback 周期动量对所有标的排序, 持有动量最强的 top_k 个
- 动量为负的不持有(绝对动量过滤, 熊市自动空仓)

params:
    lookback: 动量回看周期(默认90)
    top_k: 持有数量(默认2)
    rebalance_every: 调仓间隔bar数(默认7)
    position_pct: 总仓位上限(默认0.95)
    sizing: 仓位算法 "equal"=等权(默认) / "risk"=ATR风险反比(高波动少买)
    atr_n: ATR周期 [sizing=risk, 默认14]
    risk_pct: 单笔风险占权益比例 [sizing=risk, 默认0.01]
"""

from __future__ import annotations

import pandas as pd

from quantbox import indicators as ind
from quantbox.core.strategy import Context, Strategy


class MomentumRotationStrategy(Strategy):
    def __init__(self, params: dict | None = None) -> None:
        super().__init__(params)
        self.lookback = int(self.params.get("lookback", 90))
        self.top_k = int(self.params.get("top_k", 2))
        self.rebalance_every = int(self.params.get("rebalance_every", 7))
        self.position_pct = float(self.params.get("position_pct", 0.95))
        # ATR 风险仓位(与 donchian/supertrend 统一)
        self.sizing = str(self.params.get("sizing", "equal"))
        self.atr_n = int(self.params.get("atr_n", 14))
        self.risk_pct = float(self.params.get("risk_pct", 0.01))
        self.warmup_bars = self.lookback + 2
        self._bar_count = 0

    def on_bar(self, ctx: Context, bars: dict[str, pd.Series]) -> None:
        self._bar_count += 1
        if self._bar_count % self.rebalance_every != 0:
            return

        # 1) 计算各标的动量
        momentum: dict[str, float] = {}
        atr_vals: dict[str, float] = {}
        for symbol in bars:
            hist = ctx.history(symbol, self.lookback + 1)
            if len(hist) < self.lookback + 1:
                continue
            momentum[symbol] = float(ind.momentum(hist["close"], self.lookback).iloc[-1])
            if self.sizing == "risk":
                atr_vals[symbol] = float(ind.atr(hist, self.atr_n).iloc[-1])

        if not momentum:
            return

        # 2) 目标持仓: 动量为正的前top_k
        ranked = sorted(momentum.items(), key=lambda kv: kv[1], reverse=True)
        targets = [s for s, m in ranked[: self.top_k] if m > 0]

        # 3) 卖出不在目标里的持仓
        for symbol in ctx.portfolio.held_symbols():
            if symbol not in targets:
                ctx.close_position(symbol, note="轮出")

        # 4) 买入新目标(等权 or ATR风险反比)
        if targets:
            prices = {s: ctx.price(s) for s in momentum}
            equity = ctx.portfolio.equity(prices)
            if self.sizing == "risk" and atr_vals:
                # ATR 风险反比: 每个标的的"风险预算" = risk_pct*equity / atr
                # 名义敞口按 1/atr 反比分配 position_pct 上限, 高波动少买低波动多买
                inv_atr = {s: 1.0 / max(atr_vals.get(s, 1e-9), 1e-9) for s in targets}
                total_inv = sum(inv_atr.values()) or 1.0
                target_value = {s: equity * self.position_pct * ctx.leverage * inv_atr[s] / total_inv for s in targets}
            else:
                per_slot = equity * self.position_pct * ctx.leverage / len(targets)
                target_value = {s: per_slot for s in targets}
            for symbol in targets:
                pos = ctx.portfolio.position(symbol)
                current_value = pos.qty * prices[symbol]
                gap = target_value[symbol] - current_value
                # 偏离超过10%才调整, 减少无谓换手; 资金检查按保证金口径(名义/杠杆)
                margin_need = gap / max(ctx.leverage, 1.0)
                if gap > target_value[symbol] * 0.1 and margin_need <= ctx.portfolio.cash:
                    ctx.buy_value(symbol, gap, note=f"轮入 mom={momentum[symbol]:+.1%}")
                elif gap < -target_value[symbol] * 0.1:
                    ctx.sell(symbol, -gap / prices[symbol], note="减仓再平衡")
