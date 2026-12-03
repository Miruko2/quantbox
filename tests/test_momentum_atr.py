"""momentum_rotation 策略 ATR 风险仓位单测: sizing=risk 时高波动币拿更小仓位。"""

import numpy as np
import pandas as pd

from quantbox.strategies.momentum_rotation import MomentumRotationStrategy


class _FakePos:
    def __init__(self):
        self.qty = 0.0


class _FakePortfolio:
    def __init__(self, cash=1e6):
        self.cash = cash
        self._positions = {}
        self.buys = []  # 记录 (symbol, value)

    def position(self, symbol):
        return self._positions.setdefault(symbol, _FakePos())

    def held_symbols(self):
        return [s for s, p in self._positions.items() if abs(p.qty) > 1e-12]

    def equity(self, prices):
        return self.cash  # 简化: 忽略持仓盈亏, 用现金代表权益

    def buy_value(self, symbol, value, note=""):
        self.buys.append((symbol, value))
        self._positions.setdefault(symbol, _FakePos()).qty += value / 100.0

    def sell(self, symbol, qty, note=""):
        pass

    def close_position(self, symbol, note=""):
        if symbol in self._positions:
            self._positions[symbol].qty = 0.0


class _FakeContext:
    """最小 Context mock: 2 个币, 一个低波动一个高波动。"""

    def __init__(self, hist_calm, hist_vol):
        self._hists = {"CALM": hist_calm, "VOL": hist_vol}
        self.portfolio = _FakePortfolio()
        self.leverage = 1.0
        self._prices = {"CALM": float(hist_calm["close"].iloc[-1]),
                        "VOL": float(hist_vol["close"].iloc[-1])}

    @property
    def now(self):
        return self._hists["CALM"].index[-1]

    def history(self, symbol, n):
        return self._hists[symbol].tail(n)

    def price(self, symbol):
        return self._prices[symbol]

    def buy_value(self, symbol, value, note=""):
        self.portfolio.buy_value(symbol, value, note)

    def sell(self, symbol, qty, note=""):
        self.portfolio.sell(symbol, qty, note)

    def close_position(self, symbol, note=""):
        self.portfolio.close_position(symbol, note)


def _make_hist(closes, vol_mult=1.0):
    idx = pd.bdate_range("2024-01-02", periods=len(closes))
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "open": closes, "high": closes * (1 + 0.005 * vol_mult),
        "low": closes * (1 - 0.005 * vol_mult), "close": closes, "volume": 1000.0,
    }, index=idx)


def test_momentum_equal_sizing_default():
    """默认 sizing=equal, 两币等权分配。"""
    # 两个上涨币(动量为正), 100 根
    calm = _make_hist(np.linspace(100, 120, 100), vol_mult=1.0)
    vol = _make_hist(np.linspace(100, 125, 100), vol_mult=5.0)
    ctx = _FakeContext(calm, vol)
    strat = MomentumRotationStrategy({"lookback": 50, "top_k": 2, "rebalance_every": 1})
    strat._bar_count = -1  # 让下次 on_bar 触发(_bar_count % 1 == 0)
    bars = {"CALM": calm.iloc[-1], "VOL": vol.iloc[-1]}
    strat.on_bar(ctx, bars)
    # 等权: 两个买入金额应接近
    assert len(ctx.portfolio.buys) == 2
    vals = [v for _, v in ctx.portfolio.buys]
    assert abs(vals[0] - vals[1]) / max(vals) < 0.15  # 等权, 差异<15%


def test_momentum_risk_sizing_high_vol_gets_less():
    """sizing=risk 时, 高波动币(VOL)应拿到比低波动币(CALM)更小的名义仓位。"""
    # 高波动币: 震幅大 -> ATR 大 -> 1/ATR 小 -> 仓位小
    calm = _make_hist(np.linspace(100, 120, 100), vol_mult=0.5)
    vol = _make_hist(np.linspace(100, 125, 100), vol_mult=8.0)
    ctx = _FakeContext(calm, vol)
    strat = MomentumRotationStrategy({
        "lookback": 50, "top_k": 2, "rebalance_every": 1, "sizing": "risk", "atr_n": 14,
    })
    strat._bar_count = -1
    bars = {"CALM": calm.iloc[-1], "VOL": vol.iloc[-1]}
    strat.on_bar(ctx, bars)
    assert len(ctx.portfolio.buys) == 2
    buy_map = dict(ctx.portfolio.buys)
    # CALM(低波动)应拿到更大仓位, VOL(高波动)更小
    assert buy_map["CALM"] > buy_map["VOL"]
    # 差异应显著(高波动 ATR 是低波动的数倍)
    assert buy_map["CALM"] > buy_map["VOL"] * 1.5


def test_momentum_risk_sizing_params_parsed():
    """sizing=risk 参数应正确解析。"""
    strat = MomentumRotationStrategy({"sizing": "risk", "atr_n": 20, "risk_pct": 0.02})
    assert strat.sizing == "risk"
    assert strat.atr_n == 20
    assert strat.risk_pct == 0.02


def test_momentum_equal_sizing_params_default():
    """默认参数: sizing=equal, atr_n=14。"""
    strat = MomentumRotationStrategy({})
    assert strat.sizing == "equal"
    assert strat.atr_n == 14
