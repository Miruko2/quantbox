"""引擎黄金回归测试(P0-C) —— 锁死"无未来函数"这条命根子。

回测引擎是所有研究结论的地基: 一旦被改出未来函数(信号bar当根成交、看到未来价),
全盘皆错且极难察觉。本套用**合成数据 + 已知答案**断言引擎的因果执行契约:

  1. 信号bar的订单在**下一根bar开盘价**成交(绝不在信号当根成交=无前视)
  2. 最后一根bar的挂单按该bar收盘价成交(收尾)
  3. A股 T+1: 当日买入当日不可卖
  4. A股涨跌停: 涨停无法买入、跌停无法卖出(按执行价对前收盘的涨跌幅判定, 拒单)
  5. A股 100 股整手取整
  6. 前视哨兵: 故意让策略"偷看"信号当根收盘价下单, 断言成交价仍是次日开盘而非当根收盘——
     若有人把引擎改成信号当根成交, 该断言立即失败(未来函数被抓到)

这些测试确定性、无联网、秒级完成。任何引擎改动都必须先过这套。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbox.core.fees import FeeModel
from quantbox.core.models import Market, OrderSide
from quantbox.core.strategy import Context, Strategy
from quantbox.engine.backtest import BacktestEngine

ZERO_FEES = FeeModel()  # 零佣金/零滑点/零印花: 成交价 == 撮合价, 便于精确断言


def _make_data(opens, highs=None, lows=None, closes=None, start="2025-01-01", symbol="X"):
    """构造合成日线数据。缺省 high/low/close 由 open 派生但保持各 bar 可区分。"""
    n = len(opens)
    idx = pd.date_range(start, periods=n, freq="D")
    opens = np.asarray(opens, dtype=float)
    closes = np.asarray(closes if closes is not None else opens + 0.5, dtype=float)
    highs = np.asarray(highs if highs is not None else np.maximum(opens, closes) + 1.0, dtype=float)
    lows = np.asarray(lows if lows is not None else np.minimum(opens, closes) - 1.0, dtype=float)
    df = pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": 1000.0},
        index=idx,
    )
    return {symbol: df}, idx


class _BuyOnBar(Strategy):
    """在指定 bar 序号发一次买单, 其余 bar 不动。"""

    def __init__(self, signal_i: int, qty: float, symbol: str = "X") -> None:
        super().__init__({})
        self.signal_i = signal_i
        self.qty = qty
        self.symbol = symbol
        self.warmup_bars = 0
        self._i = -1

    def on_bar(self, ctx: Context, bars: dict) -> None:
        self._i += 1
        if self._i == self.signal_i:
            ctx.buy(self.symbol, self.qty)


class _BuyThenSellEveryBar(Strategy):
    """bar0 买入, 之后每根 bar 尝试卖出全部(用于 T+1 检验)。"""

    def __init__(self, qty: float, symbol: str = "X") -> None:
        super().__init__({})
        self.qty = qty
        self.symbol = symbol
        self.warmup_bars = 0
        self._i = -1

    def on_bar(self, ctx: Context, bars: dict) -> None:
        self._i += 1
        if self._i == 0:
            ctx.buy(self.symbol, self.qty)
        else:
            pos = ctx.portfolio.position(self.symbol)
            if pos.qty > 0:
                ctx.sell(self.symbol, pos.qty)


# ----------------------------------------------------------------------------
# 1) 信号bar的订单在下一根bar开盘价成交(核心无前视契约)
# ----------------------------------------------------------------------------
def test_fill_at_next_bar_open_no_lookahead():
    # 各 bar open 明显不同, 便于唯一定位成交价
    data, idx = _make_data(opens=[100, 110, 120, 130], closes=[105, 115, 125, 135])
    strat = _BuyOnBar(signal_i=1, qty=1.0)  # 在 bar1 发信号
    eng = BacktestEngine(data, strat, Market.CRYPTO, fees=ZERO_FEES)
    eng.run()

    fills = eng.portfolio.fills
    assert len(fills) == 1
    f = fills[0]
    # 成交在 bar2(信号 bar1 的下一根), 价格 = bar2 开盘价 120
    assert pd.Timestamp(f.dt) == idx[2]
    assert f.price == pytest.approx(120.0)
    # 绝不等于信号当根(bar1)的开盘 110 或收盘 115 —— 那是未来函数
    assert f.price != pytest.approx(110.0)
    assert f.price != pytest.approx(115.0)


# ----------------------------------------------------------------------------
# 2) 最后一根bar的挂单按该bar收盘价成交(收尾路径)
# ----------------------------------------------------------------------------
def test_last_bar_order_fills_at_close():
    data, idx = _make_data(opens=[100, 110, 120], closes=[105, 115, 125])
    strat = _BuyOnBar(signal_i=2, qty=1.0)  # 在最后一根 bar 发信号, 无"下一根"
    eng = BacktestEngine(data, strat, Market.CRYPTO, fees=ZERO_FEES)
    eng.run()

    fills = eng.portfolio.fills
    assert len(fills) == 1
    f = fills[0]
    assert pd.Timestamp(f.dt) == idx[2]
    assert f.price == pytest.approx(125.0)  # 最后一根收盘价


# ----------------------------------------------------------------------------
# 3) A股 T+1: 当日买入当日不可卖
# ----------------------------------------------------------------------------
def test_ashare_t_plus_1_cannot_sell_same_day():
    data, idx = _make_data(
        opens=[100, 100, 100, 100, 100], closes=[100, 100, 100, 100, 100], symbol="600000"
    )
    strat = _BuyThenSellEveryBar(qty=100.0, symbol="600000")
    eng = BacktestEngine(data, strat, Market.ASHARE, fees=ZERO_FEES)
    eng.run()

    fills = eng.portfolio.fills
    buys = [f for f in fills if f.side == OrderSide.BUY]
    sells = [f for f in fills if f.side == OrderSide.SELL]
    assert len(buys) == 1
    buy_day = pd.Timestamp(buys[0].dt)
    assert buy_day == idx[1]  # bar0 信号 → bar1 开盘成交
    # 关键: 不存在与买入同一天(或更早)的卖出成交
    assert sells, "应当在 T+1 之后成功卖出"
    for s in sells:
        assert pd.Timestamp(s.dt) > buy_day, "T+1 被违反: 当日或更早卖出了当日买入的股票"


# ----------------------------------------------------------------------------
# 4) A股涨跌停拒单
# ----------------------------------------------------------------------------
def test_ashare_limit_up_blocks_buy():
    # bar0 收盘 100(前收), bar1 开盘 111 = +11% >= 9.8% 涨停 → 买入拒单
    data, idx = _make_data(
        opens=[100, 111, 112], closes=[100, 111, 112], symbol="600000"
    )
    strat = _BuyOnBar(signal_i=0, qty=100.0, symbol="600000")  # bar0 信号 → bar1 成交
    eng = BacktestEngine(data, strat, Market.ASHARE, fees=ZERO_FEES)
    eng.run()
    assert len(eng.portfolio.fills) == 0  # 涨停买不进
    assert eng.portfolio.position("600000").qty == 0


def test_ashare_limit_down_blocks_sell():
    # 先正常买入, 再在跌停日尝试卖出被拒。
    # bar0 信号买 → bar1 开盘 100 成交; bar2 收盘 100(前收); bar3 开盘 89 = -11% 跌停 → 卖出拒单
    data, idx = _make_data(
        opens=[100, 100, 100, 89], closes=[100, 100, 100, 89], symbol="600000"
    )

    class _S(Strategy):
        def __init__(self):
            super().__init__({})
            self.warmup_bars = 0
            self._i = -1

        def on_bar(self, ctx, bars):
            self._i += 1
            if self._i == 0:
                ctx.buy("600000", 100.0)
            elif self._i == 2:  # bar2 发卖单 → bar3 开盘成交(bar3 跌停)
                ctx.sell("600000", 100.0)

    eng = BacktestEngine(data, _S(), Market.ASHARE, fees=ZERO_FEES)
    eng.run()
    sells = [f for f in eng.portfolio.fills if f.side == OrderSide.SELL]
    assert not sells, "跌停应无法卖出"
    assert eng.portfolio.position("600000").qty == pytest.approx(100.0)  # 仓位仍在


# ----------------------------------------------------------------------------
# 5) A股 100 股整手取整
# ----------------------------------------------------------------------------
def test_ashare_lot_rounding():
    data, idx = _make_data(opens=[10, 10, 10], closes=[10, 10, 10], symbol="600000")
    strat = _BuyOnBar(signal_i=0, qty=150.0, symbol="600000")
    eng = BacktestEngine(data, strat, Market.ASHARE, fees=ZERO_FEES)
    eng.run()
    fills = eng.portfolio.fills
    assert len(fills) == 1
    assert fills[0].qty == pytest.approx(100.0)  # 150 向下取整到 100


def test_ashare_sub_lot_order_rejected():
    data, idx = _make_data(opens=[10, 10, 10], closes=[10, 10, 10], symbol="600000")
    strat = _BuyOnBar(signal_i=0, qty=90.0, symbol="600000")  # 不足一手
    eng = BacktestEngine(data, strat, Market.ASHARE, fees=ZERO_FEES)
    eng.run()
    assert len(eng.portfolio.fills) == 0


# ----------------------------------------------------------------------------
# 6) 前视哨兵: 策略即便"偷看"信号当根收盘价, 引擎仍在次日开盘成交
#    这是"故意引入未来函数能被抓到"的守卫——若引擎被改成当根成交, 断言失败
# ----------------------------------------------------------------------------
def test_lookahead_sentinel_fill_never_uses_signal_bar_price():
    # 构造单调上升: 若在信号当根收盘成交(105/115/125), 与次日开盘(110/120/130)不同,
    # 断言成交价 == 次日开盘 而非信号当根收盘。
    data, idx = _make_data(opens=[100, 110, 120, 130], closes=[105, 115, 125, 135])

    class _PeekStrategy(Strategy):
        """故意读取当前 bar 的 close(信号日已知收盘)后下单——但成交必须发生在次日开盘。"""

        def __init__(self):
            super().__init__({})
            self.warmup_bars = 0
            self._i = -1
            self.signal_close = None

        def on_bar(self, ctx, bars):
            self._i += 1
            if self._i == 0:
                self.signal_close = float(bars["X"]["close"])  # 信号日收盘 = 105
                ctx.buy("X", 1.0)

    strat = _PeekStrategy()
    eng = BacktestEngine(data, strat, Market.CRYPTO, fees=ZERO_FEES)
    eng.run()

    f = eng.portfolio.fills[0]
    assert strat.signal_close == pytest.approx(105.0)
    # 成交价 = 次日(bar1)开盘 110, 绝不是信号日收盘 105(那才是未来函数)
    assert f.price == pytest.approx(110.0)
    assert f.price != pytest.approx(strat.signal_close)
    assert pd.Timestamp(f.dt) == idx[1]
