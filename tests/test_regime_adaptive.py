"""regime_adaptive 策略接线保护测试(基础设施, 非策略赌注验证)。

该策略是"crypto regime 自适应"主线的构件(见 AI_SELF_IMPROVE_LOG 轮次13):
固定参数版在 validation 被拒(与轮次12 同墙), 但策略类本身是后续 walk-forward
滚动重优化(P1-E备选 b)的substrate, 故保留。本测试只保证接线正确、路由生效、
不崩溃, 不对收益做断言(收益判定归 qeval)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantbox.core.fees import FeeModel
from quantbox.core.models import Market
from quantbox.engine.backtest import BacktestEngine
from quantbox.strategies import STRATEGIES

ZERO_FEES = FeeModel()


def _trend_data(n=140, symbol="BTC/USDT"):
    """持续上升趋势(高 ADX + 不断创新高): 应触发趋势腿做多。"""
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    close = 100.0 + np.arange(n) * 2.0  # 稳定上行
    df = pd.DataFrame(
        {"open": close - 1.0, "high": close + 1.0, "low": close - 2.0,
         "close": close, "volume": 1000.0},
        index=idx,
    )
    return {symbol: df}


def _choppy_data(n=140, symbol="BTC/USDT"):
    """低波动横盘(低 ADX): range_mode=flat 时应基本不开仓。"""
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    base = 100.0 + np.sin(np.arange(n) * 0.5) * 1.5  # 小幅震荡
    df = pd.DataFrame(
        {"open": base, "high": base + 0.6, "low": base - 0.6, "close": base, "volume": 1000.0},
        index=idx,
    )
    return {symbol: df}


def test_registered():
    assert "regime_adaptive" in STRATEGIES


def test_trend_regime_enters_long():
    data = _trend_data()
    strat = STRATEGIES["regime_adaptive"]({"range_mode": "flat", "allow_short": True})
    # use_real_funding=False: 引擎默认 True 会联网拉资金费率(backtest.py:42),
    # 与本测试用 ZERO_FEES 排除成本噪声的意图矛盾, 也让走哪条分支取决于网络好坏。
    eng = BacktestEngine(
        data, strat, Market.CRYPTO, fees=ZERO_FEES, leverage=3,
        use_real_funding=False,
    )
    res = eng.run()
    # 强上升趋势 → 趋势腿应开多仓(单调上行不触发出场, 故看持仓而非已平交易数)
    assert eng.portfolio.position("BTC/USDT").qty > 0
    assert np.isfinite(res.metrics["sharpe"])


def test_flat_regime_mostly_idle():
    data = _choppy_data()
    strat = STRATEGIES["regime_adaptive"]({"range_mode": "flat"})
    # use_real_funding=False: 引擎默认 True 会联网拉资金费率(backtest.py:42),
    # 与本测试用 ZERO_FEES 排除成本噪声的意图矛盾, 也让走哪条分支取决于网络好坏。
    eng = BacktestEngine(
        data, strat, Market.CRYPTO, fees=ZERO_FEES, leverage=3,
        use_real_funding=False,
    )
    res = eng.run()
    # 低 ADX 横盘 + 非趋势空仓: 交易数应很少(闸门生效), 且不崩溃
    assert res.metrics["num_trades"] <= 5
    assert np.isfinite(res.metrics["total_return"])


def test_reversion_mode_runs():
    """range_mode=reversion 分支可运行(不对盈亏断言)。"""
    data = _choppy_data()
    strat = STRATEGIES["regime_adaptive"]({"range_mode": "reversion"})
    # use_real_funding=False: 引擎默认 True 会联网拉资金费率(backtest.py:42),
    # 与本测试用 ZERO_FEES 排除成本噪声的意图矛盾, 也让走哪条分支取决于网络好坏。
    eng = BacktestEngine(
        data, strat, Market.CRYPTO, fees=ZERO_FEES, leverage=3,
        use_real_funding=False,
    )
    res = eng.run()
    assert np.isfinite(res.metrics["total_return"])
