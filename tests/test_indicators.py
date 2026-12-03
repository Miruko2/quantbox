"""指标库基础性质测试。"""

import numpy as np
import pandas as pd

from quantbox import indicators as ind


def test_rsi_bounds():
    rng = np.random.default_rng(0)
    s = pd.Series(np.cumsum(rng.normal(0, 1, 200)) + 100.0)
    r = ind.rsi(s).dropna()
    assert ((r >= 0) & (r <= 100)).all()


def test_donchian_no_lookahead():
    # 单调上升序列里, 若当前bar参与通道计算, 突破将永远不成立
    s = pd.Series(np.arange(1.0, 101.0))
    upper, _ = ind.donchian(s, 20)
    tail = upper.dropna()
    assert (tail.values < s.loc[tail.index].values).all()


def test_sma_matches_manual():
    s = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    assert float(ind.sma(s, 3).iloc[-1]) == 4.0
