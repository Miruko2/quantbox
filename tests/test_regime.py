"""B4 regime 闸门单测。"""

import numpy as np
import pandas as pd

from quantbox.research.regime import detect


def _make_index(closes, start="2024-01-02"):
    """构造指数 close 序列(bdate 索引)。"""
    idx = pd.bdate_range(start, periods=len(closes))
    return pd.Series(np.asarray(closes, dtype=float), index=idx)


def test_regime_risk_off_when_below_ma200():
    """构造单边跌破 MA200 的序列 → risk_off。"""
    # 300 根 bar, 前 200 根在 4000-5000 区间, 后 100 根跌到 3000(远低于 MA200)
    closes = list(np.linspace(4000, 5000, 200)) + list(np.linspace(5000, 3000, 100))
    s = _make_index(closes)
    r = detect(s)
    assert r["state"] == "risk_off", f"跌破MA200应 risk_off, 实际 {r['state']}"
    assert r["close_vs_ma200"] < 0, "偏离MA200应为负"


def test_regime_risk_on_when_above_ma200_and_low_vol():
    """构造平稳上升(>MA200 且波动低) → risk_on。"""
    # 300 根 bar 缓慢上升, 波动小
    closes = np.linspace(4000, 4500, 300) + np.random.RandomState(42).normal(0, 10, 300)
    s = _make_index(closes)
    r = detect(s)
    assert r["state"] == "risk_on", f"平稳上升应 risk_on, 实际 {r['state']}"
    assert r["close_vs_ma200"] > 0


def test_regime_unknown_when_insufficient_data():
    """数据不足 210 根 → unknown。"""
    s = _make_index(np.linspace(4000, 4500, 100))
    r = detect(s)
    assert r["state"] == "unknown"
