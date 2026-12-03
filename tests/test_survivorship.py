"""幸存者偏差修复的正确性测试(方向A)。

回填退市股后, 回测必须正确处理"数据到退市日为止"的股票:
1. 打分守卫: 信号日 t 距该股最后一根 bar 太远(>max_stale_days) → 已退市/长期停牌,
   当日不可交易, 不纳入打分(否则用陈旧收盘价选股/成交 = 前视)。
2. 强制清仓: 持有的股票中途退市(数据中断)必须按最后已知价平掉, 否则冻结持有到结束
   会掩盖退市损失, 反而低估幸存者偏差(与回填退市股的初衷相反)。
本套确定性、无联网。
"""

from __future__ import annotations

import pandas as pd

from quantbox.data.store import DataStore
from quantbox.research.screen_backtest import ScreenBacktest


def _bars(index, price=20.0, amount=5e8):
    return pd.DataFrame(
        {
            "open": price, "high": price * 1.01, "low": price * 0.99,
            "close": price, "volume": 3e6, "amount": amount,
        },
        index=index,
    )


# ----------------------------------------------------------------------------
# 打分守卫: 陈旧/退市股不进选股
# ----------------------------------------------------------------------------
def test_stale_stock_excluded_from_scoring():
    t = pd.Timestamp("2025-06-02")  # 周一, 交易日
    fresh = _bars(pd.bdate_range(end=t, periods=200))               # 最后 bar = t
    stale = _bars(pd.bdate_range(end=t - pd.Timedelta(days=30), periods=200))  # 最后 bar 距 t 30天
    uni = {"600000": fresh, "600001": stale}
    sb = ScreenBacktest(store=DataStore(), verbose=False, max_stale_days=15)

    out = sb._score_date(uni, t, pd.Series(dtype=float), pd.Series(dtype=float))
    assert "600000" in out.index       # 新鲜股正常打分
    assert "600001" not in out.index   # 陈旧股(退市/长停)被守卫剔除


def test_stale_guard_disabled_reproduces_old():
    """max_stale_days=0 关闭守卫 → 陈旧股仍被打分(复现旧口径, 供对拍)。"""
    t = pd.Timestamp("2025-06-02")
    stale = _bars(pd.bdate_range(end=t - pd.Timedelta(days=30), periods=200))
    uni = {"600001": stale}
    sb = ScreenBacktest(store=DataStore(), verbose=False, max_stale_days=0)

    out = sb._score_date(uni, t, pd.Series(dtype=float), pd.Series(dtype=float))
    assert "600001" in out.index


# ----------------------------------------------------------------------------
# 强制清仓: 持仓股中途退市 → 按最后已知价平掉, 不冻结持有
# ----------------------------------------------------------------------------
def test_delisted_holding_force_liquidated():
    calendar = pd.bdate_range("2025-01-01", periods=20)
    stock_idx = calendar[:7]  # 第7根 bar 后退市(数据中断)
    uni = {"600000": _bars(stock_idx)}
    scored = pd.DataFrame(
        {"tech": [10.0], "event": [0.0], "close": [20.0], "ma60": [20.0],
         "pos": [0.5], "mom5": [0.0], "combined": [10.0]},
        index=["600000"],
    )
    sb = ScreenBacktest(store=DataStore(), verbose=False, top_n=10, max_stale_days=5)

    res = sb._simulate(uni, calendar, [calendar[0]], {calendar[0]: scored}, config="tech")
    reasons = [tr.get("exit_reason") for tr in res["trades"]]
    assert "delisted_or_suspended" in reasons  # 退市持仓被强制平仓
    # 平仓后最终权益里不应再有该持仓的冻结市值(已 realize 成现金)
    assert res["metrics"]["final_equity"] > 0
