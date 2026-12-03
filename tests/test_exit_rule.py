"""B10 离场规则消融单测: 验证 _exit_triggered 在各规则下的触发逻辑。"""

import numpy as np
import pandas as pd

from quantbox.research.screen_backtest import ScreenBacktest


def _make_df(closes, start="2024-01-02"):
    """构造日线 DataFrame(close 列, bdate 索引)。"""
    idx = pd.bdate_range(start, periods=len(closes))
    closes = np.asarray(closes, dtype=float)
    return pd.DataFrame({
        "open": closes, "high": closes * 1.01, "low": closes * 0.99,
        "close": closes, "volume": 1000.0,
    }, index=idx)


def test_exit_ma20_triggers_when_below():
    """跌破20日线 → 触发。"""
    closes = list(np.linspace(10, 15, 30)) + [11.0]  # 第31根远跌破上升中的20日线
    df = _make_df(closes)
    t = df.index[30]
    universe = {"600519": df}
    holdings = {"600519": {"shares": 100, "cost": 15.0, "entry_t": df.index[0]}}
    assert ScreenBacktest._exit_triggered(universe, "600519", t, holdings, "ma20")


def test_exit_ma20_not_triggered_when_above():
    """站上20日线 → 不触发。"""
    closes = list(np.linspace(10, 15, 30)) + [15.5]
    df = _make_df(closes)
    t = df.index[30]
    universe = {"600519": df}
    holdings = {"600519": {"shares": 100, "cost": 10.0, "entry_t": df.index[0]}}
    assert not ScreenBacktest._exit_triggered(universe, "600519", t, holdings, "ma20")


def test_exit_ma60_triggers_when_below():
    """跌破60日线 → 触发。"""
    closes = list(np.linspace(10, 20, 70)) + [15.0]  # 第71根跌破60日线
    df = _make_df(closes)
    t = df.index[70]
    universe = {"600519": df}
    holdings = {"600519": {"shares": 100, "cost": 20.0, "entry_t": df.index[0]}}
    assert ScreenBacktest._exit_triggered(universe, "600519", t, holdings, "ma60")


def test_exit_atr25_triggers_on_drawback():
    """ATR2.5跟踪止损: 从高点回撤超过2.5*ATR → 触发。"""
    # 前30根缓慢升到20, 第31根急跌到15(回撤5, ATR约0.2, 2.5*ATR=0.5 < 5)
    closes = list(np.linspace(10, 20, 30)) + [15.0]
    df = _make_df(closes)
    t = df.index[30]
    universe = {"600519": df}
    holdings = {"600519": {"shares": 100, "cost": 10.0, "entry_t": df.index[0]}}
    assert ScreenBacktest._exit_triggered(universe, "600519", t, holdings, "atr2.5")


def test_exit_none_never_triggers():
    """exit_rule=none → 永不触发。"""
    closes = list(np.linspace(10, 5, 30))
    df = _make_df(closes)
    t = df.index[29]
    universe = {"600519": df}
    holdings = {"600519": {"shares": 100, "cost": 10.0, "entry_t": df.index[0]}}
    assert not ScreenBacktest._exit_triggered(universe, "600519", t, holdings, "none")


def test_exit_insufficient_data_not_triggered():
    """数据不足(i<20 for ma20) → 不触发。"""
    closes = list(np.linspace(10, 5, 15))
    df = _make_df(closes)
    t = df.index[14]
    universe = {"600519": df}
    holdings = {"600519": {"shares": 100, "cost": 10.0, "entry_t": df.index[0]}}
    assert not ScreenBacktest._exit_triggered(universe, "600519", t, holdings, "ma20")


def test_exit_cooldown_prevents_immediate_rebuy():
    """B10 冷却期: 被 exit 规则卖出的股票在 exit_cooldown 个交易日内不重买, 防止同日空转重买。"""
    import pandas as pd
    from quantbox.research.screen_backtest import ScreenBacktest

    # 构造一只股票: 前30根缓升到20, 第31根急跌触发 ma20 exit; 之后信号仍打高分诱使重买
    closes = list(np.linspace(10, 20, 30)) + [11.0] + [11.0] * 6
    df = _make_df(closes)
    universe = {"600519": df}
    calendar = df.index
    # smart 配置 _pick 需要列: event/close/ma60/pos/mom5。设值让它通过筛选且排序靠前
    sym = "600519"
    last_px = float(df["close"].iloc[-1])
    scored = pd.DataFrame(
        {"event": [5.0], "close": [last_px], "ma60": [last_px * 0.5],
         "pos": [0.3], "mom5": [0.0], "tech": [0.0], "combined": [0.0]},
        index=[sym],
    )
    # 信号日: 第0天买入, 第30天(exit次日卖)再次发信号诱使重买
    signal_days = [df.index[0], df.index[30]]
    scored_by_day = {df.index[0]: scored, df.index[30]: scored}

    bt = ScreenBacktest(universe, cash=100000, top_n=1, rebalance_days=5)
    sim = bt._simulate(universe, calendar, signal_days, scored_by_day, "smart",
                       exit_rule="ma20", exit_cooldown=5)
    trades = sim["trades"]
    # 应有 exit 卖出; 但第30天信号诱使的重买应被冷却期拦下(距 exit 卖出 < 5 日)
    exit_trades = [t for t in trades if t.get("exit_reason") == "exit_rule_ma20"]
    assert exit_trades, "应有 exit 卖出"
    exit_dt = pd.Timestamp(exit_trades[0]["exit_dt"])
    # 冷却期内不应重新买入该股(无 exit_reason 的买入记录 = 建仓买入)
    rebuys = [t for t in trades
              if t["symbol"] == sym and t.get("exit_reason") is None
              and pd.Timestamp(t["exit_dt"]) > exit_dt]
    assert not rebuys, f"冷却期内不应重买, 但有: {rebuys}"
