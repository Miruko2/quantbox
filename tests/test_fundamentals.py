"""B5 基本面因子 PIT 纪律单测: 验证 get_asof 不取未来公告。"""

import pandas as pd

from quantbox.data import fundamentals


def _make_test_df():
    """构造两期公告数据: 2025-08-15 公布Q1(净利5000万), 2026-01-30 公布Q2(净利3000万)。"""
    return pd.DataFrame([
        {"symbol": "600519", "period": "20250331", "ann_date": pd.Timestamp("2025-08-15"),
         "net_profit": 5e7, "np_yoy": 10.0, "rev_yoy": 8.0, "roe": 12.0},
        {"symbol": "600519", "period": "20250930", "ann_date": pd.Timestamp("2026-01-30"),
         "net_profit": 3e7, "np_yoy": 5.0, "rev_yoy": 3.0, "roe": 8.0},
    ])


def test_get_asof_no_future(monkeypatch):
    """PIT: date 在Q2公告前 -> 只返回Q1(不取未来公告)。"""
    df = _make_test_df()
    monkeypatch.setattr(fundamentals, "_load", lambda: df)
    # 2025-12-01 在 Q2 公告日(2026-01-30) 之前, 应只看到 Q1
    r = fundamentals.get_asof("600519", "2025-12-01")
    assert r is not None
    assert r["period"] == "20250331", f"应返回Q1, 实际返回 {r['period']}"
    assert r["net_profit"] == 5e7


def test_get_asof_after_announcement(monkeypatch):
    """PIT: date 在Q2公告后 -> 返回Q2(最新可见)。"""
    df = _make_test_df()
    monkeypatch.setattr(fundamentals, "_load", lambda: df)
    r = fundamentals.get_asof("600519", "2026-02-01")
    assert r is not None
    assert r["period"] == "20250930", f"应返回Q2, 实际返回 {r['period']}"
    assert r["net_profit"] == 3e7


def test_get_asof_exact_ann_date(monkeypatch):
    """PIT: date == 公告日当天 -> 包含该公告(<=)。"""
    df = _make_test_df()
    monkeypatch.setattr(fundamentals, "_load", lambda: df)
    r = fundamentals.get_asof("600519", "2026-01-30")
    assert r is not None
    assert r["period"] == "20250930"  # Q2 公告日当天可见


def test_get_asof_no_data_returns_none(monkeypatch):
    """PIT: 无基本面数据的股票返回 None。"""
    monkeypatch.setattr(fundamentals, "_load", lambda: pd.DataFrame(columns=["symbol", "ann_date"]))
    r = fundamentals.get_asof("999999", "2026-01-01")
    assert r is None


def test_latest_net_profit(monkeypatch):
    """latest_net_profit 取最近一期净利绝对额。"""
    df = _make_test_df()
    monkeypatch.setattr(fundamentals, "_load", lambda: df)
    np = fundamentals.latest_net_profit("600519")
    assert np == 3e7  # 最新公告是 Q2
