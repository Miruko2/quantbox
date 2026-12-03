"""U3-C1: pre-listing 探测的二分回溯，防止指数步进越过真实上市点造成早期截断。

回归 bug：ARB 真实首根 2023-03-23，旧探测指数步进(7d 起翻倍)恰落在 2023-06-09，
直接返回该点，永久漏掉 2023-03-23~2023-06-09（16 币截断根因）。修复后必须精确回到
真实首根。
"""

from __future__ import annotations

import pandas as pd

from quantbox.data.perpetual import _fetch_candle_pages, timeframe_ms


def _make_okx_mock(listing_ms: int, now_ms: int, tf_ms: int):
    """模拟 OKX fetch_ohlcv(since=X) 的窗口语义：返回 [X, X+limit*tf) 内、
    且 >=listing、<=now 的已存在 K 线。窗口整体早于 listing 即返回空。"""
    def method(symbol, timeframe=None, since=None, limit=100):
        rows = []
        t = int(since)
        for _ in range(int(limit)):
            if listing_ms <= t <= now_ms:
                rows.append([t, 1.0, 1.0, 1.0, 1.0, 1.0])
            t += tf_ms
        return rows
    return method


def test_probe_binary_search_recovers_true_listing():
    tf_ms = timeframe_ms("1h")
    listing = int(pd.Timestamp("2023-03-23 14:00:00").value // 10**6)
    now = int(pd.Timestamp("2026-07-12 00:00:00").value // 10**6)
    since = int(pd.Timestamp("2021-01-01 00:00:00").value // 10**6)
    method = _make_okx_mock(listing, now, tf_ms)

    out = _fetch_candle_pages(
        method, "ARB/USDT:USDT", "1h", since,
        max_pages=100, limit=100, rate_limit_ms=0, include_volume=True, now_ms=now,
    )
    assert not out.empty
    # 关键断言：首根 K 线精确等于真实上市点，而非被指数步进越过的 2023-06-09
    assert out.index[0] == pd.Timestamp("2023-03-23 14:00:00")
    assert out.index[0] < pd.Timestamp("2023-06-09")


def test_probe_recovers_listing_that_falls_between_exponential_steps():
    """WLD 场景：上市 2023-07-25，旧探测会越到 2025-11-21。"""
    tf_ms = timeframe_ms("1h")
    listing = int(pd.Timestamp("2023-07-25 00:00:00").value // 10**6)
    now = int(pd.Timestamp("2026-07-12 00:00:00").value // 10**6)
    since = int(pd.Timestamp("2021-01-01 00:00:00").value // 10**6)
    method = _make_okx_mock(listing, now, tf_ms)

    out = _fetch_candle_pages(
        method, "WLD/USDT:USDT", "1h", since,
        max_pages=200, limit=100, rate_limit_ms=0, include_volume=True, now_ms=now,
    )
    assert not out.empty
    assert out.index[0] == pd.Timestamp("2023-07-25 00:00:00")
    assert out.index[0] < pd.Timestamp("2025-11-21")


def test_probe_returns_data_when_since_after_listing():
    """since 晚于上市时正常从 since 取。"""
    tf_ms = timeframe_ms("1h")
    listing = int(pd.Timestamp("2021-01-01 00:00:00").value // 10**6)
    now = int(pd.Timestamp("2026-07-12 00:00:00").value // 10**6)
    since = int(pd.Timestamp("2024-01-01 00:00:00").value // 10**6)
    method = _make_okx_mock(listing, now, tf_ms)

    out = _fetch_candle_pages(
        method, "BTC/USDT:USDT", "1h", since,
        max_pages=50, limit=100, rate_limit_ms=0, include_volume=True, now_ms=now,
    )
    assert not out.empty
    assert out.index[0] == pd.Timestamp("2024-01-01 00:00:00")
