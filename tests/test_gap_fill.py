"""C2 K线缓存缺口检测与自动补拉单测。"""

import pandas as pd

from quantbox.core.models import Market
from quantbox.data.store import DataStore


def _make_bars(start, n, freq="1D"):
    """造 n 根连续 bar(收盘=序号)。"""
    idx = pd.date_range(start, periods=n, freq=freq)
    return pd.DataFrame({
        "open": range(n), "high": range(n), "low": range(n),
        "close": range(n), "volume": [100] * n,
    }, index=idx)


def test_fill_gaps_detects_and_fills(monkeypatch, tmp_path):
    """缓存有50根带空洞 → update后缺口被补拉连续。"""
    store = DataStore(tmp_path)
    # 造带缺口的缓存: 30根 + 跳过10根 + 20根 = 50根有1个缺口
    bars1 = _make_bars("2024-01-01", 30)
    bars2 = _make_bars("2024-02-10", 20)  # 跳过1月31~2月9(10天缺口)
    cached = pd.concat([bars1, bars2])
    # 预存到 parquet
    store._path(Market.CRYPTO, "BTC/USDT", "1d").parent.mkdir(parents=True, exist_ok=True)
    cached.to_parquet(store._path(Market.CRYPTO, "BTC/USDT", "1d"))

    # mock fetch_ohlcv: 增量续拉返回空(已是最新), 但补拉缺口时返回缺失的10根
    def fake_fetch(symbol, timeframe="1d", since=None, **kw):
        # 补拉缺口: 返回 since 之后的bar
        if since is not None:
            patch_idx = pd.date_range(since, periods=12, freq="1D")
            return pd.DataFrame({
                "open": range(100, 112), "high": range(100, 112), "low": range(100, 112),
                "close": range(100, 112), "volume": [100] * 12,
            }, index=patch_idx)
        return pd.DataFrame()
    monkeypatch.setattr("quantbox.data.crypto.fetch_ohlcv", fake_fetch)

    result = store.update(Market.CRYPTO, "BTC/USDT", "1d")
    # 缺口应被补拉: 检查相邻bar间隔不再 >2天
    diffs = result.index.to_series().diff()
    max_gap = diffs.max()
    assert max_gap <= pd.Timedelta("2D"), f"缺口未补全, 最大间隔={max_gap}"


def test_fill_gaps_no_gap_returns_unchanged(monkeypatch, tmp_path):
    """无缺口的缓存 → 不触发补拉。"""
    store = DataStore(tmp_path)
    cached = _make_bars("2024-01-01", 50)
    store._path(Market.CRYPTO, "BTC/USDT", "1d").parent.mkdir(parents=True, exist_ok=True)
    cached.to_parquet(store._path(Market.CRYPTO, "BTC/USDT", "1d"))

    called = {"count": 0}
    def fake_fetch(symbol, **kw):
        called["count"] += 1
        return pd.DataFrame()
    monkeypatch.setattr("quantbox.data.crypto.fetch_ohlcv", fake_fetch)

    result = store.update(Market.CRYPTO, "BTC/USDT", "1d")
    assert len(result) >= 50  # 不减少
    # 无缺口时不应调用补拉(fetch只用于增量续拉1次, 补拉不应触发)
    # 增量续拉会调1次, 补拉不应额外调用
    assert called["count"] <= 1, f"无缺口不应触发补拉, fetch调用{called['count']}次"


def test_fill_gaps_detects_single_bar_hole(monkeypatch, tmp_path):
    """C2 修复: 单根缺失(diff恰好==2×tf)也要补——旧版用 > 会漏掉最常见的单根空洞。"""
    store = DataStore(tmp_path)
    # 5根 + 跳1天(单根缺口) + 5根: 缺口处相邻 diff 恰好 = 2d = threshold
    bars1 = _make_bars("2024-01-01", 5)        # 01-01..01-05
    bars2 = _make_bars("2024-01-07", 5)        # 01-07..01-11 (跳过 01-06, 单根缺口)
    cached = pd.concat([bars1, bars2])
    store._path(Market.CRYPTO, "BTC/USDT", "1d").parent.mkdir(parents=True, exist_ok=True)
    cached.to_parquet(store._path(Market.CRYPTO, "BTC/USDT", "1d"))

    patched = {"n": 0}
    def fake_fetch(symbol, timeframe="1d", since=None, **kw):
        if since is not None:
            patched["n"] += 1
            # 返回缺失的那一根 01-06
            return pd.DataFrame({
                "open": [99], "high": [99], "low": [99], "close": [99], "volume": [100],
            }, index=pd.DatetimeIndex(["2024-01-06"]))
        return pd.DataFrame()
    monkeypatch.setattr("quantbox.data.crypto.fetch_ohlcv", fake_fetch)

    result = store.update(Market.CRYPTO, "BTC/USDT", "1d")
    # 单根缺口应被检测并补拉(fetch被调用于补拉)
    assert patched["n"] >= 1, "单根缺口(diff==2×tf)应触发补拉"
    # 补后最大间隔应回到 1d
    diffs = result.index.to_series().diff().dropna()
    assert diffs.max() <= pd.Timedelta("1D"), f"单根缺口未补全, 最大间隔={diffs.max()}"
