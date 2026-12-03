"""C1 资金费率真实化单测: 验证按真实费率计费 + 回退常数。"""

import numpy as np
import pandas as pd

from quantbox.data.crypto import fetch_funding_history


def test_fetch_funding_history_returns_df(monkeypatch, tmp_path):
    """fetch_funding_history 返回 DataFrame(dt, rate) 结构(缓存写到tmp防污染)。"""
    import quantbox.data.crypto as _c
    monkeypatch.setattr(_c, "DATA_DIR", tmp_path)  # fetch_funding_history 内部会 / "crypto"
    # mock ccxt 返回
    class FakeEx:
        rateLimit = 100
        def fetch_funding_rate_history(self, symbol, since=None, limit=1000):
            if since is None:
                return [{"timestamp": 1000000, "fundingRate": 0.0001}, {"timestamp": 1000001, "fundingRate": -0.0002}]
            return []

    df = _c.fetch_funding_history("BTC/USDT", exchange=FakeEx())
    assert "rate" in df.columns
    assert len(df) == 2
    assert float(df["rate"].iloc[0]) == 0.0001
    assert float(df["rate"].iloc[1]) == -0.0002


def test_funding_per_bar_sums_settlements(monkeypatch):
    """回测引擎: 一根日线 bar 覆盖多个8h结算时点, 累积费率=区间内费率之和。"""
    from quantbox.core.models import Market
    from quantbox.engine.backtest import BacktestEngine
    from quantbox.core.strategy import Strategy

    # 构造2根日线, 3个8h结算时点落在第2根区间内
    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
    bars_data = {"BTC/USDT": pd.DataFrame({"open": [100, 100], "high": [100, 100], "low": [100, 100], "close": [100, 100], "volume": [1, 1]}, index=dates)}

    # mock fetch_funding_history: 返回3个结算时点在01-01~01-02之间
    fund_df = pd.DataFrame({"rate": [0.0001, 0.0002, -0.0001]}, index=pd.DatetimeIndex(["2024-01-01T08:00", "2024-01-01T16:00", "2024-01-02T00:00"]))
    monkeypatch.setattr("quantbox.data.crypto.fetch_funding_history", lambda *a, **k: fund_df)

    class NoopStrategy(Strategy):
        def on_bar(self, ctx, bars):
            pass

    eng = BacktestEngine(bars_data, NoopStrategy(), Market.CRYPTO, leverage=2, verbose=False)
    assert eng._funding_source.get("BTC/USDT") == "real"
    rates = eng._funding_per_bar_real["BTC/USDT"]
    # 第2根bar(2024-01-02)的累积费率 = 0.0001+0.0002+(-0.0001) = 0.0002
    assert abs(rates[1] - 0.0002) < 1e-8, f"累积费率应=0.0002, 实际={rates[1]}"


def test_funding_fallback_when_no_data(monkeypatch):
    """无费率数据的 symbol 回退常数, source=fallback。"""
    from quantbox.core.models import Market
    from quantbox.engine.backtest import BacktestEngine
    from quantbox.core.strategy import Strategy

    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02"])
    bars_data = {"BTC/USDT": pd.DataFrame({"open": [100, 100], "high": [100, 100], "low": [100, 100], "close": [100, 100], "volume": [1, 1]}, index=dates)}

    monkeypatch.setattr("quantbox.data.crypto.fetch_funding_history", lambda *a, **k: pd.DataFrame(columns=["rate"]))

    class NoopStrategy(Strategy):
        def on_bar(self, ctx, bars):
            pass

    eng = BacktestEngine(bars_data, NoopStrategy(), Market.CRYPTO, leverage=2, verbose=False)
    assert eng._funding_source.get("BTC/USDT") == "fallback"
    assert eng._funding_per_bar_real.get("BTC/USDT") is None


def test_funding_partial_coverage_uses_fallback_and_marks_mixed(monkeypatch):
    """C1 修复: 部分覆盖(有费率历史但某些 bar 落在历史外)时, 未覆盖 bar 回退常数(不归零),
    且 source 标 mixed(不冒充 real)。"""
    from quantbox.core.models import Market
    from quantbox.engine.backtest import BacktestEngine
    from quantbox.core.strategy import Strategy

    # 3 根日线 01-01/02/03; 费率历史只有 01-01~01-02 之间一个结算, 01-02~01-03 区间无结算
    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"])
    bars_data = {"BTC/USDT": pd.DataFrame(
        {"open": [100, 100, 100], "high": [100, 100, 100], "low": [100, 100, 100],
         "close": [100, 100, 100], "volume": [1, 1, 1]}, index=dates)}

    fund_df = pd.DataFrame({"rate": [0.0003]}, index=pd.DatetimeIndex(["2024-01-01T08:00"]))
    monkeypatch.setattr("quantbox.data.crypto.fetch_funding_history", lambda *a, **k: fund_df)

    class NoopStrategy(Strategy):
        def on_bar(self, ctx, bars):
            pass

    eng = BacktestEngine(bars_data, NoopStrategy(), Market.CRYPTO, leverage=2, verbose=False)
    # bar 2 (01-03) 区间 (01-02, 01-03] 无结算 -> 回退常数, 不归零
    rates = eng._funding_per_bar_real["BTC/USDT"]
    assert rates[2] > 0, f"未覆盖 bar 应回退常数(>0), 不应归零; 实际={rates[2]}"
    # bar 1 (01-02) 区间有 1 个结算 0.0003
    assert abs(rates[1] - 0.0003) < 1e-8
    # 有任一 bar 回退常数 -> source=mixed, 不冒充 real
    assert eng._funding_source.get("BTC/USDT") == "mixed"


def test_funding_multiplier_scales_real_and_fallback(monkeypatch):
    """C1-A: 2x成本压力必须连资金费一起放大，不能只放大佣金/滑点。"""
    from quantbox.core.models import Market
    from quantbox.engine.backtest import BacktestEngine
    from quantbox.core.strategy import Strategy

    dates = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03"])
    bars = {"BTC/USDT": pd.DataFrame(
        {"open": [100] * 3, "high": [101] * 3, "low": [99] * 3,
         "close": [100] * 3, "volume": [1] * 3}, index=dates
    )}
    funding = pd.DataFrame(
        {"rate": [0.0003]}, index=pd.DatetimeIndex(["2024-01-01T08:00"])
    )
    monkeypatch.setattr("quantbox.data.crypto.fetch_funding_history", lambda *a, **k: funding)

    class Noop(Strategy):
        def on_bar(self, ctx, bars):
            pass

    base = BacktestEngine(bars, Noop(), Market.CRYPTO, leverage=2, verbose=False, funding_multiplier=1)
    stressed = BacktestEngine(bars, Noop(), Market.CRYPTO, leverage=2, verbose=False, funding_multiplier=2)
    assert stressed._funding_per_bar_real["BTC/USDT"][1] == base._funding_per_bar_real["BTC/USDT"][1] * 2
    assert stressed._funding_per_bar_real["BTC/USDT"][2] == base._funding_per_bar_real["BTC/USDT"][2] * 2
