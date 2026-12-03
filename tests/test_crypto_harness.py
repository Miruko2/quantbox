"""P1-E 单测: harness 接入 kind=crypto_strategy + crypto 前视自检(打乱K线置换)。

不联网: 用合成 OHLCV + monkeypatch DataStore/expand_symbols 跑真实回测引擎;
置换检验的代理K线逻辑用 fake run_fn 快速验证。真实全市场 evaluate 由 CLI 手动验收。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantbox.research import harness, lookahead_checks


# ---------------- 代理K线 / 置换检验 ----------------

def _synth_ohlcv(n=400, seed=0, drift=0.0005):
    rng = np.random.default_rng(seed)
    rets = rng.normal(drift, 0.02, n)
    close = 100 * np.cumprod(1 + rets)
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    openp = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(openp, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(openp, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    vol = rng.uniform(1e6, 5e6, n)
    return pd.DataFrame({"open": openp, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


def test_surrogate_preserves_ohlc_consistency_and_total_return():
    df = _synth_ohlcv()
    rng = np.random.default_rng(1)
    surro = lookahead_checks._surrogate_prices(df, rng)
    # OHLC 一致性: high 最高, low 最低
    assert (surro["high"] >= surro[["open", "close"]].max(axis=1) - 1e-9).all()
    assert (surro["low"] <= surro[["open", "close"]].min(axis=1) + 1e-9).all()
    # 打乱 bar 顺序保留收益乘积 -> 期末价与原始一致(总漂移不变, 仅路径被打乱)
    assert abs(surro["close"].iloc[-1] / df["close"].iloc[-1] - 1) < 1e-6


def test_permutation_crypto_flags_lookahead():
    df = {"X": _synth_ohlcv()}

    # 真实"策略": 用未来一根收盘(前视作弊) -> 打乱后依然"盈利" -> 应判 FAIL
    def leaky_sharpe(data):
        return 2.5  # 无论真实还是打乱数据都返回高夏普(模拟前视: 打乱也高)

    r = lookahead_checks.permutation_test_crypto(leaky_sharpe, df, seed=3, n_shuffle=6)
    assert r["passed"] is False  # 打乱后夏普仍 >= 0.5 -> 抓到

    # 正常策略: 打乱后夏普塌到 ~0
    calls = {"n": 0}
    def honest_sharpe(data):
        calls["n"] += 1
        return 1.8 if calls["n"] == 1 else 0.0  # 首次(真实)高, 之后(打乱)塌

    r2 = lookahead_checks.permutation_test_crypto(honest_sharpe, df, seed=3, n_shuffle=6)
    assert r2["passed"] is True
    assert r2["real_sharpe"] == 1.8


# ---------------- harness kind=crypto_strategy 端到端(合成数据) ----------------

def test_engine_constant_funding_no_network():
    """期货引擎 use_real_funding=False: 不联网拉费率, 用常数模型(确定性)。"""
    from quantbox.core.models import Market
    from quantbox.engine.backtest import BacktestEngine
    from quantbox.strategies import STRATEGIES

    data = {"BTC/USDT": _synth_ohlcv(n=300, seed=2, drift=0.002)}
    eng = BacktestEngine(data, STRATEGIES["donchian"]({}), Market.CRYPTO,
                         leverage=3.0, verbose=False, use_real_funding=False)
    assert eng.futures is True
    assert eng._funding_per_bar_real == {}  # 未加载任何真实费率历史(无网络)
    res = eng.run()
    assert "sharpe" in res.metrics
    assert res.metrics["funding_source"] == "none"  # 常数资金费率模型


def test_crypto_harness_evaluate_end_to_end(monkeypatch):
    from quantbox.data.store import DataStore
    import quantbox.data.universe as universe_mod

    data = {s: _synth_ohlcv(n=800, seed=i, drift=0.001) for i, s in enumerate(["BTC/USDT", "ETH/USDT"])}

    monkeypatch.setattr(universe_mod, "expand_symbols", lambda spec, market: list(data))
    monkeypatch.setattr(DataStore, "load",
                        lambda self, market, symbol, timeframe="1d": data.get(symbol))

    res = harness.evaluate({
        "kind": "crypto_strategy", "strategy": "donchian", "symbols": "top8",
        "timeframe": "1d", "leverage": 1.0, "params": {}, "months": 18,
        "objective": "risk_adjusted",
    }, split="validation", seed=42)

    assert res["kind"] == "crypto_strategy"
    # primary = 样本外夏普(与 metrics.sharpe 一致)
    assert res["primary"] == res["metrics"]["sharpe"]
    for key in ("sharpe", "total_return", "max_drawdown", "num_trades"):
        assert key in res["metrics"]
    # 成本压力 + 前视自检齐全
    assert set(res["cost_stress"]) == {"base", "2x_cost", "5x_cost"}
    assert res["look_ahead"]["checks"][0]["name"] == "permutation"
    assert isinstance(res["look_ahead"]["passed"], bool)
