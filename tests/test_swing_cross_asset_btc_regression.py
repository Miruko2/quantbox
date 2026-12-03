"""BTC 回归测试：验证跨资产模块单币结果与单币 swing_backtest 一致。

跨资产模块复用 backtest_signals，单币（只 BTC）时 portfolio 层应透传相同 trades。
关键：跨资产 size_frac=0.03 与单币默认 0.10 不同，但 net_pnl（1x名义）应一致，
scaled_net_pnl 因 exposure 不同而不同。
"""
from __future__ import annotations

import math

import pandas as pd
import pytest

from quantbox.research.swing_backtest import (
    LeverageModel,
    SwingConfig,
    backtest_signals,
    load_swing_data,
)
from quantbox.research.swing_cross_asset import (
    CrossAssetConfig,
    load_cross_asset_data,
    run_cross_asset_backtest,
)
from quantbox.research.swing_signals import SIGNAL_REGISTRY


@pytest.fixture(scope="module")
def btc_data():
    """加载真实 BTC 数据（可能较慢，模块级缓存）。"""
    return load_swing_data("BTC/USDT", timeframe="1h")


def test_btc_cross_asset_matches_single_symbol_backtest(btc_data):
    """跨资产模块单币 BTC 的 net_pnl 应与直接 backtest_signals 一致。

    注意：跨资产 size_frac=0.03 vs 单币默认 0.10，所以 scaled_net_pnl 不同，
    但 net_pnl（名义1x，不含杠杆放大）应逐笔一致。
    """
    ohlcv, funding, known_gaps = btc_data
    cfg_cross = CrossAssetConfig(symbols=("BTC/USDT",), warmup_bars=720)

    # 加载跨资产数据
    assets = load_cross_asset_data(("BTC/USDT",), timeframe="1h", warmup_bars=720)
    btc_asset = assets["BTC/USDT"]

    # 生成 atr_trailing 信号
    import quantbox.research.swing_signals as sigmod
    freeze_fn = getattr(sigmod, "atr_trailing_freeze_params", None)
    compute_fn = getattr(sigmod, "atr_trailing_compute", None)
    assert freeze_fn is not None and compute_fn is not None, "atr_trailing 信号函数必须存在"

    # fit 段：前 70%
    fit_end_ts = ohlcv.index[int(len(ohlcv) * 0.70)]
    fit_mask = ohlcv.index < fit_end_ts
    fit_ohlcv = ohlcv.loc[fit_mask]
    fit_params = freeze_fn(fit_ohlcv) or {}
    signals = compute_fn(ohlcv, **fit_params)

    # 单币 backtest_signals（size_frac=0.03 以对齐跨资产）
    lev_single = LeverageModel.from_costs(btc_asset.costs, leverage=5, size_frac=0.03)
    cfg_single = SwingConfig(max_hold_bars=72)
    # 跨资产模块有 warmup_bars=720 过滤，单币对齐时也过滤 entry_bar < 720
    signals_warmup_filtered = signals[signals["entry_bar"] >= 720].copy()
    trades_single = backtest_signals(
        ohlcv, signals_warmup_filtered, lev=lev_single, cfg=cfg_single, funding=funding,
        cost_tier="2x", known_funding_gaps=known_gaps,
    )

    # 跨资产回测（只 BTC，5x，2x成本）
    res_cross = run_cross_asset_backtest(
        assets, {"BTC/USDT": signals}, cfg=cfg_cross, leverage=5, cost_tier="2x",
    )

    cross_trades = res_cross["per_symbol"]["BTC/USDT"]["trades"]

    # 两边都应有交易（或都无）
    n_single = len(trades_single)
    n_cross = len(cross_trades)
    assert n_single == n_cross, f"交易数不一致: single={n_single} cross={n_cross}"

    if n_cross == 0:
        pytest.skip("无交易（可能是 warmup 过滤或样本不足），跳过逐笔对齐")

    # 逐笔对齐 net_pnl（名义1x，不受 size_frac 影响）
    for i, (s, c) in enumerate(zip(trades_single.itertuples(index=False), cross_trades)):
        assert math.isclose(float(s.net_pnl), c["net_pnl"], rel_tol=1e-9, abs_tol=1e-12), (
            f"trade {i} net_pnl 不一致: single={float(s.net_pnl)} cross={c['net_pnl']}"
        )
        # entry/exit bar 对齐
        assert int(s.entry_bar) == c["entry_bar"], f"trade {i} entry_bar 不一致"
        assert int(s.exit_bar) == c["exit_bar"], f"trade {i} exit_bar 不一致"
