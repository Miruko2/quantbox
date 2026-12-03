"""跨资产组合回测契约测试（X3）。

覆盖协议 crossasset_atr_transfer_v1.json 的 8 项必须测试：
1. 三币同时发信号总保证金不超 10%，超的按 symbol 字母序拒绝
2. 同币不重叠，不同币可并存；退出释放保证金后才接新仓
3. ETH/SOL 任一 funding 空洞只影响对应币，不删其他币价格/交易
4. 5x/10x/20x 分别检查 stop；不安全档拒绝且不留 0 笔假通过
5. 三币 portfolio 曲线按时间复利；改输入文件顺序不改变结果
6. 组合回测确定性（同输入同输出）
7. 任一币上市前不得产生信号；暖机不足 720bar 不得交易
8. 成本/funding/仓位/PnL 逐笔守恒
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from quantbox.research.swing_backtest import LeverageModel, SwingConfig
from quantbox.research.swing_cross_asset import (
    AssetData,
    CrossAssetConfig,
    _apply_portfolio_constraints,
    _portfolio_equity_curve,
    run_cross_asset_backtest,
)


HOUR = 3_600_000
T0 = int(pd.Timestamp("2026-01-01", tz="UTC").timestamp() * 1000)


def _make_ohlcv(n_bars: int, start_ts: pd.Timestamp, base_price: float = 100.0) -> pd.DataFrame:
    """生成合成 OHLCV，每根 bar 价格微涨。"""
    ts = pd.date_range(start_ts, periods=n_bars, freq="1h", tz="UTC").tz_localize(None)
    close = [base_price + i * 0.01 for i in range(n_bars)]
    return pd.DataFrame(
        {
            "open": close,
            "high": [c + 0.5 for c in close],
            "low": [c - 0.5 for c in close],
            "close": close,
            "volume": [10.0] * n_bars,
        },
        index=ts,
    )


def _make_funding(ohlcv: pd.DataFrame, rate: float = 0.0001) -> pd.DataFrame:
    """生成合成 funding，每 8h 一条。"""
    # funding 时间戳在 ohlcv 范围内，每 8h
    ts = ohlcv.index[::8]
    return pd.DataFrame({"rate": [rate] * len(ts)}, index=ts)


def _make_costs() -> dict:
    return {
        "base": {
            "maker_fee_rate": 0.0002, "taker_fee_rate": 0.0005,
            "slippage_bps_per_side": 5.0, "funding_multiplier": 1.0,
            "round_trip_taker_cost_bps_ex_funding": 20.0,
        },
        "2x": {
            "maker_fee_rate": 0.0004, "taker_fee_rate": 0.001,
            "slippage_bps_per_side": 10.0, "funding_multiplier": 2.0,
            "round_trip_taker_cost_bps_ex_funding": 40.0,
        },
    }


def _make_asset(symbol: str, n_bars: int = 1000, warmup: int = 720, base_price: float = 100.0) -> AssetData:
    ohlcv = _make_ohlcv(n_bars, pd.Timestamp("2026-01-01", tz="UTC").tz_localize(None), base_price)
    funding = _make_funding(ohlcv)
    return AssetData(
        symbol=symbol, ohlcv=ohlcv, funding=funding, known_gaps=[], costs=_make_costs(),
        listing_bar=min(warmup, n_bars),
    )


def _make_signal(entry_bar: int, side: int, stop_distance: float = 0.02, tp: float = 0.2) -> pd.DataFrame:
    return pd.DataFrame([{
        "entry_bar": entry_bar, "side": side,
        "stop_distance": stop_distance, "take_profit_distance": tp,
    }])


# ---------------------------------------------------------------------------
# 测试1: 三币同时发信号总保证金不超 10%，超的按 symbol 字母序拒绝
# ---------------------------------------------------------------------------


def test_portfolio_rejects_by_symbol_order_when_margin_exceeded():
    """三币同时入场各3%=9%<10%应全部接受；若把每币调到4%=12%>10%应按字母序拒绝 SOL。"""
    ts = pd.Timestamp("2026-01-01 06:00")
    trades = [
        {"symbol": "SOL/USDT", "entry_ts": ts, "exit_ts": ts + pd.Timedelta(hours=10)},
        {"symbol": "ETH/USDT", "entry_ts": ts, "exit_ts": ts + pd.Timedelta(hours=10)},
        {"symbol": "BTC/USDT", "entry_ts": ts, "exit_ts": ts + pd.Timedelta(hours=10)},
    ]
    # 每币3%，三币9%<10%，全部接受
    accepted, rejected = _apply_portfolio_constraints(
        trades, margin_cap_per_symbol=0.03, max_concurrent_positions=3, total_margin_cap=0.10
    )
    assert len(accepted) == 3
    assert len(rejected) == 0

    # 每币4%，三币12%>10%，按字母序 BTC<ETH<SOL，SOL 最后被拒
    accepted2, rejected2 = _apply_portfolio_constraints(
        trades, margin_cap_per_symbol=0.04, max_concurrent_positions=3, total_margin_cap=0.10
    )
    assert len(accepted2) == 2  # BTC + ETH = 8% < 10%
    assert len(rejected2) == 1
    assert rejected2[0]["symbol"] == "SOL/USDT"
    assert rejected2[0]["reject_reason"] == "total_margin_cap"
    # 确保拒绝顺序与未来收益无关：BTC 和 ETH 先接受（字母序）
    accepted_symbols = [t["symbol"] for t in accepted2]
    assert accepted_symbols == ["BTC/USDT", "ETH/USDT"]


# ---------------------------------------------------------------------------
# 测试2: 同币不重叠，不同币可并存；退出释放保证金后才接新仓
# ---------------------------------------------------------------------------


def test_same_symbol_rejected_different_symbols_coexist():
    """同币第二笔在第一笔平仓前入场应被拒；不同币可并存。"""
    ts0 = pd.Timestamp("2026-01-01 06:00")
    trades = [
        # BTC 第一笔：06:00 入场，20:00 平仓
        {"symbol": "BTC/USDT", "entry_ts": ts0, "exit_ts": ts0 + pd.Timedelta(hours=14)},
        # BTC 第二笔：10:00 入场（重叠）应拒
        {"symbol": "BTC/USDT", "entry_ts": ts0 + pd.Timedelta(hours=4), "exit_ts": ts0 + pd.Timedelta(hours=20)},
        # ETH：08:00 入场（与 BTC 并存）应接受
        {"symbol": "ETH/USDT", "entry_ts": ts0 + pd.Timedelta(hours=2), "exit_ts": ts0 + pd.Timedelta(hours=12)},
        # ETH 第二笔：21:00 入场（BTC 已平仓20:00，ETH 已平仓12:00）应接受
        {"symbol": "ETH/USDT", "entry_ts": ts0 + pd.Timedelta(hours=15), "exit_ts": ts0 + pd.Timedelta(hours=30)},
    ]
    accepted, rejected = _apply_portfolio_constraints(
        trades, margin_cap_per_symbol=0.03, max_concurrent_positions=3, total_margin_cap=0.10
    )
    # 接受 BTC第1、ETH第1、ETH第2；拒绝 BTC第2（重叠）
    assert len(accepted) == 3
    assert len(rejected) == 1
    assert rejected[0]["symbol"] == "BTC/USDT"
    assert rejected[0]["reject_reason"] == "overlap_same_symbol"


# ---------------------------------------------------------------------------
# 测试3: funding 空洞只影响对应币，不删其他币交易
# ---------------------------------------------------------------------------


def test_funding_gap_only_affects_own_symbol(tmp_path):
    """ETH 有 funding 空洞时，ETH 触及空洞的笔跳过，但 BTC 的交易不受影响。"""
    cfg = CrossAssetConfig(symbols=("BTC/USDT", "ETH/USDT"), warmup_bars=10)
    btc = _make_asset("BTC/USDT", n_bars=100, warmup=10, base_price=100.0)
    eth = _make_asset("ETH/USDT", n_bars=100, warmup=10, base_price=50.0)
    # 给 ETH 加一个 funding 空洞
    eth.known_gaps = [{
        "after": str(eth.ohlcv.index[50]),
        "before": str(eth.ohlcv.index[60]),
        "hours": 10.0, "reason": "test_gap",
    }]
    assets = {"BTC/USDT": btc, "ETH/USDT": eth}

    # BTC 信号在 bar 20（不触及空洞）
    # ETH 信号在 bar 55（触及空洞 50-60）
    signals = {
        "BTC/USDT": _make_signal(20, 1, stop_distance=0.02, tp=0.2),
        "ETH/USDT": _make_signal(55, 1, stop_distance=0.02, tp=0.2),
    }
    res = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=5, cost_tier="2x")
    # BTC 应有交易，ETH 应被 funding gap 跳过
    btc_trades = res["per_symbol"]["BTC/USDT"]["n_trades"]
    eth_trades = res["per_symbol"]["ETH/USDT"]["n_trades"]
    assert btc_trades == 1, "BTC 不受 ETH 空洞影响，应有1笔交易"
    assert eth_trades == 0, "ETH 触及空洞应跳过"
    assert res["skipped"]["funding_gap"] >= 1


# ---------------------------------------------------------------------------
# 测试4: 5x/10x/20x 分别检查 stop；不安全档拒绝且不留 0 笔假通过
# ---------------------------------------------------------------------------


def test_unsafe_leverage_rejected_not_fake_pass():
    """stop_distance 超过某杠杆档安全上限时，该档拒绝且 n_trades=0（不留假通过）。"""
    cfg = CrossAssetConfig(symbols=("BTC/USDT",), warmup_bars=10)
    btc = _make_asset("BTC/USDT", n_bars=100, warmup=10, base_price=100.0)
    assets = {"BTC/USDT": btc}
    # stop_distance=0.05 (5%)
    # 5x: cap=0.6/5*0.5=0.06 -> 0.05<0.06 安全
    # 10x: cap=0.6/10*0.5=0.03 -> 0.05>0.03 不安全 -> 拒绝
    # 20x: cap=0.6/20*0.5=0.015 -> 0.05>0.015 不安全 -> 拒绝
    signals = {"BTC/USDT": _make_signal(20, 1, stop_distance=0.05, tp=0.5)}

    res5 = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=5, cost_tier="2x")
    res10 = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=10, cost_tier="2x")
    res20 = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=20, cost_tier="2x")

    # 5x 安全，应有交易
    assert res5["per_symbol"]["BTC/USDT"]["n_trades"] >= 1
    # 10x 不安全，应拒绝且 reason 包含 unsafe_stop，n_trades=0
    assert res10["per_symbol"]["BTC/USDT"]["n_trades"] == 0
    assert "unsafe_stop" in res10["per_symbol"]["BTC/USDT"].get("reason", "")
    # 20x 不安全
    assert res20["per_symbol"]["BTC/USDT"]["n_trades"] == 0
    assert "unsafe_stop" in res20["per_symbol"]["BTC/USDT"].get("reason", "")


# ---------------------------------------------------------------------------
# 测试5: 三币 portfolio 曲线按时间复利；改输入顺序不改变结果
# ---------------------------------------------------------------------------


def test_portfolio_compounding_order_invariant():
    """组合复利按 exit_ts 排序，改输入 trades 顺序结果不变。"""
    ts = pd.Timestamp("2026-01-01 06:00")
    trades_a = [
        {"symbol": "BTC/USDT", "entry_ts": ts, "exit_ts": ts + pd.Timedelta(hours=10),
         "scaled_net_pnl": 0.05, "net_pnl": 0.01},
        {"symbol": "ETH/USDT", "entry_ts": ts, "exit_ts": ts + pd.Timedelta(hours=5),
         "scaled_net_pnl": 0.03, "net_pnl": 0.01},
        {"symbol": "SOL/USDT", "entry_ts": ts, "exit_ts": ts + pd.Timedelta(hours=20),
         "scaled_net_pnl": -0.02, "net_pnl": -0.01},
    ]
    # 打乱顺序
    trades_b = list(reversed(trades_a))
    # 先过组合约束（都接受，因为时间不重叠或保证金够）
    acc_a, _ = _apply_portfolio_constraints(
        trades_a, margin_cap_per_symbol=0.03, max_concurrent_positions=3, total_margin_cap=0.10
    )
    acc_b, _ = _apply_portfolio_constraints(
        trades_b, margin_cap_per_symbol=0.03, max_concurrent_positions=3, total_margin_cap=0.10
    )
    curve_a, metrics_a = _portfolio_equity_curve(acc_a, scaled=True)
    curve_b, metrics_b = _portfolio_equity_curve(acc_b, scaled=True)
    # 最终净值相同（复利按 exit_ts 排序，与输入顺序无关）
    assert math.isclose(metrics_a["scaled_total_return_compounded"], metrics_b["scaled_total_return_compounded"], rel_tol=1e-9)
    # 曲线时间顺序应按 exit_ts（ETH 5h 最先，BTC 10h 其次，SOL 20h 最后）
    assert curve_a[0]["symbol"] == "ETH/USDT"
    assert curve_a[1]["symbol"] == "BTC/USDT"
    assert curve_a[2]["symbol"] == "SOL/USDT"


# ---------------------------------------------------------------------------
# 测试6: 组合回测确定性（同输入同输出）
# ---------------------------------------------------------------------------


def test_cross_asset_backtest_deterministic():
    """同输入跑两次结果完全一致。"""
    cfg = CrossAssetConfig(symbols=("BTC/USDT", "ETH/USDT"), warmup_bars=10)
    btc = _make_asset("BTC/USDT", n_bars=200, warmup=10, base_price=100.0)
    eth = _make_asset("ETH/USDT", n_bars=200, warmup=10, base_price=50.0)
    assets = {"BTC/USDT": btc, "ETH/USDT": eth}
    signals = {
        "BTC/USDT": _make_signal(20, 1, stop_distance=0.02, tp=0.2),
        "ETH/USDT": _make_signal(30, -1, stop_distance=0.02, tp=0.2),
    }
    res1 = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=5, cost_tier="2x")
    res2 = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=5, cost_tier="2x")
    assert res1["n_accepted"] == res2["n_accepted"]
    assert math.isclose(
        res1["portfolio"]["scaled_total_return_compounded"] or 0.0,
        res2["portfolio"]["scaled_total_return_compounded"] or 0.0,
        rel_tol=1e-12,
    )


# ---------------------------------------------------------------------------
# 测试7: 上市前不得产生信号；暖机不足 720bar 不得交易
# ---------------------------------------------------------------------------


def test_warmup_filter_blocks_pre_warmup_signals():
    """entry_bar < listing_bar(warmup) 的信号应被过滤。"""
    cfg = CrossAssetConfig(symbols=("BTC/USDT",), warmup_bars=720)
    # 只有 100 bar，warmup=720 -> listing_bar=min(720,100)=100，全部信号都在 warmup 内
    btc = _make_asset("BTC/USDT", n_bars=100, warmup=720, base_price=100.0)
    assets = {"BTC/USDT": btc}
    signals = {"BTC/USDT": _make_signal(20, 1, stop_distance=0.02, tp=0.2)}
    res = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=5, cost_tier="2x")
    assert res["per_symbol"]["BTC/USDT"]["n_trades"] == 0
    assert res["skipped"]["warmup"] == 1
    # 有足够 bar 时（n=1000, warmup=720, signal at 800）应通过
    btc2 = _make_asset("BTC/USDT", n_bars=1000, warmup=720, base_price=100.0)
    assets2 = {"BTC/USDT": btc2}
    signals2 = {"BTC/USDT": _make_signal(800, 1, stop_distance=0.02, tp=0.2)}
    res2 = run_cross_asset_backtest(assets2, signals2, cfg=cfg, leverage=5, cost_tier="2x")
    assert res2["per_symbol"]["BTC/USDT"]["n_trades"] == 1


# ---------------------------------------------------------------------------
# 测试8: 成本/funding/仓位/PnL 逐笔守恒
# ---------------------------------------------------------------------------


def test_pnl_conservation_per_trade():
    """每笔 net_pnl = price_pnl + funding_pnl*mult - cost；scaled_net_pnl = net_pnl * exposure。"""
    cfg = CrossAssetConfig(symbols=("BTC/USDT",), warmup_bars=10)
    btc = _make_asset("BTC/USDT", n_bars=100, warmup=10, base_price=100.0)
    assets = {"BTC/USDT": btc}
    signals = {"BTC/USDT": _make_signal(20, 1, stop_distance=0.02, tp=0.2)}
    res = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=5, cost_tier="2x")
    trades = res["per_symbol"]["BTC/USDT"]["trades"]
    assert len(trades) >= 1
    for t in trades:
        # net_pnl = price_pnl + funding_pnl - cost (funding_pnl 列已是 mult 后)
        expected_net = t["price_pnl"] + t["funding_pnl"] - t["cost"]
        assert math.isclose(t["net_pnl"], expected_net, rel_tol=1e-9, abs_tol=1e-12), (
            f"net_pnl 守恒失败: {t['net_pnl']} != {expected_net}"
        )
        # scaled_net_pnl = net_pnl * exposure_mult
        lev = LeverageModel.from_costs(btc.costs, leverage=5, size_frac=cfg.margin_cap_per_symbol)
        exposure = lev.exposure_mult()
        expected_scaled = t["net_pnl"] * exposure
        assert math.isclose(t["scaled_net_pnl"], expected_scaled, rel_tol=1e-9, abs_tol=1e-12), (
            f"scaled_net_pnl 守恒失败: {t['scaled_net_pnl']} != {expected_scaled}"
        )


def test_3x_cost_tier_higher_than_2x():
    """3x 成本档的 net_pnl 应低于 2x（成本更高）。"""
    cfg = CrossAssetConfig(symbols=("BTC/USDT",), warmup_bars=10)
    btc = _make_asset("BTC/USDT", n_bars=200, warmup=10, base_price=100.0)
    assets = {"BTC/USDT": btc}
    signals = {"BTC/USDT": _make_signal(20, 1, stop_distance=0.02, tp=0.2)}
    res2x = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=5, cost_tier="2x")
    res3x = run_cross_asset_backtest(assets, signals, cfg=cfg, leverage=5, cost_tier="3x")
    t2 = res2x["per_symbol"]["BTC/USDT"]["trades"]
    t3 = res3x["per_symbol"]["BTC/USDT"]["trades"]
    if t2 and t3:
        # 同一笔交易，3x 的 net_pnl 应更低（成本更高）
        assert t3[0]["net_pnl"] < t2[0]["net_pnl"], "3x成本应高于2x"
