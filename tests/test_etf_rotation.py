"""离线单元测试：A 股跨资产场内 ETF 数据层与双动量轮动研究模块。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.core.fees import ASHARE_ETF_FEES, OrderSide
from quantbox.data.etf import (
    CROSS_ASSET_ETF_UNIVERSE,
    DEFENSIVE_ETF_SYMBOL,
    RISK_ETF_SYMBOLS,
    EtfCorpus,
    EtfDataError,
    baostock_etf_code,
    etf_exchange_prefix,
    load_etf_corpus,
    sync_etf_universe,
    validate_etf_frame,
)
from quantbox.research.etf_rotation import (
    FROZEN_ETF_SPEC,
    FROZEN_RISK_PARITY_TREND_SPEC,
    EtfRotationSpec,
    HoldoutSealedError,
    build_target_schedule,
    compute_risk_parity_weights_at,
    compute_target_weights_at,
    current_live_signal,
    current_risk_parity_signal,
    evaluate_etf_risk_parity_trend,
    evaluate_etf_rotation,
    simulate_portfolio,
    verify_risk_parity_zero_lookahead,
    verify_zero_lookahead,
)


def _make_synthetic_etf_frames(
    *,
    start: str = "2015-01-05",
    end: str = "2026-11-30",
    seed: int = 7,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    n = len(dates)
    frames: dict[str, pd.DataFrame] = {}

    # 制造明显轮动结构：不同阶段不同资产占优，国债平稳低波上行
    t = np.arange(n, dtype=float)
    regime_phases = {
        "510300": 0.00020 + 0.0008 * np.sin(2 * np.pi * t / 420.0),
        "510500": 0.00018 + 0.0009 * np.sin(2 * np.pi * t / 420.0 + 1.1),
        "159915": 0.00022 + 0.0012 * np.sin(2 * np.pi * t / 420.0 + 2.2),
        "510880": 0.00025 + 0.0005 * np.cos(2 * np.pi * t / 500.0),
        "513100": 0.00035 + 0.0007 * np.sin(2 * np.pi * t / 550.0 + 3.1),
        "518880": 0.00030 + 0.0006 * np.cos(2 * np.pi * t / 480.0 + 1.7),
        "511010": np.full(n, 0.00012),
    }
    vols = {
        "510300": 0.011,
        "510500": 0.013,
        "159915": 0.016,
        "510880": 0.009,
        "513100": 0.012,
        "518880": 0.008,
        "511010": 0.0015,
    }

    for sym in CROSS_ASSET_ETF_UNIVERSE:
        rets = regime_phases[sym] + rng.normal(0.0, vols[sym], size=n)
        rets = np.clip(rets, -0.09, 0.09)
        close = 1.0 * np.cumprod(1.0 + rets)
        open_px = np.concatenate([[close[0]], close[:-1] * (1.0 + rng.normal(0.0, 0.001, size=n - 1))])
        high = np.maximum(open_px, close) * 1.003
        low = np.minimum(open_px, close) * 0.997
        frames[sym] = pd.DataFrame(
            {
                "open": open_px,
                "high": high,
                "low": low,
                "close": close,
                "volume": np.full(n, 1e7),
                "amount": np.full(n, 5e8),
            },
            index=dates,
        )
    return frames


def _make_corpus(tmp_path: Path, frames: dict[str, pd.DataFrame]) -> EtfCorpus:
    def _fake_fetcher(symbol: str, start: str, end: str | None, adjust: str):
        return frames[symbol], "synthetic_test"

    sync_etf_universe(
        symbols=tuple(frames.keys()),
        root=tmp_path,
        fetcher=_fake_fetcher,
    )
    return load_etf_corpus(symbols=tuple(frames.keys()), root=tmp_path)


def test_etf_fees_have_zero_stamp_tax():
    assert ASHARE_ETF_FEES.stamp_tax_sell == 0.0
    buy_fee = ASHARE_ETF_FEES.commission(10000.0, 10.0, OrderSide.BUY)
    sell_fee = ASHARE_ETF_FEES.commission(10000.0, 10.0, OrderSide.SELL)
    assert buy_fee == sell_fee == pytest.approx(25.0)


def test_etf_exchange_prefix_mapping():
    assert etf_exchange_prefix("510300") == "sh"
    assert etf_exchange_prefix("159915") == "sz"
    assert baostock_etf_code("511010") == "sh.511010"
    with pytest.raises(ValueError):
        etf_exchange_prefix("600519")


def test_validate_etf_frame_rejects_unadjusted_jump():
    dates = pd.bdate_range("2024-01-01", periods=10)
    close = np.array([1.0, 1.01, 1.02, 0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56])
    df = pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1e6, "amount": 1e7},
        index=dates,
    )
    with pytest.raises(EtfDataError, match="疑似未复权跳变"):
        validate_etf_frame("510300", df)


def test_sync_and_load_detects_manifest_tampering(tmp_path: Path):
    frames = _make_synthetic_etf_frames(start="2022-01-03", end="2023-12-29")
    corpus = _make_corpus(tmp_path, frames)
    assert len(corpus.frames) == len(CROSS_ASSET_ETF_UNIVERSE)

    # 篡改单个 parquet 文件必须 fail-closed
    target = tmp_path / "510300_1d_hfq.parquet"
    tampered = frames["510300"].copy()
    tampered.iloc[-1, tampered.columns.get_loc("close")] *= 1.01
    tampered.to_parquet(target)
    with pytest.raises(EtfDataError, match="sha256"):
        load_etf_corpus(root=tmp_path)


def test_holdout_is_sealed_by_default(tmp_path: Path):
    frames = _make_synthetic_etf_frames()
    corpus = _make_corpus(tmp_path, frames)
    with pytest.raises(HoldoutSealedError):
        evaluate_etf_rotation(corpus, split="holdout", n_perm=0)


def test_zero_lookahead_and_defensive_fallback():
    frames = _make_synthetic_etf_frames(start="2020-01-02", end="2022-12-30")
    close_panel = pd.DataFrame({s: df["close"] for s, df in frames.items()})
    audit = verify_zero_lookahead(close_panel, FROZEN_ETF_SPEC, n_probes=6)
    assert audit["passed"] is True
    assert audit["mismatches"] == []

    # 所有风险资产暴跌而国债上涨 -> 必须 100% 切入防守国债
    bear_panel = close_panel.copy()
    for s in RISK_ETF_SYMBOLS:
        bear_panel[s] = np.linspace(2.0, 0.8, len(bear_panel))
    bear_panel[DEFENSIVE_ETF_SYMBOL] = np.linspace(1.0, 1.15, len(bear_panel))
    w, diag = compute_target_weights_at(bear_panel, bear_panel.index[-1], FROZEN_ETF_SPEC)
    assert w == {DEFENSIVE_ETF_SYMBOL: 1.0}
    assert diag["status"] == "all_defensive"


def test_cost_stress_is_monotone_and_deadband_cuts_turnover(tmp_path: Path):
    frames = _make_synthetic_etf_frames()
    corpus = _make_corpus(tmp_path, frames)
    report = evaluate_etf_rotation(corpus, split="discovery", n_perm=10, seed=42)

    assert report["lookahead_audit"]["passed"] is True
    assert report["disclosures"]["holdout_sealed"] is True
    assert report["disclosures"]["crypto_v2_ledger_n_consumed"] == 0
    assert report["cost_stress"]["1x"]["cagr"] >= report["cost_stress"]["2x"]["cagr"]
    assert report["cost_stress"]["2x"]["cagr"] >= report["cost_stress"]["5x"]["cagr"]

    # 验证死区确实降低换手
    open_panel = pd.DataFrame({s: df["open"] for s, df in frames.items()})
    close_panel = pd.DataFrame({s: df["close"] for s, df in frames.items()})
    sched, _ = build_target_schedule(close_panel, FROZEN_ETF_SPEC)
    sim_no_db = simulate_portfolio(
        open_panel, close_panel, sched,
        start_date="2016-01-01", end_date="2022-12-31", deadband=0.0,
    )
    sim_with_db = simulate_portfolio(
        open_panel, close_panel, sched,
        start_date="2016-01-01", end_date="2022-12-31", deadband=0.10,
    )
    assert sim_with_db["metrics"]["rebalance_count"] <= sim_no_db["metrics"]["rebalance_count"]
    assert sim_with_db["metrics"]["annual_turnover_one_way"] <= sim_no_db["metrics"]["annual_turnover_one_way"]


def test_current_live_signal_is_observation_only(tmp_path: Path):
    frames = _make_synthetic_etf_frames(start="2023-01-03", end="2026-11-30")
    corpus = _make_corpus(tmp_path, frames)
    sig = current_live_signal(corpus, spec=EtfRotationSpec())
    assert sig["observation_only"] is True
    assert sig["eligible_for_live_trading"] is False
    assert sum(sig["target_weights"].values()) == pytest.approx(1.0, abs=1e-3)


def test_risk_parity_trend_zero_lookahead_and_holdout_seal(tmp_path: Path):
    frames = _make_synthetic_etf_frames()
    corpus = _make_corpus(tmp_path, frames)
    close_panel = pd.DataFrame({s: df["close"] for s, df in frames.items()})
    assert verify_risk_parity_zero_lookahead(close_panel, FROZEN_RISK_PARITY_TREND_SPEC)["passed"] is True

    with pytest.raises(HoldoutSealedError):
        evaluate_etf_risk_parity_trend(corpus, split="holdout")

    rep = evaluate_etf_risk_parity_trend(corpus, split="discovery")
    assert rep["lookahead_audit"]["passed"] is True
    assert rep["disclosures"]["holdout_sealed"] is True
    assert rep["disclosures"]["crypto_v2_ledger_n_consumed"] == 0
    assert "pure_risk_parity_no_trend" in rep["benchmarks"]

    # 熊市跌破 SMA200 时，风险资产被减半并流向防守国债
    bear = close_panel.iloc[:300].copy()
    for s in RISK_ETF_SYMBOLS:
        bear[s] = np.linspace(2.0, 1.0, len(bear))
    bear[DEFENSIVE_ETF_SYMBOL] = np.linspace(1.0, 1.05, len(bear))
    w, diag = compute_risk_parity_weights_at(bear, bear.index[-1], FROZEN_RISK_PARITY_TREND_SPEC)
    assert diag["routed_to_defensive"] > 0.0
    assert w[DEFENSIVE_ETF_SYMBOL] > diag["base_weights"][DEFENSIVE_ETF_SYMBOL]
    sig = current_risk_parity_signal(corpus)
    assert sig["observation_only"] is True
    assert sum(sig["target_weights"].values()) == pytest.approx(1.0, abs=1e-3)
