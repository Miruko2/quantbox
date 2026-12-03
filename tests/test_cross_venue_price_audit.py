# -*- coding: utf-8 -*-
"""OKX vs Binance 价格语料一致性审计（只读，零 N）。

这份审计是"要不要把研究语料换到 Binance"的决策依据。它最容易出的错是 1000 系
合约的 scale 没归一——那会让价位差报成 99.9%、收益差却接近 0，两个数字互相矛盾，
而读者很可能只看其中一个。所以那条守卫排在最前面。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbox.data.binance_vision import BINANCE_SYMBOL_MAP
from quantbox.data.cross_venue_price_audit import (
    BLOCK_HOURS,
    N_PERMUTATIONS,
    CrossVenuePriceAuditError,
    aligned_bars,
    audit_cross_venue_prices,
    price_agreement,
    usable_window_gain,
)
from quantbox.research.v2_layer2_gates import ShuffleTestConfig

START = pd.Timestamp("2022-02-27")


def _write_ohlcv(path, index, close, *, wick=0.0, gap=0.0):
    close = np.asarray(close, dtype=float)
    open_ = np.concatenate(([close[0]], close[:-1])) * (1.0 + gap)
    high = np.maximum(open_, close) * 1.001
    low = np.minimum(open_, close) * (1.0 - 0.001 - wick)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close,
         "volume": np.full(len(close), 1000.0)},
        index=pd.DatetimeIndex(index),
    ).to_parquet(path)


def _corpus(tmp_path, ccy, *, n=2000, scale=1, noise=0.0, extra_bnc=0, seed=1):
    """两家同一条价格路径 + 可选噪声；Binance 侧按 scale 放大（模拟 1000 系）。"""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(START, periods=n + extra_bnc, freq="1h")
    path = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.005, n + extra_bnc))
    okx = path[:n] * 1.0
    bnc = path * (1.0 + rng.normal(0.0, noise, n + extra_bnc)) * scale
    base = tmp_path / "crypto_perp"
    _write_ohlcv(base / "okx" / f"{ccy}-USDT-SWAP" / "ohlcv_1h.parquet", idx[:n], okx)
    _write_ohlcv(
        base / "binance" / BINANCE_SYMBOL_MAP[ccy]["symbol"] / "ohlcv_1h.parquet",
        idx, bnc,
    )
    return idx


# --- ① scale 归一（错了整份审计就是废的）---


def test_thousand_series_scale_is_normalised_before_comparing(tmp_path):
    """`1000PEPEUSDT` 价格是原币 1000 倍，比较前必须归一。

    不归一的话价位差会报成 99.9%，而收益差接近 0 —— 一份自相矛盾的报告，
    读者只看其中一个就会得到完全相反的结论。
    """
    assert BINANCE_SYMBOL_MAP["PEPE"]["scale"] == 1000
    _corpus(tmp_path, "PEPE", scale=1000)
    res = price_agreement("PEPE", root=tmp_path)
    assert res["status"] == "measured"
    assert res["close_rel_diff_median"] == pytest.approx(0.0, abs=1e-9)
    assert res["return_correlation"] == pytest.approx(1.0, abs=1e-9)


def test_scale_normalisation_is_not_optional(tmp_path):
    """守卫：归一发生在装载层，调用方无法绕过（不给 raw 口径的开关）。"""
    _corpus(tmp_path, "SHIB", scale=1000)
    joined = aligned_bars("SHIB", root=tmp_path)
    ratio = (joined["close_bnc"] / joined["close_okx"]).median()
    assert ratio == pytest.approx(1.0, abs=1e-9), "装载出来就该是同一量纲"


def test_unmapped_symbol_and_missing_corpus_fail_closed(tmp_path):
    with pytest.raises(CrossVenuePriceAuditError, match="BINANCE_SYMBOL_MAP"):
        aligned_bars("NOT_A_COIN", root=tmp_path)
    with pytest.raises(CrossVenuePriceAuditError, match="missing OKX ohlcv"):
        aligned_bars("BTC", root=tmp_path)


# --- ② 收益一致性（主判据）---


def test_return_error_is_reported_relative_to_the_return_scale(tmp_path):
    """关键量是 err/level：绝对 bps 数无法判断"够不够一致"。

    真实语料实测 0.041（收益差 2.80 bps / 收益水平 69.31 bps），而同一个口径下
    funding 是 0.861 —— 价格一致性比 funding 好约 21 倍。这个对比是"换语料可行、
    替代 funding 不可行"的全部依据。
    """
    _corpus(tmp_path, "BTC", noise=0.0005, seed=7)
    res = price_agreement("BTC", root=tmp_path)
    assert res["return_err_over_level"] is not None
    assert 0.0 < res["return_err_over_level"] < 1.0
    assert res["okx_abs_return_bps"] > 0
    assert res["return_correlation"] < 1.0, "有噪声时相关系数应当 <1"


def test_identical_paths_report_perfect_agreement(tmp_path):
    _corpus(tmp_path, "BTC", noise=0.0)
    res = price_agreement("BTC", root=tmp_path)
    assert res["return_mad_bps"] == pytest.approx(0.0, abs=1e-6)
    assert res["return_err_over_level"] == pytest.approx(0.0, abs=1e-9)


def test_thin_overlap_is_flagged_not_measured(tmp_path):
    _corpus(tmp_path, "BTC", n=100)
    res = price_agreement("BTC", root=tmp_path)
    assert res["status"] == "thin_overlap"
    assert res["n_common_bars"] == 100


def test_agreement_window_restricts_the_comparison(tmp_path):
    idx = _corpus(tmp_path, "BTC", n=2000)
    res = price_agreement(
        "BTC", root=tmp_path, window=(idx[0], idx[999]), min_bars=100
    )
    assert res["n_common_bars"] == 1000


# --- ③ 尾部（门 3 的判定量）---


def test_tail_statistics_are_reported_for_both_venues(tmp_path):
    """两家插针不一致意味着门 3 的生存判决会随语料而变，必须能看见。"""
    rng = np.random.default_rng(3)
    n = 2000
    idx = pd.date_range(START, periods=n, freq="1h")
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.005, n))
    base = tmp_path / "crypto_perp"
    _write_ohlcv(base / "okx" / "BTC-USDT-SWAP" / "ohlcv_1h.parquet", idx, close)
    # Binance 侧插针深一倍
    _write_ohlcv(
        base / "binance" / "BTCUSDT" / "ohlcv_1h.parquet", idx, close, wick=0.20
    )
    res = price_agreement("BTC", root=tmp_path)
    assert res["worst_wick_bnc"] > res["worst_wick_okx"]
    assert res["wick_ratio_bnc_over_okx"] > 1.5


# --- ④ 样本增益与门 7 可判定性 ---


def test_window_gain_mirrors_the_frozen_shuffle_arithmetic():
    """可判定性算术必须与 `block_shuffle_test_baskets` 逐字一致。

    互异全局平移数 = bars // block_hours - 1，须 >= n_permutations。M3 就死在
    这里（PARTI 163 < 200），所以这份审计必须能直接回答"换语料后还会不会死在这"。
    """
    assert BLOCK_HOURS == ShuffleTestConfig().block_hours
    assert N_PERMUTATIONS == ShuffleTestConfig().n_permutations


def test_window_gain_counts_extra_bars_and_flips_decidability(tmp_path):
    """OKX 窗口下门 7 不可判定、Binance 窗口下可判定 —— 这正是 M3 的形态。"""
    idx = _corpus(tmp_path, "PARTI", n=3948, extra_bnc=8000)
    okx_win = (str(idx[0]), str(idx[3947]))
    bnc_win = (str(idx[0]), str(idx[-1]))
    gain = usable_window_gain(
        "PARTI", root=tmp_path, okx_window=okx_win, binance_window=bnc_win
    )
    assert gain["okx_bars_in_window"] == 3948
    assert gain["okx_distinct_shifts"] == 163, "与 M3 失败信息里的数字一致"
    assert gain["okx_shuffle_decidable"] is False
    assert gain["binance_distinct_shifts"] >= N_PERMUTATIONS
    assert gain["binance_shuffle_decidable"] is True
    assert gain["extra_bars"] == 8000


def test_missing_binance_corpus_counts_as_zero_not_an_error(tmp_path):
    """只缺 Binance 侧时报 0 而不是抛：审计要能在语料半全的状态下给出全貌。"""
    idx = pd.date_range(START, periods=500, freq="1h")
    _write_ohlcv(
        tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "ohlcv_1h.parquet",
        idx, np.full(500, 100.0),
    )
    gain = usable_window_gain(
        "BTC", root=tmp_path,
        okx_window=(str(idx[0]), str(idx[-1])),
        binance_window=(str(idx[0]), str(idx[-1])),
    )
    assert gain["okx_bars_in_window"] == 500
    assert gain["binance_bars_in_window"] == 0
    assert gain["extra_bars"] == -500


# --- 汇总 ---


def test_full_audit_is_read_only_and_makes_no_recommendation(tmp_path):
    """审计只给数字。换语料隐含换执行场所，那个决定不能由一份报告自动做掉。"""
    idx = _corpus(tmp_path, "BTC", n=2000, extra_bnc=3000, noise=0.0003)
    _corpus(tmp_path, "ETH", n=2000, extra_bnc=3000, noise=0.0003, seed=2)
    okx_files = sorted(
        p for p in (tmp_path / "crypto_perp").rglob("*.parquet")
    )
    before = {p: p.read_bytes() for p in okx_files}

    rep = audit_cross_venue_prices(
        ["BTC", "ETH"], root=tmp_path,
        okx_window=(str(idx[0]), str(idx[1999])),
        binance_window=(str(idx[0]), str(idx[-1])),
        reports_root=tmp_path / "reports",
    )
    assert rep["n_measured"] == 2
    assert rep["window_gain_summary"]["total_extra_bars"] == 6000
    assert "makes no recommendation" in rep["note"]
    assert "execution venue" in rep["note"]
    # 语料一个字节都不许动
    for p, blob in before.items():
        assert p.read_bytes() == blob
    assert (tmp_path / "reports" / "cross_venue_price_audit").exists()


def test_full_audit_fails_closed_when_nothing_is_measurable(tmp_path):
    _corpus(tmp_path, "BTC", n=50)
    with pytest.raises(CrossVenuePriceAuditError, match="enough common bars"):
        audit_cross_venue_prices(
            ["BTC"], root=tmp_path,
            okx_window=("2022-01-01", "2030-01-01"),
            binance_window=("2022-01-01", "2030-01-01"),
            write_report=False,
        )
