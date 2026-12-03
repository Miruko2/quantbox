"""Tests for crypto_radar_replay_horizon module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_horizon import (
    HORIZONS,
    HORIZON_SCHEMA_VERSION,
    compute_horizon_decay,
    compute_horizon_stats,
    compute_ranking_by_horizon,
    compute_volume_ranking_by_horizon,
    generate_horizon_markdown,
    run_horizon_analysis,
)
from quantbox.market.crypto_radar_replay import (
    REPLAY_SCHEMA_DIR, REPLAY_SCHEMA_VERSION, SETTLEMENT_SEMANTICS_ID, _sha256_payload,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_signal(
    symbol: str = "BTC/USDT",
    score: float = 75.0,
    signal_close: str = "2026-06-15T12:00:00Z",
    volume_ratio: float = 2.5,
    ret_t1: float = 0.001,
    ret_t4: float = 0.003,
    ret_t24: float = 0.01,
    ret_t72: float = 0.015,
) -> dict:
    return {
        "symbol": symbol,
        "state": "starting",
        "score": score,
        "signal_close": signal_close,
        "relative_btc_24h": 0.03,
        "is_episode_start": True,
        "signal_snapshot": {"volume_ratio": volume_ratio, "close": 50000.0},
        "score_components": {
            "trend": 25, "volume": 20, "volatility_release": 15,
            "relative_strength": 15, "risk_penalty": 0,
        },
        "outcomes": {
            "T+1h": {"net_return": ret_t1, "gross_return": ret_t1 + 0.002, "observed_bars": 1, "expected_bars": 1},
            "T+4h": {"net_return": ret_t4, "gross_return": ret_t4 + 0.002, "observed_bars": 4, "expected_bars": 4},
            "T+24h": {"net_return": ret_t24, "gross_return": ret_t24 + 0.002, "observed_bars": 24, "expected_bars": 24},
            "T+72h": {"net_return": ret_t72, "gross_return": ret_t72 + 0.002, "observed_bars": 72, "expected_bars": 72},
        },
    }


def _write_replay_signals(root: Path, run_id: str, signals: list[dict]) -> None:
    run_dir = root / "automation" / "crypto_radar_replay" / REPLAY_SCHEMA_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "source": "historical_replay",
        "settlement_semantics": SETTLEMENT_SEMANTICS_ID,
        "run_id": run_id,
        "config_sha256": "c" * 64,
        "replay_window": {"start": "2000-01-01T00:00:00Z", "end": "2100-01-01T00:00:00Z"},
        "count": len(signals),
        "signals": signals,
    }
    payload["signals_sha256"] = _sha256_payload(payload)
    (run_dir / "signals.json").write_text(json.dumps(payload), encoding="utf-8")
    summary = {
        "schema_version": payload["schema_version"],
        "source": payload["source"],
        "settlement_semantics": payload["settlement_semantics"],
        "run_id": payload["run_id"],
        "config_sha256": payload["config_sha256"],
        "replay_window": dict(payload["replay_window"]),
        "signals_sha256": payload["signals_sha256"],
    }
    summary["replay_sha256"] = _sha256_payload(summary)
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")


@pytest.fixture
def replay_root(tmp_path):
    """Create a temp replay root with 20 signals across all horizons."""
    signals = []
    for i in range(20):
        # Shorter horizons have smaller returns; volume_ratio correlates with short-horizon returns
        vr = 1.5 + i * 0.3
        signals.append(_make_signal(
            symbol=f"SYM{i % 5}/USDT",
            score=50.0 + i * 2,
            signal_close=f"2026-06-{10 + i:02d}T12:00:00Z",
            volume_ratio=vr,
            ret_t1=-0.001 + i * 0.0005,
            ret_t4=-0.005 + i * 0.001,
            ret_t24=-0.02 + i * 0.003,
            ret_t72=-0.03 + i * 0.004,
        ))
    _write_replay_signals(tmp_path, "20260601T00Z_20260701T00Z", signals)
    return tmp_path


@pytest.fixture
def empty_root(tmp_path):
    return tmp_path


@pytest.fixture
def small_root(tmp_path):
    signals = [
        _make_signal(signal_close=f"2026-06-15T{12 + i:02d}:00:00Z")
        for i in range(5)
    ]
    _write_replay_signals(tmp_path, "small_run", signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests: compute_horizon_stats
# ---------------------------------------------------------------------------


class TestComputeHorizonStats:
    def test_basic(self, replay_root):
        from quantbox.market.crypto_radar_replay_analysis import _filter_starting, load_replay_signals
        signals = _filter_starting(load_replay_signals(reports_root=replay_root))
        stats = compute_horizon_stats(signals, "T+24h")
        assert stats["status"] == "ok"
        assert stats["n"] == 20
        assert "mean" in stats
        assert "median" in stats
        assert "positive_ratio" in stats

    def test_missing_horizon(self, replay_root):
        from quantbox.market.crypto_radar_replay_analysis import _filter_starting, load_replay_signals
        signals = _filter_starting(load_replay_signals(reports_root=replay_root))
        stats = compute_horizon_stats(signals, "T+999h")
        assert stats["status"] == "no_data"

    def test_empty_signals(self):
        stats = compute_horizon_stats([], "T+24h")
        assert stats["status"] == "no_data"


# ---------------------------------------------------------------------------
# Tests: compute_ranking_by_horizon
# ---------------------------------------------------------------------------


class TestComputeRankingByHorizon:
    def test_basic(self, replay_root):
        from quantbox.market.crypto_radar_replay_analysis import _filter_starting, load_replay_signals
        signals = _filter_starting(load_replay_signals(reports_root=replay_root))
        result = compute_ranking_by_horizon(signals, "T+24h")
        assert result["status"] == "ok"
        assert result["n"] == 20
        assert result["spearman_score_return"] is not None

    def test_insufficient(self, small_root):
        from quantbox.market.crypto_radar_replay_analysis import _filter_starting, load_replay_signals
        signals = _filter_starting(load_replay_signals(reports_root=small_root))
        result = compute_ranking_by_horizon(signals, "T+24h")
        assert result["status"] == "insufficient_sample"


# ---------------------------------------------------------------------------
# Tests: compute_volume_ranking_by_horizon
# ---------------------------------------------------------------------------


class TestComputeVolumeRanking:
    def test_basic(self, replay_root):
        from quantbox.market.crypto_radar_replay_analysis import _filter_starting, load_replay_signals
        signals = _filter_starting(load_replay_signals(reports_root=replay_root))
        result = compute_volume_ranking_by_horizon(signals, "T+1h")
        assert result["status"] == "ok"
        assert result["spearman_volume_return"] is not None
        # Volume ratio should correlate positively with short-horizon returns in our fixture
        assert result["spearman_volume_return"] > 0


# ---------------------------------------------------------------------------
# Tests: compute_horizon_decay
# ---------------------------------------------------------------------------


class TestComputeHorizonDecay:
    def test_basic(self, replay_root):
        from quantbox.market.crypto_radar_replay_analysis import _filter_starting, load_replay_signals
        signals = _filter_starting(load_replay_signals(reports_root=replay_root))
        decay = compute_horizon_decay(signals)
        assert decay["status"] == "ok"
        assert "horizon_means" in decay
        assert "increments" in decay
        assert "best_horizon" in decay
        assert "worst_horizon" in decay
        # All 4 horizons should be present
        assert len(decay["horizon_means"]) == 4

    def test_increments_correct(self, replay_root):
        from quantbox.market.crypto_radar_replay_analysis import _filter_starting, load_replay_signals
        signals = _filter_starting(load_replay_signals(reports_root=replay_root))
        decay = compute_horizon_decay(signals)
        means = decay["horizon_means"]
        inc = decay["increments"]
        # T+1h->T+4h increment should equal T+4h mean - T+1h mean
        expected = means["T+4h"] - means["T+1h"]
        assert abs(inc["T+1h->T+4h"] - expected) < 1e-5


# ---------------------------------------------------------------------------
# Tests: run_horizon_analysis
# ---------------------------------------------------------------------------


class TestRunHorizonAnalysis:
    def test_no_data(self, empty_root):
        result = run_horizon_analysis(reports_root=empty_root)
        assert result["status"] == "no_data"

    def test_insufficient(self, small_root):
        result = run_horizon_analysis(reports_root=small_root)
        assert result["status"] == "insufficient_sample"

    def test_full_analysis(self, replay_root):
        result = run_horizon_analysis(reports_root=replay_root)
        assert result["status"] == "ok"
        assert result["schema_version"] == HORIZON_SCHEMA_VERSION
        assert result["n_signals"] == 20
        assert "per_horizon" in result
        assert "decay" in result
        assert "optimal" in result
        assert "horizon_sha256" in result

    def test_all_horizons_present(self, replay_root):
        result = run_horizon_analysis(reports_root=replay_root)
        for h in HORIZONS:
            assert h in result["per_horizon"]
            assert result["per_horizon"][h]["returns"]["status"] == "ok"

    def test_optimal_horizon(self, replay_root):
        result = run_horizon_analysis(reports_root=replay_root)
        optimal = result["optimal"]
        assert optimal["status"] == "ok"
        assert "best_sharpe" in optimal
        assert optimal["best_sharpe"]["horizon"] in HORIZONS

    def test_deterministic_hash(self, replay_root):
        r1 = run_horizon_analysis(reports_root=replay_root)
        r2 = run_horizon_analysis(reports_root=replay_root)
        assert r1["horizon_sha256"] == r2["horizon_sha256"]


# ---------------------------------------------------------------------------
# Tests: generate_horizon_markdown
# ---------------------------------------------------------------------------


class TestGenerateHorizonMarkdown:
    def test_no_data(self, empty_root):
        md = generate_horizon_markdown(reports_root=empty_root)
        assert "no_data" in md

    def test_full_report(self, replay_root):
        md = generate_horizon_markdown(reports_root=replay_root)
        assert "# Crypto 雷达 v1 多持有期对比" in md
        assert "## 各持有期表现总览" in md
        assert "## 排名质量" in md
        assert "## 收益衰减分析" in md
        assert "## 最优持有期判定" in md
        assert "校验哈希" in md

    def test_contains_all_horizons(self, replay_root):
        md = generate_horizon_markdown(reports_root=replay_root)
        for h in HORIZONS:
            assert h in md

    def test_disclaimer(self, replay_root):
        md = generate_horizon_markdown(reports_root=replay_root)
        assert "不构成持有期选择或交易建议" in md
