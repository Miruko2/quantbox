"""Tests for crypto_radar_replay_features module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_features import (
    FEATURES_SCHEMA_VERSION,
    _pearson,
    _spearman,
    compute_quintile_returns,
    generate_features_markdown,
    run_feature_analysis,
)
from quantbox.market.crypto_radar_replay import (
    REPLAY_SCHEMA_DIR, REPLAY_SCHEMA_VERSION, SETTLEMENT_SEMANTICS_ID, _sha256_payload,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_signal(
    symbol: str = "BTC/USDT",
    state: str = "starting",
    score: float = 75.0,
    signal_close: str = "2026-06-15T10:00:00Z",
    relative_btc_24h: float = 0.01,
    volume_ratio: float = 2.5,
    net_return_t24: float = 0.01,
    trend: float = 25.0,
    volume: float = 20.0,
    volatility_release: float = 15.0,
    relative_strength: float = 15.0,
    risk_penalty: float = 0.0,
) -> dict:
    return {
        "symbol": symbol,
        "state": state,
        "score": score,
        "signal_close": signal_close,
        "relative_btc_24h": relative_btc_24h,
        "signal_snapshot": {"volume_ratio": volume_ratio, "close": 50000.0},
        "score_components": {
            "trend": trend,
            "volume": volume,
            "volatility_release": volatility_release,
            "relative_strength": relative_strength,
            "risk_penalty": risk_penalty,
        },
        "outcomes": {
            "T+24h": {"net_return": net_return_t24, "observed_bars": 24, "expected_bars": 24},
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
def replay_root(tmp_path: Path) -> Path:
    """Create replay data with correlated features for testing."""
    signals = []
    # Create signals where volume_ratio has positive correlation with returns
    for i in range(20):
        vr = 1.0 + i * 0.3  # 1.0 to 6.7
        ret = -0.02 + i * 0.003  # -0.02 to +0.037 (correlated with vr)
        signals.append(
            _make_signal(
                symbol="BTC/USDT" if i % 2 == 0 else "ETH/USDT",
                volume_ratio=vr,
                net_return_t24=ret,
                score=60 + i * 1.5,
                trend=10 + i,
                volume=15 + i * 0.5,
                signal_close=f"2026-06-{i+1:02d}T10:00:00Z",
            )
        )
    _write_replay_signals(tmp_path, "run_features_test", signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests: correlation functions
# ---------------------------------------------------------------------------


class TestPearson:
    def test_perfect_positive(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [2.0, 4.0, 6.0, 8.0, 10.0]
        assert _pearson(xs, ys) == pytest.approx(1.0)

    def test_perfect_negative(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [10.0, 8.0, 6.0, 4.0, 2.0]
        assert _pearson(xs, ys) == pytest.approx(-1.0)

    def test_no_correlation(self):
        # Symmetric data with zero correlation
        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [3.0, 1.0, 5.0, 1.0, 3.0]
        r = _pearson(xs, ys)
        assert r is not None
        assert abs(r) < 0.3  # weak or no correlation

    def test_insufficient_data(self):
        assert _pearson([1.0, 2.0], [3.0, 4.0]) is None

    def test_constant_x(self):
        assert _pearson([5.0, 5.0, 5.0], [1.0, 2.0, 3.0]) is None


class TestSpearman:
    def test_perfect_monotonic(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [10.0, 20.0, 30.0, 40.0, 50.0]
        assert _spearman(xs, ys) == pytest.approx(1.0)

    def test_nonlinear_monotonic(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [1.0, 4.0, 9.0, 16.0, 25.0]  # x²
        assert _spearman(xs, ys) == pytest.approx(1.0)

    def test_insufficient_data(self):
        assert _spearman([1.0, 2.0], [3.0, 4.0]) is None


# ---------------------------------------------------------------------------
# Tests: compute_quintile_returns
# ---------------------------------------------------------------------------


class TestComputeQuintileReturns:
    def test_basic(self):
        features = list(range(20))
        returns = [0.01 * i for i in range(20)]
        result = compute_quintile_returns(features, returns, n_quantiles=4)
        assert len(result) == 4
        assert result[0]["quantile"] == 1
        assert result[3]["quantile"] == 4
        # Higher quantiles should have higher returns
        assert result[3]["mean_return"] > result[0]["mean_return"]

    def test_insufficient_data(self):
        assert compute_quintile_returns([1.0, 2.0], [0.01, 0.02], n_quantiles=5) == []


# ---------------------------------------------------------------------------
# Tests: run_feature_analysis
# ---------------------------------------------------------------------------


class TestRunFeatureAnalysis:
    def test_no_data(self, tmp_path):
        result = run_feature_analysis(reports_root=tmp_path)
        assert result["status"] == "no_data"

    def test_basic(self, replay_root):
        result = run_feature_analysis(reports_root=replay_root)
        assert result["status"] == "ok"
        assert result["schema_version"] == FEATURES_SCHEMA_VERSION
        assert result["sample_size"] == 20
        assert result["observation_only"] is True
        assert "features_sha256" in result

    def test_features_present(self, replay_root):
        result = run_feature_analysis(reports_root=replay_root)
        features = result["features"]
        assert "score" in features
        assert "volume_ratio" in features
        assert "trend" in features
        assert "volume" in features

    def test_correlation_computed(self, replay_root):
        result = run_feature_analysis(reports_root=replay_root)
        vr = result["features"]["volume_ratio"]
        assert vr["pearson"] is not None
        assert vr["spearman"] is not None
        # volume_ratio is positively correlated with returns in our fixture
        assert vr["spearman"] > 0.5

    def test_importance_ranking(self, replay_root):
        result = run_feature_analysis(reports_root=replay_root)
        ranking = result["importance_ranking"]
        assert len(ranking) > 0
        # Should be sorted by abs(spearman) descending
        for i in range(len(ranking) - 1):
            assert ranking[i]["abs_spearman"] >= ranking[i + 1]["abs_spearman"]

    def test_quintiles_present(self, replay_root):
        result = run_feature_analysis(reports_root=replay_root)
        vr = result["features"]["volume_ratio"]
        assert len(vr["quintiles"]) == 5

    def test_deterministic_hash(self, replay_root):
        r1 = run_feature_analysis(reports_root=replay_root)
        r2 = run_feature_analysis(reports_root=replay_root)
        assert r1["features_sha256"] == r2["features_sha256"]


# ---------------------------------------------------------------------------
# Tests: generate_features_markdown
# ---------------------------------------------------------------------------


class TestGenerateFeaturesMarkdown:
    def test_no_data(self, tmp_path):
        md = generate_features_markdown(reports_root=tmp_path)
        assert "无可用回放数据" in md

    def test_contains_title(self, replay_root):
        md = generate_features_markdown(reports_root=replay_root)
        assert "## Crypto 雷达 v1 特征重要性分析" in md

    def test_contains_ranking_table(self, replay_root):
        md = generate_features_markdown(reports_root=replay_root)
        assert "### 特征排序" in md
        assert "Spearman" in md

    def test_contains_quintile_analysis(self, replay_root):
        md = generate_features_markdown(reports_root=replay_root)
        assert "### 分位数分析" in md

    def test_contains_observations(self, replay_root):
        md = generate_features_markdown(reports_root=replay_root)
        assert "### 观察" in md

    def test_contains_caveats(self, replay_root):
        md = generate_features_markdown(reports_root=replay_root)
        assert "### 局限" in md
        assert "Does not constitute trading advice" in md

    def test_contains_sha_footer(self, replay_root):
        md = generate_features_markdown(reports_root=replay_root)
        assert "features_sha256:" in md
