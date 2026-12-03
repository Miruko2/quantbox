"""Tests for crypto_radar_replay_ablation module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_ablation import (
    ABLATION_SCHEMA_VERSION,
    compute_ablated_score,
    compute_ranking_quality,
    generate_ablation_markdown,
    run_ablation_analysis,
    _spearman,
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
    net_return_t24: float = 0.01,
    trend: float = 25.0,
    volume: float = 20.0,
    volatility_release: float = 15.0,
    relative_strength: float = 15.0,
    risk_penalty: float = 0.0,
) -> dict:
    return {
        "symbol": symbol,
        "state": "starting",
        "score": score,
        "signal_close": signal_close,
        "relative_btc_24h": 0.03,
        "is_episode_start": True,
        "signal_snapshot": {"volume_ratio": 2.5, "close": 50000.0},
        "score_components": {
            "trend": trend,
            "volume": volume,
            "volatility_release": volatility_release,
            "relative_strength": relative_strength,
            "risk_penalty": risk_penalty,
        },
        "outcomes": {
            "T+24h": {
                "net_return": net_return_t24,
                "gross_return": net_return_t24 + 0.002,
                "observed_bars": 24,
                "expected_bars": 24,
            },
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
    """Create a temp replay root with 20 signals for ablation testing."""
    signals = []
    # Create signals where volume component correlates positively with return
    # and trend component correlates negatively
    for i in range(20):
        # Higher volume → higher return; higher trend → lower return
        vol_component = 10.0 + i * 2.0  # 10 to 48
        trend_component = 30.0 - i * 1.0  # 30 to 11
        ret = -0.02 + i * 0.003  # -0.02 to 0.037
        signals.append(_make_signal(
            symbol=f"SYM{i % 5}/USDT",
            score=vol_component + trend_component + 15.0 + 10.0,
            signal_close=f"2026-06-{10 + i:02d}T12:00:00Z",
            net_return_t24=ret,
            trend=trend_component,
            volume=vol_component,
            volatility_release=15.0,
            relative_strength=10.0,
            risk_penalty=0.0,
        ))
    _write_replay_signals(tmp_path, "20260601T00Z_20260701T00Z", signals)
    return tmp_path


@pytest.fixture
def empty_root(tmp_path):
    """Empty reports root with no replay data."""
    return tmp_path


@pytest.fixture
def small_root(tmp_path):
    """Root with only 5 signals (below threshold)."""
    signals = [
        _make_signal(
            signal_close=f"2026-06-15T{12 + i:02d}:00:00Z",
            net_return_t24=0.01 * i,
        )
        for i in range(5)
    ]
    _write_replay_signals(tmp_path, "small_run", signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests: _spearman
# ---------------------------------------------------------------------------


class TestSpearman:
    def test_perfect_positive(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [10.0, 20.0, 30.0, 40.0, 50.0]
        rho = _spearman(xs, ys)
        assert rho is not None
        assert abs(rho - 1.0) < 1e-10

    def test_perfect_negative(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0]
        ys = [50.0, 40.0, 30.0, 20.0, 10.0]
        rho = _spearman(xs, ys)
        assert rho is not None
        assert abs(rho + 1.0) < 1e-10

    def test_too_few_samples(self):
        assert _spearman([1.0, 2.0], [3.0, 4.0]) is None

    def test_constant_values(self):
        xs = [1.0, 1.0, 1.0, 1.0, 1.0]
        ys = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert _spearman(xs, ys) is None

    def test_moderate_correlation(self):
        xs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        ys = [1.0, 3.0, 2.0, 5.0, 4.0, 7.0, 6.0, 8.0]
        rho = _spearman(xs, ys)
        assert rho is not None
        assert 0.5 < rho < 1.0


# ---------------------------------------------------------------------------
# Tests: compute_ablated_score
# ---------------------------------------------------------------------------


class TestComputeAblatedScore:
    def test_no_modification(self):
        sig = _make_signal(trend=25, volume=20, volatility_release=15,
                           relative_strength=10, risk_penalty=-5)
        # Sum = 25+20+15+10-5 = 65
        score = compute_ablated_score(sig)
        assert abs(score - 65.0) < 1e-10

    def test_drop_trend(self):
        sig = _make_signal(trend=25, volume=20, volatility_release=15,
                           relative_strength=10, risk_penalty=0)
        score = compute_ablated_score(sig, drop=["trend"])
        # 0+20+15+10+0 = 45
        assert abs(score - 45.0) < 1e-10

    def test_double_volume(self):
        sig = _make_signal(trend=25, volume=20, volatility_release=15,
                           relative_strength=10, risk_penalty=0)
        score = compute_ablated_score(sig, weights={"volume": 2.0})
        # 25+40+15+10+0 = 90
        assert abs(score - 90.0) < 1e-10

    def test_drop_and_weight(self):
        sig = _make_signal(trend=25, volume=20, volatility_release=15,
                           relative_strength=10, risk_penalty=0)
        score = compute_ablated_score(sig, drop=["trend"], weights={"volume": 2.0})
        # 0+40+15+10+0 = 65
        assert abs(score - 65.0) < 1e-10

    def test_missing_components(self):
        sig = {"score_components": {"trend": 10.0}}
        score = compute_ablated_score(sig)
        assert abs(score - 10.0) < 1e-10

    def test_no_score_components(self):
        sig = {"score": 50.0}
        score = compute_ablated_score(sig)
        assert abs(score - 0.0) < 1e-10


# ---------------------------------------------------------------------------
# Tests: compute_ranking_quality
# ---------------------------------------------------------------------------


class TestComputeRankingQuality:
    def test_empty_signals(self):
        result = compute_ranking_quality([], lambda s: s.get("score", 0))
        assert result["status"] == "no_data"

    def test_insufficient_sample(self):
        signals = [_make_signal(net_return_t24=0.01) for _ in range(5)]
        result = compute_ranking_quality(signals, lambda s: s.get("score", 0))
        assert result["status"] == "insufficient_sample"

    def test_basic_ranking(self):
        # 12 signals: higher score → higher return (perfect ranking)
        signals = []
        for i in range(12):
            signals.append(_make_signal(
                score=float(50 + i * 5),
                net_return_t24=-0.01 + i * 0.005,
            ))
        result = compute_ranking_quality(signals, lambda s: float(s["score"]))
        assert result["status"] == "ok"
        assert result["n"] == 12
        assert result["spearman_score_return"] is not None
        assert result["spearman_score_return"] > 0.9
        # Top should have higher mean than bottom
        assert result["top_minus_bottom_mean"] > 0

    def test_inverse_ranking(self):
        # Higher score → lower return
        signals = []
        for i in range(12):
            signals.append(_make_signal(
                score=float(50 + i * 5),
                net_return_t24=0.05 - i * 0.005,
            ))
        result = compute_ranking_quality(signals, lambda s: float(s["score"]))
        assert result["status"] == "ok"
        assert result["spearman_score_return"] < -0.9
        assert result["top_minus_bottom_mean"] < 0

    def test_top_pct_parameter(self):
        signals = [_make_signal(
            score=float(50 + i),
            net_return_t24=0.01 * i,
        ) for i in range(20)]
        result_10 = compute_ranking_quality(signals, lambda s: float(s["score"]), top_pct=0.10)
        result_50 = compute_ranking_quality(signals, lambda s: float(s["score"]), top_pct=0.50)
        assert result_10["top_n"] == 2
        assert result_50["top_n"] == 10


# ---------------------------------------------------------------------------
# Tests: run_ablation_analysis
# ---------------------------------------------------------------------------


class TestRunAblationAnalysis:
    def test_no_data(self, empty_root):
        result = run_ablation_analysis(reports_root=empty_root)
        assert result["status"] == "no_data"
        assert result["n_signals"] == 0

    def test_insufficient_sample(self, small_root):
        result = run_ablation_analysis(reports_root=small_root)
        assert result["status"] == "insufficient_sample"

    def test_full_analysis(self, replay_root):
        result = run_ablation_analysis(reports_root=replay_root)
        assert result["status"] == "ok"
        assert result["schema_version"] == ABLATION_SCHEMA_VERSION
        assert result["n_signals"] == 20
        assert "baseline" in result
        assert "component_ablations" in result
        assert "composite_variants" in result
        assert "rankings_by_improvement" in result
        assert "ablation_sha256" in result

    def test_baseline_structure(self, replay_root):
        result = run_ablation_analysis(reports_root=replay_root)
        baseline = result["baseline"]
        assert baseline["status"] == "ok"
        assert "spearman_score_return" in baseline
        assert "top_stats" in baseline
        assert "bottom_stats" in baseline
        assert "top_minus_bottom_mean" in baseline

    def test_component_ablations_complete(self, replay_root):
        result = run_ablation_analysis(reports_root=replay_root)
        ablations = result["component_ablations"]
        expected_components = ["trend", "volume", "volatility_release", "relative_strength", "risk_penalty"]
        for comp in expected_components:
            assert comp in ablations
            assert "drop" in ablations[comp]
            assert "double" in ablations[comp]
            assert "half" in ablations[comp]

    def test_composite_variants_present(self, replay_root):
        result = run_ablation_analysis(reports_root=replay_root)
        composites = result["composite_variants"]
        assert "drop_trend_boost_volume" in composites
        assert "no_trend" in composites
        assert "volume_only" in composites
        assert "no_risk_penalty" in composites

    def test_rankings_sorted(self, replay_root):
        result = run_ablation_analysis(reports_root=replay_root)
        rankings = result["rankings_by_improvement"]
        assert len(rankings) > 0
        # Should be sorted by delta descending
        for i in range(len(rankings) - 1):
            assert rankings[i]["delta_vs_baseline"] >= rankings[i + 1]["delta_vs_baseline"]

    def test_deterministic_hash(self, replay_root):
        r1 = run_ablation_analysis(reports_root=replay_root)
        r2 = run_ablation_analysis(reports_root=replay_root)
        assert r1["ablation_sha256"] == r2["ablation_sha256"]

    def test_custom_top_pct(self, replay_root):
        result = run_ablation_analysis(reports_root=replay_root, top_pct=0.5)
        assert result["top_pct"] == 0.5
        assert result["baseline"]["top_n"] == 10


# ---------------------------------------------------------------------------
# Tests: generate_ablation_markdown
# ---------------------------------------------------------------------------


class TestGenerateAblationMarkdown:
    def test_no_data(self, empty_root):
        md = generate_ablation_markdown(reports_root=empty_root)
        assert "no_data" in md
        assert "消融分析" in md

    def test_insufficient(self, small_root):
        md = generate_ablation_markdown(reports_root=small_root)
        assert "insufficient_sample" in md

    def test_full_report_structure(self, replay_root):
        md = generate_ablation_markdown(reports_root=replay_root)
        assert "# Crypto 雷达 v1 分数消融分析" in md
        assert "## 基线" in md
        assert "## 变体排名" in md
        assert "## 逐组件消融详情" in md
        assert "## 组合变体" in md
        assert "## 解读" in md
        assert "校验哈希" in md

    def test_contains_table(self, replay_root):
        md = generate_ablation_markdown(reports_root=replay_root)
        assert "| 变体 |" in md
        assert "|------|" in md

    def test_contains_component_names(self, replay_root):
        md = generate_ablation_markdown(reports_root=replay_root)
        assert "### trend" in md
        assert "### volume" in md
        assert "### risk_penalty" in md

    def test_disclaimer(self, replay_root):
        md = generate_ablation_markdown(reports_root=replay_root)
        assert "不构成参数选择或交易建议" in md


# ---------------------------------------------------------------------------
# Tests: integration with full report
# ---------------------------------------------------------------------------


class TestFullReportIntegration:
    def test_full_report_includes_ablation(self, replay_root):
        from quantbox.market.crypto_radar_replay_full_report import generate_full_report

        md = generate_full_report(reports_root=replay_root)
        assert "## 6. 分数消融分析" in md
        assert "## 8. 方法论与局限" in md
        assert "ablation:" in md
