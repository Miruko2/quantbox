"""Tests for crypto_radar_replay_overlap module."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_overlap import (
    OVERLAP_SCHEMA_VERSION,
    compute_clustering,
    compute_overlap_performance,
    compute_symbol_diversity,
    generate_overlap_markdown,
    run_overlap_analysis,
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
    signal_close: str = "2026-06-15T10:00:00Z",
    net_return_t24: float = 0.01,
) -> dict:
    return {
        "symbol": symbol,
        "state": state,
        "score": 75.0,
        "signal_close": signal_close,
        "signal_snapshot": {"volume_ratio": 2.5, "close": 50000.0},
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
    """Create replay data with clustered and isolated signals."""
    signals = [
        # Cluster 1: 3 signals within 2 hours (market-wide event)
        _make_signal(symbol="BTC/USDT", signal_close="2026-06-01T10:00:00Z", net_return_t24=0.02),
        _make_signal(symbol="ETH/USDT", signal_close="2026-06-01T11:00:00Z", net_return_t24=0.01),
        _make_signal(symbol="SOL/USDT", signal_close="2026-06-01T12:00:00Z", net_return_t24=-0.01),
        # Isolated signal
        _make_signal(symbol="BTC/USDT", signal_close="2026-06-05T10:00:00Z", net_return_t24=0.03),
        # Cluster 2: 2 signals same symbol (idiosyncratic)
        _make_signal(symbol="ETH/USDT", signal_close="2026-06-10T08:00:00Z", net_return_t24=-0.02),
        _make_signal(symbol="ETH/USDT", signal_close="2026-06-10T09:00:00Z", net_return_t24=-0.01),
        # Another isolated
        _make_signal(symbol="SOL/USDT", signal_close="2026-06-15T14:00:00Z", net_return_t24=0.01),
    ]
    _write_replay_signals(tmp_path, "run_overlap_test", signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests: compute_clustering
# ---------------------------------------------------------------------------


class TestComputeClustering:
    def test_empty(self):
        result = compute_clustering([])
        assert result["n_signals"] == 0

    def test_all_isolated(self):
        ts = [
            datetime(2026, 6, 1, tzinfo=timezone.utc),
            datetime(2026, 6, 5, tzinfo=timezone.utc),
            datetime(2026, 6, 10, tzinfo=timezone.utc),
        ]
        result = compute_clustering(ts, window_hours=4)
        assert result["n_windows"] == 3
        assert result["n_isolated_windows"] == 3
        assert result["n_clustered_windows"] == 0
        assert result["cluster_rate"] == 0.0

    def test_all_clustered(self):
        ts = [
            datetime(2026, 6, 1, 10, tzinfo=timezone.utc),
            datetime(2026, 6, 1, 11, tzinfo=timezone.utc),
            datetime(2026, 6, 1, 12, tzinfo=timezone.utc),
        ]
        result = compute_clustering(ts, window_hours=4)
        assert result["n_windows"] == 1
        assert result["max_cluster_size"] == 3
        assert result["cluster_rate"] == 1.0

    def test_mixed(self):
        ts = [
            datetime(2026, 6, 1, 10, tzinfo=timezone.utc),
            datetime(2026, 6, 1, 11, tzinfo=timezone.utc),
            datetime(2026, 6, 5, 10, tzinfo=timezone.utc),
        ]
        result = compute_clustering(ts, window_hours=4)
        assert result["n_windows"] == 2
        assert result["n_isolated_windows"] == 1
        assert result["n_clustered_windows"] == 1


# ---------------------------------------------------------------------------
# Tests: compute_overlap_performance
# ---------------------------------------------------------------------------


class TestComputeOverlapPerformance:
    def test_empty(self):
        result = compute_overlap_performance([])
        assert result["isolated"] is None
        assert result["clustered"] is None

    def test_basic(self):
        data = [
            (datetime(2026, 6, 1, 10, tzinfo=timezone.utc), "BTC/USDT", 0.02),
            (datetime(2026, 6, 1, 11, tzinfo=timezone.utc), "ETH/USDT", 0.01),
            (datetime(2026, 6, 5, 10, tzinfo=timezone.utc), "BTC/USDT", 0.03),
        ]
        result = compute_overlap_performance(data, window_hours=4)
        assert result["clustered"]["n"] == 2
        assert result["clustered"]["mean"] == pytest.approx(0.015)
        assert result["isolated"]["n"] == 1
        assert result["isolated"]["mean"] == pytest.approx(0.03)


# ---------------------------------------------------------------------------
# Tests: compute_symbol_diversity
# ---------------------------------------------------------------------------


class TestComputeSymbolDiversity:
    def test_empty(self):
        result = compute_symbol_diversity([])
        assert result["mean_symbols_per_window"] == 0

    def test_multi_symbol_cluster(self):
        data = [
            (datetime(2026, 6, 1, 10, tzinfo=timezone.utc), "BTC/USDT", 0.02),
            (datetime(2026, 6, 1, 11, tzinfo=timezone.utc), "ETH/USDT", 0.01),
            (datetime(2026, 6, 1, 12, tzinfo=timezone.utc), "SOL/USDT", -0.01),
        ]
        result = compute_symbol_diversity(data, window_hours=4)
        assert result["mean_unique_symbols_per_window"] == 3.0
        assert result["multi_symbol_rate"] == 1.0

    def test_same_symbol_cluster(self):
        data = [
            (datetime(2026, 6, 1, 10, tzinfo=timezone.utc), "ETH/USDT", 0.02),
            (datetime(2026, 6, 1, 11, tzinfo=timezone.utc), "ETH/USDT", 0.01),
        ]
        result = compute_symbol_diversity(data, window_hours=4)
        assert result["mean_unique_symbols_per_window"] == 1.0
        assert result["multi_symbol_rate"] == 0.0


# ---------------------------------------------------------------------------
# Tests: run_overlap_analysis
# ---------------------------------------------------------------------------


class TestRunOverlapAnalysis:
    def test_no_data(self, tmp_path):
        result = run_overlap_analysis(reports_root=tmp_path)
        assert result["status"] == "no_data"

    def test_basic(self, replay_root):
        result = run_overlap_analysis(reports_root=replay_root)
        assert result["status"] == "ok"
        assert result["schema_version"] == OVERLAP_SCHEMA_VERSION
        assert result["sample_size"] == 7
        assert result["observation_only"] is True
        assert "overlap_sha256" in result

    def test_clustering_present(self, replay_root):
        result = run_overlap_analysis(reports_root=replay_root)
        clustering = result["clustering"]
        assert clustering["n_signals"] == 7
        assert clustering["n_clustered_windows"] >= 2

    def test_performance_present(self, replay_root):
        result = run_overlap_analysis(reports_root=replay_root)
        perf = result["performance_by_cluster_type"]
        assert perf["isolated"] is not None
        assert perf["clustered"] is not None

    def test_deterministic_hash(self, replay_root):
        r1 = run_overlap_analysis(reports_root=replay_root)
        r2 = run_overlap_analysis(reports_root=replay_root)
        assert r1["overlap_sha256"] == r2["overlap_sha256"]


# ---------------------------------------------------------------------------
# Tests: generate_overlap_markdown
# ---------------------------------------------------------------------------


class TestGenerateOverlapMarkdown:
    def test_no_data(self, tmp_path):
        md = generate_overlap_markdown(reports_root=tmp_path)
        assert "无可用回放数据" in md

    def test_contains_title(self, replay_root):
        md = generate_overlap_markdown(reports_root=replay_root)
        assert "## Crypto 雷达 v1 信号时间聚集分析" in md

    def test_contains_clustering_stats(self, replay_root):
        md = generate_overlap_markdown(reports_root=replay_root)
        assert "### 聚集统计" in md
        assert "聚集率" in md

    def test_contains_performance(self, replay_root):
        md = generate_overlap_markdown(reports_root=replay_root)
        assert "### 聚集 vs 孤立信号表现" in md

    def test_contains_diversity(self, replay_root):
        md = generate_overlap_markdown(reports_root=replay_root)
        assert "### 币种多样性" in md

    def test_contains_interpretation(self, replay_root):
        md = generate_overlap_markdown(reports_root=replay_root)
        assert "### 解读" in md

    def test_contains_sha_footer(self, replay_root):
        md = generate_overlap_markdown(reports_root=replay_root)
        assert "overlap_sha256:" in md
