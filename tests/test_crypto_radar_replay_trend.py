"""Tests for crypto_radar_replay_trend module."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_trend import (
    TREND_SCHEMA_VERSION,
    _month_key,
    _parse_timestamp,
    _week_key,
    compute_period_stats,
    compute_stability,
    compute_trend_direction,
    generate_trend_markdown,
    run_trend_analysis,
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
    net_return_t24: float = 0.01,
) -> dict:
    return {
        "symbol": symbol,
        "state": state,
        "score": score,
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
    """Create replay data spanning 3 months with varying performance."""
    signals = [
        # January: positive
        _make_signal(signal_close="2026-01-05T10:00:00Z", net_return_t24=0.02),
        _make_signal(signal_close="2026-01-15T14:00:00Z", net_return_t24=0.01),
        _make_signal(signal_close="2026-01-25T08:00:00Z", net_return_t24=0.03),
        # February: mixed
        _make_signal(signal_close="2026-02-05T10:00:00Z", net_return_t24=-0.01),
        _make_signal(signal_close="2026-02-15T14:00:00Z", net_return_t24=0.02),
        _make_signal(signal_close="2026-02-25T08:00:00Z", net_return_t24=-0.02),
        # March: negative (deteriorating trend)
        _make_signal(signal_close="2026-03-05T10:00:00Z", net_return_t24=-0.03),
        _make_signal(signal_close="2026-03-15T14:00:00Z", net_return_t24=-0.02),
        _make_signal(signal_close="2026-03-25T08:00:00Z", net_return_t24=-0.04),
    ]
    _write_replay_signals(tmp_path, "run_trend_test", signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests: helpers
# ---------------------------------------------------------------------------


class TestHelpers:
    def test_parse_timestamp(self):
        sig = _make_signal(signal_close="2026-06-15T10:30:00Z")
        dt = _parse_timestamp(sig)
        assert dt is not None
        assert dt.year == 2026
        assert dt.month == 6
        assert dt.hour == 10

    def test_parse_timestamp_missing(self):
        sig = {"symbol": "BTC/USDT"}
        assert _parse_timestamp(sig) is None

    def test_month_key(self):
        dt = datetime(2026, 3, 15, tzinfo=timezone.utc)
        assert _month_key(dt) == "2026-03"

    def test_week_key(self):
        dt = datetime(2026, 1, 5, tzinfo=timezone.utc)  # Monday of week 2
        key = _week_key(dt)
        assert key.startswith("2026-W")


# ---------------------------------------------------------------------------
# Tests: compute_period_stats
# ---------------------------------------------------------------------------


class TestComputePeriodStats:
    def test_basic(self):
        data = [
            (datetime(2026, 1, 5, tzinfo=timezone.utc), 0.01),
            (datetime(2026, 1, 20, tzinfo=timezone.utc), 0.02),
            (datetime(2026, 2, 10, tzinfo=timezone.utc), -0.01),
        ]
        result = compute_period_stats(data, _month_key)
        assert len(result) == 2
        assert result[0]["period"] == "2026-01"
        assert result[0]["n"] == 2
        assert result[0]["mean"] == pytest.approx(0.015)
        assert result[1]["period"] == "2026-02"
        assert result[1]["n"] == 1

    def test_empty(self):
        assert compute_period_stats([], _month_key) == []


# ---------------------------------------------------------------------------
# Tests: compute_trend_direction
# ---------------------------------------------------------------------------


class TestComputeTrendDirection:
    def test_insufficient_data(self):
        stats = [{"mean": 0.01}, {"mean": 0.02}]
        result = compute_trend_direction(stats)
        assert result["direction"] == "insufficient_data"

    def test_deteriorating(self):
        stats = [{"mean": 0.03}, {"mean": 0.01}, {"mean": -0.01}, {"mean": -0.03}]
        result = compute_trend_direction(stats)
        assert result["direction"] == "deteriorating"
        assert result["slope_per_period"] < 0

    def test_improving(self):
        stats = [{"mean": -0.03}, {"mean": -0.01}, {"mean": 0.01}, {"mean": 0.03}]
        result = compute_trend_direction(stats)
        assert result["direction"] == "improving"
        assert result["slope_per_period"] > 0

    def test_stable(self):
        stats = [{"mean": 0.01}, {"mean": 0.011}, {"mean": 0.009}, {"mean": 0.01}]
        result = compute_trend_direction(stats)
        assert result["direction"] == "stable"

    def test_r_squared(self):
        # Perfect linear trend
        stats = [{"mean": 0.0}, {"mean": 0.01}, {"mean": 0.02}, {"mean": 0.03}]
        result = compute_trend_direction(stats)
        assert result["r_squared"] == pytest.approx(1.0, abs=0.001)


# ---------------------------------------------------------------------------
# Tests: compute_stability
# ---------------------------------------------------------------------------


class TestComputeStability:
    def test_insufficient(self):
        result = compute_stability([{"mean": 0.01}])
        assert result["stable"] is None

    def test_stable_negative(self):
        stats = [{"mean": -0.01}, {"mean": -0.012}, {"mean": -0.008}, {"mean": -0.011}]
        result = compute_stability(stats)
        assert result["stable"] is True
        assert result["sign_consistency"] == 1.0

    def test_unstable_mixed(self):
        # overall_mean > 0 but only 1/4 periods positive → sign_consistency = 0.25
        stats = [{"mean": 0.10}, {"mean": -0.02}, {"mean": -0.01}, {"mean": -0.03}]
        result = compute_stability(stats)
        assert result["stable"] is False
        assert result["sign_consistency"] == 0.25


# ---------------------------------------------------------------------------
# Tests: run_trend_analysis
# ---------------------------------------------------------------------------


class TestRunTrendAnalysis:
    def test_no_data(self, tmp_path):
        result = run_trend_analysis(reports_root=tmp_path)
        assert result["status"] == "no_data"

    def test_basic(self, replay_root):
        result = run_trend_analysis(reports_root=replay_root)
        assert result["status"] == "ok"
        assert result["schema_version"] == TREND_SCHEMA_VERSION
        assert result["sample_size"] == 9
        assert result["observation_only"] is True
        assert "trend_sha256" in result

    def test_monthly_breakdown(self, replay_root):
        result = run_trend_analysis(reports_root=replay_root)
        monthly = result["monthly"]
        assert len(monthly) == 3
        assert monthly[0]["period"] == "2026-01"
        assert monthly[1]["period"] == "2026-02"
        assert monthly[2]["period"] == "2026-03"

    def test_trend_deteriorating(self, replay_root):
        result = run_trend_analysis(reports_root=replay_root)
        trend = result["monthly_trend"]
        assert trend["direction"] == "deteriorating"
        assert trend["slope_per_period"] < 0

    def test_date_range(self, replay_root):
        result = run_trend_analysis(reports_root=replay_root)
        dr = result["date_range"]
        assert "2026-01-05" in dr["first"]
        assert "2026-03-25" in dr["last"]

    def test_deterministic_hash(self, replay_root):
        r1 = run_trend_analysis(reports_root=replay_root)
        r2 = run_trend_analysis(reports_root=replay_root)
        assert r1["trend_sha256"] == r2["trend_sha256"]


# ---------------------------------------------------------------------------
# Tests: generate_trend_markdown
# ---------------------------------------------------------------------------


class TestGenerateTrendMarkdown:
    def test_no_data(self, tmp_path):
        md = generate_trend_markdown(reports_root=tmp_path)
        assert "无可用回放数据" in md

    def test_contains_title(self, replay_root):
        md = generate_trend_markdown(reports_root=replay_root)
        assert "## Crypto 雷达 v1 时间趋势分析" in md

    def test_contains_trend_judgment(self, replay_root):
        md = generate_trend_markdown(reports_root=replay_root)
        assert "### 趋势判断" in md
        assert "恶化中" in md

    def test_contains_monthly_table(self, replay_root):
        md = generate_trend_markdown(reports_root=replay_root)
        assert "### 月度分解" in md
        assert "2026-01" in md
        assert "2026-03" in md

    def test_contains_caveats(self, replay_root):
        md = generate_trend_markdown(reports_root=replay_root)
        assert "### 局限" in md
        assert "不构成交易建议" in md

    def test_contains_sha_footer(self, replay_root):
        md = generate_trend_markdown(reports_root=replay_root)
        assert "trend_sha256:" in md
