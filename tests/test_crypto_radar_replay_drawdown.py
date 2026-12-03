"""Tests for crypto_radar_replay_drawdown module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_drawdown import (
    DRAWDOWN_SCHEMA_VERSION,
    compute_equity_curve,
    compute_max_drawdown,
    compute_recovery_stats,
    compute_rolling_performance,
    compute_streaks,
    generate_drawdown_markdown,
    run_drawdown_analysis,
)
from quantbox.market.crypto_radar_replay import (
    REPLAY_SCHEMA_DIR, REPLAY_SCHEMA_VERSION, SETTLEMENT_SEMANTICS_ID, _sha256_payload,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_signal(
    symbol: str = "BTC/USDT",
    net_return_t24: float = 0.01,
    signal_close: str = "2026-06-01T10:00:00Z",
    score: float = 72.0,
    state: str = "starting",
) -> dict:
    return {
        "symbol": symbol,
        "state": state,
        "score": score,
        "signal_close": signal_close,
        "signal_snapshot": {"volume_ratio": 2.5, "close": 65000.0},
        "outcomes": {
            "T+24h": {"net_return": net_return_t24, "entry_price": 65100.0, "observed_bars": 24, "expected_bars": 24},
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
    """Create a replay root with 10 signals (6 wins, 4 losses)."""
    signals = []
    returns = [0.02, -0.01, 0.03, -0.02, -0.01, 0.01, 0.04, -0.03, 0.02, -0.01]
    for i, ret in enumerate(returns):
        signals.append(
            _make_signal(
                symbol="BTC/USDT" if i % 2 == 0 else "ETH/USDT",
                net_return_t24=ret,
                signal_close=f"2026-06-{i+1:02d}T10:00:00Z",
            )
        )
    _write_replay_signals(tmp_path, "run_test", signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests: compute_equity_curve
# ---------------------------------------------------------------------------


class TestComputeEquityCurve:
    def test_empty(self):
        assert compute_equity_curve([]) == [0.0]

    def test_basic(self):
        curve = compute_equity_curve([0.01, -0.02, 0.03])
        assert len(curve) == 4
        assert curve[0] == 0.0
        assert abs(curve[1] - 0.01) < 1e-10
        assert abs(curve[2] - (-0.01)) < 1e-10
        assert abs(curve[3] - 0.02) < 1e-10

    def test_all_negative(self):
        curve = compute_equity_curve([-0.01, -0.02, -0.03])
        assert curve[-1] == pytest.approx(-0.06)


# ---------------------------------------------------------------------------
# Tests: compute_max_drawdown
# ---------------------------------------------------------------------------


class TestComputeMaxDrawdown:
    def test_no_drawdown(self):
        curve = [0.0, 0.01, 0.02, 0.03]
        dd = compute_max_drawdown(curve)
        assert dd["max_drawdown"] == 0.0

    def test_simple_drawdown(self):
        curve = [0.0, 0.05, 0.02, 0.01, 0.06]
        dd = compute_max_drawdown(curve)
        assert dd["max_drawdown"] == pytest.approx(-0.04)
        assert dd["peak_index"] == 1
        assert dd["trough_index"] == 3
        assert dd["recovery_index"] == 4

    def test_no_recovery(self):
        curve = [0.0, 0.05, 0.02, 0.01]
        dd = compute_max_drawdown(curve)
        assert dd["max_drawdown"] == pytest.approx(-0.04)
        assert dd["recovery_index"] is None

    def test_empty_curve(self):
        dd = compute_max_drawdown([])
        assert dd["max_drawdown"] == 0.0

    def test_single_point(self):
        dd = compute_max_drawdown([0.0])
        assert dd["max_drawdown"] == 0.0


# ---------------------------------------------------------------------------
# Tests: compute_streaks
# ---------------------------------------------------------------------------


class TestComputeStreaks:
    def test_empty(self):
        s = compute_streaks([])
        assert s["max_win_streak"] == 0
        assert s["max_loss_streak"] == 0

    def test_all_wins(self):
        s = compute_streaks([0.01, 0.02, 0.03])
        assert s["max_win_streak"] == 3
        assert s["max_loss_streak"] == 0
        assert s["current_streak_type"] == "win"
        assert s["current_streak_length"] == 3

    def test_mixed(self):
        s = compute_streaks([0.01, 0.02, -0.01, -0.02, -0.03, 0.01])
        assert s["max_win_streak"] == 2
        assert s["max_loss_streak"] == 3
        assert s["current_streak_type"] == "win"
        assert s["current_streak_length"] == 1

    def test_zero_counts_as_loss(self):
        s = compute_streaks([0.0, 0.0, 0.01])
        assert s["max_loss_streak"] == 2
        assert s["max_win_streak"] == 1


# ---------------------------------------------------------------------------
# Tests: compute_rolling_performance
# ---------------------------------------------------------------------------


class TestComputeRollingPerformance:
    def test_insufficient_data(self):
        assert compute_rolling_performance([0.01, 0.02], window=5) == []

    def test_exact_window(self):
        returns = [0.01, -0.01, 0.02, -0.02, 0.03]
        result = compute_rolling_performance(returns, window=5)
        assert len(result) == 1
        assert result[0]["end_index"] == 4
        assert result[0]["window_mean"] == pytest.approx(0.006)

    def test_multiple_windows(self):
        returns = [0.01] * 10
        result = compute_rolling_performance(returns, window=3)
        assert len(result) == 8
        assert all(r["window_mean"] == pytest.approx(0.01) for r in result)
        assert all(r["window_positive_ratio"] == 1.0 for r in result)


# ---------------------------------------------------------------------------
# Tests: compute_recovery_stats
# ---------------------------------------------------------------------------


class TestComputeRecoveryStats:
    def test_no_drawdown(self):
        curve = [0.0, 0.01, 0.02, 0.03]
        stats = compute_recovery_stats(curve)
        assert stats["n_episodes"] == 0

    def test_one_recovered_episode(self):
        curve = [0.0, 0.05, 0.03, 0.02, 0.06]
        stats = compute_recovery_stats(curve)
        assert stats["n_episodes"] == 1
        assert stats["avg_recovery_signals"] == 2.0
        assert stats["unresolved_at_end"] is False

    def test_unresolved_at_end(self):
        curve = [0.0, 0.05, 0.03, 0.02]
        stats = compute_recovery_stats(curve)
        assert stats["n_episodes"] == 1
        assert stats["unresolved_at_end"] is True


# ---------------------------------------------------------------------------
# Tests: run_drawdown_analysis
# ---------------------------------------------------------------------------


class TestRunDrawdownAnalysis:
    def test_no_data(self, tmp_path):
        result = run_drawdown_analysis(reports_root=tmp_path)
        assert result["status"] == "no_data"

    def test_basic(self, replay_root):
        result = run_drawdown_analysis(reports_root=replay_root)
        assert result["status"] == "ok"
        assert result["schema_version"] == DRAWDOWN_SCHEMA_VERSION
        assert result["sample_size"] == 10
        assert result["observation_only"] is True
        assert "drawdown_sha256" in result

    def test_overall_metrics(self, replay_root):
        result = run_drawdown_analysis(reports_root=replay_root)
        overall = result["overall"]
        assert "cumulative_return" in overall
        assert "max_drawdown" in overall
        assert "streaks" in overall
        assert "recovery" in overall
        # Sum of returns: 0.02-0.01+0.03-0.02-0.01+0.01+0.04-0.03+0.02-0.01 = 0.04
        assert overall["cumulative_return"] == pytest.approx(0.04)

    def test_per_symbol(self, replay_root):
        result = run_drawdown_analysis(reports_root=replay_root)
        per_sym = result["per_symbol"]
        assert "BTC/USDT" in per_sym
        assert "ETH/USDT" in per_sym
        assert per_sym["BTC/USDT"]["n"] == 5
        assert per_sym["ETH/USDT"]["n"] == 5

    def test_rolling_performance(self, replay_root):
        result = run_drawdown_analysis(reports_root=replay_root, rolling_window=5)
        rolling = result["rolling_performance"]
        assert len(rolling) == 6  # 10 - 5 + 1

    def test_deterministic_hash(self, replay_root):
        r1 = run_drawdown_analysis(reports_root=replay_root)
        r2 = run_drawdown_analysis(reports_root=replay_root)
        assert r1["drawdown_sha256"] == r2["drawdown_sha256"]


# ---------------------------------------------------------------------------
# Tests: generate_drawdown_markdown
# ---------------------------------------------------------------------------


class TestGenerateDrawdownMarkdown:
    def test_no_data(self, tmp_path):
        md = generate_drawdown_markdown(reports_root=tmp_path)
        assert "无可用回放数据" in md

    def test_contains_title(self, replay_root):
        md = generate_drawdown_markdown(reports_root=replay_root)
        assert "## Crypto 雷达 v1 回放风险/回撤报告" in md

    def test_contains_risk_metrics(self, replay_root):
        md = generate_drawdown_markdown(reports_root=replay_root)
        assert "### 整体风险指标" in md
        assert "最大回撤" in md

    def test_contains_streaks(self, replay_root):
        md = generate_drawdown_markdown(reports_root=replay_root)
        assert "### 连续盈亏" in md
        assert "最大连胜" in md
        assert "最大连亏" in md

    def test_contains_per_symbol(self, replay_root):
        md = generate_drawdown_markdown(reports_root=replay_root)
        assert "### 分币种风险" in md
        assert "BTC/USDT" in md

    def test_contains_caveats(self, replay_root):
        md = generate_drawdown_markdown(reports_root=replay_root)
        assert "### 局限" in md
        assert "不构成交易建议" in md

    def test_contains_sha_footer(self, replay_root):
        md = generate_drawdown_markdown(reports_root=replay_root)
        assert "drawdown_sha256:" in md
