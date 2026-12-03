"""Tests for crypto_radar_replay_full_report module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_full_report import generate_full_report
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
) -> dict:
    return {
        "symbol": symbol,
        "state": state,
        "score": score,
        "signal_close": signal_close,
        "relative_btc_24h": relative_btc_24h,
        "signal_snapshot": {"volume_ratio": volume_ratio, "close": 50000.0},
        "score_components": {"trend": 25, "volume": 20, "volatility_release": 15, "relative_strength": 15, "risk_penalty": 0},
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
    """Create replay data spanning multiple months."""
    signals = [
        _make_signal(symbol="BTC/USDT", relative_btc_24h=0.01, volume_ratio=4.5, score=80, net_return_t24=0.02, signal_close="2026-01-10T04:00:00Z"),
        _make_signal(symbol="ETH/USDT", relative_btc_24h=-0.01, volume_ratio=3.5, score=72, net_return_t24=0.01, signal_close="2026-01-20T10:00:00Z"),
        _make_signal(symbol="SOL/USDT", relative_btc_24h=0.05, volume_ratio=1.8, score=88, net_return_t24=-0.02, signal_close="2026-02-05T14:00:00Z"),
        _make_signal(symbol="BTC/USDT", relative_btc_24h=0.03, volume_ratio=2.0, score=76, net_return_t24=-0.01, signal_close="2026-02-15T22:00:00Z"),
        _make_signal(symbol="ETH/USDT", relative_btc_24h=-0.04, volume_ratio=5.0, score=70, net_return_t24=0.03, signal_close="2026-03-01T08:00:00Z"),
        _make_signal(symbol="SOL/USDT", relative_btc_24h=0.01, volume_ratio=2.2, score=74, net_return_t24=-0.01, signal_close="2026-03-10T12:00:00Z"),
    ]
    _write_replay_signals(tmp_path, "run_full_test", signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestGenerateFullReport:
    def test_no_data(self, tmp_path):
        md = generate_full_report(reports_root=tmp_path)
        assert "无可用回放数据" in md

    def test_contains_title(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        assert "# Crypto 雷达 v1 回放综合研究报告" in md

    def test_contains_executive_summary(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        assert "## 1. 执行摘要" in md
        assert "结论" in md

    def test_contains_return_analysis(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        assert "## 2. 收益分解分析" in md

    def test_contains_risk_section(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        assert "## 3. 风险与回撤" in md
        assert "最大回撤" in md

    def test_contains_trend_section(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        assert "## 4. 时间趋势" in md

    def test_contains_methodology(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        assert "## 8. 方法论与局限" in md
        assert "不构成交易建议" in md

    def test_contains_features_section(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        assert "## 5. 特征重要性" in md

    def test_contains_hash_footer(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        assert "summary:" in md
        assert "drawdown:" in md
        assert "trend:" in md
        assert "analysis:" in md
        assert "features:" in md
        assert "ablation:" in md
        assert "horizon:" in md

    def test_contains_sample_info(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        assert "6 starting signals" in md

    def test_section_separators(self, replay_root):
        md = generate_full_report(reports_root=replay_root)
        # Should have --- separators between sections
        assert md.count("---") >= 4
