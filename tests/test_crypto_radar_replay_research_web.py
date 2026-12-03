"""Tests for crypto_radar_replay_research web module."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from quantbox.web.crypto_radar_replay_research import (
    crypto_radar_replay_research_status,
)
from quantbox.market.crypto_radar_replay import (
    REPLAY_SCHEMA_DIR, REPLAY_SCHEMA_VERSION, SETTLEMENT_SEMANTICS_ID, _sha256_payload,
)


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


class TestReplayResearchStatus:
    def test_no_data(self, tmp_path):
        with patch("quantbox.web.crypto_radar_replay_research.REPORTS_DIR", tmp_path):
            result = crypto_radar_replay_research_status()
        assert result["status"] == "no_data"

    def test_with_data(self, tmp_path):
        signals = [
            _make_signal(net_return_t24=0.02, signal_close="2026-01-05T10:00:00Z"),
            _make_signal(net_return_t24=-0.01, signal_close="2026-02-10T10:00:00Z"),
            _make_signal(net_return_t24=0.01, signal_close="2026-03-15T10:00:00Z"),
        ]
        _write_replay_signals(tmp_path, "run_web_test", signals)
        with patch("quantbox.web.crypto_radar_replay_research.REPORTS_DIR", tmp_path):
            result = crypto_radar_replay_research_status()
        assert result["status"] == "ok"
        assert result["verdict"] is not None
        assert result["sample_size"] == 3
        assert result["eligible_for_formal_judgment"] is False
        assert result["observation_only"] is True
        assert "overall_t24" in result
        assert "max_drawdown" in result
        assert "trend_direction" in result
        assert "top_features" in result

    def test_legacy_v1_only_is_reported_as_degraded(self, tmp_path):
        legacy_dir = tmp_path / "automation" / "crypto_radar_replay" / "legacy_run"
        legacy_dir.mkdir(parents=True)
        legacy_payload = {
            "schema_version": 1,
            "source": "historical_replay",
            "signals": [_make_signal()],
        }
        (legacy_dir / "signals.json").write_text(
            json.dumps(legacy_payload), encoding="utf-8",
        )
        with patch("quantbox.web.crypto_radar_replay_research.REPORTS_DIR", tmp_path):
            result = crypto_radar_replay_research_status()
        assert result["status"] == "degraded"
        assert "legacy replay v1 artifacts are invalidated" in result["error"]

    def test_fail_closed(self):
        with patch(
            "quantbox.web.crypto_radar_replay_research.REPORTS_DIR",
            Path("/nonexistent/path/that/does/not/exist"),
        ):
            result = crypto_radar_replay_research_status()
        # Should return no_data (empty dir) or degraded, not crash
        assert result["status"] in ("no_data", "degraded")
