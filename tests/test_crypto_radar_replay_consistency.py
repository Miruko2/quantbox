"""Tests for crypto_radar_replay_consistency module."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_consistency import (
    CONSISTENCY_SCHEMA_VERSION,
    _normalize_symbol,
    _pearson,
    compare_outcomes,
    find_overlapping_signals,
    load_live_events,
    load_live_outcomes,
    load_replay_signals,
    run_consistency_check,
)
from quantbox.market.crypto_radar_replay import (
    REPLAY_SCHEMA_DIR,
    REPLAY_SCHEMA_VERSION,
    SETTLEMENT_SEMANTICS_ID,
    _sha256_payload,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_live_event(
    symbol: str = "BTC/USDT:USDT",
    signal_close: str = "2026-07-16T12:00:00Z",
    score: float = 75.0,
    is_episode_start: bool = True,
) -> dict:
    return {
        "kind": "crypto_radar_forward_event_v1",
        "exchange_symbol": symbol,
        "signal_close": signal_close,
        "score": score,
        "score_components": {"trend": 25, "volume": 20, "volatility_release": 15, "relative_strength": 15, "risk_penalty": 0},
        "episode": {"is_starting_episode_start": is_episode_start, "cooldown_hours": 12},
        "regime": {"trend": "up", "volatility": "normal"},
        "signal_snapshot": {"close": 50000.0, "volume_ratio": 2.5},
    }


def _make_live_outcome(
    symbol: str = "BTC/USDT:USDT",
    signal_close: str = "2026-07-16T12:00:00Z",
    horizon_hours: int = 24,
    net_return: float = 0.01,
) -> dict:
    return {
        "kind": "crypto_radar_forward_outcome_v1",
        "symbol": symbol.split(":")[0],
        "signal_close": signal_close,
        "horizon_hours": horizon_hours,
        "metrics": {
            "net_return": net_return,
            "gross_return": net_return + 0.002,
        },
    }


def _make_replay_signal(
    symbol: str = "BTC/USDT",
    signal_close: str = "2026-07-16T12:00:00Z",
    state: str = "starting",
    score: float = 75.0,
    net_return_t24: float = 0.01,
) -> dict:
    return {
        "symbol": symbol,
        "signal_close": signal_close,
        "state": state,
        "score": score,
        "is_episode_start": True,
        "signal_snapshot": {"volume_ratio": 2.5, "close": 50000.0},
        "outcomes": {
            "T+24h": {"net_return": net_return_t24, "observed_bars": 24, "expected_bars": 24},
        },
    }


def _write_live_events(root: Path, events: list[dict]) -> None:
    events_dir = root / "automation" / "crypto_radar_forward" / "events"
    for i, event in enumerate(events):
        event_dir_hash = f"20260716T{i:02d}00Z"
        event_id = f"event_{i:04d}"
        event_path = events_dir / event_dir_hash / event_id
        event_path.mkdir(parents=True, exist_ok=True)
        (event_path / "event.json").write_text(json.dumps(event), encoding="utf-8")


def _write_live_outcomes(root: Path, outcomes: list[dict]) -> None:
    outcomes_dir = root / "automation" / "crypto_radar_forward" / "outcomes"
    for i, outcome in enumerate(outcomes):
        outcome_dir = outcomes_dir / f"outcome_{i:04d}"
        outcome_dir.mkdir(parents=True, exist_ok=True)
        h = outcome.get("horizon_hours", 24)
        (outcome_dir / f"{h}h.json").write_text(json.dumps(outcome), encoding="utf-8")


def _write_replay_signals(root: Path, signals: list[dict]) -> None:
    run_dir = (
        root / "automation" / "crypto_radar_replay" /
        REPLAY_SCHEMA_DIR / "test_run"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    timestamps = sorted(
        datetime.fromisoformat(str(s["signal_close"]).replace("Z", "+00:00"))
        for s in signals
    )
    start = timestamps[0].astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    end = (timestamps[-1] + timedelta(hours=1)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    payload = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "source": "historical_replay",
        "settlement_semantics": SETTLEMENT_SEMANTICS_ID,
        "run_id": "test_run",
        "config_sha256": "c" * 64,
        "replay_window": {"start": start, "end": end},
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
def consistency_root(tmp_path):
    """Create temp root with matching live and replay data."""
    live_events = [
        _make_live_event("BTC/USDT:USDT", "2026-07-16T12:00:00Z", score=75.0),
        _make_live_event("ETH/USDT:USDT", "2026-07-16T12:00:00Z", score=68.0),
        _make_live_event("SOL/USDT:USDT", "2026-07-16T13:00:00Z", score=82.0),
        # Live-only event (not in replay)
        _make_live_event("PEPE/USDT:USDT", "2026-07-16T14:00:00Z", score=55.0),
    ]
    live_outcomes = [
        _make_live_outcome("BTC/USDT:USDT", "2026-07-16T12:00:00Z", 24, 0.015),
        _make_live_outcome("ETH/USDT:USDT", "2026-07-16T12:00:00Z", 24, -0.008),
        _make_live_outcome("SOL/USDT:USDT", "2026-07-16T13:00:00Z", 24, 0.022),
        # T+4h outcome (should not match T+24h comparison)
        _make_live_outcome("BTC/USDT:USDT", "2026-07-16T12:00:00Z", 4, 0.005),
    ]
    replay_signals = [
        _make_replay_signal("BTC/USDT", "2026-07-16T12:00:00Z", score=75.0, net_return_t24=0.014),
        _make_replay_signal("ETH/USDT", "2026-07-16T12:00:00Z", score=67.5, net_return_t24=-0.007),
        _make_replay_signal("SOL/USDT", "2026-07-16T13:00:00Z", score=82.0, net_return_t24=0.021),
        # Replay-only signal (not in live)
        _make_replay_signal("DOGE/USDT", "2026-07-16T15:00:00Z", score=71.0, net_return_t24=0.003),
    ]
    _write_live_events(tmp_path, live_events)
    _write_live_outcomes(tmp_path, live_outcomes)
    _write_replay_signals(tmp_path, replay_signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestNormalizeSymbol:
    def test_exchange_format(self):
        assert _normalize_symbol("BTC/USDT:USDT") == "BTC/USDT"

    def test_display_format(self):
        assert _normalize_symbol("BTC/USDT") == "BTC/USDT"

    def test_empty(self):
        assert _normalize_symbol("") == ""


class TestPearson:
    def test_perfect_correlation(self):
        assert _pearson([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)

    def test_negative_correlation(self):
        assert _pearson([1, 2, 3], [6, 4, 2]) == pytest.approx(-1.0)

    def test_insufficient_data(self):
        assert _pearson([1, 2], [3, 4]) is None

    def test_zero_variance(self):
        assert _pearson([1, 1, 1], [1, 2, 3]) is None


class TestFindOverlappingSignals:
    def test_basic_overlap(self, consistency_root):
        live_events = load_live_events(consistency_root)
        replay_signals = load_replay_signals(consistency_root)
        result = find_overlapping_signals(live_events, replay_signals)
        # 3 matched (BTC, ETH, SOL), 1 live-only (PEPE), 1 replay-only (DOGE)
        assert result["matched_count"] == 3
        assert result["live_only_count"] == 1
        assert result["replay_only_count"] == 1
        assert result["overlap_rate_vs_live"] == pytest.approx(0.75)

    def test_score_comparison(self, consistency_root):
        live_events = load_live_events(consistency_root)
        replay_signals = load_replay_signals(consistency_root)
        result = find_overlapping_signals(live_events, replay_signals)
        # BTC: 75-75=0, ETH: 67.5-68=-0.5, SOL: 82-82=0
        diffs = result["score_diffs"]
        assert len(diffs) == 3
        assert 0.0 in diffs
        assert -0.5 in diffs


class TestCompareOutcomes:
    def test_matched_outcomes(self, consistency_root):
        live_outcomes = load_live_outcomes(consistency_root)
        replay_signals = load_replay_signals(consistency_root)
        result = compare_outcomes(live_outcomes, replay_signals)
        # 3 matched T+24h outcomes (BTC, ETH, SOL); T+4h excluded
        assert result["matched_outcomes"] == 3
        assert result["return_correlation"] is not None
        assert result["return_correlation"] > 0.9  # very similar returns

    def test_no_overlap(self, tmp_path):
        outcomes = [_make_live_outcome("XRP/USDT:USDT", "2026-01-01T00:00:00Z")]
        signals = [_make_replay_signal("BTC/USDT", "2026-06-01T00:00:00Z")]
        result = compare_outcomes(outcomes, signals)
        assert result["matched_outcomes"] == 0


class TestRunConsistencyCheck:
    def test_no_data(self, tmp_path):
        result = run_consistency_check(reports_root=tmp_path)
        assert result["status"] == "no_data"
        assert result["eligible_for_formal_judgment"] is False

    def test_no_replay(self, tmp_path):
        _write_live_events(tmp_path, [_make_live_event()])
        result = run_consistency_check(reports_root=tmp_path)
        assert result["status"] == "no_replay_data"

    def test_no_live(self, tmp_path):
        _write_replay_signals(tmp_path, [_make_replay_signal()])
        result = run_consistency_check(reports_root=tmp_path)
        assert result["status"] == "no_live_data"

    def test_full_check(self, consistency_root):
        result = run_consistency_check(reports_root=consistency_root)
        assert result["status"] == "ok"
        assert result["schema_version"] == CONSISTENCY_SCHEMA_VERSION
        assert result["source"] == "replay_consistency_check"
        assert result["eligible_for_formal_judgment"] is False
        assert result["observation_only"] is True
        assert "consistency_sha256" in result

        # Signal overlap
        overlap = result["signal_overlap"]
        assert overlap["matched"] == 3
        assert overlap["overlap_rate_vs_live"] == pytest.approx(0.75)

        # Score consistency
        score = result["score_consistency"]
        assert score["n"] == 3
        assert score["exact_match_count"] == 2  # BTC and SOL exact
        assert score["max_abs_diff"] == pytest.approx(0.5)

        # Outcome comparison
        outcome = result["outcome_comparison"]
        assert outcome["matched_outcomes"] == 3
        assert outcome["return_correlation"] > 0.9

    def test_deterministic_hash(self, consistency_root):
        r1 = run_consistency_check(reports_root=consistency_root)
        r2 = run_consistency_check(reports_root=consistency_root)
        assert r1["consistency_sha256"] == r2["consistency_sha256"]

    def test_interpretation_guide_present(self, consistency_root):
        result = run_consistency_check(reports_root=consistency_root)
        assert "interpretation_guide" in result
        assert "expected_differences" in result
        assert len(result["expected_differences"]) >= 2
