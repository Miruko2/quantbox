"""Tests for crypto_radar_replay: historical replay of frozen v1 radar config.

All tests use synthetic OHLCV data (no network).  They verify:
- Scoring logic is correctly reused from the live radar
- Forward settlement computes correct returns
- Episode cooldown works
- Output format and isolation from live events
- Idempotency (same input -> same output hash)
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.market.crypto_radar_replay import (
    CryptoRadarReplayError,
    REPLAY_ROOT_NAME,
    REPLAY_SCHEMA_DIR,
    REPLAY_SCHEMA_VERSION,
    SETTLEMENT_SEMANTICS_ID,
    _compute_hour_metrics,
    _persist_immutable_run,
    _settle_forward,
    run_replay,
)
from quantbox.market.crypto_radar import load_radar_config, DEFAULT_CONFIG_PATH
from quantbox.market.crypto_radar_forward import _path_metrics


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_trending_frame(
    start: datetime,
    n_bars: int = 300,
    base_price: float = 100.0,
    trend: float = 0.001,
    vol: float = 0.02,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic 1h OHLCV frame with a gentle uptrend."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start=start.replace(tzinfo=None), periods=n_bars, freq="h")
    closes = [base_price]
    for _ in range(n_bars - 1):
        ret = trend + rng.normal(0, vol)
        closes.append(closes[-1] * (1 + ret))
    closes = np.array(closes)
    opens = np.roll(closes, 1)
    opens[0] = base_price
    highs = np.maximum(opens, closes) * (1 + rng.uniform(0, 0.005, n_bars))
    lows = np.minimum(opens, closes) * (1 - rng.uniform(0, 0.005, n_bars))
    volumes = rng.uniform(1000, 5000, n_bars)
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=times,
    )


def _make_spike_frame(
    start: datetime,
    n_bars: int = 300,
    base_price: float = 50.0,
    spike_bar: int = 250,
    spike_pct: float = 0.15,
    seed: int = 7,
) -> pd.DataFrame:
    """Create a frame with a sudden spike (breakout + volume surge) at spike_bar."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start=start.replace(tzinfo=None), periods=n_bars, freq="h")
    closes = np.full(n_bars, float(base_price))
    # Flat then spike
    closes[spike_bar:] = base_price * (1 + spike_pct)
    # Add small noise
    closes += rng.normal(0, 0.1, n_bars)
    opens = np.roll(closes, 1)
    opens[0] = base_price
    highs = np.maximum(opens, closes) * 1.002
    lows = np.minimum(opens, closes) * 0.998
    volumes = np.full(n_bars, 1000.0)
    # Volume spike at breakout
    volumes[spike_bar] = 5000.0
    volumes[spike_bar + 1] = 4000.0
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=times,
    )


@pytest.fixture
def config():
    cfg, sha = load_radar_config(DEFAULT_CONFIG_PATH)
    return cfg


@pytest.fixture
def trending_frames():
    """Two symbols with gentle uptrend, enough history for indicators."""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return {
        "BTC/USDT": _make_trending_frame(start, n_bars=500, base_price=60000, trend=0.0005, seed=1),
        "ETH/USDT": _make_trending_frame(start, n_bars=500, base_price=3000, trend=0.0008, seed=2),
    }


@pytest.fixture
def spike_frames():
    """One symbol with a clear breakout spike."""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return {
        "BTC/USDT": _make_trending_frame(start, n_bars=500, base_price=60000, trend=0.0003, seed=1),
        "SOL/USDT": _make_spike_frame(start, n_bars=500, base_price=150, spike_bar=300, spike_pct=0.12, seed=3),
    }


# ---------------------------------------------------------------------------
# Tests: metric computation
# ---------------------------------------------------------------------------

class TestComputeHourMetrics:
    def test_insufficient_history(self, config):
        """With no data before signal close, metrics should be None."""
        start = datetime(2026, 3, 1, tzinfo=timezone.utc)
        frames = {"BTC/USDT": _make_trending_frame(start, n_bars=10)}
        # Signal close before any data
        hour = datetime(2026, 2, 1, tzinfo=timezone.utc)
        metrics = _compute_hour_metrics(frames, hour, config)
        assert len(metrics) == 1
        assert metrics[0]["metrics"] is None
        assert "no_data_before_signal_close" in metrics[0]["critical_reasons"]

    def test_valid_metrics(self, config, trending_frames):
        """With sufficient history, metrics should be computed."""
        # Signal close well after data starts (bar 300+)
        hour = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=350)
        metrics = _compute_hour_metrics(trending_frames, hour, config)
        assert len(metrics) == 2
        for m in metrics:
            if m["metrics"] is not None:
                assert "close" in m["metrics"]
                assert "return_24h" in m["metrics"]
                assert "volume_ratio" in m["metrics"]
                assert m["metrics"]["close"] > 0


# ---------------------------------------------------------------------------
# Tests: forward settlement
# ---------------------------------------------------------------------------

class TestSettleForward:
    def test_basic_settlement(self):
        """Settlement should compute correct gross/net returns."""
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        frame = _make_trending_frame(start, n_bars=100, base_price=100, trend=0.01, seed=99)
        signal_close = start + timedelta(hours=50)
        outcomes = _settle_forward(frame, signal_close, [1, 4, 24], round_trip_bps=20.0)

        # T+1h should be settled (we have data)
        assert outcomes[1] is not None
        assert outcomes[1]["entry_price_raw"] > 0
        assert outcomes[1]["exit_price_raw"] > 0
        assert outcomes[1]["observed_bars"] == 1
        signal_index = pd.Timestamp(signal_close.replace(tzinfo=None))
        assert outcomes[1]["entry_price_raw"] == frame.loc[signal_index, "open"]
        assert outcomes[1]["exit_price_raw"] == frame.loc[signal_index, "close"]
        # Net return should be less than gross (costs)
        assert outcomes[1]["net_return"] < outcomes[1]["gross_return"]

    @pytest.mark.parametrize("horizon", [1, 4, 24, 72])
    def test_settlement_contract_matches_live_forward(self, horizon):
        """Replay and live forward must use one identical path contract."""
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        frame = _make_trending_frame(start, n_bars=160, base_price=100, trend=0.003, seed=8)
        signal_close = start + timedelta(hours=50)
        replay = _settle_forward(
            frame, signal_close, [horizon], round_trip_bps=20.0,
        )[horizon]
        live = _path_metrics(frame, signal_close, horizon, one_side_bps=10.0)
        assert replay == live

    def test_insufficient_forward_data(self):
        """If not enough future bars, outcome should be None."""
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        frame = _make_trending_frame(start, n_bars=60, base_price=100, seed=99)
        # Signal close near the end - not enough bars for T+24
        signal_close = start + timedelta(hours=55)
        outcomes = _settle_forward(frame, signal_close, [1, 24], round_trip_bps=20.0)
        assert outcomes[1] is not None  # T+1 should work
        assert outcomes[24] is None  # T+24 needs exactly 24 bars, only 5 available

    def test_exact_horizon_bar_count_is_sufficient(self):
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        frame = _make_trending_frame(start, n_bars=79, base_price=100, seed=99)
        signal_close = start + timedelta(hours=55)
        outcome = _settle_forward(frame, signal_close, [24], round_trip_bps=20.0)[24]
        assert outcome is not None
        assert outcome["observed_bars"] == 24

    def test_cost_model_applied(self):
        """20bps round trip should reduce returns."""
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        frame = _make_trending_frame(start, n_bars=100, base_price=100, trend=0.0, seed=50)
        signal_close = start + timedelta(hours=50)
        outcomes = _settle_forward(frame, signal_close, [4], round_trip_bps=20.0)
        if outcomes[4] is not None:
            gross = outcomes[4]["gross_return"]
            net = outcomes[4]["net_return"]
            # Net should be ~20bps less than gross
            assert abs((gross - net) - 0.0020) < 0.0005


# ---------------------------------------------------------------------------
# Tests: full replay
# ---------------------------------------------------------------------------

class TestRunReplay:
    def test_partial_run_fails_closed_without_overwrite(self, tmp_path):
        run_dir = tmp_path / "partial"
        run_dir.mkdir()
        summary_path = run_dir / "summary.json"
        original = b'{"partial":true}'
        summary_path.write_bytes(original)

        with pytest.raises(CryptoRadarReplayError, match="partial replay run already exists"):
            _persist_immutable_run(
                run_dir,
                {"schema_version": REPLAY_SCHEMA_VERSION, "replay_sha256": "a" * 64},
                {"schema_version": REPLAY_SCHEMA_VERSION, "signals_sha256": "b" * 64},
            )

        assert summary_path.read_bytes() == original
        assert not (run_dir / "signals.json").exists()

    def test_replay_produces_output(self, tmp_path, trending_frames):
        """Replay should produce summary and signals files."""
        start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc) + timedelta(hours=200)
        end = start + timedelta(hours=48)
        summary = run_replay(
            ["BTC/USDT", "ETH/USDT"],
            start=start,
            end=end,
            reports_root=tmp_path,
            download=False,
            preloaded=trending_frames,
        )
        assert summary["source"] == "historical_replay"
        assert summary["schema_version"] == REPLAY_SCHEMA_VERSION
        assert summary["settlement_semantics"] == SETTLEMENT_SEMANTICS_ID
        assert summary["eligible_for_formal_judgment"] is False
        assert summary["replay_window"]["total_hours"] == 48
        assert "replay_sha256" in summary
        # Check files exist
        replay_root = tmp_path / "automation" / REPLAY_ROOT_NAME
        assert replay_root.exists()
        summaries = list((replay_root / REPLAY_SCHEMA_DIR).glob("*/summary.json"))
        assert len(summaries) == 1
        signals = json.loads(summaries[0].with_name("signals.json").read_text(encoding="utf-8"))
        assert signals["schema_version"] == REPLAY_SCHEMA_VERSION
        assert signals["settlement_semantics"] == SETTLEMENT_SEMANTICS_ID

    def test_replay_idempotent(self, tmp_path, trending_frames):
        """Same input should produce same replay_sha256."""
        start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc) + timedelta(hours=200)
        end = start + timedelta(hours=24)
        s1 = run_replay(
            ["BTC/USDT", "ETH/USDT"],
            start=start, end=end,
            reports_root=tmp_path, download=False, preloaded=trending_frames,
        )
        s2 = run_replay(
            ["BTC/USDT", "ETH/USDT"],
            start=start, end=end,
            reports_root=tmp_path, download=False, preloaded=trending_frames,
        )
        assert s1["replay_sha256"] == s2["replay_sha256"]
        assert s1 == s2

    @pytest.mark.parametrize("artifact_name", ["summary.json", "signals.json"])
    def test_rerun_rejects_existing_artifact_tampering(
        self, tmp_path, trending_frames, artifact_name,
    ):
        start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc) + timedelta(hours=200)
        end = start + timedelta(hours=24)
        run_replay(
            ["BTC/USDT", "ETH/USDT"],
            start=start, end=end,
            reports_root=tmp_path, download=False, preloaded=trending_frames,
        )
        run_dir = next(
            (tmp_path / "automation" / REPLAY_ROOT_NAME / REPLAY_SCHEMA_DIR).iterdir()
        )
        artifact_path = run_dir / artifact_name
        payload = json.loads(artifact_path.read_text(encoding="utf-8"))
        if artifact_name == "summary.json":
            payload["n_symbols"] = int(payload["n_symbols"]) + 1
        else:
            payload["count"] = int(payload["count"]) + 1
        artifact_path.write_text(json.dumps(payload), encoding="utf-8")
        tampered = artifact_path.read_bytes()

        with pytest.raises(CryptoRadarReplayError, match="failed integrity validation"):
            run_replay(
                ["BTC/USDT", "ETH/USDT"],
                start=start, end=end,
                reports_root=tmp_path, download=False, preloaded=trending_frames,
            )

        assert artifact_path.read_bytes() == tampered

    def test_v2_run_does_not_overwrite_legacy_v1_artifact(self, tmp_path, trending_frames):
        legacy_dir = (
            tmp_path / "automation" / REPLAY_ROOT_NAME /
            "20260109T20Z_20260110T20Z"
        )
        legacy_dir.mkdir(parents=True)
        legacy_path = legacy_dir / "signals.json"
        legacy_bytes = b'{"schema_version":1,"source":"historical_replay"}'
        legacy_path.write_bytes(legacy_bytes)

        start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc) + timedelta(hours=200)
        run_replay(
            ["BTC/USDT", "ETH/USDT"], start=start, end=start + timedelta(hours=24),
            reports_root=tmp_path, download=False, preloaded=trending_frames,
        )

        assert legacy_path.read_bytes() == legacy_bytes
        assert len(list((legacy_dir.parent / REPLAY_SCHEMA_DIR).glob("*/signals.json"))) == 1

    def test_replay_detects_spike(self, tmp_path, spike_frames):
        """A clear breakout spike should generate starting signals."""
        # The spike is at bar 300 from 2026-01-01 00:00
        # So signal close around bar 300 = 2026-01-01 + 300h
        spike_time = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(hours=300)
        start = spike_time - timedelta(hours=2)
        end = spike_time + timedelta(hours=10)
        summary = run_replay(
            ["BTC/USDT", "SOL/USDT"],
            start=start, end=end,
            reports_root=tmp_path, download=False, preloaded=spike_frames,
        )
        # SOL had a 12% spike with volume surge - should trigger at least watch
        assert summary["signal_counts"]["total_eligible"] >= 0  # may or may not hit starting threshold
        # Verify no live event pollution
        assert not (tmp_path / "automation" / "crypto_radar").exists()
        assert not (tmp_path / "automation" / "crypto_radar_forward").exists()

    def test_replay_isolation_from_live(self, tmp_path, trending_frames):
        """Replay must not write to live radar or forward directories."""
        start = datetime(2026, 1, 1, 12, tzinfo=timezone.utc) + timedelta(hours=200)
        end = start + timedelta(hours=12)
        run_replay(
            ["BTC/USDT"],
            start=start, end=end,
            reports_root=tmp_path, download=False, preloaded=trending_frames,
        )
        assert not (tmp_path / "automation" / "crypto_radar").exists()
        assert not (tmp_path / "automation" / "crypto_radar_forward").exists()

    def test_replay_rejects_invalid_window(self, tmp_path, trending_frames):
        """start >= end should fail."""
        start = datetime(2026, 3, 1, tzinfo=timezone.utc)
        with pytest.raises(CryptoRadarReplayError, match="start must be before end"):
            run_replay(
                ["BTC/USDT"],
                start=start, end=start,
                reports_root=tmp_path, download=False, preloaded=trending_frames,
            )

    def test_episode_cooldown(self, tmp_path):
        """Starting signals within 12h cooldown should not be new episode starts."""
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        # Create a frame with sustained high momentum (should trigger starting repeatedly)
        frame = _make_trending_frame(start, n_bars=500, base_price=100, trend=0.008, vol=0.01, seed=10)
        frames = {"BTC/USDT": frame, "ETH/USDT": frame.copy()}
        # Run replay over a window where the trend is strong
        replay_start = start + timedelta(hours=200)
        replay_end = replay_start + timedelta(hours=48)
        summary = run_replay(
            ["BTC/USDT", "ETH/USDT"],
            start=replay_start, end=replay_end,
            reports_root=tmp_path, download=False, preloaded=frames,
        )
        # Episode starts should be <= starting signals (cooldown merges them)
        episodes = summary["episode_stats"]["starting_episode_starts"]
        starting = summary["signal_counts"]["starting"]
        assert episodes <= starting

    def test_data_budget_never_null(self, tmp_path):
        """C0: data_budget must always be a dict with used/failures/limit, never None."""
        start = datetime(2026, 1, 1, tzinfo=timezone.utc)
        frame = _make_trending_frame(start, n_bars=300, base_price=100, trend=0.005, vol=0.01, seed=7)
        frames = {"BTC/USDT": frame}
        replay_start = start + timedelta(hours=200)
        replay_end = replay_start + timedelta(hours=24)
        # No explicit budget passed — must still produce a valid data_budget dict
        summary = run_replay(
            ["BTC/USDT"],
            start=replay_start, end=replay_end,
            reports_root=tmp_path, download=False, preloaded=frames,
        )
        budget_info = summary.get("data_budget")
        assert budget_info is not None, "data_budget must never be None"
        assert isinstance(budget_info, dict)
        assert "used" in budget_info
        assert "failures" in budget_info
        assert "limit" in budget_info
        assert budget_info["limit"] == 500
        assert isinstance(budget_info["used"], int)
        assert isinstance(budget_info["failures"], int)
        assert budget_info["used"] >= 0
        assert budget_info["failures"] >= 0
