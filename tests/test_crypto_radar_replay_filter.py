"""Tests for crypto_radar_replay_filter module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_filter import (
    FILTER_SCHEMA_VERSION,
    ReplayFilterError,
    _extract_features,
    _matches_conditions,
    generate_filter_markdown,
    parse_filter_spec,
    run_filter_analysis,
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
) -> dict:
    return {
        "symbol": symbol,
        "state": state,
        "score": score,
        "signal_close": signal_close,
        "relative_btc_24h": relative_btc_24h,
        "signal_snapshot": {"volume_ratio": volume_ratio, "close": 50000.0},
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
    """Create replay data with varied conditions for filtering."""
    signals = [
        # btc_sideways (rel_btc between -2% and +2%), high volume
        _make_signal(symbol="BTC/USDT", relative_btc_24h=0.01, volume_ratio=4.5, score=80, net_return_t24=0.02, signal_close="2026-06-01T04:00:00Z"),
        _make_signal(symbol="ETH/USDT", relative_btc_24h=-0.01, volume_ratio=3.5, score=72, net_return_t24=0.01, signal_close="2026-06-02T10:00:00Z"),
        # btc_up (rel_btc > 2%), low volume
        _make_signal(symbol="SOL/USDT", relative_btc_24h=0.05, volume_ratio=1.8, score=88, net_return_t24=-0.02, signal_close="2026-06-03T14:00:00Z"),
        _make_signal(symbol="BTC/USDT", relative_btc_24h=0.03, volume_ratio=2.0, score=76, net_return_t24=-0.01, signal_close="2026-06-04T22:00:00Z"),
        # btc_down (rel_btc < -2%)
        _make_signal(symbol="ETH/USDT", relative_btc_24h=-0.04, volume_ratio=5.0, score=70, net_return_t24=0.03, signal_close="2026-06-05T08:00:00Z"),
        # Non-starting (should be excluded)
        _make_signal(symbol="XRP/USDT", state="watch", net_return_t24=0.05),
    ]
    _write_replay_signals(tmp_path, "run_filter_test", signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests: parse_filter_spec
# ---------------------------------------------------------------------------


class TestParseFilterSpec:
    def test_empty(self):
        assert parse_filter_spec("") == {}
        assert parse_filter_spec("  ") == {}

    def test_equality(self):
        result = parse_filter_spec("regime=btc_sideways")
        assert result == {"regime": {"eq": "btc_sideways"}}

    def test_gte(self):
        result = parse_filter_spec("volume_ratio>=3.0")
        assert result == {"volume_ratio": {"gte": 3.0}}

    def test_lte(self):
        result = parse_filter_spec("score<=85")
        assert result == {"score": {"lte": 85}}

    def test_multiple_conditions(self):
        result = parse_filter_spec("regime=btc_sideways,volume_ratio>=3.0,score>=70")
        assert result["regime"] == {"eq": "btc_sideways"}
        assert result["volume_ratio"] == {"gte": 3.0}
        assert result["score"] == {"gte": 70}

    def test_integer_value(self):
        result = parse_filter_spec("utc_hour>=4")
        assert result["utc_hour"] == {"gte": 4}

    def test_invalid_part(self):
        with pytest.raises(ReplayFilterError):
            parse_filter_spec("invalid_no_operator")


# ---------------------------------------------------------------------------
# Tests: _extract_features
# ---------------------------------------------------------------------------


class TestExtractFeatures:
    def test_basic(self):
        sig = _make_signal(relative_btc_24h=0.01, volume_ratio=3.5, score=80, signal_close="2026-06-01T04:00:00Z")
        features = _extract_features(sig)
        assert features["regime"] == "btc_sideways"
        assert features["volume_ratio"] == 3.5
        assert features["score"] == 80.0
        assert features["utc_hour"] == 4
        assert features["symbol"] == "BTC/USDT"

    def test_btc_up(self):
        sig = _make_signal(relative_btc_24h=0.05)
        assert _extract_features(sig)["regime"] == "btc_up"

    def test_btc_down(self):
        sig = _make_signal(relative_btc_24h=-0.03)
        assert _extract_features(sig)["regime"] == "btc_down"


# ---------------------------------------------------------------------------
# Tests: _matches_conditions
# ---------------------------------------------------------------------------


class TestMatchesConditions:
    def test_regime_match(self):
        features = {"regime": "btc_sideways", "volume_ratio": 3.0, "score": 75, "symbol": "BTC/USDT", "utc_hour": 10}
        assert _matches_conditions(features, {"regime": {"eq": "btc_sideways"}}) is True
        assert _matches_conditions(features, {"regime": {"eq": "btc_up"}}) is False

    def test_gte_match(self):
        features = {"regime": "btc_sideways", "volume_ratio": 4.0, "score": 75, "symbol": "BTC/USDT", "utc_hour": 10}
        assert _matches_conditions(features, {"volume_ratio": {"gte": 3.0}}) is True
        assert _matches_conditions(features, {"volume_ratio": {"gte": 5.0}}) is False

    def test_lte_match(self):
        features = {"regime": "btc_sideways", "volume_ratio": 3.0, "score": 75, "symbol": "BTC/USDT", "utc_hour": 10}
        assert _matches_conditions(features, {"score": {"lte": 80}}) is True
        assert _matches_conditions(features, {"score": {"lte": 70}}) is False

    def test_combined_conditions(self):
        features = {"regime": "btc_sideways", "volume_ratio": 4.0, "score": 80, "symbol": "BTC/USDT", "utc_hour": 4}
        conditions = {"regime": {"eq": "btc_sideways"}, "volume_ratio": {"gte": 3.0}, "utc_hour": {"gte": 2}}
        assert _matches_conditions(features, conditions) is True

    def test_min_n_ignored(self):
        features = {"regime": "btc_sideways", "volume_ratio": 3.0, "score": 75, "symbol": "BTC/USDT", "utc_hour": 10}
        assert _matches_conditions(features, {"min_n": {"eq": 20}}) is True


# ---------------------------------------------------------------------------
# Tests: run_filter_analysis
# ---------------------------------------------------------------------------


class TestRunFilterAnalysis:
    def test_no_data(self, tmp_path):
        result = run_filter_analysis(filter_spec="regime=btc_sideways", reports_root=tmp_path)
        assert result["status"] == "no_data"

    def test_basic_filter(self, replay_root):
        result = run_filter_analysis(filter_spec="regime=btc_sideways", reports_root=replay_root)
        assert result["status"] == "ok"
        assert result["schema_version"] == FILTER_SCHEMA_VERSION
        assert result["full_sample"]["n"] == 5
        assert result["filtered_subset"]["n"] == 2
        assert result["observation_only"] is True

    def test_volume_filter(self, replay_root):
        result = run_filter_analysis(filter_spec="volume_ratio>=4.0", reports_root=replay_root)
        # Signals with volume >= 4: BTC(4.5), ETH(5.0) = 2
        assert result["filtered_subset"]["n"] == 2

    def test_combined_filter(self, replay_root):
        result = run_filter_analysis(
            filter_spec="regime=btc_sideways,volume_ratio>=3.0",
            reports_root=replay_root,
        )
        # btc_sideways AND volume>=3: BTC(4.5, sideways), ETH(3.5, sideways) = 2
        assert result["filtered_subset"]["n"] == 2

    def test_no_matches(self, replay_root):
        result = run_filter_analysis(filter_spec="symbol=DOGE/USDT", reports_root=replay_root)
        assert result["filtered_subset"]["n"] == 0
        assert result["filtered_subset"]["mean"] is None

    def test_delta_mean(self, replay_root):
        result = run_filter_analysis(filter_spec="regime=btc_sideways", reports_root=replay_root)
        # sideways returns: 0.02, 0.01 → mean=0.015
        # full returns: 0.02, 0.01, -0.02, -0.01, 0.03 → mean=0.006
        assert result["delta_mean_vs_full"] is not None
        assert result["delta_mean_vs_full"] > 0

    def test_selection_rate(self, replay_root):
        result = run_filter_analysis(filter_spec="regime=btc_sideways", reports_root=replay_root)
        assert result["selection_rate"] == pytest.approx(2 / 5)

    def test_deterministic_hash(self, replay_root):
        r1 = run_filter_analysis(filter_spec="regime=btc_sideways", reports_root=replay_root)
        r2 = run_filter_analysis(filter_spec="regime=btc_sideways", reports_root=replay_root)
        assert r1["filter_sha256"] == r2["filter_sha256"]


# ---------------------------------------------------------------------------
# Tests: generate_filter_markdown
# ---------------------------------------------------------------------------


class TestGenerateFilterMarkdown:
    def test_no_data(self, tmp_path):
        md = generate_filter_markdown(filter_spec="regime=btc_sideways", reports_root=tmp_path)
        assert "无可用回放数据" in md

    def test_contains_title(self, replay_root):
        md = generate_filter_markdown(filter_spec="regime=btc_sideways", reports_root=replay_root)
        assert "## Crypto 雷达 v1 条件筛选分析" in md

    def test_contains_filter_spec(self, replay_root):
        md = generate_filter_markdown(filter_spec="volume_ratio>=4.0", reports_root=replay_root)
        assert "volume_ratio>=4.0" in md

    def test_contains_comparison_table(self, replay_root):
        md = generate_filter_markdown(filter_spec="regime=btc_sideways", reports_root=replay_root)
        assert "| 指标 | 全样本 | 筛选子集 | 差异 |" in md

    def test_contains_caveats(self, replay_root):
        md = generate_filter_markdown(filter_spec="regime=btc_sideways", reports_root=replay_root)
        assert "### 局限" in md

    def test_contains_sha_footer(self, replay_root):
        md = generate_filter_markdown(filter_spec="regime=btc_sideways", reports_root=replay_root)
        assert "filter_sha256:" in md

    def test_insufficient_sample_warning(self, replay_root):
        # Only 2 signals match, below default min_n=20
        md = generate_filter_markdown(filter_spec="regime=btc_sideways", reports_root=replay_root)
        assert "样本量不足" in md
