"""Tests for crypto_radar_replay_analysis module."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_analysis import (
    ANALYSIS_SCHEMA_VERSION,
    BTC_TREND_THRESHOLD,
    ReplayAnalysisError,
    _breakdown,
    _filter_starting,
    _iid_interval_direction,
    _stats,
    classify_regime,
    generate_markdown_report,
    generate_research_summary,
    load_replay_signals,
    run_analysis,
)
from quantbox.market.crypto_radar_replay import (
    REPLAY_SCHEMA_DIR,
    REPLAY_SCHEMA_VERSION,
    SETTLEMENT_SEMANTICS_ID,
    _sha256_payload,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _make_signal(
    symbol: str = "BTC/USDT",
    state: str = "starting",
    score: float = 75.0,
    signal_close: str = "2026-06-15T12:00:00Z",
    relative_btc_24h: float = 0.03,
    volume_ratio: float = 2.5,
    net_return_t24: float = 0.01,
    net_return_t1: float = 0.002,
    is_episode_start: bool = True,
) -> dict:
    return {
        "symbol": symbol,
        "state": state,
        "score": score,
        "signal_close": signal_close,
        "relative_btc_24h": relative_btc_24h,
        "is_episode_start": is_episode_start,
        "signal_snapshot": {"volume_ratio": volume_ratio, "close": 50000.0},
        "score_components": {"trend": 25, "volume": 20, "volatility_release": 15, "relative_strength": 15, "risk_penalty": 0},
        "outcomes": {
            "T+1h": {"net_return": net_return_t1, "gross_return": net_return_t1 + 0.002, "observed_bars": 1, "expected_bars": 1},
            "T+24h": {"net_return": net_return_t24, "gross_return": net_return_t24 + 0.002, "observed_bars": 24, "expected_bars": 24},
        },
    }


def _write_replay_signals(
    root: Path,
    run_id: str,
    signals: list[dict],
    *,
    config_sha256: str = "c" * 64,
    window_start: str | None = None,
    window_end: str | None = None,
    schema_version: int = REPLAY_SCHEMA_VERSION,
) -> None:
    run_dir = root / "automation" / "crypto_radar_replay" / REPLAY_SCHEMA_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    timestamps = sorted(
        datetime.fromisoformat(str(s["signal_close"]).replace("Z", "+00:00"))
        for s in signals if s.get("signal_close")
    )
    start = window_start or timestamps[0].astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    end = window_end or (timestamps[-1] + timedelta(hours=1)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    payload = {
        "schema_version": schema_version,
        "source": "historical_replay",
        "settlement_semantics": SETTLEMENT_SEMANTICS_ID,
        "run_id": run_id,
        "config_sha256": config_sha256,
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
def replay_root(tmp_path):
    """Create a temp replay root with sample data."""
    signals = [
        _make_signal(symbol="BTC/USDT", relative_btc_24h=0.03, net_return_t24=0.02, score=80, volume_ratio=3.0, signal_close="2026-06-15T10:00:00Z"),
        _make_signal(symbol="ETH/USDT", relative_btc_24h=-0.03, net_return_t24=-0.01, score=72, volume_ratio=2.0, signal_close="2026-06-15T14:00:00Z"),
        _make_signal(symbol="SOL/USDT", relative_btc_24h=0.01, net_return_t24=0.005, score=76, volume_ratio=4.5, signal_close="2026-06-16T08:00:00Z"),
        _make_signal(symbol="BTC/USDT", relative_btc_24h=0.05, net_return_t24=0.03, score=88, volume_ratio=5.0, signal_close="2026-06-16T22:00:00Z"),
        # Non-starting signal (should be filtered out)
        _make_signal(symbol="XRP/USDT", state="watch", net_return_t24=0.01),
        # Starting but no T+24 outcome (should be filtered out)
        {"symbol": "DOGE/USDT", "state": "starting", "score": 71, "signal_close": "2026-06-17T00:00:00Z", "outcomes": {}},
    ]
    _write_replay_signals(tmp_path, "20260601T00Z_20260701T00Z", signals)
    return tmp_path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestClassifyRegime:
    def test_btc_up(self):
        assert classify_regime(0.03) == "btc_up"
        assert classify_regime(BTC_TREND_THRESHOLD + 0.001) == "btc_up"

    def test_btc_down(self):
        assert classify_regime(-0.03) == "btc_down"
        assert classify_regime(-BTC_TREND_THRESHOLD - 0.001) == "btc_down"

    def test_btc_sideways(self):
        assert classify_regime(0.0) == "btc_sideways"
        assert classify_regime(0.01) == "btc_sideways"
        assert classify_regime(-0.01) == "btc_sideways"
        assert classify_regime(BTC_TREND_THRESHOLD) == "btc_sideways"

    def test_none(self):
        assert classify_regime(None) == "unknown"


class TestStats:
    def test_empty(self):
        assert _stats([]) == {"n": 0}

    def test_single(self):
        s = _stats([0.05])
        assert s["n"] == 1
        assert s["mean"] == 0.05
        assert s["positive_ratio"] == 1.0

    def test_multiple(self):
        s = _stats([0.01, -0.02, 0.03, -0.01])
        assert s["n"] == 4
        assert s["positive_ratio"] == 0.5
        assert abs(s["mean"] - 0.0025) < 1e-6
        assert s["min"] == -0.02
        assert s["max"] == 0.03


class TestFilterStarting:
    def test_filters_correctly(self):
        signals = [
            _make_signal(state="starting", net_return_t24=0.01),
            _make_signal(state="watch", net_return_t24=0.02),
            {"symbol": "X/USDT", "state": "starting", "outcomes": {}},
        ]
        result = _filter_starting(signals)
        assert len(result) == 1
        assert result[0]["symbol"] == "BTC/USDT"


class TestLoadReplaySignals:
    def test_loads_from_directory(self, replay_root):
        signals = load_replay_signals(replay_root)
        assert len(signals) == 6  # all signals including watch

    def test_empty_directory(self, tmp_path):
        signals = load_replay_signals(tmp_path)
        assert signals == []

    def test_ignores_non_replay_source(self, tmp_path):
        # Any signals artifact outside the v2 namespace is not silently trusted.
        run_dir = tmp_path / "automation" / "crypto_radar_replay" / "test"
        run_dir.mkdir(parents=True)
        payload = {"source": "live", "signals": [_make_signal()]}
        (run_dir / "signals.json").write_text(json.dumps(payload))
        with pytest.raises(ReplayAnalysisError, match="legacy replay v1 artifacts are invalidated"):
            load_replay_signals(tmp_path)

    def test_legacy_v1_only_is_explicitly_invalidated(self, tmp_path):
        run_dir = tmp_path / "automation" / "crypto_radar_replay" / "legacy_run"
        run_dir.mkdir(parents=True)
        payload = {
            "schema_version": 1,
            "source": "historical_replay",
            "signals": [_make_signal()],
        }
        (run_dir / "signals.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ReplayAnalysisError, match="legacy replay v1 artifacts are invalidated"):
            load_replay_signals(tmp_path)

    def test_valid_v2_is_isolated_from_coexisting_legacy_v1(self, tmp_path):
        legacy_dir = tmp_path / "automation" / "crypto_radar_replay" / "legacy_run"
        legacy_dir.mkdir(parents=True)
        legacy_payload = {
            "schema_version": 1,
            "source": "historical_replay",
            "signals": [_make_signal(symbol="LEGACY/USDT")],
        }
        (legacy_dir / "signals.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
        _write_replay_signals(tmp_path, "valid_v2", [_make_signal(symbol="V2/USDT")])
        signals = load_replay_signals(tmp_path)
        assert [signal["symbol"] for signal in signals] == ["V2/USDT"]

    def test_rejects_old_schema_inside_v2_namespace(self, tmp_path):
        _write_replay_signals(
            tmp_path, "legacy_in_v2", [_make_signal()], schema_version=1,
        )
        with pytest.raises(ReplayAnalysisError, match="unsupported replay schema"):
            load_replay_signals(tmp_path)

    def test_rejects_malformed_config_hash(self, tmp_path):
        _write_replay_signals(
            tmp_path, "bad_config", [_make_signal()], config_sha256="not-a-sha",
        )
        with pytest.raises(ReplayAnalysisError, match="config hash must be 64 lowercase hex"):
            load_replay_signals(tmp_path)

    def test_rejects_duplicate_signal_key(self, tmp_path):
        signal = _make_signal()
        _write_replay_signals(tmp_path, "duplicates", [signal, dict(signal)])
        with pytest.raises(ReplayAnalysisError, match="duplicate replay signal key"):
            load_replay_signals(tmp_path)

    def test_rejects_duplicate_signal_key_with_equivalent_utc_spelling(self, tmp_path):
        first = _make_signal(signal_close="2026-06-15T12:00:00Z")
        second = _make_signal(signal_close="2026-06-15T12:00:00+00:00")
        _write_replay_signals(tmp_path, "canonical_duplicates", [first, second])
        with pytest.raises(ReplayAnalysisError, match="duplicate replay signal key"):
            load_replay_signals(tmp_path)

    def test_rejects_tampered_artifact_hash(self, tmp_path):
        _write_replay_signals(tmp_path, "tampered", [_make_signal()])
        path = (
            tmp_path / "automation" / "crypto_radar_replay" /
            REPLAY_SCHEMA_DIR / "tampered" / "signals.json"
        )
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["signals"][0]["score"] = 999
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ReplayAnalysisError, match="artifact hash mismatch"):
            load_replay_signals(tmp_path)

    def test_rejects_signals_only_partial_run(self, tmp_path):
        _write_replay_signals(tmp_path, "signals_only", [_make_signal()])
        run_dir = (
            tmp_path / "automation" / "crypto_radar_replay" /
            REPLAY_SCHEMA_DIR / "signals_only"
        )
        (run_dir / "summary.json").unlink()
        with pytest.raises(ReplayAnalysisError, match="partial replay run"):
            load_replay_signals(tmp_path)

    def test_rejects_summary_only_partial_run(self, tmp_path):
        _write_replay_signals(tmp_path, "summary_only", [_make_signal()])
        run_dir = (
            tmp_path / "automation" / "crypto_radar_replay" /
            REPLAY_SCHEMA_DIR / "summary_only"
        )
        (run_dir / "signals.json").unlink()
        with pytest.raises(ReplayAnalysisError, match="partial replay run"):
            load_replay_signals(tmp_path)

    def test_rejects_summary_cross_binding_mismatch(self, tmp_path):
        _write_replay_signals(tmp_path, "wrong_binding", [_make_signal()])
        path = (
            tmp_path / "automation" / "crypto_radar_replay" /
            REPLAY_SCHEMA_DIR / "wrong_binding" / "summary.json"
        )
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["config_sha256"] = "d" * 64
        summary["replay_sha256"] = _sha256_payload({
            key: value for key, value in summary.items()
            if key not in {"replay_sha256", "generated_at"}
        })
        path.write_text(json.dumps(summary), encoding="utf-8")
        with pytest.raises(ReplayAnalysisError, match="summary/signals binding mismatch"):
            load_replay_signals(tmp_path)

    def test_rejects_tampered_summary_hash(self, tmp_path):
        _write_replay_signals(tmp_path, "tampered_summary", [_make_signal()])
        path = (
            tmp_path / "automation" / "crypto_radar_replay" /
            REPLAY_SCHEMA_DIR / "tampered_summary" / "summary.json"
        )
        summary = json.loads(path.read_text(encoding="utf-8"))
        summary["signals_sha256"] = "f" * 64
        path.write_text(json.dumps(summary), encoding="utf-8")
        with pytest.raises(ReplayAnalysisError, match="summary hash mismatch"):
            load_replay_signals(tmp_path)


class TestRunAnalysis:
    def test_no_data(self, tmp_path):
        result = run_analysis(reports_root=tmp_path)
        assert result["status"] == "no_data"
        assert result["eligible_for_formal_judgment"] is False

    def test_basic_analysis(self, replay_root):
        result = run_analysis(reports_root=replay_root)
        assert result["schema_version"] == ANALYSIS_SCHEMA_VERSION
        assert result["source"] == "replay_analysis"
        assert result["eligible_for_formal_judgment"] is False
        assert result["observation_only"] is True
        # 4 starting signals with mature T+24 (watch and no-outcome filtered)
        assert result["starting_with_mature_t24"] == 4
        assert result["episode_starts"] == 4
        assert "analysis_sha256" in result

    def test_overall_stats(self, replay_root):
        result = run_analysis(reports_root=replay_root)
        t24 = result["overall"]["T+24h"]
        assert t24["n"] == 4
        # Returns: 0.02, -0.01, 0.005, 0.03 → mean = 0.01125
        assert abs(t24["mean"] - 0.01125) < 1e-6
        assert t24["positive_ratio"] == 0.75

    def test_regime_breakdown(self, replay_root):
        result = run_analysis(reports_root=replay_root)
        regimes = result["breakdowns_t24"]["by_regime"]
        # BTC up: relative_btc > 0.02 → signals with 0.03, 0.05 (2 signals)
        assert "btc_up" in regimes
        assert regimes["btc_up"]["n"] == 2
        # BTC down: relative_btc < -0.02 → signal with -0.03 (1 signal)
        assert "btc_down" in regimes
        assert regimes["btc_down"]["n"] == 1
        # Sideways: 0.01 (1 signal)
        assert "btc_sideways" in regimes
        assert regimes["btc_sideways"]["n"] == 1

    def test_symbol_breakdown(self, replay_root):
        result = run_analysis(reports_root=replay_root)
        symbols = result["breakdowns_t24"]["by_symbol"]
        assert "BTC/USDT" in symbols
        assert symbols["BTC/USDT"]["n"] == 2
        assert "ETH/USDT" in symbols
        assert symbols["ETH/USDT"]["n"] == 1

    def test_score_breakdown(self, replay_root):
        result = run_analysis(reports_root=replay_root)
        scores = result["breakdowns_t24"]["by_score_bucket"]
        # Scores: 80 (75-85), 72 (70-75), 76 (75-85), 88 (85+)
        assert "75-85" in scores
        assert scores["75-85"]["n"] == 2
        assert "85+" in scores
        assert scores["85+"]["n"] == 1
        assert "70-75" in scores
        assert scores["70-75"]["n"] == 1

    def test_volume_breakdown(self, replay_root):
        result = run_analysis(reports_root=replay_root)
        vols = result["breakdowns_t24"]["by_volume_ratio"]
        # Ratios: 3.0 (2.5-4x), 2.0 (1.5-2.5x), 4.5 (4x+), 5.0 (4x+)
        assert "4x+" in vols
        assert vols["4x+"]["n"] == 2
        assert "2.5-4x" in vols
        assert vols["2.5-4x"]["n"] == 1

    def test_hour_breakdown(self, replay_root):
        result = run_analysis(reports_root=replay_root)
        hours = result["breakdowns_t24"]["by_utc_hour"]
        # Hours: 10, 14, 08, 22
        assert "10" in hours
        assert "14" in hours
        assert "08" in hours
        assert "22" in hours

    def test_deterministic_hash(self, replay_root):
        r1 = run_analysis(reports_root=replay_root)
        r2 = run_analysis(reports_root=replay_root)
        assert r1["analysis_sha256"] == r2["analysis_sha256"]

    def test_multiple_runs(self, tmp_path):
        """Analysis aggregates across multiple replay runs."""
        signals_a = [_make_signal(symbol="BTC/USDT", net_return_t24=0.01)]
        signals_b = [_make_signal(
            symbol="ETH/USDT", net_return_t24=-0.02,
            signal_close="2026-06-16T12:00:00Z",
        )]
        _write_replay_signals(tmp_path, "run_a", signals_a)
        _write_replay_signals(tmp_path, "run_b", signals_b)
        result = run_analysis(reports_root=tmp_path)
        assert result["starting_with_mature_t24"] == 2
        assert len(result["run_ids"]) == 2

    def test_rejects_mixed_configs(self, tmp_path):
        _write_replay_signals(
            tmp_path, "run_a", [_make_signal()], config_sha256="a" * 64,
        )
        _write_replay_signals(
            tmp_path, "run_b",
            [_make_signal(signal_close="2026-06-16T12:00:00Z")],
            config_sha256="b" * 64,
        )
        with pytest.raises(ReplayAnalysisError, match="mixed replay configs"):
            load_replay_signals(tmp_path)

    def test_rejects_overlapping_runs(self, tmp_path):
        _write_replay_signals(
            tmp_path, "run_a", [_make_signal(signal_close="2026-06-15T12:00:00Z")],
            window_start="2026-06-15T00:00:00Z", window_end="2026-06-16T00:00:00Z",
        )
        _write_replay_signals(
            tmp_path, "run_b", [_make_signal(signal_close="2026-06-15T18:00:00Z")],
            window_start="2026-06-15T18:00:00Z", window_end="2026-06-16T18:00:00Z",
        )
        with pytest.raises(ReplayAnalysisError, match="overlapping replay windows"):
            load_replay_signals(tmp_path)


class TestIsSignificant:
    def test_insufficient_sample(self):
        assert _iid_interval_direction({"n": 10, "ci_95_lower": 0.01, "ci_95_upper": 0.05}) == "insufficient_sample"

    def test_iid_descriptive_positive(self):
        assert _iid_interval_direction({"n": 30, "ci_95_lower": 0.001, "ci_95_upper": 0.05}) == "iid_descriptive_positive"

    def test_iid_descriptive_negative(self):
        assert _iid_interval_direction({"n": 30, "ci_95_lower": -0.05, "ci_95_upper": -0.001}) == "iid_descriptive_negative"

    def test_inconclusive(self):
        assert _iid_interval_direction({"n": 30, "ci_95_lower": -0.01, "ci_95_upper": 0.01}) == "inconclusive"


class TestGenerateResearchSummary:
    def test_no_data(self, tmp_path):
        result = generate_research_summary(reports_root=tmp_path)
        assert result["status"] == "no_data"
        assert result["eligible_for_formal_judgment"] is False

    def test_basic_summary(self, replay_root):
        result = generate_research_summary(reports_root=replay_root)
        assert result["source"] == "replay_research_summary"
        assert result["eligible_for_formal_judgment"] is False
        assert result["observation_only"] is True
        assert "verdict" in result
        assert "overall_t24" in result
        assert "v2_design_observations" in result
        assert "caveats" in result
        assert "summary_sha256" in result
        assert result["sample_size"] == 4

    def test_verdict_with_positive_data(self, replay_root):
        # replay_root has mean=0.01125 with n=4, CI will be wide → inconclusive
        result = generate_research_summary(reports_root=replay_root)
        assert result["verdict"] == "inconclusive_overall"

    def test_clustered_iid_significance_remains_descriptive(self, tmp_path):
        base = datetime(2026, 6, 1, tzinfo=timezone.utc)
        signals = [
            _make_signal(
                signal_close=(base + timedelta(hours=i)).isoformat().replace("+00:00", "Z"),
                net_return_t24=-0.01,
            )
            for i in range(30)
        ]
        _write_replay_signals(tmp_path, "clustered_negative", signals)

        result = generate_research_summary(reports_root=tmp_path)

        assert result["overall_t24"]["iid_interval_direction"] == "iid_descriptive_negative"
        assert result["verdict"] == "descriptive_negative_direction"
        assert "iid_interval_is_descriptive_not_formal_due_to_clustered_signals" in result["caveats"]
        assert "formal_judgment_requires_frozen_forward_cluster_protocol" in result["caveats"]

    def test_findings_structure(self, replay_root):
        result = generate_research_summary(reports_root=replay_root)
        findings = result["all_findings"]
        assert len(findings) > 0
        for f in findings:
            assert "dimension" in f
            assert "bucket" in f
            assert "iid_interval_direction" in f
            assert "n" in f

    def test_deterministic_hash(self, replay_root):
        r1 = generate_research_summary(reports_root=replay_root)
        r2 = generate_research_summary(reports_root=replay_root)
        assert r1["summary_sha256"] == r2["summary_sha256"]


class TestGenerateMarkdownReport:
    def test_no_data(self, tmp_path):
        md = generate_markdown_report(reports_root=tmp_path)
        assert "无可用回放数据" in md

    def test_contains_title(self, replay_root):
        md = generate_markdown_report(reports_root=replay_root)
        assert "## Crypto 雷达 v1 历史回放研究报告" in md

    def test_contains_verdict(self, replay_root):
        md = generate_markdown_report(reports_root=replay_root)
        assert "### 结论" in md

    def test_contains_breakdown_tables(self, replay_root):
        md = generate_markdown_report(reports_root=replay_root)
        assert "| 条件 | n | 均值 |" in md

    def test_contains_methodology(self, replay_root):
        md = generate_markdown_report(reports_root=replay_root)
        assert "### 方法论与局限" in md
        assert "不构成交易建议" in md

    def test_contains_v2_observations(self, replay_root):
        md = generate_markdown_report(reports_root=replay_root)
        assert "### v2 设计方向观察" in md

    def test_contains_sha_footer(self, replay_root):
        md = generate_markdown_report(reports_root=replay_root)
        assert "report_sha256:" in md

    def test_deterministic(self, replay_root):
        md1 = generate_markdown_report(reports_root=replay_root)
        md2 = generate_markdown_report(reports_root=replay_root)
        # generated_at timestamp differs by microseconds; compare sha footer instead
        sha1 = [l for l in md1.splitlines() if "report_sha256:" in l]
        sha2 = [l for l in md2.splitlines() if "report_sha256:" in l]
        assert sha1 == sha2
        # Also verify structure is identical (excluding timestamp line)
        strip_ts = lambda s: "\n".join(l for l in s.splitlines() if "生成时间" not in l)
        assert strip_ts(md1) == strip_ts(md2)
