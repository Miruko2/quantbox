"""Tests for crypto_radar_replay_v2_brief module."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from quantbox.market.crypto_radar_replay_v2_brief import (
    V2_BRIEF_SCHEMA_VERSION,
    generate_v2_brief_markdown,
    generate_v2_design_brief,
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
    relative_btc_24h: float = 0.03,
    volume_ratio: float = 2.5,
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
        "relative_btc_24h": relative_btc_24h,
        "is_episode_start": True,
        "signal_snapshot": {"volume_ratio": volume_ratio, "close": 50000.0},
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
    """Create a temp replay root with 20 signals for v2 brief testing."""
    signals = []
    for i in range(20):
        vol_component = 10.0 + i * 2.0
        trend_component = 30.0 - i * 1.0
        ret = -0.02 + i * 0.003
        signals.append(_make_signal(
            symbol=f"SYM{i % 5}/USDT",
            score=vol_component + trend_component + 15.0 + 10.0,
            signal_close=f"2026-06-{10 + i:02d}T12:00:00Z",
            net_return_t24=ret,
            relative_btc_24h=0.01 * (i % 3 - 1),
            volume_ratio=1.5 + i * 0.3,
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
    return tmp_path


@pytest.fixture
def small_root(tmp_path):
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
# Tests: generate_v2_design_brief
# ---------------------------------------------------------------------------


class TestGenerateV2DesignBrief:
    def test_no_data(self, empty_root):
        result = generate_v2_design_brief(reports_root=empty_root)
        assert result["status"] == "no_data"
        assert result["n_signals"] == 0

    def test_insufficient_sample(self, small_root):
        result = generate_v2_design_brief(reports_root=small_root)
        assert result["status"] == "insufficient_sample"

    def test_full_brief(self, replay_root):
        result = generate_v2_design_brief(reports_root=replay_root)
        assert result["status"] == "ok"
        assert result["schema_version"] == V2_BRIEF_SCHEMA_VERSION
        assert result["n_signals"] == 20
        assert "findings" in result
        assert "recommendations" in result
        assert "open_questions" in result
        assert "module_hashes" in result
        assert "v2_brief_sha256" in result

    def test_findings_not_empty(self, replay_root):
        result = generate_v2_design_brief(reports_root=replay_root)
        assert len(result["findings"]) > 0

    def test_findings_have_required_fields(self, replay_root):
        result = generate_v2_design_brief(reports_root=replay_root)
        for f in result["findings"]:
            assert "category" in f
            assert "finding" in f
            assert "confidence" in f

    def test_recommendations_structure(self, replay_root):
        result = generate_v2_design_brief(reports_root=replay_root)
        recs = result["recommendations"]
        assert len(recs) > 0
        for r in recs:
            assert "id" in r
            assert "priority" in r
            assert "title" in r
            assert "rationale" in r
            assert "evidence" in r
            assert "risk" in r

    def test_open_questions_present(self, replay_root):
        result = generate_v2_design_brief(reports_root=replay_root)
        assert len(result["open_questions"]) >= 3

    def test_module_hashes_present(self, replay_root):
        result = generate_v2_design_brief(reports_root=replay_root)
        hashes = result["module_hashes"]
        assert "summary" in hashes
        assert "features" in hashes
        assert "ablation" in hashes
        assert "overlap" in hashes
        assert "trend" in hashes

    def test_deterministic_hash(self, replay_root):
        r1 = generate_v2_design_brief(reports_root=replay_root)
        r2 = generate_v2_design_brief(reports_root=replay_root)
        assert r1["v2_brief_sha256"] == r2["v2_brief_sha256"]

    def test_critical_recommendation_for_negative_verdict(self, replay_root):
        # With mostly negative returns, should have a critical recommendation
        result = generate_v2_design_brief(reports_root=replay_root)
        recs = result["recommendations"]
        priorities = [r["priority"] for r in recs]
        # At least one high or critical recommendation expected
        assert "critical" in priorities or "high" in priorities


# ---------------------------------------------------------------------------
# Tests: generate_v2_brief_markdown
# ---------------------------------------------------------------------------


class TestGenerateV2BriefMarkdown:
    def test_no_data(self, empty_root):
        md = generate_v2_brief_markdown(reports_root=empty_root)
        assert "no_data" in md
        assert "v2 设计简报" in md

    def test_insufficient(self, small_root):
        md = generate_v2_brief_markdown(reports_root=small_root)
        assert "insufficient_sample" in md

    def test_full_report_structure(self, replay_root):
        md = generate_v2_brief_markdown(reports_root=replay_root)
        assert "# Crypto 雷达 v2 设计简报" in md
        assert "## 一句话结论" in md
        assert "## 核心发现" in md
        assert "## 设计建议" in md
        assert "## 待解答问题" in md
        assert "## 方法论说明" in md

    def test_contains_disclaimer(self, replay_root):
        md = generate_v2_brief_markdown(reports_root=replay_root)
        assert "不构成参数选择或交易建议" in md

    def test_contains_hash(self, replay_root):
        md = generate_v2_brief_markdown(reports_root=replay_root)
        assert "校验哈希" in md

    def test_contains_recommendation_ids(self, replay_root):
        md = generate_v2_brief_markdown(reports_root=replay_root)
        # Should have at least R1 or R2
        assert "R1" in md or "R2" in md or "R4" in md
