from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from quantbox.market.crypto_radar_forward import load_forward_config
from quantbox.market.crypto_radar_forward_analysis import (
    CryptoRadarForwardAnalysisError,
    _holm_adjust,
    build_forward_analysis,
    load_analysis_protocol,
)


UTC = timezone.utc
START = datetime(2026, 7, 1, 0, tzinfo=UTC)


def _event(i: int, *, state: str = "starting", same_close: bool = False) -> dict:
    close = START if same_close else START + timedelta(days=i)
    return {
        "event_id": f"{i + 1:064x}",
        "state": state,
        "signal_close": close.isoformat().replace("+00:00", "Z"),
        "next_bar_open_time": close.isoformat().replace("+00:00", "Z"),
        "episode": {
            "is_starting_episode_start": state == "starting",
            "episode_id": f"episode-{i}",
        },
    }


def _outcome(event: dict, *, horizon: int = 24, relative: float = 0.01,
             net: float = 0.008, status: str = "mature") -> dict:
    return {
        "event_id": event["event_id"],
        "state": event["state"],
        "signal_close": event["signal_close"],
        "horizon_hours": horizon,
        "status": status,
        "metrics": {"net_return": net} if status == "mature" else None,
        "benchmark": {"relative_btc_return": relative} if status == "mature" else {},
    }


def _summary(*, reliable: bool = True) -> dict:
    _, forward_sha = load_forward_config()
    return {
        "forward_config_sha256": forward_sha,
        "summary_sha256": "s" * 64,
        "source_artifacts": {
            "event_set_sha256": "e" * 64,
            "outcome_set_sha256": "o" * 64,
        },
        "reliability": {
            "status": "healthy" if reliable else "failed",
            "artifact_count_consistent": reliable,
            "overdue_pending": 0 if reliable else 2,
        },
    }


def _build(events: list[dict], outcomes: list[dict], *, reliable: bool = True) -> dict:
    protocol, protocol_sha = load_analysis_protocol()
    return build_forward_analysis(
        events,
        outcomes,
        forward_summary=_summary(reliable=reliable),
        protocol=protocol,
        protocol_sha256=protocol_sha,
        now=START + timedelta(days=45),
    )


def test_analysis_protocol_is_separate_frozen_and_discloses_prior_evidence():
    protocol, digest = load_analysis_protocol()
    _, forward_sha = load_forward_config()
    assert protocol["source_forward_config_sha256"] == forward_sha
    assert protocol["primary"]["population"] == "starting_episode_starts"
    assert protocol["primary"]["horizon_hours"] == 24
    assert protocol["primary"]["independent_unit"] == "signal_close_cluster"
    assert protocol["readiness"]["min_starting_episode_starts"] == 30
    assert protocol["readiness"]["min_primary_signal_clusters"] == 20
    assert protocol["evidence_disclosure"]["watch_t1_outcomes_observed_before_lock"] == 20
    assert protocol["secondary"]["promotion_eligible"] is False
    assert len(digest) == 64


def test_protocol_missing_field_or_wrong_forward_binding_fails_closed(tmp_path):
    protocol, _ = load_analysis_protocol()
    protocol.pop("decision")
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(CryptoRadarForwardAnalysisError, match="missing fields"):
        load_analysis_protocol(path)
    protocol, _ = load_analysis_protocol()
    protocol["source_forward_config_sha256"] = "0" * 64
    path.write_text(json.dumps(protocol), encoding="utf-8")
    with pytest.raises(CryptoRadarForwardAnalysisError, match="forward config binding"):
        load_analysis_protocol(path)


def test_watch_events_never_satisfy_starting_readiness():
    events = [_event(i, state="watch") for i in range(60)]
    outcomes = [_outcome(event) for event in events]
    analysis = _build(events, outcomes)
    assert analysis["decision"] == "inconclusive_not_ready"
    assert analysis["readiness"]["starting_episode_starts"] == 0
    assert analysis["primary_result"] is None
    assert analysis["alpha_validated"] is False


def test_same_timestamp_is_one_independent_cluster_and_stays_not_ready():
    events = [_event(i, same_close=True) for i in range(30)]
    outcomes = [_outcome(event) for event in events]
    analysis = _build(events, outcomes)
    assert analysis["readiness"]["starting_episode_starts"] == 30
    assert analysis["readiness"]["mature_primary_outcomes"] == 30
    assert analysis["readiness"]["primary_signal_clusters"] == 1
    assert "primary_signal_clusters" in analysis["readiness"]["unmet_sample_gates"]
    assert analysis["decision"] == "inconclusive_not_ready"


def test_ready_positive_primary_passes_without_promoting_champion():
    events = [_event(i) for i in range(30)]
    outcomes = [_outcome(event, relative=0.01, net=0.008) for event in events]
    analysis = _build(events, outcomes)
    assert analysis["status"] == "ready_pass"
    assert analysis["decision"] == "pass"
    assert analysis["primary_result"]["lower_confidence_bound"] > 0
    assert analysis["primary_result"]["cluster_mean_net_return"] > 0
    assert analysis["alpha_validated"] is True
    assert analysis["champion_promotion"] is False
    assert analysis["order_entry"] is False


def test_ready_negative_primary_is_honestly_rejected():
    events = [_event(i) for i in range(30)]
    outcomes = [_outcome(event, relative=-0.01, net=-0.012) for event in events]
    analysis = _build(events, outcomes)
    assert analysis["status"] == "ready_reject"
    assert analysis["decision"] == "reject_not_demonstrated"
    assert analysis["primary_result"]["lower_confidence_bound"] < 0
    assert analysis["alpha_validated"] is False


def test_excess_missing_or_broken_artifact_closure_blocks_decision():
    events = [_event(i) for i in range(30)]
    outcomes = [
        _outcome(event, status="missing_data" if i < 4 else "mature")
        for i, event in enumerate(events)
    ]
    analysis = _build(events, outcomes)
    assert analysis["readiness"]["primary_outcome_coverage"] == pytest.approx(26 / 30)
    assert analysis["decision"] == "inconclusive_data_quality"
    assert analysis["primary_result"] is None
    broken = _build(events, [_outcome(event) for event in events], reliable=False)
    assert broken["decision"] == "inconclusive_data_quality"
    assert "artifact_count_consistent" in broken["readiness"]["data_quality_blockers"]


def test_holm_adjustment_is_deterministic_and_controls_family():
    adjusted = _holm_adjust({"1": 0.01, "4": 0.03, "72": 0.04})
    assert adjusted == {"1": pytest.approx(0.03), "4": pytest.approx(0.06), "72": pytest.approx(0.06)}
