from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quantbox.market.crypto_radar_forward import SUMMARY_KIND, _self_hash, load_forward_config
from quantbox.web.crypto_radar_forward import crypto_radar_forward_status


NOW = datetime(2026, 7, 20, 15, tzinfo=timezone.utc)


def _write_summary(reports_root: Path, *, generated_at: datetime = NOW) -> dict:
    config, config_sha = load_forward_config()
    summary = {
        "schema_version": 1,
        "kind": SUMMARY_KIND,
        "status": "ok",
        "generated_at": generated_at.isoformat().replace("+00:00", "Z"),
        "forward_config_sha256": config_sha,
        "protocol_version": config["protocol_version"],
        "horizons_hours": config["horizons_hours"],
        "cost_model": config["cost_model"],
        "ledger": {
            "kind": "immutable_event_artifacts", "events": 1,
            "starting_events": 0, "watch_events": 1,
            "starting_episode_starts": 0, "signal_time_clusters": 1,
            "calendar_days": 1, "first_signal_close": "2026-07-20T10:00:00Z",
            "last_signal_close": "2026-07-20T10:00:00Z", "span_hours": 5.0,
        },
        "outcomes": {"artifacts": 1, "mature": 1, "missing_data": 0, "pending": 3},
        "maturity": {
            "status": "pipeline_warmup",
            "gates": {"pipeline_health_48h": False, "preliminary": False, "formal": False, "preferred": False},
            "requirements": config["maturity"], "calendar_days": 1,
            "starting_episode_starts": 0, "alpha_validated": False, "conclusion": None,
        },
        "per_horizon": {},
        "recent_events": [{
            "event_id": "a" * 64,
            "symbol": "<img src=x onerror=alert(1)>",
            "state": "watch",
            "score": 55.0,
            "signal_close": "2026-07-20T10:00:00Z",
            "horizons": {"1": {"status": "mature", "net_return": -0.01}},
        }],
        "refresh": {},
        "reliability": {
            "status": "healthy",
            "artifact_count_consistent": True,
            "expected_outcomes": 4,
            "accounted_outcomes": 1,
            "overdue_pending": 0,
            "source_signal_age_hours": 5.0,
            "max_source_lag_hours": 2.0,
            "permanent_missing": 0,
            "refresh_failed_symbols": 0,
            "refresh_deferred_symbols": 0,
            "alerts": [],
        },
        "source_artifacts": {
            "event_count": 1, "event_set_sha256": "e" * 64,
            "outcome_count": 1, "outcome_set_sha256": "o" * 64,
        },
        "semantics": config["semantics"],
        "observation_only": True,
        "automatic_parameter_search": False,
        "alpha_validated": False,
        "champion_promotion": False,
        "account_access": False,
        "order_entry": False,
    }
    summary["summary_sha256"] = _self_hash(summary, "summary_sha256")
    path = reports_root / "automation" / "crypto_radar_forward" / "summary.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(summary), encoding="utf-8")
    return summary


def test_absent_forward_status_is_read_only_and_has_frozen_protocol(tmp_path):
    before = list(tmp_path.rglob("*"))
    status = crypto_radar_forward_status(reports_root=tmp_path, now=NOW)
    assert list(tmp_path.rglob("*")) == before == []
    assert status["status"] == "absent"
    assert status["horizons_hours"] == [1, 4, 24, 72]
    assert status["observation_only"] is True
    assert status["alpha_validated"] is False
    assert status["account_access"] is False
    assert status["order_entry"] is False


def test_valid_summary_is_projected_with_negative_results_unchanged(tmp_path):
    summary = _write_summary(tmp_path)
    status = crypto_radar_forward_status(
        reports_root=tmp_path, now=NOW + timedelta(minutes=30)
    )
    assert status["status"] == "ok"
    assert status["run_status"] == "ok"
    assert status["age_minutes"] == 30.0
    assert status["summary_sha256"] == summary["summary_sha256"]
    assert status["recent_events"][0]["horizons"]["1"]["net_return"] == -0.01
    assert status["maturity"]["conclusion"] is None


def test_stale_and_tampered_forward_summary_fail_closed(tmp_path):
    _write_summary(tmp_path, generated_at=NOW - timedelta(hours=3))
    stale = crypto_radar_forward_status(reports_root=tmp_path, now=NOW)
    assert stale["status"] == "stale"
    assert "forward_summary_stale" in stale["warnings"]
    path = tmp_path / "automation" / "crypto_radar_forward" / "summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["alpha_validated"] = True
    path.write_text(json.dumps(payload), encoding="utf-8")
    invalid = crypto_radar_forward_status(reports_root=tmp_path, now=NOW)
    assert invalid["status"] == "invalid"
    assert "hash mismatch" in invalid["errors"][0]


def test_summary_with_wrong_frozen_config_binding_fails_closed(tmp_path):
    _write_summary(tmp_path)
    path = tmp_path / "automation" / "crypto_radar_forward" / "summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["forward_config_sha256"] = "0" * 64
    payload["summary_sha256"] = _self_hash(payload, "summary_sha256")
    path.write_text(json.dumps(payload), encoding="utf-8")
    invalid = crypto_radar_forward_status(reports_root=tmp_path, now=NOW)
    assert invalid["status"] == "invalid"
    assert "forward_config_binding_mismatch" in invalid["errors"]


def test_legacy_summary_without_reliability_is_explicitly_unknown(tmp_path):
    _write_summary(tmp_path)
    path = tmp_path / "automation" / "crypto_radar_forward" / "summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("reliability")
    payload["summary_sha256"] = _self_hash(payload, "summary_sha256")
    path.write_text(json.dumps(payload), encoding="utf-8")
    status = crypto_radar_forward_status(reports_root=tmp_path, now=NOW)
    assert status["reliability"]["status"] == "unknown"
    assert "forward_reliability_absent" in status["warnings"]


def test_frontend_escapes_forward_event_strings_and_has_no_auto_tuning_control():
    js = (Path(__file__).parents[1] / "quantbox/web/static/js/crypto_radar.js").read_text(
        encoding="utf-8"
    )
    html = (Path(__file__).parents[1] / "quantbox/web/static/index.html").read_text(
        encoding="utf-8"
    )
    assert "${esc(event.symbol)}" in js
    assert "${esc(crSignalTime(event.signal_close))}" in js
    assert "前向验证成熟度" in html
    assert "管线健康" in js
    assert "逾期未结算" in js
    assert "自动采用最佳阈值" not in html
    assert "alpha_validated=false" in js
