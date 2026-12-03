from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quantbox.market.crypto_radar_forward import SUMMARY_KIND, _self_hash, load_forward_config
from quantbox.market.crypto_radar_forward_analysis import (
    build_forward_analysis,
    load_analysis_protocol,
)
from quantbox.web.crypto_radar_forward_analysis import crypto_radar_forward_analysis_status


NOW = datetime(2026, 7, 20, 15, tzinfo=timezone.utc)


def _write_artifacts(reports_root: Path, *, generated_at: datetime = NOW) -> tuple[dict, dict]:
    _, forward_sha = load_forward_config()
    summary = {
        "schema_version": 1,
        "kind": SUMMARY_KIND,
        "status": "ok",
        "generated_at": generated_at.isoformat().replace("+00:00", "Z"),
        "forward_config_sha256": forward_sha,
        "source_artifacts": {
            "event_set_sha256": "e" * 64,
            "outcome_set_sha256": "o" * 64,
        },
        "reliability": {
            "status": "healthy",
            "artifact_count_consistent": True,
            "overdue_pending": 0,
        },
    }
    summary["summary_sha256"] = _self_hash(summary, "summary_sha256")
    root = reports_root / "automation" / "crypto_radar_forward"
    root.mkdir(parents=True, exist_ok=True)
    (root / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    protocol, protocol_sha = load_analysis_protocol()
    analysis = build_forward_analysis(
        [], [], forward_summary=summary, protocol=protocol,
        protocol_sha256=protocol_sha, now=generated_at,
    )
    (root / "analysis.json").write_text(json.dumps(analysis), encoding="utf-8")
    return summary, analysis


def test_absent_analysis_status_is_read_only_and_explicitly_inconclusive(tmp_path):
    before = list(tmp_path.rglob("*"))
    status = crypto_radar_forward_analysis_status(reports_root=tmp_path, now=NOW)
    assert list(tmp_path.rglob("*")) == before == []
    assert status["status"] == "absent"
    assert status["decision"] == "inconclusive_not_ready"
    assert status["primary_protocol"]["horizon_hours"] == 24
    assert status["primary_result"] is None
    assert status["alpha_validated"] is False
    assert status["account_access"] is False
    assert status["order_entry"] is False


def test_valid_not_ready_analysis_projects_protocol_without_peeking(tmp_path):
    summary, analysis = _write_artifacts(tmp_path)
    status = crypto_radar_forward_analysis_status(
        reports_root=tmp_path, now=NOW + timedelta(minutes=30)
    )
    assert status["status"] == "not_ready"
    assert status["decision"] == "inconclusive_not_ready"
    assert status["age_minutes"] == 30.0
    assert status["analysis_sha256"] == analysis["analysis_sha256"]
    assert status["source_forward_summary_sha256"] == summary["summary_sha256"]
    assert status["primary_result"] is None


def test_tamper_and_superseded_source_summary_fail_closed(tmp_path):
    _write_artifacts(tmp_path)
    path = tmp_path / "automation" / "crypto_radar_forward" / "analysis.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["decision"] = "pass"
    path.write_text(json.dumps(payload), encoding="utf-8")
    invalid = crypto_radar_forward_analysis_status(reports_root=tmp_path, now=NOW)
    assert invalid["status"] == "invalid"
    assert "hash mismatch" in invalid["errors"][0]

    summary, analysis = _write_artifacts(tmp_path)
    summary["generated_at"] = (NOW + timedelta(hours=1)).isoformat().replace("+00:00", "Z")
    summary["summary_sha256"] = _self_hash(summary, "summary_sha256")
    summary_path = tmp_path / "automation" / "crypto_radar_forward" / "summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    stale = crypto_radar_forward_analysis_status(reports_root=tmp_path, now=NOW)
    assert stale["status"] == "stale"
    assert "analysis_source_summary_superseded" in stale["warnings"]
    assert stale["analysis_sha256"] == analysis["analysis_sha256"]


def test_analysis_frontend_exposes_frozen_primary_and_no_auto_selection():
    js = (Path(__file__).parents[1] / "quantbox/web/static/js/crypto_radar.js").read_text(
        encoding="utf-8"
    )
    html = (Path(__file__).parents[1] / "quantbox/web/static/index.html").read_text(
        encoding="utf-8"
    )
    assert "/api/crypto-radar-forward-analysis" in js
    assert "冻结统计判定协议" in html
    assert "T+24" in js
    assert "watch不计入正式门槛" in js
    assert "自动选择最佳期限" not in html
    assert "自动选择最佳期限" not in js
