"""S2 read-only observation status: fail-closed, never 500."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from quantbox.web.observer_status import ashare_observation_status

NOW = datetime(2026, 7, 14, 8, 0, tzinfo=timezone.utc)


def _automation(reports: Path) -> Path:
    p = reports / "automation"
    p.mkdir(parents=True, exist_ok=True)
    return p


def test_absent_when_no_files(tmp_path):
    res = ashare_observation_status(tmp_path / "reports", now=NOW)
    assert res["run"]["status"] == "absent"
    assert res["latest_observation"]["status"] == "absent"
    assert res["errors"] == []
    assert res["account_access"] is False


def test_present_run_and_observation(tmp_path):
    reports = tmp_path / "reports"
    auto = _automation(reports)
    (auto / "ashare_observer_status.json").write_text(json.dumps({
        "status": "ok", "stage": "published", "run_id": "abc",
        "report_date": "2026-07-14", "exit_code": 0, "reason": None,
        "idempotent_reuse": False,
        "inputs": {"pit_sha256": "p" * 64, "event_sha256": "e" * 64,
                   "config_sha256": "c" * 64, "code_commit": "deadbeef"},
    }), encoding="utf-8")
    artifact_rel = "automation/observations/2026-07-14/cfgshort/observation.json"
    (auto / "latest_observation.json").write_text(json.dumps({
        "report_date": "2026-07-14", "config_version": "ashare_observer_v1",
        "config_sha256": "c" * 64, "observation_sha256": "o" * 64,
        "artifact": artifact_rel, "generated_at": NOW.isoformat(),
    }), encoding="utf-8")
    art_path = reports / artifact_rel
    art_path.parent.mkdir(parents=True, exist_ok=True)
    art_path.write_text(json.dumps({
        "code_commit": "deadbeef",
        "inputs": {
            "pit": {"sha256": "p" * 64}, "events": {"sha256": "e" * 64},
            "data_note": {"warnings": ["spot degraded"]},
        },
        "screen": {"picks": [{"symbol": "600000"}, {"symbol": "600519"}]},
    }), encoding="utf-8")

    res = ashare_observation_status(reports, now=NOW)
    assert res["run"]["status"] == "ok"
    assert res["run"]["inputs"]["config_sha256"] == "c" * 64
    obs = res["latest_observation"]
    assert obs["status"] == "present"
    assert obs["config_version"] == "ashare_observer_v1"
    assert obs["pit_sha256"] == "p" * 64
    assert obs["event_sha256"] == "e" * 64
    assert obs["data_warnings"] == ["spot degraded"]
    assert obs["n_picks"] == 2
    assert res["errors"] == []


def test_corrupt_status_reports_error_without_raising(tmp_path):
    reports = tmp_path / "reports"
    auto = _automation(reports)
    (auto / "ashare_observer_status.json").write_text("{broken", encoding="utf-8")
    res = ashare_observation_status(reports, now=NOW)
    assert res["run"]["status"] == "absent"
    assert any("run_status" in e for e in res["errors"])


def test_corrupt_latest_reports_error(tmp_path):
    reports = tmp_path / "reports"
    auto = _automation(reports)
    (auto / "latest_observation.json").write_text("{broken", encoding="utf-8")
    res = ashare_observation_status(reports, now=NOW)
    assert res["latest_observation"]["status"] == "absent"
    assert any("latest_observation" in e for e in res["errors"])
