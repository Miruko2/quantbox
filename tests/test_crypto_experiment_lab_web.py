from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from quantbox.research.crypto_experiment_lab import load_experiment_lab_protocol
from quantbox.web.crypto_experiment_lab import crypto_experiment_lab_status


NOW = datetime(2026, 7, 20, 12, tzinfo=timezone.utc)


def _analysis(status: str, *, ready: bool) -> dict:
    protocol, _ = load_experiment_lab_protocol()
    return {
        "status": status,
        "analysis_protocol_sha256": protocol["source_analysis_protocol_sha256"],
        "analysis_sha256": "a" * 64,
        "source_forward_summary_sha256": "b" * 64,
        "readiness": {
            "ready": ready,
            "calendar_days": 30 if ready else 1,
            "starting_episode_starts": 30 if ready else 1,
            "mature_primary_outcomes": 30 if ready else 0,
            "primary_signal_clusters": 20 if ready else 0,
            "unmet_sample_gates": [] if ready else [
                "calendar_days", "starting_episode_starts",
                "mature_primary_outcomes", "primary_signal_clusters",
            ],
            "data_quality_blockers": [],
        },
    }


def test_absent_lab_status_is_read_only_and_structural_only(tmp_path):
    before = list(tmp_path.rglob("*"))
    status = crypto_experiment_lab_status(reports_root=tmp_path, now=NOW)
    assert list(tmp_path.rglob("*")) == before == []
    assert status["status"] == "locked_structural_only"
    assert status["real_data_experiments_allowed"] is False
    assert status["allowed_actions"] == ["schema_validation", "synthetic_fixture", "dry_run"]
    assert status["registry"]["specs"] == 0
    assert status["executor"]["status"] == "ready_synthetic_only"
    assert status["executor"]["execution_logs"]["executions"] == 0
    assert status["executor"]["real_market_data_consumption"] is False
    assert status["executor"]["automatic_parameter_search"] is False
    assert status["champion_promotion"] is False
    assert status["okx_demo_enablement"] is False
    assert status["account_access"] is False
    assert status["order_entry"] is False


def test_ready_analysis_opens_research_gate_but_no_promotion_or_execution(tmp_path):
    status = crypto_experiment_lab_status(
        reports_root=tmp_path,
        now=NOW,
        analysis=_analysis("ready_pass", ready=True),
    )
    assert status["status"] == "ready_for_controlled_real_experiments"
    assert status["real_data_experiments_allowed"] is True
    assert "historical_forward_experiment" in status["allowed_actions"]
    assert "champion_promotion" in status["forbidden_actions"]
    assert status["champion_promotion"] is False
    assert status["order_entry"] is False


def test_stale_or_data_quality_analysis_keeps_lab_locked(tmp_path):
    stale = crypto_experiment_lab_status(
        reports_root=tmp_path, now=NOW, analysis=_analysis("stale", ready=True)
    )
    assert stale["real_data_experiments_allowed"] is False
    assert "analysis_status:stale" in stale["blockers"]
    broken = _analysis("data_quality_blocked", ready=True)
    broken["readiness"]["data_quality_blockers"] = ["overdue_pending"]
    blocked = crypto_experiment_lab_status(reports_root=tmp_path, now=NOW, analysis=broken)
    assert blocked["real_data_experiments_allowed"] is False
    assert "overdue_pending" in blocked["blockers"]


def test_corrupt_registry_fails_closed_without_running_anything(tmp_path):
    path = tmp_path / "automation" / "crypto_experiment_lab" / "specs" / "bad.json"
    path.parent.mkdir(parents=True)
    path.write_text("{bad", encoding="utf-8")
    status = crypto_experiment_lab_status(
        reports_root=tmp_path, now=NOW, analysis=_analysis("ready_pass", ready=True)
    )
    assert status["status"] == "invalid"
    assert status["real_data_experiments_allowed"] is False
    assert status["registry"]["invalid_artifacts"] == 1
    assert "registry_tamper_or_corruption" in status["blockers"]


def test_corrupt_executor_log_fails_closed_and_removes_all_actions(tmp_path):
    path = (
        tmp_path / "automation" / "crypto_synthetic_experiment_executor"
        / "executions" / "bad.json"
    )
    path.parent.mkdir(parents=True)
    path.write_text("{bad", encoding="utf-8")
    status = crypto_experiment_lab_status(
        reports_root=tmp_path, now=NOW, analysis=_analysis("ready_pass", ready=True)
    )
    assert status["status"] == "invalid"
    assert status["real_data_experiments_allowed"] is False
    assert status["allowed_actions"] == []
    assert status["executor"]["status"] == "invalid"
    assert "synthetic_executor_invalid" in status["blockers"]


def test_frontend_is_read_only_and_has_no_optimization_or_promotion_button():
    root = Path(__file__).parents[1]
    js = (root / "quantbox/web/static/js/crypto_radar.js").read_text(encoding="utf-8")
    html = (root / "quantbox/web/static/index.html").read_text(encoding="utf-8")
    assert "/api/crypto-experiment-lab" in js
    assert "受控实验室（S6.1 合成执行层）" in html
    assert "合成执行器" in js
    assert "页面没有运行按钮" in js
    assert "真实历史参数实验仍被拒绝" in js
    assert "开始自动优化" not in html
    assert "开始自动优化" not in js
    assert "晋级champion" not in html
    assert 'id="cr-lab' in html
    assert 'id="cr-lab-run"' not in html
