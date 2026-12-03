"""治理层测试：协议驱动执行、退役条件、计划任务沉默失败、面板暴露面。

这些都属于"纪律必须由代码强制，而不是写在文档里"的范畴。
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from quantbox.production.data_contract_check import (
    SCHEDULE_GRACE_HOURS,
    data_contract_schedule_state,
)
from quantbox.research import retirement
from quantbox.research.strict_runner import (
    StrictRunError,
    protocol_parameters,
    resolve_window,
    run_protocol_window,
)

SH = ZoneInfo("Asia/Shanghai")


# ==================== 协议驱动执行 ====================


class TestProtocolDrivenRun:
    def test_a2_window_comes_from_protocol(self):
        window = resolve_window("A2")
        assert window["start_date"] == "2026-07-13"
        assert window["as_of"] == "2026-07-28"
        assert window["window_id"] == "A2"

    def test_a2_as_of_cannot_be_overridden(self):
        with pytest.raises(StrictRunError, match="freezes as_of"):
            resolve_window("A2", as_of="2026-08-31")

    def test_a3_requires_explicit_as_of(self):
        with pytest.raises(StrictRunError, match="only_forward_expansion"):
            resolve_window("A3")
        window = resolve_window("A3", as_of="2026-09-30")
        assert window["start_date"] == "2026-07-13"
        assert window["as_of"] == "2026-09-30"

    def test_unknown_window_fails_closed(self):
        with pytest.raises(StrictRunError, match="unknown window_id"):
            resolve_window("A9")

    def test_parameters_are_taken_from_protocol_not_caller(self):
        params = protocol_parameters()
        assert params["rebalance_days"] == 5
        assert params["top_n"] == 10
        assert params["cash"] == 1_000_000
        assert params["primary_config"] == "smart_regime"
        assert params["fees"]["slippage_bps"] == 10.0

    def test_run_protocol_window_writes_audit_and_evidence(self, tmp_path):
        captured: dict = {}

        class _StubBacktest:
            def __init__(self, params):
                captured.update(params)

            def run(self):
                return {
                    "strict_replay_audit": {
                        "signal_dates_used": [
                            "2026-07-13", "2026-07-16", "2026-07-17",
                            "2026-07-20", "2026-07-21",
                        ],
                        "blockers": [],
                        "valid_for_inference": True,
                        "dates": [],
                    },
                    "sims": {"smart_regime": {"metrics": {"total_return": 0.02}}},
                    "price_manifest": {"000001": "a" * 64},
                    "price_physical_manifest": None,
                }

        with patch(
            "quantbox.research.strict_evidence.get_code_commit",
            return_value="deadbeefcommit",
        ):
            outcome = run_protocol_window(
                "A2", report_root=tmp_path, backtest_factory=_StubBacktest,
            )

        # 参数必须来自协议，而不是调用方
        assert captured["rebalance_days"] == 5
        assert captured["top_n"] == 10
        assert captured["start_date"] == "2026-07-13"
        assert captured["as_of"] == "2026-07-28"

        assert outcome["valid_for_inference"] is True
        assert outcome["evidence_error"] is None
        assert outcome["audit_path"].exists()
        assert outcome["evidence_path"].exists()
        assert outcome["eligible_for_promotion"] is False
        audit_payload = json.loads(outcome["audit_path"].read_text(encoding="utf-8"))
        assert audit_payload["status"] == "passed_data_gates_diagnostic_only"
        assert audit_payload["metrics_published"] is False

        from quantbox.research.strict_evidence import verify_evidence

        assert verify_evidence(outcome["evidence_path"])["valid"] is True


# ==================== 退役条件 ====================


class TestRetirement:
    def test_protocol_is_frozen_and_non_acting(self):
        proto = retirement.load_retirement_protocol()
        assert proto["protocol_id"] == "strategy_retirement_v1"
        assert proto["status"] == "frozen"
        assert proto["semantics"]["automatic_action"] is False
        assert proto["semantics"]["requires_user_authorization"] is True

    def test_missing_artifacts_report_insufficient_data(self, tmp_path):
        out = retirement.evaluate_all(tmp_path)
        assert out["action_required"] is False
        assert {row["status"] for row in out["targets"]} == {
            retirement.STATUS_INSUFFICIENT
        }

    def test_ashare_timeout_forces_a_decision(self, tmp_path):
        audit_dir = tmp_path / "automation" / "strict_pit_replay"
        audit_dir.mkdir(parents=True)
        (audit_dir / "audit_20270101T000000Z.json").write_text(
            json.dumps({
                "audit": {
                    "signal_dates_used": ["2026-07-13", "2026-07-16"],
                    "blockers": ["fewer_than_5_independent_snapshot_dates"],
                }
            }),
            encoding="utf-8",
        )
        out = retirement.evaluate_ashare(tmp_path, today=date(2027, 1, 2))
        assert out["status"] == retirement.STATUS_FIX_OR_RETIRE
        assert "deadline" in out["reason"]

    def test_ashare_still_collecting_is_active(self, tmp_path):
        audit_dir = tmp_path / "automation" / "strict_pit_replay"
        audit_dir.mkdir(parents=True)
        (audit_dir / "audit_20260728T000000Z.json").write_text(
            json.dumps({"audit": {"signal_dates_used": ["2026-07-13"], "blockers": []}}),
            encoding="utf-8",
        )
        out = retirement.evaluate_ashare(tmp_path, today=date(2026, 7, 28))
        assert out["status"] == retirement.STATUS_ACTIVE

    def test_crypto_ready_reject_recommends_retirement(self, tmp_path):
        with patch(
            "quantbox.market.crypto_radar_forward_analysis.read_forward_analysis",
            return_value={
                "status": "ready_reject",
                "decision": "reject_not_demonstrated",
                "readiness": {"calendar_days": 45, "unmet": []},
            },
        ):
            out = retirement.evaluate_crypto(tmp_path)
        assert out["status"] == retirement.STATUS_RETIRE

    def test_crypto_observation_timeout(self, tmp_path):
        with patch(
            "quantbox.market.crypto_radar_forward_analysis.read_forward_analysis",
            return_value={
                "status": "not_ready",
                "decision": "inconclusive_not_ready",
                "readiness": {"calendar_days": 400, "unmet": ["starting_episode_starts"]},
            },
        ):
            out = retirement.evaluate_crypto(tmp_path)
        assert out["status"] == retirement.STATUS_FIX_OR_RETIRE

    def test_corrupt_crypto_analysis_is_not_silently_ok(self, tmp_path):
        with patch(
            "quantbox.market.crypto_radar_forward_analysis.read_forward_analysis",
            side_effect=RuntimeError("hash mismatch"),
        ):
            out = retirement.evaluate_crypto(tmp_path)
        assert out["status"] == retirement.STATUS_INSUFFICIENT
        assert "hash mismatch" in out["reason"]


# ==================== 计划任务沉默失败 ====================


class TestDataContractSchedule:
    def test_never_executed_alerts(self, tmp_path):
        state = data_contract_schedule_state(
            logs_dir=tmp_path, now=datetime(2026, 7, 27, 10, 0, tzinfo=SH),
        )
        assert state["status"] == "never_executed"
        assert state["alert"] is True
        assert state["last_run"] is None

    def test_recent_run_is_ok(self, tmp_path):
        evidence = tmp_path / "data_contract_checks"
        evidence.mkdir(parents=True)
        (evidence / "latest.json").write_text(
            json.dumps({
                "started_at": "2026-07-26T03:31:00+08:00",
                "status": "passed", "ok": True, "trigger": "systemd_weekly",
                "skipped": 2,
            }),
            encoding="utf-8",
        )
        state = data_contract_schedule_state(
            logs_dir=tmp_path, now=datetime(2026, 7, 27, 10, 0, tzinfo=SH),
        )
        assert state["status"] == "ok"
        assert state["alert"] is False
        # skip 必须如实带出，不做涂绿折算
        assert state["last_skipped"] == 2

    def test_overdue_alerts_after_grace(self, tmp_path):
        evidence = tmp_path / "data_contract_checks"
        evidence.mkdir(parents=True)
        (evidence / "latest.json").write_text(
            json.dumps({"started_at": "2026-07-19T03:31:00+08:00", "status": "passed"}),
            encoding="utf-8",
        )
        # 上一个计划时刻是 2026-07-26 03:20，宽限期后仍无新记录
        now = datetime(2026, 7, 26, 3, 20, tzinfo=SH) + timedelta(
            hours=SCHEDULE_GRACE_HOURS + 1
        )
        state = data_contract_schedule_state(logs_dir=tmp_path, now=now)
        assert state["status"] == "overdue"
        assert state["alert"] is True

    def test_unreadable_evidence_alerts(self, tmp_path):
        evidence = tmp_path / "data_contract_checks"
        evidence.mkdir(parents=True)
        (evidence / "latest.json").write_text("{not json", encoding="utf-8")
        state = data_contract_schedule_state(
            logs_dir=tmp_path, now=datetime(2026, 7, 27, 10, 0, tzinfo=SH),
        )
        assert state["status"] == "unreadable"
        assert state["alert"] is True


# ==================== 面板暴露面 ====================


class _StubClient:
    def __init__(self, host: str):
        self.host = host


class _StubRequest:
    def __init__(self, host: str, headers: dict | None = None):
        self.client = _StubClient(host)
        self.headers = headers or {}
        self.query_params = {}


async def _pass_through(_request):
    return "reached_route"


class TestDashboardExposure:
    """面板没有用户体系；loopback 之外必须要 token（此前完全没有代码约束）。"""

    def _call(self, request):
        import asyncio

        from quantbox.web import app as webapp

        return asyncio.run(webapp._require_token_off_loopback(request, _pass_through))

    def test_loopback_variants_recognized(self):
        from quantbox.web import app as webapp

        for host in ("127.0.0.1", "::1", "localhost", "::ffff:127.0.0.1", "testclient"):
            assert webapp._is_loopback(_StubRequest(host)) is True
        assert webapp._is_loopback(_StubRequest("10.0.0.5")) is False

    def test_non_loopback_without_token_is_rejected(self, monkeypatch):
        from quantbox.web import app as webapp

        monkeypatch.delenv(webapp.DASHBOARD_TOKEN_ENV, raising=False)
        response = self._call(_StubRequest("10.0.0.5"))
        assert getattr(response, "status_code", None) == 403
        assert b"dashboard_is_loopback_only" in response.body

    def test_non_loopback_with_wrong_token_is_rejected(self, monkeypatch):
        from quantbox.web import app as webapp

        monkeypatch.setenv(webapp.DASHBOARD_TOKEN_ENV, "s3cret")
        response = self._call(
            _StubRequest("10.0.0.5", {"x-quantbox-token": "guess"})
        )
        assert getattr(response, "status_code", None) == 403

    def test_non_loopback_with_matching_token_passes(self, monkeypatch):
        from quantbox.web import app as webapp

        monkeypatch.setenv(webapp.DASHBOARD_TOKEN_ENV, "s3cret")
        assert self._call(
            _StubRequest("10.0.0.5", {"x-quantbox-token": "s3cret"})
        ) == "reached_route"

    def test_loopback_stays_frictionless(self, monkeypatch):
        from quantbox.web import app as webapp

        monkeypatch.delenv(webapp.DASHBOARD_TOKEN_ENV, raising=False)
        assert self._call(_StubRequest("127.0.0.1")) == "reached_route"

    def test_cli_refuses_non_loopback_bind_without_token(self, monkeypatch):
        from typer.testing import CliRunner

        import quantbox.cli as cli

        monkeypatch.delenv("QUANTBOX_DASHBOARD_TOKEN", raising=False)
        result = CliRunner().invoke(cli.app, ["dashboard", "--host", "0.0.0.0"])
        assert result.exit_code == 2
        assert "QUANTBOX_DASHBOARD_TOKEN" in result.output

    def test_schedule_endpoint_is_registered_read_only(self):
        from quantbox.web import app as webapp

        # 用 iter_routes 而不是 app.routes: FastAPI 0.139 的 include_router 是延迟的,
        # app.routes 里只有一个 _IncludedRouter 占位对象, 经 router 注册的路由全不可见。
        # 该端点目前还在 app.py 里, 但按域拆分正在进行, 提前改成健壮写法。
        routes = {
            route.path: set(route.methods)
            for route in webapp.iter_routes()
            if getattr(route, "methods", None)
        }
        assert routes["/api/data-contract-schedule"] <= {"GET", "HEAD"}
        payload = webapp.data_contract_schedule()
        assert "status" in payload

    def test_backlog_history_endpoint_never_offers_writes(self):
        from quantbox.web import app as webapp

        payload = webapp.backlog_history()
        assert payload["read_only"] is True
        assert payload["write_operations_available"] is False
