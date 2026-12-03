"""自动运行(懒人模式)单测: 周期规则 + 去重逻辑。"""

from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from quantbox.web import app as app_mod


def _set_history(hist):
    """monkeypatch _load_task_history 返回指定历史。"""
    app_mod._load_task_history = lambda: hist


def test_is_due_daily_never_run():
    """从未跑过的任务 -> 该跑(daily)。"""
    _set_history([])
    assert app_mod._is_due("daily", None) is True


def test_is_due_daily_ran_today():
    """今天已跑过 -> 不该跑(daily)。"""
    today = datetime.now().strftime("%Y-%m-%d")
    assert app_mod._is_due("daily", f"{today} 17:00:00") is False


def test_is_due_daily_ran_yesterday():
    """昨天跑过 -> 今天该跑(daily)。"""
    yest = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    assert app_mod._is_due("daily", f"{yest} 17:00:00") is True


def test_is_due_weekly():
    """本周已跑过 -> 不该跑; 上周跑过 -> 该跑。"""
    now = datetime.now()
    monday = (now - timedelta(days=now.weekday())).strftime("%Y-%m-%d")
    last_week = (now - timedelta(days=now.weekday() + 7)).strftime("%Y-%m-%d")
    assert app_mod._is_due("weekly", f"{monday} 10:00:00") is False
    assert app_mod._is_due("weekly", f"{last_week} 10:00:00") is True


def test_is_due_monthly():
    """本月已跑过 -> 不该跑; 上月跑过 -> 该跑。"""
    now = datetime.now()
    month_start = now.strftime("%Y-%m-01")
    last_month = (now.replace(day=1) - timedelta(days=1)).strftime("%Y-%m-01")
    assert app_mod._is_due("monthly", f"{month_start} 10:00:00") is False
    assert app_mod._is_due("monthly", f"{last_month} 10:00:00") is True


def test_is_due_quarterly():
    """本季度已跑过 -> 不该跑; 上季度跑过 -> 该跑。"""
    now = datetime.now()
    q_month = ((now.month - 1) // 3) * 3 + 1
    q_start = f"{now.year}-{q_month:02d}-01"
    # 上季度首月
    prev_q_month = q_month - 3 if q_month > 1 else 10
    prev_q_year = now.year if q_month > 1 else now.year - 1
    prev_q_start = f"{prev_q_year}-{prev_q_month:02d}-01"
    assert app_mod._is_due("quarterly", f"{q_start} 10:00:00") is False
    assert app_mod._is_due("quarterly", f"{prev_q_start} 10:00:00") is True


def test_last_ok_run_finds_most_recent_success():
    """_last_ok_run 返回该 kind 最近一次成功的 started_at。"""
    _set_history([
        {"kind": "screen", "started_at": "2026-07-06 17:00:00", "ok": False},
        {"kind": "screen", "started_at": "2026-07-05 17:00:00", "ok": True},
        {"kind": "track-record", "started_at": "2026-07-06 18:00:00", "ok": True},
    ])
    assert app_mod._last_ok_run("screen") == "2026-07-05 17:00:00"
    assert app_mod._last_ok_run("track-record") == "2026-07-06 18:00:00"
    assert app_mod._last_ok_run("ml-train") is None  # 没跑过


def test_auto_run_check_excludes_running(tmp_path, monkeypatch):
    """已在运行中的任务不算 due。"""
    _set_history([])  # 全部从未跑过 -> 本应全部 due
    # 模拟 screen 正在运行
    class FakeProc:
        def poll(self):
            return None
    monkeypatch.setattr(app_mod, "_task_procs", {"screen": {"proc": FakeProc(), "started_at": 0}})
    chk = app_mod.auto_run_check()
    due_kinds = [d["kind"] for d in chk["due"]]
    assert "screen" not in due_kinds, "运行中的任务不应算 due"
    assert "track-record" in due_kinds, "未运行的任务应算 due"
    assert "screen" in chk["running"]


def test_startup_data_tasks_are_manual_visible():
    assert app_mod.TASKS["snapshot-pit"]["args"] == ["snapshot-pit"]
    assert app_mod.TASKS["snapshot-events"]["args"] == ["snapshot-events"]


def test_startup_data_before_close_waits_without_marking_complete(monkeypatch):
    monkeypatch.setattr(app_mod, "_load_task_history", lambda: [])
    monkeypatch.setattr(app_mod, "_task_procs", {})
    result = app_mod._startup_data_decision(datetime(2026, 7, 10, 10, 0), None)
    assert result["eligible"] is False
    assert result["reason"] == "before_close"
    assert [item["kind"] for item in result["due"]] == ["snapshot-pit", "snapshot-events"]


def test_startup_data_skips_weekend_and_weekday_holiday(monkeypatch):
    monkeypatch.setattr(app_mod, "_load_task_history", lambda: [])
    monkeypatch.setattr(app_mod, "_task_procs", {})
    weekend = app_mod._startup_data_decision(datetime(2026, 7, 11, 16, 0), "2026-07-10")
    holiday = app_mod._startup_data_decision(datetime(2026, 7, 10, 16, 0), "2026-07-09")
    assert weekend["reason"] == "weekend"
    assert holiday["reason"] == "non_trading_day"


def test_startup_data_after_close_runs_only_missing_snapshots(monkeypatch):
    monkeypatch.setattr(app_mod, "_task_procs", {})
    monkeypatch.setattr(app_mod, "_load_task_history", lambda: [
        {"kind": "snapshot-pit", "started_at": "2026-07-10 15:45:00", "ok": True},
        {"kind": "snapshot-events", "started_at": "2026-07-10 15:46:00", "ok": False},
    ])
    result = app_mod._startup_data_decision(
        datetime(2026, 7, 10, 16, 0), "2026-07-10"
    )
    assert result["eligible"] is True
    assert result["reason"] == "due"
    assert [item["kind"] for item in result["due"]] == ["snapshot-events"]


def test_startup_data_complete_today_is_idempotent(monkeypatch):
    monkeypatch.setattr(app_mod, "_task_procs", {})
    monkeypatch.setattr(app_mod, "_load_task_history", lambda: [
        {"kind": kind, "started_at": "2026-07-10 15:45:00", "ok": True}
        for kind in app_mod._STARTUP_DATA_TASKS
    ])
    result = app_mod._startup_data_decision(
        datetime(2026, 7, 10, 16, 0), "2026-07-10"
    )
    assert result["eligible"] is True
    assert result["reason"] == "complete"
    assert result["due"] == []


def test_missed_trading_day_is_recoverable_only_before_open(monkeypatch):
    monkeypatch.setattr(app_mod, "_task_procs", {})
    row = {"date": "2026-07-15", "stage": "trading_day_check", "reason": "stale"}
    ready = lambda day: {"status": "ready", "market_date": day}  # noqa: E731

    early = app_mod._observation_recovery_state(
        datetime(2026, 7, 16, 6, 0),
        status_payload={}, backlog_rows=[row], readiness_fn=ready,
    )
    late = app_mod._observation_recovery_state(
        datetime(2026, 7, 16, 9, 15),
        status_payload={}, backlog_rows=[row], readiness_fn=ready,
    )

    assert early["eligible"] is True
    assert early["target_date"] == "2026-07-15"
    assert early["preempts_startup"] is True
    assert late["eligible"] is False
    assert late["window_open"] is False
    assert late["preempts_startup"] is False
    assert late["disposition"] == "audit_only_window_closed"


def test_old_backlog_is_audit_only_after_market_has_advanced(monkeypatch):
    monkeypatch.setattr(app_mod, "_task_procs", {})
    row = {"date": "2026-07-15", "stage": "screen", "reason": "old failure"}

    state = app_mod._observation_recovery_state(
        datetime(2026, 7, 22, 6, 0),
        status_payload={},
        backlog_rows=[row],
        readiness_fn=lambda _day: {"status": "ready", "market_date": "2026-07-21"},
    )

    assert state["eligible"] is False
    assert state["preempts_startup"] is False
    assert state["disposition"] == "audit_only_market_advanced"


def test_old_backlog_does_not_hijack_current_startup_check(monkeypatch):
    class FixedDateTime(datetime):
        @classmethod
        def now(cls, tz=None):
            current = cls(2026, 7, 22, 16, 0)
            return current if tz is None else current.replace(tzinfo=tz)

    stale = {
        "target_date": "2026-07-15",
        "running": False,
        "eligible": False,
        "preempts_startup": False,
        "disposition": "audit_only_window_closed",
    }
    monkeypatch.setattr(app_mod, "datetime", FixedDateTime)
    monkeypatch.setattr(app_mod, "_observation_recovery_state", lambda _now: stale)
    monkeypatch.setattr(app_mod, "_latest_market_date_cached", lambda: "2026-07-22")
    monkeypatch.setattr(app_mod, "_task_procs", {})
    monkeypatch.setattr(app_mod, "_load_task_history", lambda: [])

    result = app_mod.startup_data_check()

    assert result["reason"] == "due"
    assert [item["kind"] for item in result["due"]] == ["snapshot-pit", "snapshot-events"]
    assert result["backlog_audit"] == stale


def test_startup_trigger_runs_date_pinned_recovery(monkeypatch):
    captured = {}

    def trigger(kind, **kwargs):
        captured.update(kind=kind, **kwargs)
        return True

    monkeypatch.setattr(app_mod, "_startup_queue_state", {"active": False})
    monkeypatch.setattr(app_mod, "_trigger_task", trigger)
    monkeypatch.setattr(app_mod, "startup_data_check", lambda: {
        "eligible": True,
        "reason": "missed_trading_day",
        "due": [{"kind": "ashare-recover"}],
        "recovery": {"target_date": "2026-07-15", "eligible": True},
    })

    result = app_mod.startup_data_trigger()

    assert result["reason"] == "started"
    assert result["target_date"] == "2026-07-15"
    assert captured["kind"] == "ashare-recover"
    assert captured["extra_args"] == ["--date", "2026-07-15"]
    assert captured["history_meta"]["recovery"] is True


def test_startup_data_trigger_is_single_instance(monkeypatch):
    class _Thread:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def start(self):
            pass

    monkeypatch.setattr(app_mod, "_startup_queue_state", {"active": False})
    monkeypatch.setattr(app_mod._th, "Thread", _Thread)
    monkeypatch.setattr(app_mod, "startup_data_check", lambda: {
        "eligible": True,
        "reason": "due",
        "due": [{"kind": "snapshot-pit"}, {"kind": "snapshot-events"}],
    })

    first = app_mod.startup_data_trigger()
    second = app_mod.startup_data_trigger()

    assert first["reason"] == "started"
    assert first["triggered"] == ["snapshot-pit", "snapshot-events"]
    assert second["reason"] == "running"
    assert second["triggered"] == first["triggered"]


def test_market_calendar_failure_fails_closed(monkeypatch):
    from quantbox.data import ashare

    monkeypatch.setattr(app_mod, "_market_day_cache", {"checked_at": 0.0, "date": None})
    monkeypatch.setattr(app_mod.time, "time", lambda: 1000.0)
    monkeypatch.setattr(
        ashare,
        "fetch_index_daily",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("source down")),
    )

    assert app_mod._latest_market_date_cached() is None
    assert app_mod._market_day_cache == {"checked_at": 1000.0, "date": None}


# --------------------------------------------------------------------------- #
# S2 安全边界: 研究/训练/交易任务绝不进 startup/auto/production 队列
# --------------------------------------------------------------------------- #

# 任何自动/启动/生产队列里都不允许出现的 CLI 子命令(研究/训练/评估/Demo/交易)。
_FORBIDDEN_AUTO_SUBCOMMANDS = {
    "screen-backtest", "ml-train", "event-study", "optimize",
    "perp-demo-run", "perp-demo-close", "perp-live", "qeval",
}
_FORBIDDEN_AUTO_TOKENS = (
    "optimize", "backtest", "ml-train", "event-study",
    "holdout", "demo", "perp-live",
)


def test_research_tasks_flagged_and_absent_from_auto_schedules():
    assert app_mod._RESEARCH_ONLY_TASKS == frozenset(
        {"screen-backtest", "ml-train", "event-study"}
    )
    for kind in app_mod._RESEARCH_ONLY_TASKS:
        assert kind in app_mod.TASKS, f"{kind} 应保留在任务中心供人工运行"
        assert app_mod.TASKS[kind].get("research_only") is True
        assert kind not in app_mod._AUTO_RUN_SCHEDULE
        assert kind not in app_mod._AUTO_RUN_PRIORITY


def test_crypto_radar_is_public_data_task_separate_from_daily_auto_and_startup_jobs():
    spec = app_mod.TASKS["crypto-radar"]
    assert spec["args"] == ["crypto-radar", "run"]
    assert spec.get("research_only") is not True
    assert "crypto-radar" not in app_mod._AUTO_RUN_SCHEDULE
    assert "crypto-radar" not in app_mod._AUTO_RUN_PRIORITY
    assert "crypto-radar" not in app_mod._STARTUP_DATA_TASKS


def test_track_outcomes_is_safe_manual_refresh_outside_automatic_queues():
    spec = app_mod.TASKS["track-outcomes"]
    assert spec["args"] == ["track-outcomes"]
    assert spec.get("research_only") is not True
    assert "track-outcomes" not in app_mod._AUTO_RUN_SCHEDULE
    assert "track-outcomes" not in app_mod._AUTO_RUN_PRIORITY
    assert "track-outcomes" not in app_mod._STARTUP_DATA_TASKS
    assert "不参与策略晋级" in spec["hint"]


def test_data_contract_check_uses_independent_runner_not_dashboard_schedule():
    spec = app_mod.TASKS["data-check"]
    assert spec["args"] == ["data-contract-check", "--trigger", "dashboard"]
    assert spec["writes_own_history"] is True
    assert "is_pytest" not in spec
    assert "data-check" not in app_mod._AUTO_RUN_SCHEDULE
    assert "systemd timer" in spec["hint"]


def test_data_contract_history_exposes_pass_fail_skip_counts(monkeypatch):
    monkeypatch.setattr(app_mod, "_load_task_history", lambda: [{
        "kind": "data-check",
        "ended_at": "2026-07-19T03:21:00+08:00",
        "duration_s": 12,
        "status": "degraded_skipped",
        "ok": False,
        "scheduled": True,
        "passed": 8,
        "skipped": 2,
        "failed": 0,
        "errors": 0,
    }])
    payload = app_mod.tasks_history("data-check")
    assert payload["title"] == "数据契约体检历史（skip不算通过）"
    assert payload["rows"][0]["结果"] == "降级（存在skip）"
    assert payload["rows"][0]["触发"] == "每周timer"
    assert payload["rows"][0]["通过"] == 8
    assert payload["rows"][0]["跳过"] == 2


def test_dashboard_data_check_does_not_duplicate_runner_history(tmp_path, monkeypatch):
    captured = {}

    class FakeProc:
        def wait(self):
            return 0

        def poll(self):
            return 0

    class ImmediateThread:
        def __init__(self, target=None, **kwargs):
            self.target = target

        def start(self):
            self.target()

    def popen(command, **kwargs):
        captured["command"] = command
        return FakeProc()

    monkeypatch.setattr(app_mod, "_task_procs", {})
    monkeypatch.setattr(app_mod, "TASK_LOG_DIR", tmp_path / "tasks")
    monkeypatch.setattr(app_mod._sp, "Popen", popen)
    monkeypatch.setattr(app_mod._th, "Thread", ImmediateThread)
    monkeypatch.setattr(
        app_mod,
        "_append_task_history",
        lambda *_: pytest.fail("runner-owned history must not be appended twice"),
    )

    assert app_mod._trigger_task("data-check") is True
    assert captured["command"][-3:] == ["data-contract-check", "--trigger", "dashboard"]


def test_crypto_radar_hourly_scheduler_is_bounded_and_only_launches_radar(monkeypatch):
    calls = []
    monkeypatch.setattr(app_mod, "_crypto_radar_scheduler_last_close", None)
    monkeypatch.setattr(
        app_mod,
        "_crypto_radar_due",
        lambda now=None: (True, "2026-07-16T12:00:00Z"),
    )
    monkeypatch.setattr(
        app_mod,
        "_trigger_task",
        lambda kind, **kwargs: calls.append((kind, kwargs)) or True,
    )
    assert app_mod._crypto_radar_scheduler_tick() is True
    assert app_mod._crypto_radar_scheduler_tick() is False
    assert calls == [(
        "crypto-radar",
        {"history_meta": {"scheduled": True, "signal_bar_close": "2026-07-16T12:00:00Z"}},
    )]


def test_no_research_or_trading_command_in_automatic_queues():
    auto_kinds = (
        set(app_mod._AUTO_RUN_SCHEDULE)
        | set(app_mod._AUTO_RUN_PRIORITY)
        | set(app_mod._STARTUP_DATA_TASKS)
    )
    for kind in auto_kinds:
        assert kind in app_mod.TASKS, f"{kind} 未在 TASKS 定义"
        spec = app_mod.TASKS[kind]
        assert not spec.get("research_only"), f"{kind} 是研究任务, 不得进自动队列"
        args = spec["args"]
        subcommand = "pytest" if spec.get("is_pytest") else args[0]
        assert subcommand not in _FORBIDDEN_AUTO_SUBCOMMANDS, (
            f"{kind} 子命令 {subcommand} 属禁用范围"
        )
        joined = " ".join(str(a) for a in args).lower()
        for bad in _FORBIDDEN_AUTO_TOKENS:
            assert bad not in joined, f"{kind} 参数含禁用命令片段 {bad}"


def test_auto_run_check_filters_research_even_if_schedule_drifts(monkeypatch):
    """纵深防御: 即使有人把研究任务写回 schedule, check 也不返回它。"""
    _set_history([])  # 全部从未跑过
    monkeypatch.setattr(app_mod, "_task_procs", {})
    monkeypatch.setattr(
        app_mod, "_AUTO_RUN_SCHEDULE",
        {"screen": "daily", "ml-train": "daily", "event-study": "daily"},
    )
    due_kinds = [d["kind"] for d in app_mod.auto_run_check()["due"]]
    assert "screen" in due_kinds
    assert "ml-train" not in due_kinds
    assert "event-study" not in due_kinds


def test_auto_run_trigger_never_queues_research_tasks(monkeypatch):
    captured: dict = {}

    class _Thread:
        def __init__(self, target=None, args=(), **kwargs):
            captured["args"] = args

        def start(self):
            pass

    monkeypatch.setattr(app_mod._th, "Thread", _Thread)
    monkeypatch.setattr(app_mod, "_task_procs", {})
    # 强行让 check 返回混入研究任务的 due 列表, 验证 trigger 硬过滤。
    monkeypatch.setattr(app_mod, "auto_run_check", lambda: {
        "due": [
            {"kind": "screen"}, {"kind": "ml-train"},
            {"kind": "event-study"}, {"kind": "track-record"},
        ],
        "running": [],
    })
    result = app_mod.auto_run_trigger()
    assert "ml-train" not in result["triggered"]
    assert "event-study" not in result["triggered"]
    assert "screen" in result["triggered"]
    # 传入后台队列的顺序里也不得含研究任务。
    queued = captured["args"][0] if captured.get("args") else []
    assert "ml-train" not in queued and "event-study" not in queued
