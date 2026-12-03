"""S2 A股固定配置观察编排: 失败关闭、原子发布、幂等、单实例。"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quantbox.data.sync_manifest import write_dataset_sidecar
from quantbox.production.ashare_observer import (
    BACKLOG_NAME,
    STATUS_NAME,
    ObserverError,
    _InstanceLock,
    _record_observation_backlog,
    load_frozen_config,
    observation_already_published,
    observation_backlog,
    run_ashare_observation,
    run_daily_observation,
    select_daily_observation_date,
)

TZ = ZoneInfo("Asia/Shanghai")
NOW = datetime(2026, 7, 14, 16, 0, tzinfo=TZ)
DATE = "2026-07-14"
COMPACT = "20260714"


class _ScreenSpy:
    def __init__(self, report: dict, markdown: str = "# report") -> None:
        self.report = report
        self.markdown = markdown
        self.calls = 0

    def __call__(self, cfg: dict) -> dict:
        self.calls += 1
        return {"report": self.report, "markdown": self.markdown}


def _make_snapshot(
    data_root: Path, rel: str, dataset: str, *, closed: bool = True, audit: bool = True,
    captured_at: str = "2026-07-14T15:42:00",
    capture_mode: str = "same_day_close",
    market_date: str = DATE,
) -> None:
    path = data_root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": ["600000"], "close": [10.0]}).to_parquet(path)
    write_dataset_sidecar(path, {
        "dataset": dataset,
        "schema_version": 1,
        "date": COMPACT,
        "row_count": 1,
        "min_timestamp": "2026-07-14T15:00:00",
        "max_timestamp": "2026-07-14T15:00:00",
        "closed": closed,
        "audit_passed": audit,
        # 生产 sidecar 的真实形状：capture_mode/captured_at 是"什么时候看的"的证据，
        # 校验侧要拿它判盘内/盘后，缺了就必须失败关闭。
        "metadata": {
            "quality_claim": "test",
            "captured_at": captured_at,
            "capture_mode": capture_mode,
            "market_date": market_date,
        },
    })


def _seed_snapshots(data_root: Path, *, pit: bool = True, events: bool = True,
                    pit_closed: bool = True, events_closed: bool = True) -> None:
    if pit:
        _make_snapshot(data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit", closed=pit_closed)
    if events:
        _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events", closed=events_closed)


def _write_config(path: Path, *, top_n: int = 20) -> Path:
    path.write_text(json.dumps({
        "schema_version": 1,
        "config_version": f"test_v_{top_n}",
        "effective_date": "2026-07-14",
        "author": "tester",
        "screen": {"top_n": top_n, "candidate_pool": 300,
                   "with_news": True, "with_events": True},
        "cost_model": {
            "commission_bps": 2.5, "stamp_duty_sell_bps": 5.0, "slippage_bps": 5.0,
            "fill_rule": "next_trading_day_open", "eval_rule": "close",
        },
    }), encoding="utf-8")
    return path


def _report(picks: list[dict] | None = None, date: str = DATE) -> dict:
    return {"date": date, "picks": picks if picks is not None else [{"symbol": "600000"}],
            "data_warnings": []}


def _run(tmp_path, *, spy, config=None, market_date=DATE, **kw):
    config = config or _write_config(tmp_path / "cfg.json")
    return run_ashare_observation(
        date=kw.pop("date", DATE),
        config_path=config,
        screen_fn=spy,
        data_root=tmp_path / "data",
        reports_root=tmp_path / "reports",
        now=NOW,
        market_date=market_date,
        code_commit="testcommit",
        **kw,
    )


# --------------------------------------------------------------------------- #
# frozen config
# --------------------------------------------------------------------------- #

def test_real_v1_config_loads_with_stable_hash():
    path = Path("quantbox/production/configs/ashare_observer_v1.json")
    cfg, sha = load_frozen_config(path)
    assert cfg["config_version"] == "ashare_observer_v1"
    assert len(sha) == 64
    # deterministic
    assert load_frozen_config(path)[1] == sha


def test_config_missing_fields_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")
    with pytest.raises(ObserverError):
        load_frozen_config(bad)


# --------------------------------------------------------------------------- #
# happy path + atomic publish
# --------------------------------------------------------------------------- #

def test_happy_path_publishes_artifact_and_status(tmp_path):
    _seed_snapshots(tmp_path / "data")
    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy)

    assert status["status"] == "ok"
    assert spy.calls == 1
    assert status["inputs"]["config_sha256"]
    assert status["inputs"]["pit_sha256"]
    assert status["inputs"]["event_sha256"]
    assert status["inputs"]["code_commit"] == "testcommit"

    artifact = Path(status["artifact_path"])
    assert artifact.is_file()
    obs = json.loads(artifact.read_text(encoding="utf-8"))
    assert obs["report_date"] == DATE
    assert obs["inputs"]["pit"]["sha256"] == status["inputs"]["pit_sha256"]
    assert obs["observation_sha256"] == status["observation_sha256"]

    # compatible screen report + status + latest pointer all written
    assert (tmp_path / "reports" / f"screen_{COMPACT}.json").is_file()
    assert (tmp_path / "reports" / f"screen_{COMPACT}.md").is_file()
    assert (tmp_path / "reports" / "automation" / STATUS_NAME).is_file()
    assert (tmp_path / "reports" / "automation" / "latest_observation.json").is_file()


def test_empty_picks_is_legal_success(tmp_path):
    _seed_snapshots(tmp_path / "data")
    spy = _ScreenSpy(_report(picks=[]))
    status = _run(tmp_path, spy=spy)
    assert status["status"] == "ok"


# --------------------------------------------------------------------------- #
# trading-day gate (fail-closed, screen never runs)
# --------------------------------------------------------------------------- #

def test_non_trading_day_skips_without_running_screen(tmp_path):
    _seed_snapshots(tmp_path / "data")
    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy, market_date="2026-07-10")
    assert status["status"] == "skipped_non_trading_day"
    assert spy.calls == 0


def test_market_calendar_unavailable_fails_closed(tmp_path):
    _seed_snapshots(tmp_path / "data")
    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy, market_date=None)
    assert status["status"] == "failed"
    assert status["reason"] == "market_calendar_unavailable"
    assert spy.calls == 0


# --------------------------------------------------------------------------- #
# snapshot verification (fail-closed BEFORE screen)
# --------------------------------------------------------------------------- #

def test_missing_pit_snapshot_fails_before_screen(tmp_path):
    _seed_snapshots(tmp_path / "data", pit=False)
    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy)
    assert status["status"] == "failed"
    assert status["stage"] == "verify_snapshots"
    assert spy.calls == 0


def test_unclosed_pit_snapshot_fails(tmp_path):
    _seed_snapshots(tmp_path / "data", pit_closed=False)
    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy)
    assert status["status"] == "failed"
    assert status["stage"] == "verify_snapshots"
    assert spy.calls == 0


def test_missing_event_snapshot_fails(tmp_path):
    _seed_snapshots(tmp_path / "data", events=False)
    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy)
    assert status["status"] == "failed"
    assert spy.calls == 0


# --------------------------------------------------------------------------- #
# staging validation + last-good preservation
# --------------------------------------------------------------------------- #

def test_duplicate_symbols_rejected_and_last_good_preserved(tmp_path):
    _seed_snapshots(tmp_path / "data")
    reports = tmp_path / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    last_good = reports / f"screen_{COMPACT}.json"
    last_good.write_text(json.dumps({"date": DATE, "picks": [{"symbol": "LASTGOOD"}]}),
                         encoding="utf-8")

    spy = _ScreenSpy(_report(picks=[{"symbol": "600000"}, {"symbol": "600000"}]))
    status = _run(tmp_path, spy=spy)
    assert status["status"] == "failed"
    assert status["stage"] == "validate_report"
    # last-good screen report untouched
    assert json.loads(last_good.read_text(encoding="utf-8"))["picks"][0]["symbol"] == "LASTGOOD"


def test_report_date_mismatch_rejected(tmp_path):
    _seed_snapshots(tmp_path / "data")
    spy = _ScreenSpy(_report(date="2026-07-13"))
    status = _run(tmp_path, spy=spy)
    assert status["status"] == "failed"
    assert status["stage"] == "validate_report"


# --------------------------------------------------------------------------- #
# idempotency + config change
# --------------------------------------------------------------------------- #

def test_same_date_config_is_idempotent(tmp_path):
    _seed_snapshots(tmp_path / "data")
    cfg = _write_config(tmp_path / "cfg.json")
    spy = _ScreenSpy(_report())
    first = _run(tmp_path, spy=spy, config=cfg)
    second = _run(tmp_path, spy=spy, config=cfg)
    assert first["status"] == "ok"
    assert second["status"] == "already_present"
    assert second["idempotent_reuse"] is True
    assert spy.calls == 1  # screen not re-run


def test_force_reruns_screen(tmp_path):
    _seed_snapshots(tmp_path / "data")
    cfg = _write_config(tmp_path / "cfg.json")
    spy = _ScreenSpy(_report())
    _run(tmp_path, spy=spy, config=cfg)
    forced = _run(tmp_path, spy=spy, config=cfg, force=True)
    assert forced["status"] == "ok"
    assert spy.calls == 2


def test_different_config_does_not_overwrite_other_artifact(tmp_path):
    _seed_snapshots(tmp_path / "data")
    cfg_a = _write_config(tmp_path / "a.json", top_n=20)
    cfg_b = _write_config(tmp_path / "b.json", top_n=10)
    spy = _ScreenSpy(_report())
    status_a = _run(tmp_path, spy=spy, config=cfg_a)
    status_b = _run(tmp_path, spy=spy, config=cfg_b)
    assert status_a["artifact_path"] != status_b["artifact_path"]
    assert Path(status_a["artifact_path"]).is_file()
    assert Path(status_b["artifact_path"]).is_file()


# --------------------------------------------------------------------------- #
# single instance lock
# --------------------------------------------------------------------------- #

def test_instance_lock_blocks_second_holder(tmp_path):
    lock_path = tmp_path / ".lock"
    with _InstanceLock(lock_path):
        with pytest.raises(ObserverError):
            with _InstanceLock(lock_path):
                pass
    # released on exit -> re-acquirable
    with _InstanceLock(lock_path):
        pass


# --------------------------------------------------------------------------- #
# run_daily_observation (systemd oneshot orchestration)
# --------------------------------------------------------------------------- #

def _daily(
    tmp_path, *, spy, pit_fn, events_fn, market_date=DATE,
    market_status=None, market_reason=None, market_details=None,
    cfg=None, force=False,
):
    cfg = cfg or _write_config(tmp_path / "cfg.json")
    return run_daily_observation(
        config_path=cfg, screen_fn=spy,
        snapshot_pit_fn=pit_fn, snapshot_events_fn=events_fn,
        market_date=market_date, market_status=market_status,
        market_reason=market_reason, market_details=market_details,
        now=NOW,
        data_root=tmp_path / "data", reports_root=tmp_path / "reports",
        code_commit="testcommit", force=force,
    )


def test_daily_trading_day_snapshots_then_observes(tmp_path):
    data_root = tmp_path / "data"
    calls = {"pit": 0, "events": 0}

    def pit():
        calls["pit"] += 1
        _make_snapshot(data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit")

    def events():
        calls["events"] += 1
        _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    spy = _ScreenSpy(_report())
    status = _daily(tmp_path, spy=spy, pit_fn=pit, events_fn=events)
    assert status["status"] == "ok"
    assert calls == {"pit": 1, "events": 1}
    assert spy.calls == 1


def test_preopen_target_selector_recovers_latest_prior_trading_day():
    now = datetime(2026, 7, 16, 6, 10, tzinfo=TZ)
    target = select_daily_observation_date(
        now=now,
        trade_dates=pd.to_datetime(["2026-07-14", "2026-07-15", "2026-07-16"]),
    )
    assert target == "2026-07-15"


def test_historical_target_rejected_after_preopen_cutoff():
    now = datetime(2026, 7, 16, 9, 15, tzinfo=TZ)
    with pytest.raises(ObserverError, match="recovery window closed"):
        select_daily_observation_date(
            now=now,
            trade_dates=[],
            requested_date="2026-07-15",
        )


def test_same_day_target_rejected_while_the_session_is_still_open():
    """09:15--15:10 之间没有合法目标：宁可失败，也不能拍一张盘中价当月收盘。

    2026-11-26 的开机补跑落在 14:54:57，旧实现"09:15 之后一律瞄准今天"，于是把
    盘中报价写成了 ``capture_mode=same_day_close`` 的收盘 PIT。
    """
    now = datetime(2026, 11, 26, 14, 54, 57, tzinfo=TZ)
    with pytest.raises(ObserverError, match="has not closed yet"):
        select_daily_observation_date(now=now, trade_dates=[])


def test_requested_today_rejected_before_the_close_cutoff():
    now = datetime(2026, 11, 26, 10, 0, tzinfo=TZ)
    with pytest.raises(ObserverError, match="has not closed yet"):
        select_daily_observation_date(
            now=now, trade_dates=[], requested_date="2026-11-26",
        )


def test_same_day_target_allowed_after_the_close_cutoff():
    now = datetime(2026, 11, 26, 15, 40, tzinfo=TZ)
    assert select_daily_observation_date(now=now, trade_dates=[]) == "2026-11-26"


def test_preopen_without_a_confirmed_prior_day_fails_closed():
    """盘前拿不到任何已确认交易日时不能退化成"瞄准今天"——那是给上一场收盘贴今天的标签。"""
    now = datetime(2026, 11, 26, 6, 10, tzinfo=TZ)
    with pytest.raises(ObserverError, match="no confirmed prior trading day"):
        select_daily_observation_date(now=now, trade_dates=[])


def test_daily_non_trading_day_skips_snapshots_and_screen(tmp_path):
    calls = {"n": 0}

    def bump():
        calls["n"] += 1

    spy = _ScreenSpy(_report())
    status = _daily(tmp_path, spy=spy, pit_fn=bump, events_fn=bump, market_date="2026-07-10")
    assert status["status"] == "skipped_non_trading_day"
    assert calls["n"] == 0
    assert spy.calls == 0


def test_daily_market_unavailable_fails_without_snapshots(tmp_path):
    calls = {"n": 0}

    def bump():
        calls["n"] += 1

    spy = _ScreenSpy(_report())
    status = _daily(tmp_path, spy=spy, pit_fn=bump, events_fn=bump, market_date=None)
    assert status["status"] == "failed"
    assert status["reason"] == "market_calendar_unavailable"
    assert calls["n"] == 0
    assert spy.calls == 0


def test_daily_idempotent_retry_skips_snapshots_and_screen(tmp_path):
    data_root = tmp_path / "data"
    calls = {"pit": 0}

    def pit():
        calls["pit"] += 1
        _make_snapshot(data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit")

    def events():
        _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    spy = _ScreenSpy(_report())
    cfg = _write_config(tmp_path / "cfg.json")
    first = _daily(tmp_path, spy=spy, pit_fn=pit, events_fn=events, cfg=cfg)
    second = _daily(tmp_path, spy=spy, pit_fn=pit, events_fn=events, cfg=cfg)
    assert first["status"] == "ok"
    assert second["status"] == "already_present"
    assert calls["pit"] == 1  # retry did not re-snapshot
    assert spy.calls == 1  # retry did not re-run screen


def test_daily_runs_tracking_after_success_and_idempotent_retry(tmp_path):
    data_root = tmp_path / "data"

    def pit():
        _make_snapshot(data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit")

    def events():
        _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    cfg = _write_config(tmp_path / "cfg.json")
    spy = _ScreenSpy(_report())
    tracked = []

    def track(day):
        tracked.append(day)
        return {"status": "ok", "evaluation_as_of": day}

    kwargs = dict(
        config_path=cfg, screen_fn=spy, snapshot_pit_fn=pit,
        snapshot_events_fn=events, market_date=DATE, now=NOW,
        data_root=data_root, reports_root=tmp_path / "reports",
        code_commit="testcommit", track_outcomes_fn=track,
    )
    first = run_daily_observation(**kwargs)
    second = run_daily_observation(**kwargs)

    assert first["status"] == "ok"
    assert second["status"] == "already_present"
    assert tracked == [DATE, DATE]
    assert second["tracking"]["status"] == "ok"


def test_daily_tracking_failure_does_not_invalidate_observation(tmp_path):
    data_root = tmp_path / "data"

    def pit():
        _make_snapshot(data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit")

    def events():
        _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    def fail_tracking(_day):
        raise RuntimeError("index unavailable")

    status = run_daily_observation(
        config_path=_write_config(tmp_path / "cfg.json"),
        screen_fn=_ScreenSpy(_report()), snapshot_pit_fn=pit,
        snapshot_events_fn=events, market_date=DATE, now=NOW,
        data_root=data_root, reports_root=tmp_path / "reports",
        code_commit="testcommit", track_outcomes_fn=fail_tracking,
    )

    assert status["status"] == "ok"
    assert status["stage"] == "published"
    assert status["tracking"]["status"] == "failed"
    assert "index unavailable" in status["tracking"]["reason"]


def test_observation_already_published_helper(tmp_path):
    data_root = tmp_path / "data"
    reports = tmp_path / "reports"
    _seed_snapshots(data_root)
    cfg = _write_config(tmp_path / "cfg.json")
    spy = _ScreenSpy(_report())
    assert observation_already_published(date=DATE, config_path=cfg, reports_root=reports) is False
    run_ashare_observation(
        date=DATE, config_path=cfg, screen_fn=spy,
        data_root=data_root, reports_root=reports, now=NOW,
        market_date=DATE, code_commit="c",
    )
    assert observation_already_published(date=DATE, config_path=cfg, reports_root=reports) is True


def test_explicit_trading_day_with_stale_market_data_fails(tmp_path):
    calls = {"n": 0}

    def bump():
        calls["n"] += 1

    spy = _ScreenSpy(_report())
    details = {
        "status": "market_data_stale", "target_date": DATE,
        "market_date": "2026-07-13", "is_trading_day": True,
    }
    status = _daily(
        tmp_path, spy=spy, pit_fn=bump, events_fn=bump,
        market_date="2026-07-13", market_status="market_data_stale",
        market_reason="trading_day_close_not_ready: latest_market_date=2026-07-13",
        market_details=details,
    )
    assert status["status"] == "failed"
    assert status["exit_code"] == 2
    assert status["stage"] == "trading_day_check"
    assert "close_not_ready" in status["reason"]
    assert status["inputs"]["market_readiness"] == details
    assert calls["n"] == 0
    assert spy.calls == 0
    pending = observation_backlog(tmp_path / "reports")
    assert [row["date"] for row in pending] == [DATE]
    assert (tmp_path / "reports" / "automation" / BACKLOG_NAME).is_file()


def test_successful_daily_retry_clears_persisted_backlog(tmp_path):
    reports = tmp_path / "reports"
    automation = reports / "automation"
    automation.mkdir(parents=True)
    (automation / BACKLOG_NAME).write_text(json.dumps({
        "schema_version": 1,
        "pending": [{"date": DATE, "stage": "trading_day_check", "reason": "stale"}],
    }), encoding="utf-8")
    data_root = tmp_path / "data"

    def pit():
        _make_snapshot(data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit")

    def events():
        _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    status = _daily(tmp_path, spy=_ScreenSpy(_report()), pit_fn=pit, events_fn=events)
    assert status["status"] == "ok"
    assert observation_backlog(reports) == []
    payload = json.loads((automation / BACKLOG_NAME).read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["history"][0]["date"] == DATE
    assert payload["history"][0]["resolution"] == "recovered"
    assert payload["history"][0]["recoverable"] is False


def test_later_success_archives_old_v1_backlog_without_fabricating_snapshot(tmp_path):
    reports = tmp_path / "reports"
    automation = reports / "automation"
    automation.mkdir(parents=True)
    old_date = "2026-07-13"
    (automation / BACKLOG_NAME).write_text(json.dumps({
        "schema_version": 1,
        "pending": [{"date": old_date, "stage": "screen", "reason": "old failure"}],
    }), encoding="utf-8")
    data_root = tmp_path / "data"

    def pit():
        _make_snapshot(data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit")

    def events():
        _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    status = _daily(tmp_path, spy=_ScreenSpy(_report()), pit_fn=pit, events_fn=events)

    assert status["status"] == "ok"
    assert observation_backlog(reports) == []
    payload = json.loads((automation / BACKLOG_NAME).read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    assert payload["pending"] == []
    assert payload["history"] == [{
        "date": old_date,
        "stage": "screen",
        "reason": "old failure",
        "resolution": "superseded_by_later_close",
        "recoverable": False,
        "archived_at": payload["history"][0]["archived_at"],
        "superseded_by": DATE,
    }]
    assert not (data_root / "pit" / "spot_20260713.parquet").exists()


@pytest.mark.parametrize("schema_version", [3, "2", True])
def test_backlog_writer_rejects_unknown_or_invalid_schema_without_mutation(
    tmp_path, schema_version,
):
    reports = tmp_path / "reports"
    path = reports / "automation" / BACKLOG_NAME
    path.parent.mkdir(parents=True)
    original = (
        json.dumps({
            "schema_version": schema_version,
            "pending": [{"date": DATE, "stage": "screen"}],
            "future_audit_field": {"must_survive": True},
        }, ensure_ascii=False, separators=(",", ":")) + "\n"
    ).encode("utf-8")
    path.write_bytes(original)

    with pytest.raises(ObserverError, match="unsupported schema_version"):
        _record_observation_backlog(
            reports_root=reports,
            date=DATE,
            status={"status": "ok"},
        )

    assert path.read_bytes() == original


def test_v2_history_is_preserved_and_success_is_not_archived_twice(tmp_path):
    reports = tmp_path / "reports"
    path = reports / "automation" / BACKLOG_NAME
    path.parent.mkdir(parents=True)
    existing_history = {
        "date": "2026-07-10",
        "stage": "screen",
        "reason": "historical failure",
        "resolution": "superseded_by_later_close",
        "recoverable": False,
        "archived_at": "2026-07-15T00:00:00+00:00",
        "superseded_by": "2026-07-14",
        "future_safe_metadata": {"source": "preserve-verbatim", "count": 1},
    }
    path.write_text(json.dumps({
        "schema_version": 2,
        "updated_at": "2026-07-15T00:00:00+00:00",
        "pending": [{"date": DATE, "stage": "screen", "reason": "retry me"}],
        "history": [existing_history],
    }), encoding="utf-8")

    status = {"status": "ok"}
    _record_observation_backlog(reports_root=reports, date=DATE, status=status)
    first = json.loads(path.read_text(encoding="utf-8"))
    _record_observation_backlog(reports_root=reports, date=DATE, status=status)
    second = json.loads(path.read_text(encoding="utf-8"))

    assert first["history"][0] == existing_history
    assert second["history"][0] == existing_history
    assert [row["resolution"] for row in second["history"]].count("recovered") == 1
    assert len(second["history"]) == 2
    assert second["pending"] == []


def test_explicit_calendar_holiday_skips(tmp_path):
    calls = {"n": 0}

    def bump():
        calls["n"] += 1

    spy = _ScreenSpy(_report())
    status = _daily(
        tmp_path, spy=spy, pit_fn=bump, events_fn=bump,
        market_date=None, market_status="non_trading_day",
        market_reason="calendar_confirmed_non_trading_day",
        market_details={"status": "non_trading_day", "is_trading_day": False},
    )
    assert status["status"] == "skipped_non_trading_day"
    assert status["reason"] == "calendar_confirmed_non_trading_day"
    assert calls["n"] == 0
    assert spy.calls == 0


# --------------------------------------------------------------------------- #
# PIT 采集时间窗：sidecar 的 closed 只说明"作者以为写完了"，不说明"什么时候看的"
# --------------------------------------------------------------------------- #

def test_intraday_pit_capture_is_rejected_at_verification(tmp_path):
    """closed=true + audit_passed=true 也不够：captured_at 必须晚于收盘。

    这是 2026-11-26 那份 sidecar 的真实形状（captured_at 14:54:57，收盘前 5 分钟）。
    """
    data_root = tmp_path / "data"
    _make_snapshot(
        data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit",
        captured_at="2026-07-14T14:54:57",
    )
    _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy)

    assert status["status"] == "failed"
    assert status["stage"] == "verify_snapshots"
    assert "capture window invalid" in status["reason"]
    assert "before the 15:10 close cutoff" in status["reason"]
    assert spy.calls == 0, "校验失败必须挡在 screen 之前"
    assert status["artifact_path"] is None


def test_preopen_recovery_capture_is_still_accepted(tmp_path):
    """不能把合法通道一起挡掉：次日 09:15 之前补的是上一场收盘。"""
    data_root = tmp_path / "data"
    _make_snapshot(
        data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit",
        captured_at="2026-07-15T06:12:00", capture_mode="preopen_recovery",
    )
    _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy)

    assert status["status"] == "ok"
    assert spy.calls == 1


def test_preopen_recovery_capture_after_the_cutoff_is_rejected(tmp_path):
    data_root = tmp_path / "data"
    _make_snapshot(
        data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit",
        captured_at="2026-07-15T09:40:00", capture_mode="preopen_recovery",
    )
    _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy)

    assert status["status"] == "failed"
    assert status["stage"] == "verify_snapshots"
    assert "09:15 cutoff" in status["reason"]


def test_pit_sidecar_without_a_capture_stamp_is_rejected(tmp_path):
    """没有采集时刻就无法证明它是收盘价——失败关闭，不猜。"""
    data_root = tmp_path / "data"
    _make_snapshot(
        data_root, f"pit/spot_{COMPACT}.parquet", "ashare_pit", captured_at="",
    )
    _make_snapshot(data_root, f"events/daily/{COMPACT}.parquet", "ashare_events")

    spy = _ScreenSpy(_report())
    status = _run(tmp_path, spy=spy)

    assert status["status"] == "failed"
    assert status["stage"] == "verify_snapshots"
    assert "no captured_at" in status["reason"]


# --------------------------------------------------------------------------- #
# 幂等复用必须核对 artifact 绑定的证据还在
# --------------------------------------------------------------------------- #

def test_idempotent_reuse_fails_when_the_bound_snapshot_is_gone(tmp_path):
    """artifact 存在 != 这天还好；它绑定的 PIT 没了就必须说出来，不能静默复用。"""
    data_root = tmp_path / "data"
    _seed_snapshots(data_root)
    spy = _ScreenSpy(_report())

    first = _run(tmp_path, spy=spy)
    assert first["status"] == "ok"

    (data_root / "pit" / f"spot_{COMPACT}.parquet").unlink()
    second = _run(tmp_path, spy=spy)

    assert second["status"] == "failed"
    assert second["stage"] == "idempotent_inputs"
    assert "is gone" in second["reason"]
    assert spy.calls == 1, "不能悄悄重跑 screen 掩盖证据缺失"


def test_idempotent_reuse_fails_when_the_bound_snapshot_changed(tmp_path):
    data_root = tmp_path / "data"
    _seed_snapshots(data_root)
    spy = _ScreenSpy(_report())
    assert _run(tmp_path, spy=spy)["status"] == "ok"

    # 同一路径、不同内容：hash 对不上就是证据换了
    (data_root / "pit" / f"spot_{COMPACT}.parquet").write_bytes(b"not the same bytes")

    second = _run(tmp_path, spy=spy)
    assert second["status"] == "failed"
    assert second["stage"] == "idempotent_inputs"
    assert "changed since publication" in second["reason"]
