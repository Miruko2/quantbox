"""交易日 accepted 缺口监控的回归。

`complete_months()` 是全有全无的：8 月少一天，最早合格月对就从 8+9 变成 9+10，
正式裁决从 10 月初滑到 11 月初。因此这个监控的两类错误都很贵：
漏报（缺口没被发现）直接损失一个月日历时间；误报（把宽限期内的空缺算成缺口）
会让告警每天都响，然后被无视——效果等同漏报。
"""

from __future__ import annotations

import json
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quantbox.production import corpus_gap_monitor as mon
from quantbox.production.corpus_gap_monitor import (
    FORMAL_MONITOR_START,
    MONITOR_KIND,
    CorpusGapMonitorError,
    check_corpus_gaps,
    write_gap_report,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")

AUG = [
    "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07",
]


def _calendar(tmp_path, days=AUG):
    from quantbox.data.trading_calendar import (
        list_calendar_snapshots,
        refresh_calendar_snapshot,
    )

    directory = tmp_path / "calendar"
    if list_calendar_snapshots(directory):
        # 快照是追加式的，同一测试内多次检查复用同一份（不能覆盖）。
        return directory
    # 按整自然月请求：月份分母冻结需要"这一整月都问过了"的快照。
    refresh_calendar_snapshot(
        f"{days[0][:7]}-01", f"{days[-1][:7]}-31",
        calendar_dir=directory,
        fetcher=lambda s, e: [d for d in days if s <= d <= e],
        now=datetime(2026, 8, 1, 1, 2, 3, tzinfo=ZoneInfo("UTC")),
    )
    return directory


def _accept_day(data_root, day, *, pit=True, events=True, closed=True, audited=True):
    """造一份能通过（或刻意过不了）四条校验的当日语料。"""
    compact = day.replace("-", "")
    if pit:
        pit_dir = data_root / "pit"
        pit_dir.mkdir(parents=True, exist_ok=True)
        path = pit_dir / f"spot_{compact}.parquet"
        pd.DataFrame({"symbol": ["600000"], "passed_risk_filter": [True]}).to_parquet(
            path, index=False,
        )
        (path.parent / (path.name + ".sync.json")).write_text(json.dumps({
            "dataset": "ashare_pit", "date": compact,
            "closed": closed, "audit_passed": audited,
        }), encoding="utf-8")
    if events:
        ev_dir = data_root / "events" / "daily"
        ev_dir.mkdir(parents=True, exist_ok=True)
        path = ev_dir / f"{compact}.parquet"
        pd.DataFrame({"symbol": ["600000"], "key": ["lhb_buy"]}).to_parquet(
            path, index=False,
        )
        (path.parent / (path.name + ".sync.json")).write_text(json.dumps({
            "dataset": "ashare_events", "date": compact,
            "closed": closed, "audit_passed": audited,
        }), encoding="utf-8")


def _offline(_s, _e):
    return {"status": "cross_check_unavailable", "reason": "test_offline"}


def _run(tmp_path, *, now, days=AUG, provider=_offline, allow_replay_ledger=True):
    # 默认放行 replay 台账：绝大多数测试关心的是缺口分类本身。权威台账要求另有
    # TestFormalMonthsRequireAnAuthoritativeLedger 专门覆盖（默认是不放行的）。
    return check_corpus_gaps(
        start=days[0], end=days[-1],
        data_root=tmp_path / "data",
        calendar_dir=_calendar(tmp_path, days),
        now=now,
        index_days_provider=provider,
        allow_replay_ledger=allow_replay_ledger,
    )


class TestAcceptanceCriteria:
    def test_uses_strict_replay_verifier_itself_not_a_copy(self):
        """判据必须是回放模块本体，否则监控与判定器会各自"通过"。"""
        from pathlib import Path

        text = Path(mon.__file__).read_text(encoding="utf-8")
        assert "ScreenBacktest._verify_replay_sidecar" in text
        # 不得自己复制那四条判据
        for banned in ('"closed"', '"audit_passed"', "audit_sidecar_date_mismatch"):
            assert banned not in text, f"duplicated acceptance predicate: {banned}"

    def test_all_accepted_is_clean(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        assert out["accepted_dates"] == AUG
        assert out["overdue_gap_dates"] == []
        assert out["exit_code"] == 0
        assert out["verdict"] == "clean"

    def test_file_present_but_not_audited_is_rejected_not_missing(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        _accept_day(data_root, "2026-08-05", audited=False)
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        assert out["rejected_dates"] == ["2026-08-05"]
        assert out["overdue_gap_dates"] == []
        assert "sidecar_verification_failed" in out["blockers"]
        assert out["exit_code"] == 2
        row = next(r for r in out["per_date"] if r["date"] == "2026-08-05")
        assert any("snapshot_not_closed_or_audited" in r for r in row["reasons"])

    def test_events_missing_alone_blocks_the_day(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        (data_root / "events" / "daily" / "20260806.parquet").unlink()
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        assert "2026-08-06" in out["rejected_dates"] + out["overdue_gap_dates"]
        assert out["exit_code"] == 2

    def test_completely_missing_day_is_overdue_gap(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            if day != "2026-08-04":
                _accept_day(data_root, day)
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        assert out["overdue_gap_dates"] == ["2026-08-04"]
        assert "overdue_accepted_day_gap" in out["blockers"]


class TestTimingClassification:
    """到期规则：下一个**自然日** 08:40（Asia/Shanghai）。

    06:10 是恢复任务的启动时刻而非完成时刻（实测 2026-07-24 周五那份在周六 06:13
    才完成）；而"下一个**交易日**"会把周五的缺口拖到周一才暴露。

    **2026-08-22 从 06:30 改到 08:40**：早间恢复由 1 次（06:10）加到 3 次
    （06:10/07:10/08:10），截止必须晚于**最后一次**尝试，否则监控会在 07:10/08:10
    还要去补的时候先宣布 overdue。代价是缺口晚 2 小时被判。
    """

    def test_未收盘当日不算缺口(self, tmp_path):
        out = _run(tmp_path, now=datetime(2026, 8, 3, 10, 0, tzinfo=SHANGHAI))
        assert out["future_dates"] == AUG
        assert out["overdue_gap_dates"] == []
        assert out["exit_code"] == 0

    def test_收盘后仍在恢复宽限期内报_pending(self, tmp_path):
        out = _run(tmp_path, now=datetime(2026, 8, 3, 16, 0, tzinfo=SHANGHAI))
        assert out["pending_recovery_dates"] == ["2026-08-03"]
        assert out["overdue_gap_dates"] == []
        assert out["exit_code"] == 0

    def test_周一交易日次日周二0840到期(self, tmp_path):
        """2026-08-03 是周一 -> due_at 必须是周二 08-04 08:40。"""
        out = _run(tmp_path, now=datetime(2026, 8, 3, 16, 0, tzinfo=SHANGHAI))
        row = next(r for r in out["per_date"] if r["date"] == "2026-08-03")
        assert row["due_at"].startswith("2026-08-04T08:40")

    def test_周五交易日次日周六0840到期(self, tmp_path):
        """2026-08-07 是周五 -> due_at 是周六 08-08 08:40，不是下周一。

        恢复任务按自然日运行；按"下一个交易日"算会白丢两天反应时间。
        """
        out = _run(tmp_path, now=datetime(2026, 8, 7, 16, 0, tzinfo=SHANGHAI))
        row = next(r for r in out["per_date"] if r["date"] == "2026-08-07")
        assert row["due_at"].startswith("2026-08-08T08:40")
        # 周六 08:41 就该报逾期，而不是等到周一
        late = _run(tmp_path, now=datetime(2026, 8, 8, 8, 41, tzinfo=SHANGHAI))
        assert "2026-08-07" in late["overdue_gap_dates"]

    def test_0839仍是_pending_0841才_overdue(self, tmp_path):
        early = _run(tmp_path, now=datetime(2026, 8, 4, 8, 39, tzinfo=SHANGHAI))
        assert early["overdue_gap_dates"] == []
        assert "2026-08-03" in early["pending_recovery_dates"]
        late = _run(tmp_path, now=datetime(2026, 8, 4, 8, 41, tzinfo=SHANGHAI))
        assert late["overdue_gap_dates"] == ["2026-08-03"]
        assert late["exit_code"] == 2

    def test_早间三次尝试期间都还是_pending(self, tmp_path):
        """06:10/07:10/08:10 三次尝试都在宽限期内 —— 这正是把截止推到 08:40 的原因。

        旧口径（06:30）下 07:10 与 08:10 这两次尝试是在"已经被判 overdue"之后才跑的，
        那种红是假红。
        """
        for hh, mm in ((6, 11), (7, 11), (8, 11), (8, 39)):
            out = _run(tmp_path, now=datetime(2026, 8, 4, hh, mm, tzinfo=SHANGHAI))
            assert out["overdue_gap_dates"] == [], (hh, mm)
            assert "2026-08-03" in out["pending_recovery_dates"], (hh, mm)
            assert out["exit_code"] == 0, (hh, mm)

    def test_0610后0840前完成的恢复仍算accepted(self, tmp_path):
        """实测的恢复完成时刻（06:13）必须落在 accepted 一侧。"""
        data_root = tmp_path / "data"
        _accept_day(data_root, "2026-08-03")
        out = _run(tmp_path, now=datetime(2026, 8, 4, 6, 13, tzinfo=SHANGHAI))
        assert out["accepted_dates"] == ["2026-08-03"]
        assert out["overdue_gap_dates"] == []
        # 第三次尝试（08:10 起）落盘的恢复同样算 accepted
        third = _run(tmp_path, now=datetime(2026, 8, 4, 8, 13, tzinfo=SHANGHAI))
        assert third["accepted_dates"] == ["2026-08-03"]
        # 同一份恢复在 08:41 之后依然是 accepted（accepted 与时点无关）
        after = _run(tmp_path, now=datetime(2026, 8, 4, 8, 41, tzinfo=SHANGHAI))
        assert after["accepted_dates"] == ["2026-08-03"]

    def test_due_count_only_counts_expired_days(self, tmp_path):
        out = _run(tmp_path, now=datetime(2026, 8, 4, 8, 41, tzinfo=SHANGHAI))
        assert out["expected_count"] == len(AUG)
        assert out["due_count"] == 1

    def test_report_records_the_due_at_policy(self, tmp_path):
        from quantbox.production.corpus_gap_monitor import DUE_AT_POLICY

        out = _run(tmp_path, now=datetime(2026, 8, 4, 8, 41, tzinfo=SHANGHAI))
        assert out["due_at_policy"] == DUE_AT_POLICY
        assert "08:40" in out["due_at_policy"]
        # 策略串带版本：旧报告（06:30 口径）因此仍可辨识，不会被误当同一口径比较
        assert out["due_at_policy"].endswith("_v2")


class TestJulyIsInformationalOnly:
    def test_july_gaps_never_block(self, tmp_path):
        """7 月语料从 13 日才开始，历史不完整不得让监控永久 exit 2。"""
        july = ["2026-07-13", "2026-07-16", "2026-07-31"]
        out = _run(
            tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI), days=july,
        )
        assert out["overdue_gap_dates"] == []
        assert out["rejected_dates"] == []
        assert out["informational_dates"] == july
        assert out["exit_code"] == 0
        assert out["formal_monitor_start"] == FORMAL_MONITOR_START

    def test_august_in_the_same_window_still_blocks(self, tmp_path):
        days = ["2026-07-31", "2026-08-03"]
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI), days=days)
        assert out["overdue_gap_dates"] == ["2026-08-03"]
        assert out["informational_dates"] == ["2026-07-31"]
        assert out["exit_code"] == 2


class TestCrossCheck:
    def test_unavailable_is_not_a_conflict(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        assert out["cross_check"]["status"] == "cross_check_unavailable"
        assert out["cross_check"]["conflicts"] == []
        assert "trading_calendar_conflict_with_index" not in out["blockers"]
        assert out["exit_code"] == 0

    def test_conflict_blocks_and_is_not_auto_resolved(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)

        def provider(_s, _e):
            # 指数源少了 08-05：正是会把不完整月假判为完整的那个方向
            return {"status": "ok", "days": [d for d in AUG if d != "2026-08-05"]}

        out = _run(
            tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI), provider=provider,
        )
        assert out["cross_check"]["blocked_dates"] == ["2026-08-05"]
        assert "trading_calendar_conflict_with_index" in out["blockers"]
        assert out["exit_code"] == 2
        assert "chosen" not in out["cross_check"]

    def test_only_due_days_are_cross_checked(self, tmp_path):
        seen = {}

        def provider(start, end):
            seen["range"] = (start, end)
            return {"status": "ok", "days": AUG[:1]}

        out = _run(
            tmp_path, now=datetime(2026, 8, 4, 8, 41, tzinfo=SHANGHAI), provider=provider,
        )
        assert out["cross_check"]["comparison_window"] == ["2026-08-03", "2026-08-03"]
        assert seen["range"] == (AUG[0], AUG[-1])

    def test_index_source_empty_frame_is_unavailable(self, monkeypatch):
        """fetch_index_daily 失败时返回空表而不抛，空表必须被读成"源不可用"。"""
        import quantbox.data.ashare as ashare

        monkeypatch.setattr(
            ashare, "fetch_index_daily", lambda **_k: pd.DataFrame(),
        )
        out = mon._default_index_days("2026-08-01", "2026-08-31")
        assert out["status"] == "cross_check_unavailable"
        assert out["reason"] == "index_source_returned_empty"


class TestNecessaryInputs:
    def test_missing_calendar_snapshot_fails_closed(self, tmp_path):
        with pytest.raises(CorpusGapMonitorError, match="no verified calendar snapshot"):
            check_corpus_gaps(
                start="2026-08-03", end="2026-08-07",
                data_root=tmp_path / "data",
                calendar_dir=tmp_path / "empty",
                now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI),
                index_days_provider=_offline,
            )

    def test_report_binds_the_calendar_snapshot(self, tmp_path):
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        cal = out["calendar"]
        assert cal["snapshot"].startswith("ashare_trading_days_")
        assert len(cal["data_sha256"]) == 64
        assert len(cal["content_sha256"]) == 64
        assert cal["coverage_start"] == AUG[0] and cal["coverage_end"] == AUG[-1]
        assert out["cutoff_shanghai"].startswith("2026-08-12T09:00:00")


class TestReportPersistence:
    def test_atomic_write_and_no_overwrite(self, tmp_path):
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        directory = tmp_path / "reports"
        path = write_gap_report(out, report_dir=directory)
        assert path.is_file()
        assert json.loads(path.read_text(encoding="utf-8"))["kind"] == MONITOR_KIND
        with pytest.raises(CorpusGapMonitorError, match="refusing to overwrite"):
            write_gap_report(out, report_dir=directory)
        assert list(directory.glob("*.tmp")) == []

    def test_report_dir_is_inside_the_archive_scope(self):
        """报告必须落在已归档的 reports/automation 树内。"""
        from quantbox.production.data_archive import (
            IRREPLACEABLE,
            SERVER_IRREPLACEABLE,
        )
        from quantbox.production.corpus_gap_monitor import GAP_REPORT_DIR
        from quantbox.paths import ROOT

        rel = GAP_REPORT_DIR.relative_to(ROOT).as_posix()
        assert rel.startswith("reports/automation/")
        assert "reports/automation/**/*" in IRREPLACEABLE["forward_ledgers"]
        assert "reports/automation" in SERVER_IRREPLACEABLE


class TestFrozenMonthDivergenceIsAlsoABlockerHere:
    """reconcile 因偏离停止入账时，每日监控不能仍显示正常。"""

    def _ledger(self, tmp_path):
        from quantbox.production.corpus_ledger import freeze_month_denominator

        return freeze_month_denominator(
            "2026-08",
            ledger_path=tmp_path / "data" / "ledger" / "ashare_corpus_ledger.jsonl",
            calendar_dir=_calendar(tmp_path),
        )

    def test_clean_when_frozen_matches(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        self._ledger(tmp_path)
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        assert out["corpus_ledger"] == "present"
        assert out["frozen_month_divergence"] == []
        assert out["exit_code"] == 0

    def test_divergence_blocks_the_monitor_too(self, tmp_path):
        from quantbox.data.trading_calendar import refresh_calendar_snapshot

        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        self._ledger(tmp_path)
        # 更新的日历多出一天 -> 冻结分母偏离
        refresh_calendar_snapshot(
            "2026-08-01", "2026-08-31",
            calendar_dir=tmp_path / "calendar",
            fetcher=lambda s, e: [*AUG, "2026-08-10"],
            now=datetime(2026, 8, 20, 1, 2, 3, tzinfo=ZoneInfo("UTC")),
        )
        out = check_corpus_gaps(
            start="2026-08-01", end="2026-08-31",
            data_root=data_root,
            calendar_dir=tmp_path / "calendar",
            now=datetime(2026, 8, 25, 9, 0, tzinfo=SHANGHAI),
            index_days_provider=_offline,
        )
        assert "frozen_month_calendar_diverged" in out["blockers"]
        assert out["frozen_month_divergence"][0]["month"] == "2026-08"
        assert out["exit_code"] == 2

    def test_no_ledger_yet_is_not_a_blocker(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        assert out["corpus_ledger"] == "absent"
        assert out["exit_code"] == 0

    def test_monitor_does_not_write_the_ledger(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        entry = self._ledger(tmp_path)["entry"]
        ledger = data_root / "ledger" / "ashare_corpus_ledger.jsonl"
        before = ledger.read_bytes()
        _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        assert ledger.read_bytes() == before
        assert entry["kind"] == "month_denominator"


class TestReadOnlyContract:
    def test_monitor_does_not_touch_inputs(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        before = {
            p.relative_to(data_root).as_posix(): p.read_bytes()
            for p in data_root.rglob("*") if p.is_file()
        }
        _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        after = {
            p.relative_to(data_root).as_posix(): p.read_bytes()
            for p in data_root.rglob("*") if p.is_file()
        }
        assert before == after

    def test_monitor_declares_it_appends_no_ledger(self, tmp_path):
        out = _run(tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI))
        assert out["read_only"] is True
        assert out["appends_ledger"] is False


class TestFormalMonthsRequireAnAuthoritativeLedger:
    """2026-08-01 起的正式月份必须由 role=authoritative 且契约有效的台账承载。"""

    def test_default_blocks_when_there_is_no_authoritative_ledger(self, tmp_path):
        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        out = _run(
            tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI),
            allow_replay_ledger=False,
        )
        assert "no_authoritative_corpus_ledger" in out["blockers"]
        assert out["corpus_authority"]["checked"] is True
        assert out["corpus_authority"]["valid"] is False
        assert out["exit_code"] == 2

    def test_replay_only_ledger_does_not_satisfy_it(self, tmp_path):
        from quantbox.production.corpus_ledger import (
            ROLE_REPLAY_ONLY,
            create_authority_contract,
            default_ledger_path,
        )

        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        create_authority_contract(
            ROLE_REPLAY_ONLY, ledger_path=default_ledger_path(data_root),
        )
        out = _run(
            tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI),
            allow_replay_ledger=False,
        )
        assert out["corpus_authority"]["role"] == ROLE_REPLAY_ONLY
        assert "no_authoritative_corpus_ledger" in out["blockers"]
        assert out["exit_code"] == 2

    def test_authoritative_ledger_satisfies_it(self, tmp_path):
        from quantbox.production.corpus_ledger import (
            ROLE_AUTHORITATIVE,
            create_authority_contract,
            default_ledger_path,
        )

        data_root = tmp_path / "data"
        for day in AUG:
            _accept_day(data_root, day)
        create_authority_contract(
            ROLE_AUTHORITATIVE, ledger_path=default_ledger_path(data_root),
        )
        out = _run(
            tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI),
            allow_replay_ledger=False,
        )
        assert out["corpus_authority"]["valid"] is True
        assert "no_authoritative_corpus_ledger" not in out["blockers"]
        assert out["exit_code"] == 0

    def test_informational_july_check_is_not_affected(self, tmp_path):
        """7 月只作 informational，不因缺权威台账报错。"""
        july = ["2026-07-13", "2026-07-16", "2026-07-31"]
        out = _run(
            tmp_path, now=datetime(2026, 8, 12, 9, 0, tzinfo=SHANGHAI),
            days=july, allow_replay_ledger=False,
        )
        assert out["corpus_authority"]["checked"] is False
        assert out["blockers"] == []
        assert out["exit_code"] == 0
