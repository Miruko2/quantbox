"""服务器语料维护链（Python 入口 + systemd unit）的契约与行为测试。

8 月开始时，采集 -> 入账 -> 缺口告警 -> 权威验证必须是一条闭环自动链，而且这条链
**不会**自动做治理动作、也不会放宽权威校验。

这里既测 unit 文件的契约（它们不会被 Python 执行，只能断言），也**真正执行**维护链
本身——正式起点门是语义约束，不能只靠读代码相信。
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from quantbox.paths import ROOT
from quantbox.production.corpus_gap_monitor import FORMAL_MONITOR_START
from quantbox.production.corpus_maintenance import LEDGER_START, run_maintenance

SHANGHAI = ZoneInfo("Asia/Shanghai")
DEPLOY = Path(ROOT) / "deploy" / "linux"
MAINTENANCE_SERVICE = DEPLOY / "quantbox-corpus-maintenance.service"
MAINTENANCE_TIMER = DEPLOY / "quantbox-corpus-maintenance.timer"
CALENDAR_SERVICE = DEPLOY / "quantbox-trading-calendar.service"
CALENDAR_TIMER = DEPLOY / "quantbox-trading-calendar.timer"
INSTALLER = DEPLOY / "install.sh"

UNIT_FILES = (
    MAINTENANCE_SERVICE, MAINTENANCE_TIMER, CALENDAR_SERVICE, CALENDAR_TIMER,
)

MAINTENANCE_COMMAND = (
    "/opt/quantbox/current/.venv/bin/python -m quantbox.cli corpus-ledger maintenance"
)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _offline(_s, _e):
    return {"status": "cross_check_unavailable", "reason": "test_offline"}


def _paths(tmp_path):
    return {
        "data_root": tmp_path / "data",
        "ledger_path": tmp_path / "data" / "ledger" / "ashare_corpus_ledger.jsonl",
        "calendar_dir": tmp_path / "calendar",
        "report_dir": tmp_path / "reports",
    }


# --------------------------------------------------------------- 正式起点门（行为）

class TestFormalStartGateActuallyRuns:
    """P0 复核：2026-08-01 之前跑整条链，ledger 必须不创建、不改变，且 exit 0。

    之前的 shell 版本固定执行 `reconcile --start 2026-07-01 --end $TODAY`，7 月运行时
    **不是**空窗口，所以「8 月前 no-op」这句话当时是错的：timer 随部署即 enable，若先于
    人工 `corpus-ledger init` 触发，就会去创建/写入一份身份未定的 ledger，或者因为服务器
    还没有日历快照而直接失败。
    """

    def test_july_run_does_not_create_the_ledger(self, tmp_path):
        p = _paths(tmp_path)
        out = run_maintenance(
            now=datetime(2026, 7, 31, 6, 35, tzinfo=SHANGHAI),
            index_days_provider=_offline, **p,
        )
        assert out["before_formal_start"] is True
        assert out["exit_code"] == 0
        assert not p["ledger_path"].exists(), "8 月前不得创建台账"
        assert not p["ledger_path"].parent.exists()

    def test_july_run_leaves_an_existing_ledger_byte_identical(self, tmp_path):
        from quantbox.production.corpus_ledger import (
            ROLE_AUTHORITATIVE,
            create_authority_contract,
        )

        p = _paths(tmp_path)
        create_authority_contract(ROLE_AUTHORITATIVE, ledger_path=p["ledger_path"])
        before = p["ledger_path"].read_bytes()
        out = run_maintenance(
            now=datetime(2026, 7, 31, 17, 30, tzinfo=SHANGHAI),
            index_days_provider=_offline, **p,
        )
        assert out["exit_code"] == 0
        assert p["ledger_path"].read_bytes() == before

    def test_july_run_skips_reconcile_with_a_named_reason(self, tmp_path):
        out = run_maintenance(
            now=datetime(2026, 7, 31, 6, 35, tzinfo=SHANGHAI),
            index_days_provider=_offline, **_paths(tmp_path),
        )
        step = next(s for s in out["steps"] if s["step"] == "reconcile")
        assert step["status"] == "skipped"
        assert step["reason"] == "before_formal_monitor_start"

    def test_july_run_still_writes_a_not_started_gap_report(self, tmp_path):
        p = _paths(tmp_path)
        out = run_maintenance(
            now=datetime(2026, 7, 31, 6, 35, tzinfo=SHANGHAI),
            index_days_provider=_offline, **p,
        )
        step = next(s for s in out["steps"] if s["step"] == "gap_check")
        assert step["verdict"] == "formal_monitoring_not_started"
        assert step["exit_code"] == 0
        assert Path(step["report_path"]).is_file()
        assert list(p["report_dir"].glob("gap_*.json"))

    def test_july_run_needs_no_calendar_snapshot_at_all(self, tmp_path):
        """服务器刚发布、还没跑过日历刷新时也不能失败。"""
        p = _paths(tmp_path)
        assert not p["calendar_dir"].exists()
        out = run_maintenance(
            now=datetime(2026, 7, 29, 6, 35, tzinfo=SHANGHAI),
            index_days_provider=_offline, **p,
        )
        assert out["exit_code"] == 0

    def test_the_gate_boundary_is_the_formal_start_itself(self, tmp_path):
        """2026-08-01 当天必须开始真正对账（此时会因缺日历而 fail-closed，可见即正确）。"""
        out = run_maintenance(
            now=datetime(2026, 8, 1, 6, 35, tzinfo=SHANGHAI),
            index_days_provider=_offline, **_paths(tmp_path),
        )
        assert out["before_formal_start"] is False
        step = next(s for s in out["steps"] if s["step"] == "reconcile")
        assert step["status"] == "failed"
        assert out["exit_code"] == 2

    def test_gate_uses_the_shared_constant(self):
        assert FORMAL_MONITOR_START == "2026-08-01"
        assert LEDGER_START == "2026-07-01"


class TestSequenceAndFaultTolerance:
    def test_reconcile_runs_before_gap_check(self, tmp_path):
        out = run_maintenance(
            now=datetime(2026, 8, 12, 6, 35, tzinfo=SHANGHAI),
            index_days_provider=_offline, **_paths(tmp_path),
        )
        assert [s["step"] for s in out["steps"]] == ["reconcile", "gap_check"]

    def test_gap_report_is_produced_even_when_reconcile_fails(self, tmp_path):
        p = _paths(tmp_path)
        out = run_maintenance(
            now=datetime(2026, 8, 12, 6, 35, tzinfo=SHANGHAI),
            index_days_provider=_offline, **p,
        )
        reconcile_step = next(s for s in out["steps"] if s["step"] == "reconcile")
        gap_step = next(s for s in out["steps"] if s["step"] == "gap_check")
        assert reconcile_step["status"] == "failed"
        assert gap_step["exit_code"] is not None
        assert out["exit_code"] == 2

    def test_exit_code_is_the_worst_step(self, tmp_path):
        out = run_maintenance(
            now=datetime(2026, 8, 12, 6, 35, tzinfo=SHANGHAI),
            index_days_provider=_offline, **_paths(tmp_path),
        )
        assert out["exit_code"] == max(s["exit_code"] for s in out["steps"])

    def test_never_relaxes_the_authority_check(self):
        import quantbox.production.corpus_maintenance as mnt

        body = "\n".join(
            line for line in _text(Path(mnt.__file__)).splitlines()
            if not line.lstrip().startswith("#")
        )
        assert "allow_replay_ledger=False" in body
        assert "allow_replay_ledger=True" not in body

    @pytest.mark.parametrize("forbidden", [
        "create_authority_contract",
        "freeze_month_denominator",
        "amend_month_denominator",
    ])
    def test_never_performs_governance_actions(self, forbidden):
        import quantbox.production.corpus_maintenance as mnt

        body = "\n".join(
            line for line in _text(Path(mnt.__file__)).splitlines()
            if not line.lstrip().startswith("#")
        )
        assert forbidden not in body


# ------------------------------------------------------------------ unit 文件契约

class TestUnitFiles:
    @pytest.mark.parametrize("path", UNIT_FILES, ids=lambda p: p.name)
    def test_file_exists(self, path):
        assert path.is_file(), path

    @pytest.mark.parametrize("path", UNIT_FILES, ids=lambda p: p.name)
    def test_no_crlf_and_no_bom(self, path):
        raw = path.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), "BOM"
        assert b"\r\n" not in raw, "CRLF"

    @pytest.mark.parametrize("path", UNIT_FILES, ids=lambda p: p.name)
    def test_installer_copies_the_unit(self, path):
        assert path.name in _text(INSTALLER)

    def test_no_wrapper_script_is_left_behind(self):
        """包装脚本已被单一 Python 入口取代；留着它就是第二份起点门实现。"""
        assert not (DEPLOY / "ashare_corpus_maintenance.sh").exists()
        assert "HELPER_SCRIPTS" not in _text(INSTALLER)

    def test_maintenance_service_runs_one_command(self):
        text = _text(MAINTENANCE_SERVICE)
        assert f"ExecStart={MAINTENANCE_COMMAND}" in text
        assert text.count("ExecStart=") == 1

    def test_maintenance_service_does_not_invoke_the_steps_separately(self):
        """两步顺序由单一入口保证，不靠 systemd 串联。"""
        directives = [
            line for line in _text(MAINTENANCE_SERVICE).splitlines()
            if line.startswith("ExecStart")
        ]
        joined = "\n".join(directives)
        assert "corpus-ledger reconcile" not in joined
        assert "trading-calendar gap-check" not in joined

    def test_calendar_refresh_is_a_separate_unit(self):
        assert "trading-calendar refresh" in _text(CALENDAR_SERVICE)
        assert "trading-calendar refresh" not in "\n".join(
            line for line in _text(MAINTENANCE_SERVICE).splitlines()
            if line.startswith("ExecStart")
        )


class TestSchedule:
    def test_formal_check_is_after_the_recovery_deadline(self):
        """2026-08-22：早间恢复 1 次 -> 3 次，截止与检查时刻同步往后（06:30/06:35 -> 08:40/08:45）。

        关系（而不是字面量）由
        `test_deploy_linux_units.py::test_gap_monitor_deadline_sits_after_the_last_morning_attempt`
        钉住；这里保留字面量，是为了让"有人只改了 timer 没改常量"在两个文件里都红。
        """
        from quantbox.production.corpus_gap_monitor import RECOVERY_DEADLINE

        assert (RECOVERY_DEADLINE.hour, RECOVERY_DEADLINE.minute) == (8, 40)
        assert "Mon..Sat *-*-* 08:45:00 Asia/Shanghai" in _text(MAINTENANCE_TIMER)

    def test_saturday_is_included(self):
        text = _text(MAINTENANCE_TIMER)
        assert "Mon..Sat" in text
        assert "Mon..Fri *-*-* 08:45" not in text

    def test_evening_state_record_on_weekdays(self):
        assert "Mon..Fri *-*-* 17:30:00 Asia/Shanghai" in _text(MAINTENANCE_TIMER)

    def test_calendar_refresh_is_weekly_sunday(self):
        assert "Sun *-*-* 02:45:00 Asia/Shanghai" in _text(CALENDAR_TIMER)

    @staticmethod
    def _duration(raw: str) -> timedelta:
        raw = raw.strip()
        if raw.endswith("min"):
            return timedelta(minutes=float(raw[:-3]))
        if raw.endswith("s"):
            return timedelta(seconds=float(raw[:-1]))
        raise AssertionError(f"unsupported systemd duration: {raw!r}")

    @staticmethod
    def _value(path: Path, key: str) -> str:
        for line in _text(path).splitlines():
            if line.startswith(f"{key}="):
                return line.split("=", 1)[1]
        raise AssertionError(f"{path.name} 缺 {key}")

    def test_calendar_latest_start_is_before_the_contract_audit(self):
        """算出来，不是声称：计划时刻 + 最大抖动 + AccuracySec 必须早于 03:00。

        原来的 03:00 + 10min + 5min 最晚 03:15 才启动，再加联网耗时就可能压到既有
        data-contract（Sun 03:20）上，所以当时"不重叠"的说法是错的。
        """
        planned = datetime(2026, 8, 2, 2, 45, tzinfo=SHANGHAI)
        assert self._value(CALENDAR_TIMER, "OnCalendar").startswith(
            "Sun *-*-* 02:45:00",
        )
        latest = (
            planned
            + self._duration(self._value(CALENDAR_TIMER, "RandomizedDelaySec"))
            + self._duration(self._value(CALENDAR_TIMER, "AccuracySec"))
        )
        assert latest <= datetime(2026, 8, 2, 3, 0, tzinfo=SHANGHAI), latest
        # 与既有周任务之间留出的实际运行余量
        contract = _text(DEPLOY / "quantbox-data-contract.timer")
        assert "Sun *-*-* 03:20:00" in contract
        assert latest < datetime(2026, 8, 2, 3, 20, tzinfo=SHANGHAI)

    def test_maintenance_jitter_stays_inside_the_due_at_margin(self):
        """抖动只向后延迟，但不得大到把 06:35 的检查推离到期判断的合理窗口之外。"""
        jitter = self._duration(self._value(MAINTENANCE_TIMER, "RandomizedDelaySec"))
        accuracy = self._duration(self._value(MAINTENANCE_TIMER, "AccuracySec"))
        assert jitter + accuracy <= timedelta(minutes=5), (jitter, accuracy)

    @pytest.mark.parametrize("path", [MAINTENANCE_TIMER, CALENDAR_TIMER],
                             ids=lambda p: p.name)
    def test_every_oncalendar_pins_asia_shanghai(self, path):
        lines = [
            line for line in _text(path).splitlines()
            if line.startswith("OnCalendar=")
        ]
        assert lines
        for line in lines:
            assert line.endswith("Asia/Shanghai"), line

    @pytest.mark.parametrize("path", [MAINTENANCE_TIMER, CALENDAR_TIMER],
                             ids=lambda p: p.name)
    def test_persistent_is_true(self, path):
        assert "Persistent=true" in _text(path)


class TestNoAutomatedGovernanceInUnits:
    @pytest.mark.parametrize("forbidden", [
        "corpus-ledger init", "freeze-month", "amend-month",
    ])
    @pytest.mark.parametrize("path", [MAINTENANCE_SERVICE, CALENDAR_SERVICE],
                             ids=lambda p: p.name)
    def test_units_never_run_governance_commands(self, path, forbidden):
        directives = [
            line for line in _text(path).splitlines()
            if line and not line.lstrip().startswith("#")
        ]
        assert all(forbidden not in line for line in directives)

    @pytest.mark.parametrize("path", [MAINTENANCE_SERVICE, CALENDAR_SERVICE],
                             ids=lambda p: p.name)
    def test_units_never_relax_the_authority_check(self, path):
        directives = [
            line for line in _text(path).splitlines()
            if line and not line.lstrip().startswith("#")
        ]
        assert all("--allow-replay-ledger" not in line for line in directives)

    def test_allow_replay_ledger_is_only_reachable_from_gap_check(self):
        offenders = []
        for path in (Path(ROOT) / "quantbox").rglob("*.py"):
            text = path.read_text(encoding="utf-8", errors="replace")
            if "allow_replay_ledger" not in text:
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel not in (
                "quantbox/production/corpus_gap_monitor.py",
                "quantbox/production/corpus_maintenance.py",
                "quantbox/cli_data_ops.py",
            ):
                offenders.append(rel)
        assert offenders == [], offenders

    def test_adjudicator_has_no_authority_relaxing_switch(self):
        import quantbox.research.strict_adjudicator as adj

        text = Path(adj.__file__).read_text(encoding="utf-8")
        for banned in ("allow_replay_ledger", "ROLE_REPLAY_ONLY", "require_role"):
            assert banned not in text, banned


class TestFailuresStayVisible:
    @staticmethod
    def _directives(path: Path) -> list[str]:
        return [
            line for line in _text(path).splitlines()
            if line and not line.lstrip().startswith("#")
        ]

    def test_maintenance_does_not_mask_exit_2(self):
        assert not any(
            line.startswith("SuccessExitStatus")
            for line in self._directives(MAINTENANCE_SERVICE)
        )

    def test_calendar_refresh_does_not_mask_failure_either(self):
        assert not any(
            line.startswith("SuccessExitStatus")
            for line in self._directives(CALENDAR_SERVICE)
        )

    def test_strict_replay_still_masks_its_expected_2(self):
        assert "SuccessExitStatus=2" in _text(
            DEPLOY / "quantbox-strict-replay.service",
        )


class TestNetworkingIsDocumentedHonestly:
    def test_maintenance_service_does_not_claim_to_be_fully_offline(self):
        """判定读本地快照；指数交叉校验可能联网。注释不得声称整条链离线。"""
        text = _text(MAINTENANCE_SERVICE).lower()
        assert "cross-check may reach the network" in text
        assert "not fully offline" in text
        assert "fully offline chain" not in text

    def test_module_docstring_states_the_same(self):
        import quantbox.production.corpus_maintenance as mnt

        doc = mnt.__doc__ or ""
        assert "可能" in doc and "degraded" in doc


class TestHardening:
    @pytest.mark.parametrize("path", [MAINTENANCE_SERVICE, CALENDAR_SERVICE],
                             ids=lambda p: p.name)
    def test_runs_as_quantbox_with_hardening(self, path):
        text = _text(path)
        assert "User=quantbox" in text
        assert "Type=oneshot" in text
        for flag in (
            "NoNewPrivileges=true", "PrivateTmp=true",
            "ProtectHome=true", "ProtectSystem=strict",
        ):
            assert flag in text, flag

    def test_maintenance_may_write_data_and_reports(self):
        assert "ReadWritePaths=/opt/quantbox/data /opt/quantbox/reports" in _text(
            MAINTENANCE_SERVICE,
        )

    def test_calendar_refresh_only_writes_data(self):
        assert "ReadWritePaths=/opt/quantbox/data" in _text(CALENDAR_SERVICE)
        assert "/opt/quantbox/reports" not in _text(CALENDAR_SERVICE)

    def test_no_install_section_on_services(self):
        for path in (MAINTENANCE_SERVICE, CALENDAR_SERVICE):
            sections = [
                line for line in _text(path).splitlines() if line.startswith("[")
            ]
            assert "[Install]" not in sections, path.name

    def test_timers_are_installable(self):
        for path in (MAINTENANCE_TIMER, CALENDAR_TIMER):
            assert "WantedBy=timers.target" in _text(path)
