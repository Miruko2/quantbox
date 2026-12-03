from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from quantbox.live.process_lock import ProcessLock
from quantbox.production.data_contract_check import (
    DataContractCheckAlreadyRunning,
    parse_junit_report,
    run_data_contract_check,
)
from quantbox.production.task_history import load_task_history


def _runner_with_cases(cases: list[tuple[str, str]], *, returncode: int = 0):
    def run(command, **kwargs):
        junit_arg = next(arg for arg in command if str(arg).startswith("--junitxml="))
        junit_path = Path(str(junit_arg).split("=", 1)[1])
        suite = ET.Element("testsuite")
        for name, status in cases:
            case = ET.SubElement(suite, "testcase", name=name, classname="contracts", time="0.1")
            if status == "skipped":
                ET.SubElement(case, "skipped", message="source unavailable")
            elif status == "failed":
                ET.SubElement(case, "failure", message="schema changed")
            elif status == "error":
                ET.SubElement(case, "error", message="collection error")
        junit_path.parent.mkdir(parents=True, exist_ok=True)
        ET.ElementTree(suite).write(junit_path, encoding="utf-8", xml_declaration=True)
        kwargs["stdout"].write("synthetic pytest output\n")
        return SimpleNamespace(returncode=returncode)

    return run


def test_parse_junit_counts_each_outcome(tmp_path):
    report = tmp_path / "report.xml"
    _runner_with_cases([
        ("one", "passed"),
        ("two", "skipped"),
        ("three", "failed"),
        ("four", "error"),
    ])([f"--junitxml={report}"], stdout=SimpleNamespace(write=lambda *_: None))

    parsed = parse_junit_report(report)
    assert {key: parsed[key] for key in ("total", "passed", "skipped", "failed", "errors")} == {
        "total": 4,
        "passed": 1,
        "skipped": 1,
        "failed": 1,
        "errors": 1,
    }


def test_all_passed_is_the_only_success(tmp_path):
    root = tmp_path / "repo"
    logs = root / "logs"
    seen: dict = {}
    base_runner = _runner_with_cases([("one", "passed"), ("two", "passed")])

    def runner(command, **kwargs):
        seen["command"] = list(command)
        return base_runner(command, **kwargs)

    result = run_data_contract_check(
        trigger="systemd_weekly",
        root=root,
        logs_dir=logs,
        command_runner=runner,
    )

    assert result["status"] == "passed"
    assert result["ok"] is True
    assert result["runner_exit_code"] == 0
    assert result["scheduled"] is True
    assert "--run-network" in seen["command"]
    assert seen["command"].index("--run-network") > next(
        i for i, value in enumerate(seen["command"])
        if str(value).endswith("test_data_contracts.py")
    )
    assert load_task_history(logs / "task_history.json", strict=True) == [result]
    assert (logs / "data_contract_checks" / "latest.json").is_file()


def test_skip_is_degraded_nonzero_and_not_a_false_green(tmp_path):
    root = tmp_path / "repo"
    logs = root / "logs"
    result = run_data_contract_check(
        trigger="dashboard",
        root=root,
        logs_dir=logs,
        command_runner=_runner_with_cases([("one", "passed"), ("two", "skipped")]),
    )

    assert result["status"] == "degraded_skipped"
    assert result["ok"] is False
    assert result["runner_exit_code"] == 2
    assert result["passed"] == 1 and result["skipped"] == 1


def test_pytest_failure_and_missing_evidence_fail_closed(tmp_path):
    failed_root = tmp_path / "failed"
    failed = run_data_contract_check(
        root=failed_root,
        logs_dir=failed_root / "logs",
        command_runner=_runner_with_cases([("one", "failed")], returncode=1),
    )
    assert failed["status"] == "failed"
    assert failed["runner_exit_code"] == 1

    missing_root = tmp_path / "missing"
    missing = run_data_contract_check(
        root=missing_root,
        logs_dir=missing_root / "logs",
        command_runner=lambda *args, **kwargs: SimpleNamespace(returncode=0),
    )
    assert missing["status"] == "runner_error"
    assert missing["ok"] is False
    assert "JUnit report missing" in missing["error"]


def test_runner_is_single_instance_across_dashboard_and_timer(tmp_path):
    logs = tmp_path / "logs"
    held = ProcessLock(logs / "data_contract_check.lock")
    held.acquire()
    try:
        with pytest.raises(DataContractCheckAlreadyRunning):
            run_data_contract_check(root=tmp_path, logs_dir=logs)
    finally:
        held.release()
