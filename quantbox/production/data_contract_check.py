"""Independent, auditable runner for public-data contract tests.

Pytest treats a suite containing only passed and skipped tests as exit code 0.
For an external data-source audit that is misleading: an unavailable source is
degraded, not healthy.  This runner parses JUnit evidence, records pass/fail/
skip separately, and returns success only when every collected contract passes.
"""

from __future__ import annotations

from datetime import datetime, timedelta as _timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable
from uuid import uuid4
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

from quantbox.live.process_lock import AlreadyRunningError, ProcessLock
from quantbox.paths import LOGS_DIR, ROOT
from quantbox.production.task_history import append_task_history, atomic_write_json


VALID_TRIGGERS = frozenset({"manual_cli", "dashboard", "systemd_weekly"})
MAX_JUNIT_BYTES = 10 * 1024 * 1024


class DataContractCheckError(RuntimeError):
    """The audit runner could not produce trustworthy evidence."""


class DataContractCheckAlreadyRunning(DataContractCheckError):
    """Another process owns the single-instance audit lock."""


def _now_shanghai() -> datetime:
    return datetime.now(ZoneInfo("Asia/Shanghai"))


def parse_junit_report(path: str | Path) -> dict:
    """Parse per-test JUnit outcomes instead of trusting pytest's exit code."""
    report = Path(path)
    try:
        size = report.stat().st_size
    except OSError as exc:
        raise DataContractCheckError(f"JUnit report missing: {report}") from exc
    if size <= 0 or size > MAX_JUNIT_BYTES:
        raise DataContractCheckError(f"JUnit report size outside allowed range: {size}")
    try:
        root = ET.parse(report).getroot()
    except (ET.ParseError, OSError) as exc:
        raise DataContractCheckError(f"invalid JUnit report: {exc}") from exc

    cases: list[dict] = []
    counts = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    for case in root.iter("testcase"):
        status = "passed"
        count_key = "passed"
        detail = ""
        for candidate in ("failure", "error", "skipped"):
            child = case.find(candidate)
            if child is not None:
                status = {"failure": "failed", "error": "error", "skipped": "skipped"}[candidate]
                count_key = {"failure": "failed", "error": "errors", "skipped": "skipped"}[candidate]
                detail = str(child.get("message") or child.text or "").strip()[:1000]
                break
        counts[count_key] += 1
        row = {
            "id": ".".join(
                part for part in (str(case.get("classname") or ""), str(case.get("name") or ""))
                if part
            ),
            "status": status,
            "duration_s": float(case.get("time") or 0.0),
        }
        if detail:
            row["detail"] = detail
        cases.append(row)

    if not cases:
        raise DataContractCheckError("JUnit report contains no test cases")
    return {"total": len(cases), **counts, "cases": cases}


def _result_status(summary: dict, pytest_exit_code: int) -> tuple[str, bool, int]:
    if summary["failed"] or summary["errors"] or pytest_exit_code != 0:
        return "failed", False, 1
    if summary["skipped"]:
        return "degraded_skipped", False, 2
    if summary["passed"] != summary["total"]:
        return "runner_error", False, 1
    return "passed", True, 0


def _relative_artifact(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def run_data_contract_check(
    *,
    trigger: str = "manual_cli",
    root: Path = ROOT,
    logs_dir: Path = LOGS_DIR,
    command_runner: Callable[..., object] = subprocess.run,
    timeout_s: int = 1200,
) -> dict:
    """Run the frozen contract suite once and persist structured evidence."""
    if trigger not in VALID_TRIGGERS:
        raise DataContractCheckError(f"invalid trigger: {trigger}")
    root = Path(root).resolve()
    logs_dir = Path(logs_dir)
    task_log_dir = logs_dir / "tasks"
    evidence_dir = logs_dir / "data_contract_checks"
    runtime_home = logs_dir / "data_contract_home"
    task_log_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    runtime_home.mkdir(parents=True, exist_ok=True)

    lock_path = logs_dir / "data_contract_check.lock"
    if lock_path.is_symlink():
        raise DataContractCheckError(f"refusing symlink lock: {lock_path}")
    lock = ProcessLock(lock_path)
    try:
        lock.acquire()
    except AlreadyRunningError as exc:
        raise DataContractCheckAlreadyRunning("data contract check is already running") from exc

    started_dt = _now_shanghai()
    started_mono = time.monotonic()
    run_id = f"{started_dt.strftime('%Y%m%dT%H%M%S%z')}-{os.getpid()}-{uuid4().hex[:8]}"
    junit_path = evidence_dir / f"{run_id}.xml"
    latest_path = evidence_dir / "latest.json"
    # Keep evidence output separate from the Dashboard's outer task log.  The
    # Dashboard subprocess captures this CLI's final JSON in tasks/data-check.log;
    # sharing that pathname with pytest would create two truncating writers.
    log_path = evidence_dir / f"{run_id}.log"
    basetemp = logs_dir / ".pytest_data_contract"
    if log_path.is_symlink() or junit_path.is_symlink():
        lock.release()
        raise DataContractCheckError("refusing symlink audit artifact")

    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "no:cacheprovider",
        f"--basetemp={basetemp}",
        f"--junitxml={junit_path}",
        str(root / "tests" / "test_data_contracts.py"),
        # 生产入口的职责就是执行活数据源契约；不显式放行时，conftest 会把
        # 整个模块跳过，得到“pytest exit 0 + 10/10 skipped”的假执行。
        "--run-network",
        "-q",
    ]
    pytest_exit_code = -1
    summary: dict = {"total": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "cases": []}
    runner_error = ""
    try:
        env = {
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "TQDM_DISABLE": "1",
            "HOME": str(runtime_home),
            "XDG_CACHE_HOME": str(runtime_home / ".cache"),
            "MPLCONFIGDIR": str(runtime_home / ".matplotlib"),
        }
        with log_path.open("w", encoding="utf-8", newline="\n") as handle:
            try:
                completed = command_runner(
                    command,
                    cwd=str(root),
                    env=env,
                    stdout=handle,
                    stderr=subprocess.STDOUT,
                    timeout=timeout_s,
                    check=False,
                )
                pytest_exit_code = int(getattr(completed, "returncode"))
                summary = parse_junit_report(junit_path)
            except subprocess.TimeoutExpired:
                runner_error = f"pytest timed out after {timeout_s}s"
            except Exception as exc:  # noqa: BLE001 evidence errors must be persisted
                runner_error = f"{type(exc).__name__}: {exc}"[:1000]

        if runner_error:
            status, ok, runner_exit_code = "runner_error", False, 1
        else:
            status, ok, runner_exit_code = _result_status(summary, pytest_exit_code)
        ended_dt = _now_shanghai()
        result = {
            "schema_version": 1,
            "kind": "data-check",
            "trigger": trigger,
            "scheduled": trigger == "systemd_weekly",
            "started_at": started_dt.isoformat(timespec="seconds"),
            "ended_at": ended_dt.isoformat(timespec="seconds"),
            "duration_s": max(0, int(time.monotonic() - started_mono)),
            "status": status,
            "ok": ok,
            "runner_exit_code": runner_exit_code,
            "pytest_exit_code": pytest_exit_code,
            "total": summary["total"],
            "passed": summary["passed"],
            "failed": summary["failed"],
            "errors": summary["errors"],
            "skipped": summary["skipped"],
            "contract_file": "tests/test_data_contracts.py",
            "junit_path": _relative_artifact(junit_path, root),
            "log_path": _relative_artifact(log_path, root),
        }
        if runner_error:
            result["error"] = runner_error
        latest = {**result, "cases": summary["cases"]}
        try:
            atomic_write_json(latest_path, latest)
            append_task_history(logs_dir / "task_history.json", result)
        except Exception as exc:  # noqa: BLE001 persistence failure must fail the unit cleanly
            raise DataContractCheckError(f"cannot persist audit result: {exc}") from exc
        return result
    finally:
        lock.release()


def result_as_json(result: dict) -> str:
    return json.dumps(result, ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# 计划执行状态：沉默失败必须自己冒出来，而不是等人到验收日去查
# --------------------------------------------------------------------------- #

# 与 deploy/linux/quantbox-data-contract.timer 一致：每周日 03:20 Asia/Shanghai。
SCHEDULE_WEEKDAY = 6  # Monday=0 ... Sunday=6
SCHEDULE_TIME = (3, 20)
# RandomizedDelaySec=20min + AccuracySec=5min + 运行时长；宽限期给足 4 小时后
# 仍无记录就不能再叫"等一等"。
SCHEDULE_GRACE_HOURS = 4


def _previous_scheduled_run(now: datetime) -> datetime:
    """上一次应当触发的时刻（含宽限期判定用）。"""
    hour, minute = SCHEDULE_TIME
    candidate = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    days_back = (candidate.weekday() - SCHEDULE_WEEKDAY) % 7
    candidate = candidate - _timedelta(days=days_back)
    if candidate > now:
        candidate = candidate - _timedelta(days=7)
    return candidate


def data_contract_schedule_state(
    *,
    logs_dir: Path = LOGS_DIR,
    now: datetime | None = None,
) -> dict:
    """判断每周契约任务是否真的执行过，以及是否已逾期。

    `systemctl is-active`、`Result=success` 的默认值和 `list-timers` 的启用时间都
    无法证明 service 跑过（v73/v74 已实录）。这里只认自己写出的 evidence：
    `logs/data_contract_checks/latest.json`。

    返回 status:
    - ``never_executed``: 从未产生任何 evidence（不是 ok，也不是"暂时没数据"）
    - ``overdue``: 有历史记录，但上一个计划时刻 + 宽限期已过且没有新记录
    - ``ok``: 最近一次计划时刻之后有记录
    永不自动补跑、永不改写 evidence；只报告。
    """
    now = now or _now_shanghai()
    latest_path = Path(logs_dir) / "data_contract_checks" / "latest.json"
    expected = _previous_scheduled_run(now)
    deadline = expected + _timedelta(hours=SCHEDULE_GRACE_HOURS)

    payload: dict | None = None
    try:
        payload = json.loads(latest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        payload = None
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "unreadable",
            "alert": True,
            "reason": f"latest.json unreadable: {type(exc).__name__}",
            "expected_last_run": expected.isoformat(timespec="seconds"),
            "grace_deadline": deadline.isoformat(timespec="seconds"),
            "last_run": None,
        }

    if not isinstance(payload, dict) or not payload.get("started_at"):
        return {
            "status": "never_executed",
            "alert": True,
            "reason": (
                "no data contract evidence has ever been written; timer being "
                "active does not prove the service ran"
            ),
            "expected_last_run": expected.isoformat(timespec="seconds"),
            "grace_deadline": deadline.isoformat(timespec="seconds"),
            "last_run": None,
        }

    try:
        last_run = datetime.fromisoformat(str(payload["started_at"]))
    except ValueError:
        return {
            "status": "unreadable",
            "alert": True,
            "reason": "latest.json has an unparsable started_at",
            "expected_last_run": expected.isoformat(timespec="seconds"),
            "grace_deadline": deadline.isoformat(timespec="seconds"),
            "last_run": str(payload.get("started_at")),
        }
    if last_run.tzinfo is None:
        last_run = last_run.replace(tzinfo=ZoneInfo("Asia/Shanghai"))

    overdue = last_run < expected and now > deadline
    return {
        "status": "overdue" if overdue else "ok",
        "alert": overdue,
        "reason": (
            "no run recorded since the last scheduled trigger" if overdue else None
        ),
        "expected_last_run": expected.isoformat(timespec="seconds"),
        "grace_deadline": deadline.isoformat(timespec="seconds"),
        "last_run": last_run.isoformat(timespec="seconds"),
        "last_status": payload.get("status"),
        "last_ok": payload.get("ok"),
        "last_trigger": payload.get("trigger"),
        # skip 必须保持降级：这里如实带出 skipped 数，不做任何"涂绿"折算。
        "last_skipped": payload.get("skipped"),
    }
