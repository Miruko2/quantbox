"""A股固定配置每日观察编排（S2，approach A：不改 screen 取数，如实绑定输入 hash）。

单次 ``run_ashare_observation`` 的强制顺序（全程失败关闭）：

1. 取单实例锁；校验目标日期是已确认的交易日（``market_date == date``）。
2. 冻结配置：读取已提交的 versioned JSON，算 ``config_sha256``；运行中不接受调参。
3. 幂等：同一 ``(date, config_sha256)`` 已有有效 artifact 则直接复用，不重跑 screen。
4. 校验 PIT / 事件快照 sidecar（``closed=true`` + ``audit_passed=true``）；任一不合格则在
   运行 screen 之前失败关闭。
5. 绑定 PIT hash、事件 hash、代码 commit、config hash、本次数据降级/截止元数据。
6. 用冻结配置运行一次 screen（注入式 ``screen_fn``，便于离线测试）。
7. staging 校验：报告日期一致、无重复 symbol、空榜单合法；不合格保留 last-good。
8. 原子发布不可变 artifact，再兼容更新 ``reports/screen_YYYYMMDD.json/.md`` 与 latest 指针。
9. 原子写 ``reports/automation/ashare_observer_status.json``（run_id/阶段/输入 hash/失败原因/幂等）。

它永远不调参、不训练、不消费 holdout、不晋级、不读账户、不下单。
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import date as _date, datetime, time as _clock_time, timedelta, timezone
from pathlib import Path
from typing import Callable

from quantbox.core.provenance import (  # noqa: F401 - 有意 re-export
    resolve_code_commit as _resolve_code_commit,
    resolve_code_commit_str as _resolve_code_commit_str,
)
from quantbox.data.sync_manifest import file_sha256, sidecar_path
from quantbox.paths import DATA_DIR, REPORTS_DIR, ROOT

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,
    sha256_bytes as _sha256,
)

OBSERVER_SCHEMA_VERSION = 1
OBSERVATION_KIND = "ashare-observation"
STATUS_KIND = "ashare-observer-status"
STATUS_NAME = "ashare_observer_status.json"
BACKLOG_NAME = "ashare_observation_backlog.json"
BACKLOG_SCHEMA_VERSION = 2

_REQUIRED_CONFIG = frozenset(
    {"schema_version", "config_version", "effective_date", "author", "screen", "cost_model"}
)
_REQUIRED_SCREEN = frozenset({"top_n", "candidate_pool", "with_news", "with_events"})

# --- PIT 采集时间窗（唯一口径来源，写入侧与校验侧都从这里取） -----------------
# A 股 15:00 收盘（含 14:57--15:00 收盘集合竞价）。行情源只有收盘后才把当日 bar 收成
# 收盘价，所以"当天收盘快照"只允许在收盘之后落盘/采信。留 10 分钟给收盘竞价与数据源
# 刷新；第一条当日定时是 15:40，任何落在 (15:00, 15:40) 的取值都不与 timer 冲突。
SAME_DAY_CLOSE_CUTOFF = _clock_time(15, 10)
# 次日 09:15 之前，现货快照仍然代表上一场已收盘 session，这是唯一合法的回补窗口。
PREOPEN_RECOVERY_CUTOFF = _clock_time(9, 15)
SAME_DAY_CAPTURE_MODE = "same_day_close"
PREOPEN_CAPTURE_MODE = "preopen_recovery"


class ObserverError(RuntimeError):
    """A frozen config, snapshot or staging report violates the protocol."""


def select_daily_observation_date(
    *,
    now: datetime,
    trade_dates: object,
    requested_date: str | None = None,
    recovery_cutoff: _clock_time = PREOPEN_RECOVERY_CUTOFF,
    same_day_close_cutoff: _clock_time = SAME_DAY_CLOSE_CUTOFF,
) -> str:
    """Choose the close date for the deterministic daily observation.

    Three legal states, one forbidden one:

    * before 09:15 -> the latest confirmed prior trading day (its close is what the
      live snapshot still represents);
    * after 15:10 -> today, because the session has closed and the sources now
      carry today's close bar;
    * between them (session open, or closed but sources not refreshed) -> **no legal
      target**.  A scheduled retry landing in that window (a ``Persistent=true``
      catch-up after a reboot is the real case) must fail instead of photographing
      intraday quotes and calling them a close.  This is the 2026-11-26 incident:
      a boot catch-up at 14:54 wrote ``capture_mode=same_day_close`` from live
      quotes five minutes before the close.

    Historical targets stay rejected after 09:15 for the mirror-image reason:
    relabelling live quotes as yesterday would silently corrupt the backtest pool.
    """
    if now.tzinfo is None:
        raise ObserverError("now must be timezone-aware")
    today = now.date()
    if requested_date:
        try:
            target = _date.fromisoformat(requested_date)
        except ValueError as exc:
            raise ObserverError(f"invalid date: {requested_date!r}") from exc
        if target > today:
            raise ObserverError(f"future recovery date is forbidden: {target}")
        if target < today and now.time() >= recovery_cutoff:
            raise ObserverError(
                f"historical PIT recovery window closed at {recovery_cutoff:%H:%M}; "
                f"refusing to label live quotes as {target}"
            )
        if target == today and now.time() < same_day_close_cutoff:
            raise ObserverError(
                f"today's session has not closed yet "
                f"(same-day close cutoff {same_day_close_cutoff:%H:%M}); refusing to "
                f"label intraday quotes as {target}"
            )
        return target.isoformat()

    if now.time() < recovery_cutoff:
        prior: list[_date] = []
        for raw in (() if trade_dates is None else trade_dates):
            try:
                day = _date.fromisoformat(str(raw)[:10])
            except (TypeError, ValueError):
                continue
            if day < today:
                prior.append(day)
        if prior:
            return max(prior).isoformat()
        # 没有可确认的上一交易日时不能退化成"瞄准今天"：盘前拿到的现货快照代表的是
        # 上一场收盘，贴今天的标签就是伪造。宁可失败关闭。
        raise ObserverError(
            "no confirmed prior trading day is available before the pre-open cutoff; "
            "refusing to label the previous session's close as today"
        )
    if now.time() < same_day_close_cutoff:
        raise ObserverError(
            f"today's session has not closed yet "
            f"(same-day close cutoff {same_day_close_cutoff:%H:%M}); an intraday "
            f"capture must never be published as a same-day close snapshot"
        )
    return today.isoformat()
def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _load_observation_backlog(
    reports_root: Path | str = REPORTS_DIR,
    *,
    for_write: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Load pending rows and immutable audit history from backlog schema v1/v2.

    Read-only callers treat an unknown/corrupt document as unavailable.  A
    writer must instead fail closed: silently rewriting a future schema as v2
    could erase audit fields that this version does not understand.
    """
    path = Path(reports_root) / "automation" / BACKLOG_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], []
    except (OSError, json.JSONDecodeError) as exc:
        if for_write:
            raise ObserverError(f"cannot safely update backlog: {type(exc).__name__}") from exc
        return [], []
    if not isinstance(payload, dict):
        if for_write:
            raise ObserverError("cannot safely update backlog: root is not an object")
        return [], []
    schema_version = payload.get("schema_version")
    supported_schema = (
        schema_version is None
        or (type(schema_version) is int and schema_version in {1, BACKLOG_SCHEMA_VERSION})
    )
    if not supported_schema:
        if for_write:
            raise ObserverError(
                f"cannot safely update backlog: unsupported schema_version={schema_version!r}"
            )
        return [], []
    rows = payload.get("pending")
    if not isinstance(rows, list):
        rows = []
    history = payload.get("history")
    if not isinstance(history, list):
        history = []
    pending_rows = sorted(
        (row for row in rows if isinstance(row, dict) and row.get("date")),
        key=lambda row: str(row["date"]),
    )
    history_rows = sorted(
        (row for row in history if isinstance(row, dict) and row.get("date")),
        key=lambda row: (str(row["date"]), str(row.get("archived_at") or "")),
    )
    return pending_rows, history_rows


def backlog_document_state(reports_root: Path | str = REPORTS_DIR) -> dict:
    """Classify the backlog document so read-only callers can stay honest.

    ``_load_observation_backlog`` deliberately degrades to empty lists for
    read-only callers, which makes "corrupt file" look identical to "no
    history".  Anything user-facing must be able to tell those apart instead of
    reporting a green empty list.
    """
    path = Path(reports_root) / "automation" / BACKLOG_NAME
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"status": "missing", "schema_version": None}
    except (OSError, json.JSONDecodeError) as exc:
        return {"status": "unreadable", "schema_version": None,
                "reason": type(exc).__name__}
    if not isinstance(payload, dict):
        return {"status": "unreadable", "schema_version": None,
                "reason": "root_is_not_an_object"}
    schema_version = payload.get("schema_version")
    if not (schema_version is None
            or (type(schema_version) is int
                and schema_version in {1, BACKLOG_SCHEMA_VERSION})):
        return {"status": "unsupported_schema", "schema_version": schema_version}
    return {"status": "ok", "schema_version": schema_version or 1}


def observation_backlog(reports_root: Path | str = REPORTS_DIR) -> list[dict]:
    """Return persisted, still-recoverable candidates, oldest first (read-only).

    Schema-v1 files remain readable.  Schema v2 additionally keeps retired
    rows in ``history`` so an impossible historical PIT is never fabricated or
    silently forgotten merely to unblock the dashboard.
    """
    pending, _history = _load_observation_backlog(reports_root)
    return pending


def _record_observation_backlog(
    *,
    reports_root: Path | str,
    date: str,
    status: dict,
) -> None:
    """Persist failures and retire impossible gaps without erasing their audit trail."""
    try:
        _date.fromisoformat(date)
    except ValueError:
        return
    pending_rows, history = _load_observation_backlog(reports_root, for_write=True)
    pending = {str(row["date"]): dict(row) for row in pending_rows}
    state = str(status.get("status") or "")
    updated_at = datetime.now(timezone.utc).isoformat()

    def archive(row: dict, *, resolution: str, superseded_by: str | None = None) -> None:
        archived = dict(row)
        archived.update({
            "resolution": resolution,
            "recoverable": False,
            "archived_at": updated_at,
        })
        if superseded_by is not None:
            archived["superseded_by"] = superseded_by
        history.append(archived)

    if state == "failed":
        readiness = (status.get("inputs") or {}).get("market_readiness") or {}
        # Calendar failures cannot prove that this is a trading day; do not create
        # a false missing-session claim.  All later pipeline failures are genuine.
        if status.get("stage") != "trading_day_check" or readiness.get("is_trading_day") is True:
            pending[date] = {
                "date": date,
                "stage": status.get("stage"),
                "reason": status.get("reason"),
                "last_attempt_at": status.get("ended_at"),
            }
    elif state in {"ok", "already_present"}:
        # A successful observation for a later close proves that current quotes
        # have advanced past every older missing date.  Those dates must not be
        # retried as PIT snapshots, but their failure evidence remains in history.
        for old_date in sorted(key for key in pending if key <= date):
            row = pending.pop(old_date)
            archive(
                row,
                resolution=("recovered" if old_date == date else "superseded_by_later_close"),
                superseded_by=date,
            )
    elif state == "skipped_non_trading_day":
        row = pending.pop(date, None)
        if row is not None:
            archive(row, resolution="calendar_confirmed_non_trading_day")
    payload = {
        "schema_version": BACKLOG_SCHEMA_VERSION,
        "updated_at": updated_at,
        "pending": [pending[key] for key in sorted(pending)],
        "history": sorted(
            history,
            key=lambda row: (str(row.get("date") or ""), str(row.get("archived_at") or "")),
        ),
    }
    _atomic_write_json(Path(reports_root) / "automation" / BACKLOG_NAME, payload)


def _current_commit() -> str:
    """委托给 quantbox/core/provenance.py（唯一实现）。

    此前只跑 `git rev-parse HEAD`，因此在服务器 release（`git archive` 部署、
    目录里没有 .git）上一律返回 "unknown"，把血缘不明的日观察制品边采集边写进
    台账。现在原子 release 目录名会被识别为 commit。
    """
    return _resolve_code_commit_str(ROOT)


def load_frozen_config(path: Path | str) -> tuple[dict, str]:
    """Load a committed versioned config and return ``(config, config_sha256)``."""
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise ObserverError(f"frozen config missing or not regular: {p}")
    try:
        cfg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ObserverError(f"frozen config invalid JSON: {exc}") from exc
    if not isinstance(cfg, dict) or not _REQUIRED_CONFIG.issubset(cfg):
        missing = sorted(_REQUIRED_CONFIG - set(cfg if isinstance(cfg, dict) else {}))
        raise ObserverError(f"frozen config missing fields: {missing}")
    if cfg.get("schema_version") != OBSERVER_SCHEMA_VERSION:
        raise ObserverError("frozen config schema mismatch")
    screen = cfg.get("screen")
    if not isinstance(screen, dict) or not _REQUIRED_SCREEN.issubset(screen):
        raise ObserverError("frozen config screen block incomplete")
    # S3: cost_model 必填且口径必须与 screen_backtest 一致(否则追踪与回测不可比)。
    cost = cfg.get("cost_model")
    if not isinstance(cost, dict):
        raise ObserverError("frozen config cost_model block missing or not an object")
    from quantbox.core.cost_model import CostModelError, fee_model_from_config, validate_cost_rules
    try:
        fee_model_from_config(cost)
        validate_cost_rules(cost)
    except CostModelError as exc:
        raise ObserverError(f"frozen config cost_model invalid: {exc}") from exc
    return cfg, _sha256(_canonical_bytes(cfg))


def _pit_capture_window_reason(metadata: dict, date_compact: str) -> str | None:
    """Return why a PIT sidecar's capture stamp is illegal, or ``None`` if legal.

    ``closed=true`` only says the writer thought it was done; it says nothing about
    *when* it looked.  The 2026-11-26 sidecar was ``closed=true, audit_passed=true``
    with ``captured_at=14:54:57`` -- five minutes before the close.  Re-verify the
    stamp here so a bad snapshot can never be accepted just because it exists.
    """
    if not isinstance(metadata, dict):
        return "pit sidecar metadata is not an object"
    raw = metadata.get("captured_at")
    mode = metadata.get("capture_mode")
    market_date = metadata.get("market_date")
    if not isinstance(raw, str) or not raw:
        return "pit sidecar has no captured_at; capture window cannot be verified"
    if not isinstance(market_date, str) or not market_date:
        return "pit sidecar has no market_date; capture window cannot be verified"
    try:
        captured = datetime.fromisoformat(raw)
        market_day = _date.fromisoformat(market_date)
    except ValueError:
        return f"pit sidecar capture stamp is not ISO-8601: {raw!r} / {market_date!r}"
    if captured.tzinfo is not None:
        from zoneinfo import ZoneInfo

        captured = captured.astimezone(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)
    expected_day = _date(
        int(date_compact[:4]), int(date_compact[4:6]), int(date_compact[6:]),
    )
    if market_day != expected_day:
        return f"pit sidecar market_date {market_date!r} != snapshot date {date_compact}"
    if mode == SAME_DAY_CAPTURE_MODE:
        if captured.date() != market_day:
            return (
                f"same_day_close captured_at {raw} is not on market_date {market_date}"
            )
        if captured.time() < SAME_DAY_CLOSE_CUTOFF:
            return (
                f"same_day_close captured_at {raw} is before the "
                f"{SAME_DAY_CLOSE_CUTOFF:%H:%M} close cutoff; intraday quotes were "
                f"labelled as the close"
            )
        return None
    if mode == PREOPEN_CAPTURE_MODE:
        if captured.date() <= market_day:
            return (
                f"preopen_recovery captured_at {raw} must be after market_date {market_date}"
            )
        if (captured.date() - market_day) > timedelta(days=4):
            return (
                f"preopen_recovery captured_at {raw} is more than one session after "
                f"market_date {market_date}"
            )
        if captured.time() >= PREOPEN_RECOVERY_CUTOFF:
            return (
                f"preopen_recovery captured_at {raw} is at/after the "
                f"{PREOPEN_RECOVERY_CUTOFF:%H:%M} cutoff; live quotes no longer "
                f"represent {market_date}'s close"
            )
        return None
    return f"pit sidecar capture_mode {mode!r} is not a known legal mode"


def _verify_snapshot(
    data_root: Path, rel_path: str, expected_dataset: str, date_compact: str,
) -> dict:
    """Fail-closed verify a closed+audited snapshot and return its bound metadata."""
    path = Path(data_root) / rel_path
    if path.is_symlink() or not path.is_file():
        raise ObserverError(f"{expected_dataset} snapshot missing: {rel_path}")
    side = sidecar_path(path)
    if side.is_symlink() or not side.is_file():
        raise ObserverError(f"{expected_dataset} sidecar missing: {rel_path}")
    try:
        meta = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ObserverError(f"{expected_dataset} sidecar invalid: {exc}") from exc
    if meta.get("dataset") != expected_dataset:
        raise ObserverError(f"{expected_dataset} sidecar dataset mismatch")
    if str(meta.get("date")) != date_compact:
        raise ObserverError(f"{expected_dataset} sidecar date mismatch: {meta.get('date')}")
    if meta.get("closed") is not True or meta.get("audit_passed") is not True:
        raise ObserverError(
            f"{expected_dataset} snapshot not closed/audited; fail-closed"
        )
    if expected_dataset == "ashare_pit":
        reason = _pit_capture_window_reason(meta.get("metadata") or {}, date_compact)
        if reason is not None:
            raise ObserverError(f"{expected_dataset} capture window invalid: {reason}")
    return {
        "path": rel_path,
        "sha256": file_sha256(path),
        "sidecar_sha256": _sha256(side.read_bytes()),
        "date": meta.get("date"),
        "row_count": meta.get("row_count"),
        "metadata": meta.get("metadata") or {},
    }


def _validate_report(report: object, target_date: str) -> None:
    """staging 校验：日期一致、无重复 symbol；空榜单合法（不算失败）。"""
    if not isinstance(report, dict):
        raise ObserverError("screen report is not an object")
    rdate = report.get("date")
    if rdate is not None and str(rdate) != target_date:
        raise ObserverError(f"report date {rdate!r} != target {target_date}")
    picks = report.get("picks")
    if isinstance(picks, list):
        symbols = [
            str(p.get("symbol")) for p in picks
            if isinstance(p, dict) and p.get("symbol") is not None
        ]
        if len(symbols) != len(set(symbols)):
            raise ObserverError("duplicate symbols in picks")


class _InstanceLock:
    """Single-instance guard via O_EXCL lock file; released on exit."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._fd: int | None = None

    def __enter__(self) -> "_InstanceLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise ObserverError(
                "another ashare observation is already running (lock held)"
            ) from exc
        os.write(self._fd, str(os.getpid()).encode("ascii"))
        return self

    def __exit__(self, *exc_info: object) -> None:
        try:
            if self._fd is not None:
                os.close(self._fd)
            self.path.unlink(missing_ok=True)
        except OSError:
            pass


def _observation_artifact_path(reports_root: Path, date: str, config_sha: str) -> Path:
    return (
        Path(reports_root) / "automation" / "observations" / date
        / config_sha[:12] / "observation.json"
    )


def observation_already_published(
    *,
    date: str,
    config_path: Path | str,
    reports_root: Path | str = REPORTS_DIR,
) -> bool:
    """True if a valid immutable artifact for (date, config) already exists."""
    try:
        _, config_sha = load_frozen_config(config_path)
    except ObserverError:
        return False
    path = _observation_artifact_path(Path(reports_root), date, config_sha)
    if not path.is_file():
        return False
    try:
        existing = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        isinstance(existing, dict)
        and existing.get("config_sha256") == config_sha
        and existing.get("report_date") == date
    )


def _bound_inputs_drift(existing: dict, data_root: Path) -> str | None:
    """Return why a published observation's bound snapshots no longer match.

    Idempotent reuse must not be a blind "the artifact exists" shortcut: the artifact
    binds the PIT/events sha256 it was built from, so re-check those files.  If the
    evidence is gone the day is broken and has to be said out loud, not reused.
    """
    inputs = existing.get("inputs")
    if not isinstance(inputs, dict):
        return "published observation has no bound inputs"
    for key in ("pit", "events"):
        bound = inputs.get(key)
        if not isinstance(bound, dict):
            return f"published observation has no bound {key} input"
        rel = bound.get("path")
        want = bound.get("sha256")
        if not isinstance(rel, str) or not rel or not isinstance(want, str) or not want:
            return f"published observation has an incomplete bound {key} input"
        path = Path(data_root) / rel
        if path.is_symlink() or not path.is_file():
            return f"bound {key} snapshot is gone: {rel}"
        try:
            actual = file_sha256(path)
        except OSError as exc:
            return f"bound {key} snapshot unreadable: {rel} ({exc})"
        if actual != want:
            return f"bound {key} snapshot changed since publication: {rel}"
    return None


def run_ashare_observation(
    *,
    date: str,
    config_path: Path | str,
    screen_fn: Callable[[dict], dict],
    data_root: Path | str = DATA_DIR,
    reports_root: Path | str = REPORTS_DIR,
    now: datetime | None = None,
    market_date: str | None = None,
    market_status: str | None = None,
    market_reason: str | None = None,
    market_details: dict | None = None,
    code_commit: str | None = None,
    force: bool = False,
) -> dict:
    """Run one fixed-config A-share observation for ``date`` (YYYY-MM-DD).

    ``screen_fn(config) -> {"report": dict, "markdown": str}`` runs the frozen
    screen and must not write files itself; this orchestrator owns all writes.
    ``market_date`` is the latest confirmed trading day (or ``None`` if the
    calendar could not be resolved → fail-closed).
    """
    started = now or datetime.now(timezone.utc)
    if started.tzinfo is None:
        raise ObserverError("now must be timezone-aware")
    started_utc = started.astimezone(timezone.utc)
    run_id = uuid.uuid4().hex[:16]
    data_root = Path(data_root)
    reports_root = Path(reports_root)
    automation = reports_root / "automation"
    status_path = automation / STATUS_NAME

    def _status(
        status: str,
        *,
        stage: str,
        reason: str | None = None,
        exit_code: int = 0,
        idempotent: bool = False,
        inputs: dict | None = None,
        observation_sha: str | None = None,
        artifact: str | None = None,
    ) -> dict:
        payload = {
            "schema_version": OBSERVER_SCHEMA_VERSION,
            "kind": STATUS_KIND,
            "run_id": run_id,
            "report_date": date,
            "status": status,
            "stage": stage,
            "started_at": started_utc.isoformat(),
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "exit_code": exit_code,
            "reason": reason,
            "idempotent_reuse": idempotent,
            "inputs": inputs or {},
            "observation_sha256": observation_sha,
            "artifact_path": artifact,
        }
        _atomic_write_json(status_path, payload)
        return payload

    lock_path = automation / ".ashare_observe.lock"
    with _InstanceLock(lock_path):
        # 1. date + trading-day gate
        try:
            target = _date.fromisoformat(date)
        except ValueError:
            return _status("failed", stage="validate_date",
                           reason=f"invalid date: {date!r}", exit_code=2)
        date_compact = target.strftime("%Y%m%d")
        market_input = dict(market_details or {})
        if market_status == "non_trading_day":
            return _status(
                "skipped_non_trading_day", stage="trading_day_check",
                reason=market_reason or "calendar_confirmed_non_trading_day",
                exit_code=0, inputs={"market_readiness": market_input},
            )
        if market_status in ("calendar_unavailable", "market_data_stale"):
            return _status(
                "failed", stage="trading_day_check",
                reason=market_reason or market_status, exit_code=2,
                inputs={"market_readiness": market_input},
            )
        if market_status == "ready" and market_date != date:
            return _status(
                "failed", stage="trading_day_check",
                reason=f"ready market date {market_date!r} != target {date}", exit_code=2,
                inputs={"market_readiness": market_input},
            )
        # Backward-compatible direct-call behavior for callers without the
        # explicit calendar/readiness classification. Production CLI always
        # supplies market_status and therefore never confuses stale data with a holiday.
        if market_status is None:
            if market_date is None:
                return _status("failed", stage="trading_day_check",
                               reason="market_calendar_unavailable", exit_code=2)
            if market_date != date:
                return _status("skipped_non_trading_day", stage="trading_day_check",
                               reason=f"latest_market_date={market_date}", exit_code=0)
        elif market_status != "ready":
            return _status(
                "failed", stage="trading_day_check",
                reason=f"unsupported market readiness: {market_status}", exit_code=2,
                inputs={"market_readiness": market_input},
            )

        # 2. frozen config
        try:
            cfg, config_sha = load_frozen_config(config_path)
        except ObserverError as exc:
            return _status("failed", stage="load_config", reason=str(exc), exit_code=2)
        artifact_path = _observation_artifact_path(reports_root, date, config_sha)

        # 3. idempotency: same (date, config) already published and valid
        if artifact_path.is_file() and not force:
            try:
                existing = json.loads(artifact_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
            if (
                isinstance(existing, dict)
                and existing.get("config_sha256") == config_sha
                and existing.get("report_date") == date
            ):
                drift = _bound_inputs_drift(existing, data_root)
                if drift is not None:
                    return _status(
                        "failed", stage="idempotent_inputs", reason=drift, exit_code=2,
                        inputs={"config_sha256": config_sha,
                                "artifact_path": str(artifact_path)},
                        observation_sha=existing.get("observation_sha256"),
                        artifact=str(artifact_path),
                    )
                return _status(
                    "already_present", stage="idempotent", idempotent=True,
                    inputs={"config_sha256": config_sha,
                            "code_commit": existing.get("code_commit")},
                    observation_sha=existing.get("observation_sha256"),
                    artifact=str(artifact_path),
                )

        # 4. verify snapshots BEFORE running screen (fail-closed)
        try:
            pit = _verify_snapshot(
                data_root, f"pit/spot_{date_compact}.parquet", "ashare_pit", date_compact,
            )
            events = _verify_snapshot(
                data_root, f"events/daily/{date_compact}.parquet", "ashare_events", date_compact,
            )
        except ObserverError as exc:
            return _status("failed", stage="verify_snapshots", reason=str(exc), exit_code=2)

        commit = code_commit or _current_commit()

        # 6. run frozen-config screen (only after snapshots verified)
        try:
            produced = screen_fn(cfg)
        except Exception as exc:  # noqa: BLE001 screen failure must be recorded, not crash
            return _status("failed", stage="screen",
                           reason=f"{type(exc).__name__}: {exc}", exit_code=2)
        report = produced.get("report") if isinstance(produced, dict) else None
        markdown = produced.get("markdown") if isinstance(produced, dict) else None

        # 7. staging validation
        try:
            _validate_report(report, date)
        except ObserverError as exc:
            return _status("failed", stage="validate_report", reason=str(exc), exit_code=2)

        # 5/8. bind metadata + build immutable observation
        data_note = {
            "warnings": list(report.get("data_warnings") or []),
            "cutoff": started_utc.isoformat(),
            "capture_mode": (
                "same_day_close"
                if started.date().isoformat() == date
                else "preopen_recovery"
            ),
            "input_note": "approach_A: screen consumed run-time cache; hashes bound as-run",
            "market_readiness": market_input,
        }
        report_sha = _sha256(_canonical_bytes(report))
        observation = {
            "schema_version": OBSERVER_SCHEMA_VERSION,
            "kind": OBSERVATION_KIND,
            "report_date": date,
            "generated_at": started_utc.isoformat(),
            "config_version": cfg.get("config_version"),
            "config_sha256": config_sha,
            "code_commit": commit,
            "inputs": {"pit": pit, "events": events, "data_note": data_note},
            "report_sha256": report_sha,
            "screen": report,
        }
        observation_sha = _sha256(_canonical_bytes(observation))
        observation["observation_sha256"] = observation_sha

        # 8. atomic publish: immutable artifact, then compatible report + pointer
        _atomic_write_json(artifact_path, observation)
        _atomic_write_json(reports_root / f"screen_{date_compact}.json", report)
        if isinstance(markdown, str) and markdown:
            _atomic_write_text(reports_root / f"screen_{date_compact}.md", markdown)
        _atomic_write_json(automation / "latest_observation.json", {
            "report_date": date,
            "config_version": cfg.get("config_version"),
            "config_sha256": config_sha,
            "observation_sha256": observation_sha,
            "artifact": str(artifact_path.relative_to(reports_root).as_posix()),
            "generated_at": started_utc.isoformat(),
        })

        return _status(
            "ok", stage="published",
            inputs={
                "pit_sha256": pit["sha256"],
                "event_sha256": events["sha256"],
                "config_sha256": config_sha,
                "code_commit": commit,
                "market_readiness": market_input,
            },
            observation_sha=observation_sha,
            artifact=str(artifact_path),
        )


def run_daily_observation(
    *,
    config_path: Path | str,
    screen_fn: Callable[[dict], dict],
    snapshot_pit_fn: Callable[[], object],
    snapshot_events_fn: Callable[[], object],
    market_date: str | None,
    now: datetime,
    market_status: str | None = None,
    market_reason: str | None = None,
    market_details: dict | None = None,
    data_root: Path | str = DATA_DIR,
    reports_root: Path | str = REPORTS_DIR,
    code_commit: str | None = None,
    force: bool = False,
    date: str | None = None,
    track_outcomes_fn: Callable[[str], object] | None = None,
) -> dict:
    """Deterministic daily orchestration for the systemd oneshot (approach A).

    On a confirmed trading day it snapshots PIT + events (best-effort producers)
    then delegates to :func:`run_ashare_observation`, whose sidecar verification
    is the authoritative fail-closed gate and single status source.  Snapshots
    are skipped on non-trading days and when today's observation is already
    published (idempotent retries do not re-fetch or re-run screen).
    """
    if now.tzinfo is None:
        raise ObserverError("now must be timezone-aware")
    date = date or now.date().isoformat()

    is_trading_day = (
        market_status == "ready"
        if market_status is not None
        else market_date is not None and market_date == date
    )
    already = (
        not force
        and observation_already_published(
            date=date, config_path=config_path, reports_root=reports_root,
        )
    )
    if is_trading_day and not already:
        for produce in (snapshot_pit_fn, snapshot_events_fn):
            try:
                produce()
            except Exception:  # noqa: BLE001 observer verify is the authoritative gate
                pass

    status = run_ashare_observation(
        date=date,
        config_path=config_path,
        screen_fn=screen_fn,
        data_root=data_root,
        reports_root=reports_root,
        now=now,
        market_date=market_date,
        market_status=market_status,
        market_reason=market_reason,
        market_details=market_details,
        code_commit=code_commit,
        force=force,
    )
    _record_observation_backlog(reports_root=reports_root, date=date, status=status)
    # S3.1: observation publication is the primary transaction.  Tracking is
    # an isolated, best-effort second stage that also runs on idempotent retries
    # so old T+5/T+20 horizons can mature each closed session.  A tracking
    # failure is returned for visibility but never rewrites/invalidates the
    # already-published observation or changes its success status.
    if track_outcomes_fn is not None and status.get("status") in {"ok", "already_present"}:
        try:
            tracking = track_outcomes_fn(date)
        except Exception as exc:  # noqa: BLE001 - failure isolation is the contract
            tracking = {
                "status": "failed",
                "stage": "unexpected_exception",
                "reason": f"{type(exc).__name__}: {exc}",
            }
        status = dict(status)
        status["tracking"] = tracking
    return status
