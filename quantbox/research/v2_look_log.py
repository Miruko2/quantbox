"""Look log: every backtest of a spec on the real corpus leaves a record first.

Why (2026-09-28, after the user handed the research programme to the assistant): the
global trial ledger counts a trial when it goes through the layer-2 suite (or a batch or
miner registration).  The execution shell itself could compute any spec's returns on the
real corpus without leaving a trace, so "run many variants privately, register only the
best one" was held back by discipline alone.

From now on `v2_execution_shell.run_backtest` appends an entry here *before* it settles
anything, whenever the OKX corpus it reads is the real one (inside DATA_DIR) and the read
is historical (as_of <= HISTORY_END).  If the entry cannot be written, the backtest does
not run.  Forward reads are recorded by the validation ledger (`window_read`, written
before the read) and are not duplicated here.

The validation channel counts every spec whose returns were first computed in the channel
era toward `n_screened`, registered or not (`v2_validation_channel.channel_era_screened`),
so every extra variant looked at lengthens the planned window of every later shortlist.

What it is not:
- a record of results: no return, SR or PnL is written, only the spec's identity and the
  number of events the backtest was about to settle;
- a proof: code that settles trades by itself from raw bars leaves no entry.  The protocol
  forbids that; this log makes the ordinary path auditable.

The file is JSON lines, hash-chained, appended under a process lock.  A torn or edited
line makes the log unreadable, and then every real-corpus backtest is refused until a
person repairs it: an unreadable record is treated like a missing one.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.live.process_lock import AlreadyRunningError, ProcessLock
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.research.candidate_spec_v2 import SIGNIFICANCE_POLICY_KEY

ENTRY_KIND = "v2_look_log_entry"
# Genesis of the chain.  Changing it declares every existing chain void, so it is frozen.
CHAIN_DOMAIN = "v2_look_log/chain/v1"
DEFAULT_LOOK_LOG_PATH = REPORTS_DIR / "v2_look_log.jsonl"
SCOPE_HISTORY = "history"
LOCK_TIMEOUT_SECONDS = 30.0
# Frames of these modules are skipped when naming the caller of a look.
_INTERNAL_MODULES = frozenset({__name__, "quantbox.research.v2_execution_shell"})


class LookLogError(RuntimeError):
    """The look could not be recorded (so it must not happen), or the log is not intact."""


def _canonical(obj: Any) -> str:
    # The same canonical form as `v2_validation_channel.document_sha256` (pinned by a
    # test), so a look can be matched to the spec_sha256 frozen in a shortlist.
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def spec_sha256(spec: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(spec).encode("utf-8")).hexdigest()


def genesis_hash() -> str:
    return hashlib.sha256(CHAIN_DOMAIN.encode("utf-8")).hexdigest()


def _entry_hash(body: dict[str, Any], prev_hash: str) -> str:
    return hashlib.sha256(f"{prev_hash}\n{_canonical(body)}".encode("utf-8")).hexdigest()


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def corpus_is_real(root: Path | str) -> bool:
    """True when `root` is the real data tree or inside it (unknown counts as real)."""
    try:
        resolved = Path(root).resolve()
        data = Path(DATA_DIR).resolve()
    except OSError:
        return True
    return resolved == data or resolved.is_relative_to(data)


def _caller() -> str:
    frame = sys._getframe(1)
    while frame is not None and frame.f_globals.get("__name__") in _INTERNAL_MODULES:
        frame = frame.f_back
    if frame is None:
        return "unknown"
    return f"{frame.f_globals.get('__name__', '?')}:{frame.f_code.co_name}"


def verify_looks(entries: list[dict[str, Any]]) -> str:
    """Check kind, index and the hash chain; return the tip."""
    prev = genesis_hash()
    for index, entry in enumerate(entries):
        body = {k: v for k, v in entry.items() if k not in ("prev_hash", "entry_hash")}
        if entry.get("kind") != ENTRY_KIND or body.get("index") != index:
            raise LookLogError(f"look log entry {index} is malformed")
        if entry.get("prev_hash") != prev or entry.get("entry_hash") != _entry_hash(body, prev):
            raise LookLogError(f"look log chain broken at entry {index}")
        prev = entry["entry_hash"]
    return prev


def read_looks(path: Path | str | None = None) -> list[dict[str, Any]]:
    """All entries, chain verified.  A missing file is an empty log."""
    target = Path(path) if path is not None else DEFAULT_LOOK_LOG_PATH
    if not target.exists():
        return []
    entries: list[dict[str, Any]] = []
    try:
        with target.open("r", encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, 1):
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise LookLogError(
                        f"look log {target} line {lineno} is not JSON (torn write or edit): {exc}"
                    ) from exc
                if not isinstance(entry, dict):
                    raise LookLogError(f"look log {target} line {lineno} is not an object")
                entries.append(entry)
    except OSError as exc:
        raise LookLogError(f"look log {target} unreadable: {exc}") from exc
    verify_looks(entries)
    return entries


def _acquire(lock: ProcessLock, target: Path) -> None:
    deadline = time.monotonic() + LOCK_TIMEOUT_SECONDS
    while True:
        try:
            lock.acquire()
            return
        except AlreadyRunningError as exc:
            if time.monotonic() > deadline:
                raise LookLogError(f"look log {target} is locked by another process") from exc
            time.sleep(0.05)


def record_look(
    *,
    spec: dict[str, Any],
    trial_id: str,
    as_of: str,
    n_candidate_events: int,
    sample_unit: str,
    corpus_root: Path | str,
    path: Path | str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Append one history-scope look.  Raises instead of returning if it cannot."""
    target = Path(path) if path is not None else DEFAULT_LOOK_LOG_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise LookLogError(f"look log directory unavailable: {exc}") from exc
    lock = ProcessLock(target.with_name(target.name + ".lock"))
    _acquire(lock, target)
    try:
        entries = read_looks(target)
        body = {
            "kind": ENTRY_KIND,
            "index": len(entries),
            "recorded_at": _iso(now or datetime.now(timezone.utc)),
            "scope": SCOPE_HISTORY,
            "trial_id": str(trial_id),
            "spec_id": spec.get("spec_id"),
            "spec_sha256": spec_sha256(spec),
            "hunting_ground": spec.get("hunting_ground"),
            "significance_policy": spec.get(SIGNIFICANCE_POLICY_KEY),
            "as_of": str(as_of),
            "backtest_window": dict(spec.get("backtest_window") or {}),
            "sample_unit": str(sample_unit),
            "n_candidate_events": int(n_candidate_events),
            "corpus_root": str(corpus_root),
            "caller": _caller(),
            "pid": os.getpid(),
        }
        prev = entries[-1]["entry_hash"] if entries else genesis_hash()
        entry = {**body, "prev_hash": prev, "entry_hash": _entry_hash(body, prev)}
        try:
            with target.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError as exc:
            raise LookLogError(f"look log {target} not writable: {exc}") from exc
        return entry
    finally:
        lock.release()


def summarize_looks(path: Path | str | None = None) -> dict[str, Any]:
    """Counts only (no results): entries, distinct specs, callers, first and last look."""
    target = Path(path) if path is not None else DEFAULT_LOOK_LOG_PATH
    entries = read_looks(target)
    callers: dict[str, int] = {}
    for entry in entries:
        callers[entry["caller"]] = callers.get(entry["caller"], 0) + 1
    return {
        "path": str(target),
        "n_entries": len(entries),
        "tip": entries[-1]["entry_hash"] if entries else genesis_hash(),
        "distinct_trial_ids": len({e["trial_id"] for e in entries}),
        "first_recorded_at": entries[0]["recorded_at"] if entries else None,
        "last_recorded_at": entries[-1]["recorded_at"] if entries else None,
        "by_caller": dict(sorted(callers.items(), key=lambda kv: -kv[1])),
    }


__all__ = [
    "CHAIN_DOMAIN",
    "DEFAULT_LOOK_LOG_PATH",
    "ENTRY_KIND",
    "SCOPE_HISTORY",
    "LookLogError",
    "corpus_is_real",
    "genesis_hash",
    "read_looks",
    "record_look",
    "spec_sha256",
    "summarize_looks",
    "verify_looks",
]
