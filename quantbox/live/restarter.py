"""Finite, fail-closed supervisor for the OKX Demo perp process.

The supervisor never broadens trading authority. It only relaunches the existing
Demo CLI after a read-only exchange/state reconciliation proves that doing so is
safe. It is deliberately opt-in and bounded; it is not a Windows service.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from quantbox.live.state import PerpDemoState


@dataclass(frozen=True)
class RestartDecision:
    allowed: bool
    reason: str


def assess_restart(status: dict[str, Any], state: PerpDemoState | None) -> RestartDecision:
    """Return whether launching/relaunching the Demo child is safe.

    A stopped process with a protected managed position is allowed: restarting is
    exactly how monitoring resumes. Unknown exchange state, ordinary open orders,
    unprotected positions, or ownership drift are all hard stops.
    """
    if not status.get("ok"):
        return RestartDecision(False, f"status query failed: {status.get('error')}")
    if status.get("process_running"):
        return RestartDecision(False, "another perp-demo process is already running")

    positions = status.get("positions")
    open_orders = status.get("open_orders")
    pending = status.get("pending_algo_stops")
    if not isinstance(positions, list):
        return RestartDecision(False, "positions are unknown")
    if not isinstance(open_orders, list):
        return RestartDecision(False, "ordinary orders are unknown")
    if not isinstance(pending, list):
        return RestartDecision(False, "algo orders are unknown")
    if open_orders:
        return RestartDecision(False, "ordinary open orders exist")

    if not positions and not pending:
        return RestartDecision(True, "account is flat and clean")

    if pending and not positions:
        return RestartDecision(False, "orphan algo orders exist without positions")

    if state is None:
        return RestartDecision(False, "positions/algo orders exist but local state is missing")

    managed_symbols = set(state.managed_positions)
    position_symbols = {
        str(row.get("symbol") or "") for row in positions if isinstance(row, dict)
    }
    unmanaged_positions = sorted(position_symbols - managed_symbols)
    if unmanaged_positions:
        return RestartDecision(False, f"unmanaged positions: {unmanaged_positions}")

    managed_algo_ids = set(state.algo_stop_ids.values())
    managed_algo_cl_ids = {
        mp.algo_cl_ord_id
        for mp in state.managed_positions.values()
        if mp.algo_cl_ord_id
    }
    for row in pending:
        if not isinstance(row, dict):
            return RestartDecision(False, "malformed pending algo order")
        algo_id = str(row.get("algoId") or "")
        algo_cl_id = str(row.get("algoClOrdId") or "")
        if algo_id not in managed_algo_ids and algo_cl_id not in managed_algo_cl_ids:
            return RestartDecision(False, f"unmanaged algo order: ...{algo_id[-8:]}")

    coverage = status.get("native_stop_coverage") or {}
    if not isinstance(coverage, dict):
        return RestartDecision(False, "native stop coverage is unknown")
    if int(coverage.get("uncovered") or 0) != 0:
        return RestartDecision(False, "one or more positions lack a native stop")
    if positions and int(coverage.get("covered") or 0) < len(positions):
        return RestartDecision(False, "native stop coverage is incomplete")
    if positions and not pending:
        return RestartDecision(False, "positions exist without pending native stops")

    return RestartDecision(True, "managed positions are fully protected")


def _append_event(path: Path, event: str, **details: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        **details,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def supervise(
    command: Sequence[str],
    *,
    status_provider: Callable[[], dict[str, Any]],
    state_provider: Callable[[], PerpDemoState | None],
    event_log: Path,
    max_restarts: int = 3,
    backoff_base_s: float = 5.0,
    max_backoff_s: float = 60.0,
    popen_factory: Callable[..., Any] = subprocess.Popen,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Run the child and restart only after a safe read-only preflight.

    Exit 0 from the child is treated as an intentional stop and is never
    restarted. Non-zero exits may be restarted at most ``max_restarts`` times.
    """
    if max_restarts < 0:
        raise ValueError("max_restarts must be >= 0")
    if backoff_base_s < 0 or max_backoff_s < 0:
        raise ValueError("backoff values must be >= 0")

    restarts = 0
    while True:
        decision = assess_restart(status_provider(), state_provider())
        _append_event(
            event_log,
            "preflight",
            allowed=decision.allowed,
            reason=decision.reason,
            restart_index=restarts,
        )
        if not decision.allowed:
            return 3

        creationflags = 0
        if hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            creationflags = subprocess.CREATE_NEW_PROCESS_GROUP
        child = popen_factory(list(command), creationflags=creationflags)
        _append_event(event_log, "child_started", pid=getattr(child, "pid", None))
        try:
            code = int(child.wait())
        except KeyboardInterrupt:
            _append_event(event_log, "supervisor_interrupt", pid=getattr(child, "pid", None))
            try:
                child.terminate()
                child.wait(timeout=15)
            except Exception:  # noqa: BLE001 child may already be gone
                pass
            return 0
        _append_event(event_log, "child_exited", code=code, restart_index=restarts)
        if code == 0:
            return 0
        if restarts >= max_restarts:
            _append_event(event_log, "restart_limit_reached", code=code)
            return code if code != 0 else 4

        delay = min(backoff_base_s * (2**restarts), max_backoff_s)
        _append_event(event_log, "restart_backoff", seconds=delay)
        sleep_fn(delay)
        restarts += 1
