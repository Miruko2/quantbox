from __future__ import annotations

from pathlib import Path

from quantbox.live.restarter import assess_restart, supervise
from quantbox.live.state import ManagedPosition, PerpDemoState


def _clean_status(**overrides):
    status = {
        "ok": True,
        "error": None,
        "process_running": False,
        "positions": [],
        "open_orders": [],
        "pending_algo_stops": [],
        "native_stop_coverage": {"covered": 0, "uncovered": 0, "details": []},
    }
    status.update(overrides)
    return status


def _protected_state():
    state = PerpDemoState(strategy="donchian", symbols=["BTC/USDT"], timeframe="1h")
    state.managed_positions["BTC/USDT"] = ManagedPosition(
        symbol="BTC/USDT", qty=0.01, entry=50000,
        algo_id="algo-owned", algo_cl_ord_id="qaowned", owner="donchian",
    )
    state.algo_stop_ids["BTC/USDT"] = "algo-owned"
    return state


def _protected_status():
    return _clean_status(
        positions=[{"symbol": "BTC/USDT", "qty": 0.01}],
        pending_algo_stops=[{
            "algoId": "algo-owned", "algoClOrdId": "qaowned",
            "symbol": "BTC/USDT", "reduceOnly": True,
        }],
        native_stop_coverage={"covered": 1, "uncovered": 0, "details": []},
    )


def test_assess_allows_flat_clean_account():
    assert assess_restart(_clean_status(), None).allowed


def test_assess_allows_managed_protected_position():
    decision = assess_restart(_protected_status(), _protected_state())
    assert decision.allowed
    assert "protected" in decision.reason


def test_assess_rejects_unknown_or_competing_state():
    assert not assess_restart({"ok": False, "error": "down"}, None).allowed
    assert not assess_restart(_clean_status(process_running=True), None).allowed
    assert not assess_restart(_clean_status(open_orders=[{"id": "x"}]), None).allowed


def test_assess_rejects_position_without_state_or_stop():
    status = _clean_status(
        positions=[{"symbol": "BTC/USDT", "qty": 0.01}],
        native_stop_coverage={"covered": 0, "uncovered": 1, "details": []},
    )
    assert not assess_restart(status, None).allowed
    assert not assess_restart(status, _protected_state()).allowed


def test_assess_rejects_unmanaged_algo():
    status = _protected_status()
    status["pending_algo_stops"][0]["algoId"] = "algo-stranger"
    status["pending_algo_stops"][0]["algoClOrdId"] = "qastranger"
    assert not assess_restart(status, _protected_state()).allowed


def test_assess_rejects_orphan_algo_even_if_state_claims_it():
    status = _clean_status(pending_algo_stops=[{
        "algoId": "algo-owned", "algoClOrdId": "qaowned", "symbol": "BTC/USDT"
    }])
    assert not assess_restart(status, _protected_state()).allowed


class _Child:
    def __init__(self, code: int, pid: int):
        self.code = code
        self.pid = pid
        self.terminated = False

    def wait(self, timeout=None):
        return self.code

    def terminate(self):
        self.terminated = True


class _PopenSequence:
    def __init__(self, codes):
        self.codes = list(codes)
        self.calls = []

    def __call__(self, command, creationflags=0):
        self.calls.append((command, creationflags))
        return _Child(self.codes.pop(0), 1000 + len(self.calls))


def test_supervisor_clean_exit_is_not_restarted(tmp_path):
    popen = _PopenSequence([0])
    code = supervise(
        ["python", "-m", "quantbox.cli", "perp-demo"],
        status_provider=_clean_status,
        state_provider=lambda: None,
        event_log=tmp_path / "restarter.jsonl",
        popen_factory=popen,
        sleep_fn=lambda _: None,
    )
    assert code == 0
    assert len(popen.calls) == 1


def test_supervisor_restarts_once_after_safe_nonzero_exit(tmp_path):
    popen = _PopenSequence([7, 0])
    sleeps = []
    code = supervise(
        ["child"], status_provider=_clean_status, state_provider=lambda: None,
        event_log=tmp_path / "restarter.jsonl", max_restarts=3,
        backoff_base_s=2, popen_factory=popen, sleep_fn=sleeps.append,
    )
    assert code == 0
    assert len(popen.calls) == 2
    assert sleeps == [2]


def test_supervisor_stops_when_post_crash_preflight_is_unsafe(tmp_path):
    popen = _PopenSequence([7])
    statuses = iter([
        _clean_status(),
        _clean_status(
            positions=[{"symbol": "BTC/USDT", "qty": 0.01}],
            native_stop_coverage={"covered": 0, "uncovered": 1, "details": []},
        ),
    ])
    code = supervise(
        ["child"], status_provider=lambda: next(statuses), state_provider=lambda: None,
        event_log=tmp_path / "restarter.jsonl", popen_factory=popen,
        sleep_fn=lambda _: None,
    )
    assert code == 3
    assert len(popen.calls) == 1


def test_supervisor_honors_restart_limit(tmp_path):
    popen = _PopenSequence([9, 9])
    code = supervise(
        ["child"], status_provider=_clean_status, state_provider=lambda: None,
        event_log=Path(tmp_path) / "restarter.jsonl", max_restarts=1,
        popen_factory=popen, sleep_fn=lambda _: None,
    )
    assert code == 9
    assert len(popen.calls) == 2
