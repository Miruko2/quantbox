from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import threading

import pandas as pd
import pytest

from quantbox.data import ashare, health


@pytest.fixture(autouse=True)
def _isolated_daily_sources(monkeypatch):
    monkeypatch.setattr(
        ashare,
        "call_with_timeout",
        lambda fn, *args, timeout: fn(*args),
    )
    monkeypatch.setattr(ashare, "_no_proxy_env", lambda: {})
    monkeypatch.setattr(ashare, "_restore_proxy_env", lambda _old: None)
    monkeypatch.setattr(health, "record", lambda *args, **kwargs: None)
    with ashare._daily_chain_lock:
        ashare._daily_chain_start = 0
        ashare._daily_batch = None
        ashare._daily_batch_users = 0
    yield
    with ashare._daily_chain_lock:
        ashare._daily_chain_start = 0
        ashare._daily_batch = None
        ashare._daily_batch_users = 0


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "volume": [1000.0],
        },
        index=pd.DatetimeIndex(["2026-07-16"], name="dt"),
    )


def _install_sources(monkeypatch, factory: Callable[[str], Callable]) -> None:
    monkeypatch.setattr(ashare, "_fetch_daily_em", factory("东财"))
    monkeypatch.setattr(ashare, "_fetch_daily_tx", factory("腾讯"))
    monkeypatch.setattr(ashare, "_fetch_daily_sina", factory("新浪"))
    monkeypatch.setattr(ashare, "_fetch_daily_baostock", factory("baostock"))


def test_batch_circuit_bounds_repeated_failures(monkeypatch):
    calls = {name: 0 for name in ("东财", "腾讯", "新浪", "baostock")}

    def factory(name: str):
        def fail(*_args):
            calls[name] += 1
            raise RuntimeError(f"{name} unavailable")

        return fail

    _install_sources(monkeypatch, factory)

    with ashare.daily_fetch_batch(failure_threshold=3) as batch:
        for i in range(12):
            with pytest.raises(RuntimeError, match="所有日线数据源均失败"):
                ashare.fetch_daily(f"600{i:03d}")

    summary = batch.summary()
    assert calls == {name: 3 for name in calls}
    assert all(state["open"] is True for state in summary.values())
    assert all(state["skipped"] == 9 for state in summary.values())


def test_batch_circuit_is_shared_safely_across_workers(monkeypatch):
    calls = {name: 0 for name in ("东财", "腾讯", "新浪", "baostock")}
    calls_lock = threading.Lock()

    def factory(name: str):
        def fail(*_args):
            with calls_lock:
                calls[name] += 1
            raise RuntimeError(f"{name} unavailable")

        return fail

    _install_sources(monkeypatch, factory)

    def fetch(i: int) -> None:
        with pytest.raises(RuntimeError):
            ashare.fetch_daily(f"600{i:03d}")

    with ashare.daily_fetch_batch(failure_threshold=3) as batch:
        with ThreadPoolExecutor(max_workers=8) as executor:
            list(executor.map(fetch, range(40)))

    summary = batch.summary()
    # 熔断前已进入调用的线程允许完成，所以并发上限是 threshold + workers - 1。
    assert all(value <= 10 for value in calls.values())
    assert all(state["open"] is True for state in summary.values())
    assert all(state["skipped"] > 0 for state in summary.values())


def test_empty_source_falls_through_without_opening_circuit(monkeypatch):
    calls = {"东财": 0, "腾讯": 0}

    def em(*_args):
        calls["东财"] += 1
        return pd.DataFrame(columns=ashare.COLUMNS)

    def tx(*_args):
        calls["腾讯"] += 1
        return _frame()

    monkeypatch.setattr(ashare, "_fetch_daily_em", em)
    monkeypatch.setattr(ashare, "_fetch_daily_tx", tx)

    with ashare.daily_fetch_batch(failure_threshold=1) as batch:
        result = ashare.fetch_daily("600519")

    assert result.equals(_frame())
    assert calls == {"东财": 1, "腾讯": 1}
    summary = batch.summary()
    assert summary["东财"]["empties"] == 1
    assert summary["东财"]["failures"] == 0
    assert summary["东财"]["open"] is False


def test_new_batch_reprobes_source_after_previous_circuit(monkeypatch):
    healthy = False
    calls = {name: 0 for name in ("东财", "腾讯", "新浪", "baostock")}

    def factory(name: str):
        def source(*_args):
            calls[name] += 1
            if name == "东财" and healthy:
                return _frame()
            raise RuntimeError(f"{name} unavailable")

        return source

    _install_sources(monkeypatch, factory)
    with ashare.daily_fetch_batch(failure_threshold=1):
        with pytest.raises(RuntimeError):
            ashare.fetch_daily("600000")

    healthy = True
    with ashare.daily_fetch_batch(failure_threshold=1) as second_batch:
        result = ashare.fetch_daily("600519")

    assert not result.empty
    assert calls["东财"] == 2
    assert second_batch.summary()["东财"]["successes"] == 1
    assert ashare._daily_chain_start == 0
