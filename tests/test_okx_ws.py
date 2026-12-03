from __future__ import annotations

import asyncio
import json
import time

from quantbox.live.okx_ws import OkxWsMonitor, sanitize_order, sanitize_position
from quantbox.live.runner import LiveRunner
from tests.test_okx_perp import FakeOkx, _broker


def _monitor(tmp_path, exchange_factory=lambda: None):
    return OkxWsMonitor(
        "secret-key", "secret-value", "secret-pass",
        ["BTC/USDT:USDT"],
        event_log=tmp_path / "ws_events.jsonl",
        status_path=tmp_path / "ws_status.json",
        exchange_factory=exchange_factory,
        backoff_base_s=0.1,
        max_backoff_s=0.2,
    )


def test_sanitizers_keep_execution_fields_and_drop_credentials():
    order = sanitize_order({
        "id": "123456789", "clientOrderId": "qb1", "symbol": "BTC/USDT:USDT",
        "side": "buy", "status": "closed", "filled": 1, "average": 50000,
        "apiKey": "leak", "secret": "leak",
    })
    assert order["id_tail"] == "23456789"
    assert order["client_id"] == "qb1"
    assert "apiKey" not in order and "secret" not in order
    position = sanitize_position({
        "symbol": "BTC/USDT:USDT", "side": "long", "contracts": 1,
        "entryPrice": 50000, "unrealizedPnl": 3, "password": "leak",
    })
    assert position["contracts"] == 1
    assert "password" not in position


def test_order_watch_emits_sanitized_event_and_requests_reconcile(tmp_path):
    class Exchange:
        async def watch_orders(self, *args, **kwargs):
            return [{"id": "order-12345678", "symbol": "BTC/USDT:USDT", "status": "closed"}]

    monitor = _monitor(tmp_path)
    events = []
    reasons = []

    def on_event(kind, payload):
        events.append((kind, payload))
        monitor._stop.set()

    monitor.set_callbacks(on_event, reasons.append)
    asyncio.run(monitor._watch_orders(Exchange()))
    assert events[0][0] == "order"
    assert events[0][1]["id_tail"] == "12345678"
    assert reasons == ["ws_order"]


def test_duplicate_order_update_is_logged_and_reconciled_once(tmp_path):
    class Exchange:
        calls = 0
        async def watch_orders(self, *args, **kwargs):
            self.calls += 1
            if self.calls >= 2:
                monitor._stop.set()
            return [{
                "id": "same-order", "symbol": "BTC/USDT:USDT", "status": "closed",
                "filled": 1, "timestamp": self.calls,
            }]

    monitor = _monitor(tmp_path)
    events = []
    reasons = []
    monitor.set_callbacks(lambda kind, payload: events.append(kind), reasons.append)
    asyncio.run(monitor._watch_orders(Exchange()))
    assert events == ["order"]
    assert reasons == ["ws_order"]


def test_position_watch_emits_and_requests_reconcile(tmp_path):
    class Exchange:
        async def watch_positions(self, symbols):
            assert symbols == ["BTC/USDT:USDT"]
            return [{"symbol": symbols[0], "side": "long", "contracts": 1}]

    monitor = _monitor(tmp_path)
    events = []
    reasons = []

    def on_event(kind, payload):
        events.append((kind, payload))
        monitor._stop.set()

    monitor.set_callbacks(on_event, reasons.append)
    asyncio.run(monitor._watch_positions(Exchange()))
    assert events[0] == ("position", {
        "symbol": "BTC/USDT:USDT", "side": "long", "contracts": 1,
        "entry_price": None, "mark_price": None, "unrealized_pnl": None,
        "timestamp": None,
    })
    assert events[1] == ("positions_snapshot", {"count": 1})
    assert reasons == ["ws_position"]


def test_emit_writes_sanitized_log_and_status(tmp_path):
    monitor = _monitor(tmp_path)
    seen = []
    monitor.set_callbacks(lambda kind, payload: seen.append(kind), None)
    monitor._emit("order", {"symbol": "BTC/USDT:USDT", "id_tail": "12345678"})
    log_text = (tmp_path / "ws_events.jsonl").read_text(encoding="utf-8")
    assert "secret-key" not in log_text
    assert "12345678" in log_text
    status = json.loads((tmp_path / "ws_status.json").read_text(encoding="utf-8"))
    assert status["connected"] is True
    assert status["last_event_kind"] == "order"
    assert seen == ["order"]


def test_monitor_thread_sandbox_connects_and_stops(tmp_path):
    created = []

    class Exchange:
        def __init__(self):
            self.sandbox = False
            self.closed = False
            self.release = asyncio.Event()

        def set_sandbox_mode(self, value):
            self.sandbox = value

        async def load_markets(self):
            return {}

        async def watch_orders(self, *args, **kwargs):
            await asyncio.sleep(60)

        async def watch_positions(self, *args, **kwargs):
            await asyncio.sleep(60)

        async def watch_ticker(self, *args, **kwargs):
            await asyncio.sleep(60)

        async def close(self):
            self.closed = True

    def factory():
        exchange = Exchange()
        created.append(exchange)
        return exchange

    monitor = _monitor(tmp_path, factory)
    monitor.start()
    for _ in range(100):
        if created and (tmp_path / "ws_status.json").exists():
            status = json.loads((tmp_path / "ws_status.json").read_text(encoding="utf-8"))
            if status.get("connected"):
                break
        time.sleep(0.01)
    monitor.stop()
    assert created and created[0].sandbox is True
    assert created[0].closed is True
    assert monitor._thread is None


def test_monitor_reconnects_after_failure_and_closes_each_exchange(tmp_path):
    created = []
    private_seen = False
    ticker_seen = False

    class Exchange:
        def __init__(self, fail_load=False):
            self.fail_load = fail_load
            self.closed = False
            self.sandbox = False

        def set_sandbox_mode(self, value): self.sandbox = value

        async def load_markets(self):
            if self.fail_load:
                raise ConnectionError("first session down")
            return {}

        async def watch_orders(self, *args, **kwargs):
            await asyncio.sleep(60)

        async def watch_positions(self, *args, **kwargs):
            await asyncio.sleep(0.01)
            return []

        async def watch_ticker(self, *args, **kwargs):
            await asyncio.sleep(0.01)
            return {"last": 50000, "timestamp": 1}

        async def close(self): self.closed = True

    def factory():
        exchange = Exchange(fail_load=not created)
        created.append(exchange)
        return exchange

    monitor = _monitor(tmp_path, factory)

    def on_event(kind, payload):
        nonlocal private_seen, ticker_seen
        private_seen = private_seen or kind == "positions_snapshot"
        ticker_seen = ticker_seen or kind == "ticker"

    monitor.set_callbacks(on_event, lambda reason: None)
    monitor.start()
    for _ in range(300):
        if private_seen and ticker_seen:
            break
        time.sleep(0.01)
    monitor.stop()
    assert len(created) >= 2
    assert created[0].closed is True
    assert created[1].closed is True
    assert private_seen and ticker_seen
    status = json.loads((tmp_path / "ws_status.json").read_text(encoding="utf-8"))
    assert status["reconnect_count"] >= 1


def test_runner_ws_event_requests_main_thread_rest_reconcile(tmp_path):
    class Monitor:
        def set_callbacks(self, on_event, on_reconcile):
            self.on_event = on_event
            self.on_reconcile = on_reconcile

        def start(self):
            pass

        def stop(self):
            pass

    class Strategy:
        warmup_bars = 0
        def on_bar(self, ctx, bars): pass
        def on_start(self, ctx): pass
        def on_stop(self, ctx): pass

    ex = FakeOkx()
    broker = _broker(ex)
    monitor = Monitor()
    runner = LiveRunner(
        ["BTC/USDT"], Strategy(), broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5,
        data_symbols={"BTC/USDT": "BTC/USDT:USDT"}, ws_monitor=monitor,
    )
    monitor.on_event("position", {"symbol": "BTC/USDT:USDT"})
    monitor.on_reconcile("ws_position")
    assert runner._ws_reconcile_requested.is_set()
    runner._process_ws_reconcile()
    assert not runner._ws_reconcile_requested.is_set()
    assert runner._native_stop_fail_closed is False
    assert runner._heartbeat.state["last_ws_event_kind"] == "position"
