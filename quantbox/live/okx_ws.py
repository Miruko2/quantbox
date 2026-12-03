"""OKX Demo WebSocket monitor using ccxt.pro.

REST remains the source of truth. WebSocket messages are sanitized, logged and
used only to request a REST reconciliation in the runner's main thread.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


EventCallback = Callable[[str, dict[str, Any]], None]
ReconcileCallback = Callable[[str], None]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_order(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id_tail": str(row.get("id") or row.get("orderId") or "")[-8:],
        "client_id": str(row.get("clientOrderId") or row.get("clOrdId") or ""),
        "symbol": str(row.get("symbol") or ""),
        "side": str(row.get("side") or ""),
        "status": str(row.get("status") or ""),
        "filled": row.get("filled"),
        "remaining": row.get("remaining"),
        "average": row.get("average"),
        "timestamp": row.get("timestamp"),
    }


def sanitize_position(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "symbol": str(row.get("symbol") or ""),
        "side": str(row.get("side") or ""),
        "contracts": row.get("contracts"),
        "entry_price": row.get("entryPrice"),
        "mark_price": row.get("markPrice"),
        "unrealized_pnl": row.get("unrealizedPnl"),
        "timestamp": row.get("timestamp"),
    }


class OkxWsMonitor:
    """Daemon WS monitor with bounded exponential reconnect backoff."""

    def __init__(
        self,
        api_key: str,
        secret: str,
        passphrase: str,
        market_symbols: list[str],
        *,
        event_log: str | Path,
        status_path: str | Path,
        exchange_factory: Callable[[], Any] | None = None,
        backoff_base_s: float = 1.0,
        max_backoff_s: float = 30.0,
    ) -> None:
        self._credentials = (api_key, secret, passphrase)
        self.market_symbols = list(dict.fromkeys(market_symbols))
        self.event_log = Path(event_log)
        self.status_path = Path(status_path)
        self.exchange_factory = exchange_factory
        self.backoff_base_s = max(0.1, float(backoff_base_s))
        self.max_backoff_s = max(self.backoff_base_s, float(max_backoff_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._tasks: list[asyncio.Task] = []
        self._on_event: EventCallback | None = None
        self._on_reconcile: ReconcileCallback | None = None
        self._reconnect_count = 0
        self._seen_order_keys: set[str] = set()
        self._seen_order_queue: deque[str] = deque(maxlen=500)
        self._last_positions_fingerprint: str | None = None

    def set_callbacks(
        self,
        on_event: EventCallback | None,
        on_reconcile: ReconcileCallback | None,
    ) -> None:
        self._on_event = on_event
        self._on_reconcile = on_reconcile

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._thread_main, name="okx-ws", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 8.0) -> None:
        self._stop.set()
        loop = self._loop
        if loop is not None and loop.is_running():
            loop.call_soon_threadsafe(self._cancel_tasks)
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
        self._thread = None

    def _cancel_tasks(self) -> None:
        for task in list(self._tasks):
            task.cancel()

    def _thread_main(self) -> None:
        asyncio.run(self._run())

    def _make_exchange(self):
        if self.exchange_factory is not None:
            exchange = self.exchange_factory()
        else:
            import ccxt.pro as ccxtpro

            api_key, secret, passphrase = self._credentials
            exchange = ccxtpro.okx({
                "apiKey": api_key,
                "secret": secret,
                "password": passphrase,
                "enableRateLimit": True,
                "options": {"defaultType": "swap"},
            })
        exchange.set_sandbox_mode(True)
        # 与REST broker复用系统代理。ccxt.pro的REST预加载和WSS分别读取
        # httpsProxy / wssProxy；缺一会在当前网络下反复ExchangeNotAvailable。
        try:
            from quantbox.data.crypto import _system_proxies

            proxies = _system_proxies()
        except Exception:  # noqa: BLE001 proxy discovery failure falls back to direct
            proxies = {}
        if proxies:
            proxy = proxies.get("https") or proxies.get("http")
            if proxy:
                exchange.httpsProxy = proxy
                exchange.wssProxy = proxy
        return exchange

    async def _run(self) -> None:
        self._loop = asyncio.get_running_loop()
        attempt = 0
        self._write_status(connected=False, last_error=None)
        while not self._stop.is_set():
            exchange = self._make_exchange()
            self._tasks = []
            try:
                await exchange.load_markets()
                self._emit("connected", {"subscriptions": ["orders", "positions", "ticker"]})
                self._write_status(connected=True, last_error=None)
                self._last_positions_fingerprint = None
                if self._on_reconcile:
                    self._on_reconcile("ws_connected")
                attempt = 0
                self._tasks = [
                    asyncio.create_task(self._watch_orders(exchange)),
                    asyncio.create_task(self._watch_positions(exchange)),
                ]
                if self.market_symbols:
                    self._tasks.append(
                        asyncio.create_task(self._watch_ticker(exchange, self.market_symbols[0]))
                    )
                await asyncio.gather(*self._tasks)
            except asyncio.CancelledError:
                if not self._stop.is_set():
                    self._emit("disconnected", {"error": "subscription cancelled"})
            except Exception as exc:  # noqa: BLE001 reconnect boundary
                error = f"{type(exc).__name__}: {exc}"[:500]
                self._reconnect_count += 1
                self._emit("disconnected", {"error": error})
                self._write_status(connected=False, last_error=error)
                if self._on_reconcile:
                    self._on_reconcile("ws_disconnected")
            finally:
                for task in self._tasks:
                    task.cancel()
                if self._tasks:
                    await asyncio.gather(*self._tasks, return_exceptions=True)
                self._tasks = []
                try:
                    await exchange.close()
                except Exception:  # noqa: BLE001 shutdown must continue
                    pass
            if self._stop.is_set():
                break
            delay = min(self.backoff_base_s * (2**attempt), self.max_backoff_s)
            attempt += 1
            await self._wait_or_stop(delay)
        self._write_status(connected=False, last_error=None)

    async def _wait_or_stop(self, seconds: float) -> None:
        remaining = seconds
        while remaining > 0 and not self._stop.is_set():
            step = min(0.2, remaining)
            await asyncio.sleep(step)
            remaining -= step

    async def _watch_orders(self, exchange) -> None:
        while not self._stop.is_set():
            rows = await exchange.watch_orders(None, params={"instType": "SWAP"})
            changed = False
            for row in rows or []:
                payload = sanitize_order(row)
                key = json.dumps(
                    {k: v for k, v in payload.items() if k != "timestamp"},
                    sort_keys=True,
                    default=str,
                )
                if key in self._seen_order_keys:
                    continue
                if len(self._seen_order_queue) == self._seen_order_queue.maxlen:
                    oldest = self._seen_order_queue.popleft()
                    self._seen_order_keys.discard(oldest)
                self._seen_order_queue.append(key)
                self._seen_order_keys.add(key)
                self._emit("order", payload)
                changed = True
            if changed and self._on_reconcile:
                self._on_reconcile("ws_order")

    async def _watch_positions(self, exchange) -> None:
        while not self._stop.is_set():
            rows = await exchange.watch_positions(self.market_symbols)
            sanitized = [sanitize_position(row) for row in (rows or [])]
            stable_positions = [
                {k: v for k, v in row.items() if k != "timestamp"}
                for row in sanitized
            ]
            fingerprint = json.dumps(
                sorted(stable_positions, key=lambda row: (row.get("symbol", ""), row.get("side", ""))),
                sort_keys=True,
                default=str,
            )
            if fingerprint == self._last_positions_fingerprint:
                continue
            self._last_positions_fingerprint = fingerprint
            for payload in sanitized:
                self._emit("position", payload)
            self._emit("positions_snapshot", {"count": len(sanitized)})
            if self._on_reconcile:
                self._on_reconcile("ws_position")

    async def _watch_ticker(self, exchange, symbol: str) -> None:
        while not self._stop.is_set():
            ticker = await exchange.watch_ticker(symbol)
            self._emit("ticker", {
                "symbol": symbol,
                "last": ticker.get("last") if isinstance(ticker, dict) else None,
                "timestamp": ticker.get("timestamp") if isinstance(ticker, dict) else None,
            })

    def _emit(self, kind: str, payload: dict[str, Any]) -> None:
        row = {"ts": _utc_now(), "kind": kind, **payload}
        self.event_log.parent.mkdir(parents=True, exist_ok=True)
        with self.event_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self._write_status(
            connected=kind != "disconnected",
            last_event_at=row["ts"],
            last_event_kind=kind,
        )
        if self._on_event:
            self._on_event(kind, payload)

    def _write_status(self, **updates: Any) -> None:
        current: dict[str, Any] = {}
        if self.status_path.exists():
            try:
                loaded = json.loads(self.status_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    current = loaded
            except Exception:  # noqa: BLE001 damaged status is replaced atomically
                current = {}
        current.update({
            "updated_at": _utc_now(),
            "reconnect_count": self._reconnect_count,
            "subscriptions": ["orders", "positions", "ticker"],
            **updates,
        })
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_suffix(self.status_path.suffix + ".tmp")
        tmp.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.status_path)
