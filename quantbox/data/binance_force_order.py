"""Binance USDS-M 强平 WS 采集：采样流、无官方历史、断档如实记账。

只访问公开 WebSocket，不读账户、不下单。

实测（2026-08-18 探针）：
- `wss://fstream.binance.com/market/ws/!forceOrder@arr` 12 秒内收到真实 forceOrder；
- 文档常见的 `/ws/!forceOrder@arr` 同窗 0 条（连接未断，像被静默限流）。
默认 URL 用实测活路径，旧路径留在常量里供对照，不作为默认。

诚实边界（必须进 provenance，不能只写文档）：
- 这是**采样流**：每 symbol 每 1000ms 最多一条最新快照，不是完整 tape。
  用它度量「级联总量」会系统性低估。
- 连接约 24h 被服务端强制断开，采集器做计划内重连；断开区间落 blind window，
  不插值、不假装连续。
"""

from __future__ import annotations

import json
import math
import re
import signal
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Iterator

import pandas as pd

from quantbox.data.perpetual import _atomic_write_json, _utc_iso
from quantbox.paths import DATA_DIR

SCHEMA_VERSION = 1
BINANCE_FORCE_ORDER_URL = "wss://fstream.binance.com/market/ws/!forceOrder@arr"
BINANCE_FORCE_ORDER_URL_LEGACY_WS = "wss://fstream.binance.com/ws/!forceOrder@arr"
BINANCE_FORCE_ORDER_USER_AGENT = "Mozilla/5.0 (compatible; quantbox-binance-liq/1.0)"
BINANCE_FORCE_ORDER_MEASURED_AT = "2026-08-18"
TRUST_MODE = "binance_public_ws_sampled"
STREAM_NOTE = (
    "采样流：每symbol每1000ms最多1条最新强平快照，不是完整tape；"
    "用它度量级联总量会系统性低估；24h强制断线，断档记blind window、不插值"
)
# 下划线覆盖季度合约（如 BTCUSDT_250926）——它们也在 !forceOrder@arr 里，
# 丢掉等于静默削减样本；目录名里下划线在两个平台都安全。
_SYMBOL_RE = re.compile(r"^[A-Z0-9_]{3,40}$")
_SIDES = frozenset({"BUY", "SELL"})
EVENT_FIELDS = (
    "ts_ms", "event_ms", "symbol", "side", "order_type", "time_in_force",
    "qty", "price", "avg_price", "status", "last_filled_qty", "cum_filled_qty",
)
HEALTH_STALE_AFTER_S = 15 * 60
# 市场级 forceOrder 流跨全部 USDS-M 品种；2 小时零事件在真实市场里不会发生，
# 只可能是"连接活着但被静默限流"（探针里 /ws/ 路径就是这个形态）。
SILENT_STREAM_AFTER_S = 2 * 3600
# message 驱动的 health/provenance 写盘节流下限；connect/disconnect/heartbeat 强制写。
HEALTH_WRITE_MIN_INTERVAL_S = 1.0
PLANNED_RECONNECT_S = 23 * 3600


def stream_dir(root: str | Path) -> Path:
    return Path(root) / "crypto_perp" / "binance" / "liquidations_ws"


def symbol_dir(root: str | Path, symbol: str) -> Path:
    return stream_dir(root) / symbol


def _validate_symbol(symbol: str) -> str:
    text = symbol.strip().upper()
    if not _SYMBOL_RE.match(text):
        raise ValueError(f"Binance symbol 非法: {symbol!r}")
    return text


def _finite_positive(value: object, *, allow_zero: bool = False) -> float:
    number = float(value)
    if number != number or abs(number) == float("inf"):
        raise ValueError(f"非有限值: {value!r}")
    if number < 0 or (not allow_zero and number == 0):
        raise ValueError(f"非法数值: {value!r}")
    return number


def _unwrap_payload(payload: object) -> list[dict]:
    if isinstance(payload, str):
        payload = json.loads(payload)
    if isinstance(payload, dict) and "data" in payload and isinstance(payload.get("data"), (dict, list)):
        payload = payload["data"]
    if isinstance(payload, dict):
        return [payload]
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    raise ValueError(f"forceOrder 负载类型异常: {type(payload).__name__}")


def parse_force_order_payload(payload: object) -> list[dict]:
    """把一条 WS 文本展平为事件行。脏行 fail-closed。"""
    rows: list[dict] = []
    for item in _unwrap_payload(payload):
        if item.get("e") not in (None, "forceOrder"):
            raise ValueError(f"非 forceOrder 事件: {item.get('e')!r}")
        order = item.get("o")
        if not isinstance(order, dict):
            raise ValueError(f"forceOrder 缺 o: {item!r}")
        symbol = _validate_symbol(str(order.get("s") or ""))
        side = str(order.get("S") or "").strip().upper()
        if side not in _SIDES:
            raise ValueError(f"forceOrder side 非法: {order!r}")
        trade_ms = int(order.get("T") or 0)
        event_ms = int(item.get("E") or trade_ms)
        if trade_ms <= 0:
            raise ValueError(f"forceOrder 缺成交时间: {order!r}")
        rows.append({
            "ts_ms": trade_ms,
            "event_ms": event_ms,
            "symbol": symbol,
            "side": side,
            "order_type": str(order.get("o") or ""),
            "time_in_force": str(order.get("f") or ""),
            "qty": _finite_positive(order.get("q")),
            "price": _finite_positive(order.get("p"), allow_zero=True),
            "avg_price": _finite_positive(order.get("ap"), allow_zero=True),
            "status": str(order.get("X") or ""),
            "last_filled_qty": _finite_positive(order.get("l"), allow_zero=True),
            "cum_filled_qty": _finite_positive(order.get("z"), allow_zero=True),
        })
    return rows


def _day_key(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, timezone.utc).strftime("%Y%m%d")


def append_events(root: str | Path, events: Iterable[dict]) -> dict:
    """按 symbol/日追加 JSONL。同键行覆盖写在读取侧做；这里只追加。"""
    counts: dict[str, int] = {}
    last_ts = None
    for event in events:
        symbol = _validate_symbol(str(event["symbol"]))
        day = _day_key(int(event["ts_ms"]))
        folder = symbol_dir(root, symbol)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"liq_{day}.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        counts[symbol] = counts.get(symbol, 0) + 1
        last_ts = int(event["ts_ms"]) if last_ts is None else max(last_ts, int(event["ts_ms"]))
    return {"appended": int(sum(counts.values())), "symbols": counts, "last_ts_ms": last_ts}


def audit_jsonl_file(
    path: str | Path,
    *,
    expected_symbol: str | None = None,
    expected_day: date | str | None = None,
) -> dict:
    """Validate one persisted daily event file and return immutable bounds.

    The watcher writes append-only JSONL, so this audit is deliberately stricter
    than the live parser's input tolerance.  A file is publishable only when it
    is a stable regular file whose every row matches the storage schema, symbol
    directory and UTC day encoded in its filename.
    """
    file_path = Path(path)
    if file_path.is_symlink() or not file_path.is_file():
        raise ValueError(f"Binance JSONL 不是普通文件: {file_path}")
    match = re.fullmatch(r"liq_(\d{8})\.jsonl", file_path.name)
    if not match:
        raise ValueError(f"Binance JSONL 文件名非法: {file_path.name}")
    try:
        file_day = datetime.strptime(match.group(1), "%Y%m%d").date()
    except ValueError as exc:
        raise ValueError(f"Binance JSONL 日期非法: {file_path.name}") from exc
    if expected_day is not None:
        try:
            if isinstance(expected_day, datetime):
                expected = expected_day.date()
            elif isinstance(expected_day, date):
                expected = expected_day
            else:
                expected = date.fromisoformat(str(expected_day))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Binance JSONL expected_day 非法: {expected_day!r}") from exc
        if file_day != expected:
            raise ValueError(
                f"Binance JSONL 日期与期望不符: {file_path.name} != {expected.isoformat()}"
            )
    symbol = _validate_symbol(expected_symbol or file_path.parent.name)
    rows = 0
    min_ts: int | None = None
    max_ts: int | None = None
    before = file_path.stat()
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            for line_no, raw_line in enumerate(handle, start=1):
                if not raw_line.strip():
                    raise ValueError(f"{file_path}:{line_no}: 空 JSONL 行")
                try:
                    event = json.loads(raw_line)
                except (TypeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"{file_path}:{line_no}: JSON 无法解析") from exc
                if not isinstance(event, dict):
                    raise ValueError(f"{file_path}:{line_no}: 事件必须是对象")
                missing = [field for field in EVENT_FIELDS if field not in event]
                if missing:
                    raise ValueError(
                        f"{file_path}:{line_no}: 缺少字段 {','.join(missing)}"
                    )
                try:
                    if not isinstance(event["symbol"], str):
                        raise ValueError("symbol must be a string")
                    row_symbol = _validate_symbol(event["symbol"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{file_path}:{line_no}: symbol 非法") from exc
                if row_symbol != symbol:
                    raise ValueError(
                        f"{file_path}:{line_no}: symbol 与目录不一致 ({row_symbol} != {symbol})"
                    )
                if not isinstance(event["side"], str) or event["side"] not in _SIDES:
                    raise ValueError(f"{file_path}:{line_no}: side 非法")
                for field in ("order_type", "time_in_force", "status"):
                    if not isinstance(event[field], str) or not event[field]:
                        raise ValueError(f"{file_path}:{line_no}: {field} 非法")
                for field in ("ts_ms", "event_ms"):
                    value = event[field]
                    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                        raise ValueError(f"{file_path}:{line_no}: {field} 非法")
                numeric_rules = {
                    "qty": False,
                    "price": True,
                    "avg_price": True,
                    "last_filled_qty": True,
                    "cum_filled_qty": True,
                }
                for field, allow_zero in numeric_rules.items():
                    value = event[field]
                    if isinstance(value, bool) or not isinstance(value, (int, float)):
                        raise ValueError(f"{file_path}:{line_no}: {field} 非法")
                    number = float(value)
                    if not math.isfinite(number) or number < 0 or (not allow_zero and number == 0):
                        raise ValueError(f"{file_path}:{line_no}: {field} 非法")
                try:
                    event_day = datetime.fromtimestamp(
                        event["ts_ms"] / 1000, timezone.utc
                    ).date()
                except (OverflowError, OSError, ValueError) as exc:
                    raise ValueError(f"{file_path}:{line_no}: ts_ms 越界") from exc
                if event_day != file_day:
                    raise ValueError(
                        f"{file_path}:{line_no}: ts_ms 不属于文件 UTC 日 {file_day.isoformat()}"
                    )
                rows += 1
                min_ts = event["ts_ms"] if min_ts is None else min(min_ts, event["ts_ms"])
                max_ts = event["ts_ms"] if max_ts is None else max(max_ts, event["ts_ms"])
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"Binance JSONL 无法读取: {file_path}") from exc
    after = file_path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Binance JSONL 在审计期间发生变化: {file_path}")
    return {
        "symbol": symbol,
        "date": file_day.isoformat(),
        "row_count": rows,
        "min_timestamp": (
            datetime.fromtimestamp(min_ts / 1000, timezone.utc).isoformat()
            if min_ts is not None else None
        ),
        "max_timestamp": (
            datetime.fromtimestamp(max_ts / 1000, timezone.utc).isoformat()
            if max_ts is not None else None
        ),
        "bytes": int(after.st_size),
        "mtime_ns": int(after.st_mtime_ns),
    }


def record_blind_window(
    root: str | Path,
    *,
    started_at: str,
    ended_at: str,
    reason: str,
) -> Path:
    folder = stream_dir(root) / "_stream"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "blind_windows.jsonl"
    row = {
        "started_at": started_at,
        "ended_at": ended_at,
        "reason": reason,
        "recorded_at": _utc_iso(),
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return path


def write_health(root: str | Path, health: dict) -> Path:
    folder = stream_dir(root) / "_stream"
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "trust_mode": TRUST_MODE,
        "source_url": BINANCE_FORCE_ORDER_URL,
        "measured_at": BINANCE_FORCE_ORDER_MEASURED_AT,
        "note": STREAM_NOTE,
        **health,
        "updated_at": _utc_iso(),
    }
    path = folder / "health.json"
    _atomic_write_json(path, payload)
    return path


def write_stream_provenance(root: str | Path, extra: dict | None = None) -> Path:
    folder = stream_dir(root) / "_stream"
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "trust_mode": TRUST_MODE,
        "exchange": "binance",
        "source_name": "binance_usdm_force_order_ws",
        "source_url": BINANCE_FORCE_ORDER_URL,
        "legacy_url_silent_in_probe": BINANCE_FORCE_ORDER_URL_LEGACY_WS,
        "measured_at": BINANCE_FORCE_ORDER_MEASURED_AT,
        "note": STREAM_NOTE,
        **(extra or {}),
        "updated_at": _utc_iso(),
    }
    path = folder / "provenance.json"
    _atomic_write_json(path, payload)
    return path


def _parse_iso(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _age_seconds(now: datetime, value: str) -> float:
    parsed = _parse_iso(str(value))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (now - parsed).total_seconds()


def audit_binance_liq(
    root: str | Path = DATA_DIR,
    *,
    now: datetime | None = None,
    stale_after_s: int = HEALTH_STALE_AFTER_S,
    blind_open_after_s: int = HEALTH_STALE_AFTER_S,
    silent_after_s: int = SILENT_STREAM_AFTER_S,
) -> dict:
    """只读看门狗。三个失败模式都必须变红，不联网：

    1. stale_health：进程死了（心跳停更）。
    2. blind_window_open：进程活着但一直连不上——重连循环每次都刷 health，
       只查新鲜度会永远绿，而流是盲的。
    3. silent_stream：连接活着但长时间零事件——探针实测 /ws/ 路径就是
       "连接不断、消息为零"的静默限流形态；市场级强平流 2 小时零事件
       不是安静市场，是死流。
    """
    now = now or datetime.now(timezone.utc)
    health_path = stream_dir(root) / "_stream" / "health.json"
    if not health_path.exists():
        return {"passed": False, "reason": "missing_health", "health_path": str(health_path)}
    health = json.loads(health_path.read_text(encoding="utf-8"))
    age_s = _age_seconds(now, str(health.get("updated_at")))

    reason = "ok"
    if age_s > stale_after_s:
        reason = "stale_health"
    elif health.get("open_blind_since") and _age_seconds(now, str(health["open_blind_since"])) > blind_open_after_s:
        reason = "blind_window_open"
    else:
        last_event_ms = health.get("last_event_ts_ms")
        if last_event_ms:
            anchor_age = (now - datetime.fromtimestamp(int(last_event_ms) / 1000, timezone.utc)).total_seconds()
        elif health.get("connected_at"):
            anchor_age = _age_seconds(now, str(health["connected_at"]))
        else:
            anchor_age = age_s
        if anchor_age > silent_after_s:
            reason = "silent_stream"

    return {
        "passed": reason == "ok",
        "reason": reason,
        "age_s": round(age_s, 1),
        "stale_after_s": stale_after_s,
        "blind_open_after_s": blind_open_after_s,
        "silent_after_s": silent_after_s,
        "open_blind_since": health.get("open_blind_since"),
        "last_event_ts_ms": health.get("last_event_ts_ms"),
        "events_total": health.get("events_total"),
        "health_path": str(health_path),
    }


def iter_jsonl_events(root: str | Path, symbol: str) -> Iterator[dict]:
    folder = symbol_dir(root, _validate_symbol(symbol))
    if not folder.exists():
        return
    for path in sorted(folder.glob("liq_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


def events_frame(root: str | Path, symbol: str) -> pd.DataFrame:
    rows = list(iter_jsonl_events(root, symbol))
    if not rows:
        return pd.DataFrame(columns=list(EVENT_FIELDS))
    return pd.DataFrame(rows, columns=list(EVENT_FIELDS))


class WatchState:
    def __init__(self) -> None:
        self.events_total = 0
        self.bad_messages = 0
        self.last_event_ts_ms: int | None = None
        self.connected_at: str | None = None
        self.open_blind_since: str | None = None
        self.open_blind_reason: str = ""
        self.reconnects = 0
        self.last_persist_mono = 0.0


def bootstrap_state(root: str | Path) -> WatchState:
    """新进程启动时，从上一份 health.json 恢复未关账的盲窗标记。

    进程死亡（优雅停机、崩溃、断电）到下一次连上之间是真实盲窗。上一份
    health 里要么有显式 `open_blind_since`（优雅停机路径），要么有最后一次
    心跳 `updated_at`（暴死路径——用它当起点会把死前仍在收流的至多一个
    心跳间隔也计入盲窗，方向是**高估盲区**，保守）。标记挂回状态机后由
    首次 connect 的既有逻辑关窗落账，reason=process_gap。
    读不回旧 health 时不伪造窗口，从零开始（缺证据不编造证据）。
    """
    state = WatchState()
    health_path = stream_dir(root) / "_stream" / "health.json"
    if not health_path.exists():
        return state
    try:
        prior = json.loads(health_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return state
    if not isinstance(prior, dict):
        return state
    marker = prior.get("open_blind_since") or prior.get("updated_at")
    if marker:
        state.open_blind_since = str(marker)
        state.open_blind_reason = "process_gap"
    return state


def apply_watch_event(
    root: str | Path,
    state: WatchState,
    kind: str,
    payload: object = None,
    *,
    now_iso: str | None = None,
    reason: str = "",
) -> dict:
    """把一条连接/消息/断开事件落到磁盘。供测试与常驻循环共用。"""
    now_iso = now_iso or _utc_iso()
    if kind == "connect":
        if state.open_blind_since:
            record_blind_window(
                root,
                started_at=state.open_blind_since,
                ended_at=now_iso,
                reason=state.open_blind_reason or reason or "reconnect",
            )
            state.open_blind_since = None
            state.open_blind_reason = ""
        state.connected_at = now_iso
    elif kind == "disconnect":
        if state.open_blind_since is None:
            state.open_blind_since = now_iso
            state.open_blind_reason = reason or "disconnect"
        if reason != "shutdown":
            state.reconnects += 1
        state.connected_at = None
    elif kind == "bad_message":
        state.bad_messages += 1
    elif kind == "message":
        events = parse_force_order_payload(payload)
        stats = append_events(root, events)
        state.events_total += stats["appended"]
        if stats["last_ts_ms"] is not None:
            state.last_event_ts_ms = stats["last_ts_ms"]
    elif kind != "heartbeat":
        raise ValueError(f"未知 watch 事件: {kind}")
    health = {
        "events_total": state.events_total,
        "last_event_ts_ms": state.last_event_ts_ms,
        "connected_at": state.connected_at,
        "open_blind_since": state.open_blind_since,
        "reconnects": state.reconnects,
        "bad_messages": state.bad_messages,
    }
    # 级联高峰 = 消息峰值 = 最不该被自己的状态写盘拖住的时刻。message 类
    # 事件按 HEALTH_WRITE_MIN_INTERVAL_S 节流；状态转换（connect/disconnect/
    # heartbeat）强制写，保证 audit 看到的心跳最多落后一个心跳间隔。
    force = kind in {"connect", "disconnect", "heartbeat"}
    if force or time.monotonic() - state.last_persist_mono >= HEALTH_WRITE_MIN_INTERVAL_S:
        write_health(root, health)
        write_stream_provenance(root, {"events_total": state.events_total})
        state.last_persist_mono = time.monotonic()
    return health


def run_watch_from_events(
    events: Iterable[tuple[str, object]],
    *,
    root: str | Path,
    stop: Callable[[], bool] | None = None,
    state: WatchState | None = None,
) -> WatchState:
    """同步驱动：事件是 (kind, payload)。用于单元测试，不碰网络。"""
    state = state or WatchState()
    for kind, payload in events:
        if stop is not None and stop():
            break
        extra = payload if kind != "message" else None
        reason = str(extra) if kind in {"connect", "disconnect"} and extra is not None else ""
        apply_watch_event(
            root, state, kind, payload if kind == "message" else None, reason=reason,
        )
    return state


def _install_stop_signals(stop_flag: dict) -> None:
    def _handle(signum, _frame) -> None:
        stop_flag["stop"] = True
        stop_flag["signal"] = int(signum)

    signal.signal(signal.SIGINT, _handle)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle)


async def _watch_websocket(
    *,
    root: Path,
    url: str,
    stop_flag: dict,
    max_seconds: float,
    max_events: int,
    heartbeat_s: float,
    planned_reconnect_s: float,
    connect_factory,
    state: WatchState | None = None,
) -> WatchState:
    import asyncio

    state = state or WatchState()
    started = time.monotonic()
    backoff = 1.0
    while not stop_flag.get("stop"):
        if max_seconds > 0 and time.monotonic() - started >= max_seconds:
            break
        if max_events > 0 and state.events_total >= max_events:
            break
        session = None
        ws = None
        try:
            session, ws = await connect_factory(url)
            apply_watch_event(root, state, "connect", reason="connected")
            backoff = 1.0
            connected_mono = time.monotonic()
            last_beat = time.monotonic()
            while not stop_flag.get("stop"):
                if max_seconds > 0 and time.monotonic() - started >= max_seconds:
                    break
                if planned_reconnect_s > 0 and time.monotonic() - connected_mono >= planned_reconnect_s:
                    apply_watch_event(root, state, "disconnect", reason="planned_24h_reconnect")
                    break
                timeout = min(heartbeat_s, 5.0)
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=timeout)
                except asyncio.TimeoutError:
                    if time.monotonic() - last_beat >= heartbeat_s:
                        apply_watch_event(root, state, "heartbeat")
                        last_beat = time.monotonic()
                    continue
                if msg.type.name in {"CLOSE", "CLOSED", "ERROR"}:
                    apply_watch_event(root, state, "disconnect", reason=f"ws_{msg.type.name.lower()}")
                    break
                if msg.type.name != "TEXT":
                    continue
                try:
                    apply_watch_event(root, state, "message", msg.data)
                except ValueError:
                    apply_watch_event(root, state, "bad_message")
                last_beat = time.monotonic()
                if max_events > 0 and state.events_total >= max_events:
                    break
        except Exception as exc:
            apply_watch_event(root, state, "disconnect", reason=f"{type(exc).__name__}")
            if stop_flag.get("stop"):
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, 60.0)
        finally:
            if ws is not None:
                await ws.close()
            if session is not None:
                await session.close()
    if state.connected_at and state.open_blind_since is None:
        apply_watch_event(root, state, "disconnect", reason="shutdown")
    return state


def _default_connect_factory(url: str):
    import aiohttp

    async def _connect(target: str):
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=20)
        session = aiohttp.ClientSession(
            timeout=timeout,
            headers={"User-Agent": BINANCE_FORCE_ORDER_USER_AGENT},
        )
        ws = await session.ws_connect(target, heartbeat=20.0, autoclose=True, autoping=True)
        return session, ws

    return _connect


def run_binance_liq_watch(
    *,
    root: str | Path = DATA_DIR,
    url: str = BINANCE_FORCE_ORDER_URL,
    max_seconds: float = 0.0,
    max_events: int = 0,
    heartbeat_s: float = 30.0,
    planned_reconnect_s: float = PLANNED_RECONNECT_S,
    connect_factory=None,
    install_signals: bool = True,
) -> dict:
    """常驻采集入口。测试可注入 connect_factory；真跑用 aiohttp。"""
    import asyncio

    root = Path(root)
    stop_flag = {"stop": False}
    if install_signals:
        _install_stop_signals(stop_flag)
    factory = connect_factory or _default_connect_factory(url)
    state = asyncio.run(_watch_websocket(
        root=root,
        url=url,
        stop_flag=stop_flag,
        max_seconds=max_seconds,
        max_events=max_events,
        heartbeat_s=heartbeat_s,
        planned_reconnect_s=planned_reconnect_s,
        connect_factory=factory,
        state=bootstrap_state(root),
    ))
    return {
        "ready": True,
        "events_total": state.events_total,
        "last_event_ts_ms": state.last_event_ts_ms,
        "reconnects": state.reconnects,
        "bad_messages": state.bad_messages,
        "folder": str(stream_dir(root)),
    }
