"""Forward-only OKX public microstructure collector.

The collector uses public ``bbo-tbt``, ``books5`` and aggregated ``trades``
channels.  It never authenticates, reads an account or places an order.  Raw
messages are reduced into bounded five-second execution buckets: BBO summaries,
the last five-level book, and taker-side trade totals.  Disconnects and process
gaps remain explicit blind windows; the output must not be described as a full
tick tape.

One implementation serves two physically separate streams (see
``DEFAULT_STREAM_NAME`` / ``UNIVERSE_STREAM_NAME``): the BTC/ETH five-second
execution-evidence stream and the coarser 29-coin research-universe stream.  Each
has its own directory, health file, blind-window ledger and process lock.
"""

from __future__ import annotations

import json
import math
import os
import re
import signal
import time
import urllib.request
from collections import deque
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Iterable

from quantbox.paths import DATA_DIR


SCHEMA_VERSION = 1
BUCKET_KIND = "okx_microstructure_bucket_v1"
TRUST_MODE = "okx_public_ws_aggregated"
OKX_PUBLIC_WS_URL = "wss://ws.okx.com:8443/ws/v5/public"
OKX_PUBLIC_WS_USER_AGENT = "Mozilla/5.0 (compatible; quantbox-okx-micro/1.0)"
CHANNELS = ("bbo-tbt", "books5", "trades")
DEFAULT_BUCKET_MS = 5_000
# Two physically separate streams share one collector implementation:
#   * DEFAULT_STREAM_NAME  - BTC/ETH five-second buckets; the 90-complete-day taker
#     execution evidence (`taker-shadow-status`) reads this stream and only this one.
#   * UNIVERSE_STREAM_NAME - the 29 research-admitted perps at a coarser bucket, so the
#     cost surface has a measured denominator for the coins a cross-sectional candidate
#     would actually trade. It must never write into the default stream: a blind window
#     or health hiccup on 29 alts must not touch the BTC/ETH evidence clock.
DEFAULT_STREAM_NAME = "microstructure_ws"
UNIVERSE_STREAM_NAME = "microstructure_ws_universe"
UNIVERSE_DEFAULT_BUCKET_MS = 30_000
_STREAM_NAME_RE = re.compile(r"^microstructure_ws(_[a-z0-9]{1,24})?$")
HEALTH_STALE_AFTER_S = 180
BLIND_OPEN_AFTER_S = 180
CHANNEL_SILENT_AFTER_S = 5 * 60
HEALTH_WRITE_MIN_INTERVAL_S = 1.0
PLANNED_RECONNECT_S = 23 * 3600
# 2026-09-28 data-silence watchdog.  On 09-04 and 09-05 the socket stayed open for
# 30 s / 35 s with no market data (heartbeats kept health.json fresh), the blind
# ledger recorded only the 0.2 s reconnect that eventually followed, and each stall
# alone exceeded the 25 s executable-gap limit of a complete UTC day.  BTC/ETH
# bbo-tbt updates many times per second, so a stream-wide absence of public data
# for this long is a stall, not a quiet market: reconnect, and book the blind
# window from the last data message (not from the moment the stall is noticed).
DATA_SILENCE_RECONNECT_S = 10.0
# Exception/short-lived-connection backoff: 1 s doubling, capped here (was 60 s).
RECONNECT_BACKOFF_MAX_S = 10.0
# A connection closed by the peer sooner than this backs off before reconnecting,
# so a close storm cannot turn into a tight reconnect loop.
SHORT_LIVED_CONNECTION_S = 5.0
STREAM_NOTE = (
    "公开WS前向5秒执行桶：BBO为桶内首末与spread统计，books5为桶内最后快照，"
    "trades按taker side汇总；不是完整tick tape，不插值，断线记blind window"
)
_INST_ID_RE = re.compile(r"^[A-Z0-9][A-Z0-9-]{2,59}-SWAP$")


class OkxMicrostructureError(RuntimeError):
    """The public stream message or persisted state is unsafe to consume."""


class OkxSubscriptionError(OkxMicrostructureError):
    """OKX rejected a required public subscription."""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json_atomic(path: Path, data: dict) -> None:
    """Persist small control state without importing the pandas data stack."""
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with staging.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(
                data,
                handle,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(staging, path)
    finally:
        staging.unlink(missing_ok=True)


def normalize_stream_name(stream: str | None) -> str:
    """Stream names are a closed shape; anything else could escape the OKX data root."""
    text = DEFAULT_STREAM_NAME if stream is None else str(stream).strip()
    if not _STREAM_NAME_RE.fullmatch(text):
        raise ValueError(f"OKX microstructure stream 名非法: {stream!r}")
    return text


def stream_dir(root: str | Path, stream: str = DEFAULT_STREAM_NAME) -> Path:
    return Path(root) / "crypto_perp" / "okx" / normalize_stream_name(stream)


def symbol_dir(root: str | Path, inst_id: str, stream: str = DEFAULT_STREAM_NAME) -> Path:
    return stream_dir(root, stream) / normalize_inst_id(inst_id)


def watch_lock_name(stream: str = DEFAULT_STREAM_NAME) -> str:
    """Per-stream process lock; the default stream keeps its historical lock file name."""
    name = normalize_stream_name(stream)
    if name == DEFAULT_STREAM_NAME:
        return "okx_micro_watch.lock"
    return f"okx_micro_watch.{name}.lock"


def normalize_inst_id(value: str) -> str:
    text = str(value).strip().upper()
    if ":" in text:
        text = text.split(":", 1)[0]
    if "/" in text:
        text = text.replace("/", "-") + "-SWAP"
    if not _INST_ID_RE.fullmatch(text):
        raise ValueError(f"OKX SWAP instId 非法: {value!r}")
    return text


def subscription_args(inst_ids: Iterable[str]) -> list[dict[str, str]]:
    normalized = list(dict.fromkeys(normalize_inst_id(item) for item in inst_ids))
    if not normalized:
        raise ValueError("至少需要一个 OKX SWAP instId")
    return [
        {"channel": channel, "instId": inst_id}
        for inst_id in normalized
        for channel in CHANNELS
    ]


def _finite(value: object, *, positive: bool = False, nonnegative: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"非数值: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"非有限值: {value!r}")
    if positive and number <= 0:
        raise ValueError(f"必须为正数: {value!r}")
    if nonnegative and number < 0:
        raise ValueError(f"必须为非负数: {value!r}")
    return number


def _integer(value: object, *, positive: bool = False, nonnegative: bool = False) -> int:
    if isinstance(value, bool):
        raise ValueError(f"布尔值不是整数: {value!r}")
    try:
        number = int(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"非整数: {value!r}") from exc
    if positive and number <= 0:
        raise ValueError(f"整数必须为正: {value!r}")
    if nonnegative and number < 0:
        raise ValueError(f"整数必须非负: {value!r}")
    return number


def _book_levels(raw: object, *, side: str, max_levels: int) -> list[list[float | int]]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= max_levels:
        raise ValueError(f"{side} 档位数非法: {len(raw) if isinstance(raw, list) else type(raw).__name__}")
    levels: list[list[float | int]] = []
    for level in raw:
        if not isinstance(level, list) or len(level) < 2:
            raise ValueError(f"{side} 档位形状非法: {level!r}")
        price = _finite(level[0], positive=True)
        size = _finite(level[1], nonnegative=True)
        orders = _integer(level[3], nonnegative=True) if len(level) > 3 and level[3] != "" else 0
        levels.append([price, size, orders])
    prices = [float(level[0]) for level in levels]
    expected = sorted(prices, reverse=side == "bids")
    if prices != expected or len(prices) != len(set(prices)):
        raise ValueError(f"{side} 价格未严格排序")
    return levels


def _parse_book(channel: str, inst_id: str, raw: dict) -> dict:
    max_levels = 1 if channel == "bbo-tbt" else 5
    bids = _book_levels(raw.get("bids"), side="bids", max_levels=max_levels)
    asks = _book_levels(raw.get("asks"), side="asks", max_levels=max_levels)
    if float(asks[0][0]) < float(bids[0][0]):
        raise ValueError("live execution book is crossed")
    ts_ms = _integer(raw.get("ts"), positive=True)
    seq_id = _integer(raw.get("seqId"), nonnegative=True)
    return {
        "channel": channel,
        "inst_id": inst_id,
        "ts_ms": ts_ms,
        "seq_id": seq_id,
        "bids": bids,
        "asks": asks,
    }


def _parse_trade(inst_id: str, raw: dict) -> dict:
    if normalize_inst_id(str(raw.get("instId") or inst_id)) != inst_id:
        raise ValueError("trade instId 与订阅不一致")
    side = str(raw.get("side") or "").lower()
    if side not in {"buy", "sell"}:
        raise ValueError(f"trade taker side 非法: {side!r}")
    trade_id = str(raw.get("tradeId") or "")
    if not trade_id.isdigit():
        raise ValueError(f"tradeId 非法: {trade_id!r}")
    return {
        "channel": "trades",
        "inst_id": inst_id,
        "ts_ms": _integer(raw.get("ts"), positive=True),
        "seq_id": (
            _integer(raw.get("seqId"), nonnegative=True)
            if raw.get("seqId") not in (None, "") else None
        ),
        "trade_id": trade_id,
        "price": _finite(raw.get("px"), positive=True),
        "size_contracts": _finite(raw.get("sz"), positive=True),
        "taker_side": side,
        "match_count": _integer(raw.get("count") or 1, positive=True),
        "source": str(raw.get("source") or "0"),
    }


def parse_public_message(payload: object, *, allowed_inst_ids: set[str] | None = None) -> dict:
    """Parse one OKX public WS message into a control event or validated rows."""
    if isinstance(payload, bytes):
        payload = payload.decode("utf-8")
    if isinstance(payload, str):
        if payload.strip() == "pong":
            return {"kind": "pong"}
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError("OKX WS message is not JSON/pong") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"OKX WS payload 类型非法: {type(payload).__name__}")
    if payload.get("event"):
        event = str(payload.get("event"))
        if event == "error":
            raise OkxSubscriptionError(
                f"OKX subscription error {payload.get('code')}: {payload.get('msg')}"
            )
        if event != "subscribe":
            raise ValueError(f"未知 OKX control event: {event}")
        arg = payload.get("arg") or {}
        channel = str(arg.get("channel") or "")
        inst_id = normalize_inst_id(str(arg.get("instId") or ""))
        if channel not in CHANNELS:
            raise ValueError(f"未知订阅确认 channel: {channel}")
        if allowed_inst_ids is not None and inst_id not in allowed_inst_ids:
            raise ValueError(f"订阅确认越过 allowlist: {inst_id}")
        return {"kind": "subscribed", "subscription": f"{inst_id}:{channel}"}

    arg = payload.get("arg")
    rows = payload.get("data")
    if not isinstance(arg, dict) or not isinstance(rows, list) or not rows:
        raise ValueError("OKX data message 缺 arg/data")
    channel = str(arg.get("channel") or "")
    if channel not in CHANNELS:
        raise ValueError(f"未知 OKX data channel: {channel}")
    inst_id = normalize_inst_id(str(arg.get("instId") or ""))
    if allowed_inst_ids is not None and inst_id not in allowed_inst_ids:
        raise ValueError(f"data message 越过 allowlist: {inst_id}")
    parsed: list[dict] = []
    for raw in rows:
        if not isinstance(raw, dict):
            raise ValueError("OKX data row 不是对象")
        parsed.append(
            _parse_trade(inst_id, raw)
            if channel == "trades" else _parse_book(channel, inst_id, raw)
        )
    return {"kind": "data", "events": parsed}


def _bucket_time(bucket_ms: int) -> str:
    return datetime.fromtimestamp(bucket_ms / 1000, timezone.utc).isoformat()


class ExecutionBucketAggregator:
    """Keep current/previous buckets so cross-channel messages can arrive slightly late."""

    def __init__(self, bucket_ms: int = DEFAULT_BUCKET_MS) -> None:
        if bucket_ms < 1_000 or bucket_ms % 1_000:
            raise ValueError("bucket_ms 必须是 >=1000 的整秒")
        self.bucket_ms = int(bucket_ms)
        self._buckets: dict[tuple[str, int], dict] = {}
        self._latest: dict[str, int] = {}

    def _new_bucket(self, inst_id: str, bucket_ms: int) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": BUCKET_KIND,
            "trust_mode": TRUST_MODE,
            "sampling_interval_ms": self.bucket_ms,
            "inst_id": inst_id,
            "bucket_ms": bucket_ms,
            "bucket_time": _bucket_time(bucket_ms),
            "source_first_ts_ms": None,
            "source_last_ts_ms": None,
            "raw_updates": 0,
            "bbo": None,
            "books5": None,
            "trades": None,
        }

    @staticmethod
    def _update_bbo(bucket: dict, event: dict) -> None:
        bid, ask = event["bids"][0], event["asks"][0]
        bid_px, ask_px = float(bid[0]), float(ask[0])
        mid = (bid_px + ask_px) / 2.0
        spread_bps = (ask_px - bid_px) / mid * 10_000.0
        bbo = bucket.get("bbo")
        if bbo is None:
            bucket["bbo"] = {
                "updates": 1,
                "first": {"bid": bid, "ask": ask, "ts_ms": event["ts_ms"]},
                "last": {"bid": bid, "ask": ask, "ts_ms": event["ts_ms"]},
                "spread_bps_min": spread_bps,
                "spread_bps_max": spread_bps,
                "spread_bps_mean": spread_bps,
                "seq_id_first": event["seq_id"],
                "seq_id_last": event["seq_id"],
            }
            return
        count = int(bbo["updates"])
        bbo["updates"] = count + 1
        bbo["last"] = {"bid": bid, "ask": ask, "ts_ms": event["ts_ms"]}
        bbo["spread_bps_min"] = min(float(bbo["spread_bps_min"]), spread_bps)
        bbo["spread_bps_max"] = max(float(bbo["spread_bps_max"]), spread_bps)
        bbo["spread_bps_mean"] = (
            float(bbo["spread_bps_mean"]) * count + spread_bps
        ) / (count + 1)
        bbo["seq_id_last"] = event["seq_id"]

    @staticmethod
    def _update_books5(bucket: dict, event: dict) -> None:
        bid_depth = sum(float(level[1]) for level in event["bids"])
        ask_depth = sum(float(level[1]) for level in event["asks"])
        total = bid_depth + ask_depth
        previous = bucket.get("books5")
        bucket["books5"] = {
            "updates": int((previous or {}).get("updates") or 0) + 1,
            "ts_ms": event["ts_ms"],
            "seq_id": event["seq_id"],
            "bids": event["bids"],
            "asks": event["asks"],
            "bid_depth_contracts": bid_depth,
            "ask_depth_contracts": ask_depth,
            "imbalance_top5": (bid_depth - ask_depth) / total if total > 0 else None,
        }

    @staticmethod
    def _update_trades(bucket: dict, event: dict) -> None:
        trades = bucket.get("trades")
        if trades is None:
            trades = {
                "updates": 0,
                "buy_messages": 0,
                "sell_messages": 0,
                "buy_matches": 0,
                "sell_matches": 0,
                "buy_contracts": 0.0,
                "sell_contracts": 0.0,
                "buy_px_contracts": 0.0,
                "sell_px_contracts": 0.0,
                "price_min": event["price"],
                "price_max": event["price"],
                "first_trade_id": event["trade_id"],
                "last_trade_id": event["trade_id"],
                "source_first_ts_ms": event["ts_ms"],
                "source_last_ts_ms": event["ts_ms"],
                "seq_id_first": event["seq_id"],
                "seq_id_last": event["seq_id"],
            }
            bucket["trades"] = trades
        side = event["taker_side"]
        size = float(event["size_contracts"])
        price = float(event["price"])
        trades["updates"] += 1
        trades[f"{side}_messages"] += 1
        trades[f"{side}_matches"] += int(event["match_count"])
        trades[f"{side}_contracts"] += size
        trades[f"{side}_px_contracts"] += price * size
        trades["price_min"] = min(float(trades["price_min"]), price)
        trades["price_max"] = max(float(trades["price_max"]), price)
        trades["last_trade_id"] = event["trade_id"]
        trades["source_last_ts_ms"] = event["ts_ms"]
        trades["seq_id_last"] = event["seq_id"]

    def add(self, event: dict) -> list[dict]:
        inst_id = normalize_inst_id(event["inst_id"])
        source_ms = int(event["ts_ms"])
        bucket_ms = source_ms // self.bucket_ms * self.bucket_ms
        latest = self._latest.get(inst_id)
        if latest is not None and bucket_ms < latest - self.bucket_ms:
            raise ValueError(
                f"late OKX event fell behind retained watermark: {inst_id} {bucket_ms} < {latest}"
            )
        self._latest[inst_id] = max(latest or bucket_ms, bucket_ms)
        key = (inst_id, bucket_ms)
        bucket = self._buckets.setdefault(key, self._new_bucket(inst_id, bucket_ms))
        first = bucket["source_first_ts_ms"]
        last = bucket["source_last_ts_ms"]
        bucket["source_first_ts_ms"] = source_ms if first is None else min(int(first), source_ms)
        bucket["source_last_ts_ms"] = source_ms if last is None else max(int(last), source_ms)
        bucket["raw_updates"] += 1
        if event["channel"] == "bbo-tbt":
            self._update_bbo(bucket, event)
        elif event["channel"] == "books5":
            self._update_books5(bucket, event)
        elif event["channel"] == "trades":
            self._update_trades(bucket, event)
        else:
            raise ValueError(f"unexpected normalized channel: {event['channel']}")
        threshold = self._latest[inst_id] - self.bucket_ms
        return self._pop_where(lambda item: item[0] == inst_id and item[1] < threshold)

    def _pop_where(self, predicate) -> list[dict]:
        keys = sorted(key for key in self._buckets if predicate(key))
        return [self._buckets.pop(key) for key in keys]

    def flush_all(self) -> list[dict]:
        return self._pop_where(lambda _key: True)


def _day_key(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, timezone.utc).strftime("%Y%m%d")


def append_buckets(
    root: str | Path,
    rows: Iterable[dict],
    *,
    last_persisted: dict[str, int] | None = None,
    stream: str = DEFAULT_STREAM_NAME,
) -> dict:
    """Append one compact row per instrument/bucket; restart overlap is skipped."""
    last_persisted = last_persisted if last_persisted is not None else {}
    appended = 0
    skipped_overlap = 0
    for row in sorted(rows, key=lambda item: (item["bucket_ms"], item["inst_id"])):
        inst_id = normalize_inst_id(row["inst_id"])
        bucket_ms = int(row["bucket_ms"])
        if bucket_ms <= int(last_persisted.get(inst_id, -1)):
            skipped_overlap += 1
            continue
        folder = symbol_dir(root, inst_id, stream)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"micro_{_day_key(bucket_ms)}.jsonl"
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n")
        last_persisted[inst_id] = bucket_ms
        appended += 1
    return {"appended": appended, "skipped_overlap": skipped_overlap}


def record_blind_window(
    root: str | Path,
    *,
    started_at: str,
    ended_at: str,
    reason: str,
    stream: str = DEFAULT_STREAM_NAME,
    detail: str = "",
) -> None:
    folder = stream_dir(root, stream) / "_stream"
    folder.mkdir(parents=True, exist_ok=True)
    row = {"started_at": started_at, "ended_at": ended_at, "reason": reason}
    if detail:
        # Forensics only (close code, exception text, silence length); readers key on
        # started_at/ended_at/reason, so rows without detail keep their old shape.
        row["detail"] = str(detail)[:300]
    with (folder / "blind_windows.jsonl").open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_health(root: str | Path, health: dict, *, stream: str = DEFAULT_STREAM_NAME) -> Path:
    folder = stream_dir(root, stream) / "_stream"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "health.json"
    _write_json_atomic(path, {
        "schema_version": SCHEMA_VERSION,
        "trust_mode": TRUST_MODE,
        "source_url": OKX_PUBLIC_WS_URL,
        "stream": normalize_stream_name(stream),
        "note": STREAM_NOTE,
        **health,
        "updated_at": _utc_now_iso(),
    })
    return path


def write_stream_provenance(
    root: str | Path,
    *,
    inst_ids: Iterable[str],
    bucket_ms: int,
    stream: str = DEFAULT_STREAM_NAME,
) -> Path:
    folder = stream_dir(root, stream) / "_stream"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "provenance.json"
    _write_json_atomic(path, {
        "schema_version": SCHEMA_VERSION,
        "trust_mode": TRUST_MODE,
        "exchange": "okx",
        "source_name": "okx_public_microstructure_ws",
        "source_url": OKX_PUBLIC_WS_URL,
        "stream": normalize_stream_name(stream),
        "channels": list(CHANNELS),
        "inst_ids": sorted(normalize_inst_id(item) for item in inst_ids),
        "sampling_interval_ms": int(bucket_ms),
        "trade_side_semantics": "taker_side",
        "book_size_unit": "contracts",
        "note": STREAM_NOTE,
        "updated_at": _utc_now_iso(),
    })
    return path


class WatchState:
    def __init__(
        self,
        *,
        bucket_ms: int = DEFAULT_BUCKET_MS,
        stream: str = DEFAULT_STREAM_NAME,
    ) -> None:
        self.stream = normalize_stream_name(stream)
        self.aggregator = ExecutionBucketAggregator(bucket_ms)
        self.raw_events_total = 0
        self.persisted_buckets = 0
        self.skipped_overlap = 0
        self.bad_messages = 0
        self.reconnects = 0
        self.last_error: str | None = None
        self.ever_subscriptions_ready = False
        self.connected_at: str | None = None
        self.open_blind_since: str | None = None
        self.open_blind_reason = ""
        self.open_blind_detail = ""
        self.subscriptions: set[str] = set()
        self.last_source_ts_ms: dict[str, int] = {}
        self.raw_events_by_channel = {channel: 0 for channel in CHANNELS}
        self.last_persisted: dict[str, int] = {}
        self.last_persist_mono = 0.0
        self._seen_trade_ids: set[str] = set()
        self._seen_trade_queue: deque[str] = deque(maxlen=50_000)

    def dedupe_trade(self, event: dict) -> bool:
        if event["channel"] != "trades":
            return False
        key = f"{event['inst_id']}:{event['trade_id']}"
        if key in self._seen_trade_ids:
            return True
        if len(self._seen_trade_queue) == self._seen_trade_queue.maxlen:
            oldest = self._seen_trade_queue.popleft()
            self._seen_trade_ids.discard(oldest)
        self._seen_trade_queue.append(key)
        self._seen_trade_ids.add(key)
        return False


def _last_jsonl_row(path: Path) -> dict:
    """Read only the final non-empty line of a potentially large active WAL."""
    with path.open("rb") as handle:
        handle.seek(0, 2)
        position = handle.tell()
        buffer = b""
        while position > 0:
            step = min(position, 64 * 1024)
            position -= step
            handle.seek(position)
            buffer = handle.read(step) + buffer
            lines = buffer.splitlines()
            if position == 0 or len(lines) > 1:
                for line in reversed(lines):
                    if line.strip():
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError as exc:
                            raise OkxMicrostructureError(
                                f"active microstructure WAL has invalid tail: {path}"
                            ) from exc
                        if not isinstance(row, dict):
                            raise OkxMicrostructureError(
                                f"active microstructure WAL tail is not an object: {path}"
                            )
                        return row
        raise OkxMicrostructureError(f"active microstructure WAL is empty: {path}")


def bootstrap_state(
    root: str | Path,
    *,
    inst_ids: Iterable[str],
    bucket_ms: int = DEFAULT_BUCKET_MS,
    stream: str = DEFAULT_STREAM_NAME,
) -> WatchState:
    """Recover counters, process-gap evidence and per-symbol append watermarks."""
    state = WatchState(bucket_ms=bucket_ms, stream=stream)
    health_path = stream_dir(root, state.stream) / "_stream" / "health.json"
    if health_path.exists():
        try:
            prior = json.loads(health_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            prior = None
        if not isinstance(prior, dict):
            # Fail closed: an unreadable health file still proves an earlier process
            # ran.  Its last write is the latest moment anyone can vouch for, so the
            # restart gap is booked from there instead of silently starting clean.
            try:
                marker_dt = datetime.fromtimestamp(health_path.stat().st_mtime, timezone.utc)
            except OSError:
                marker_dt = None
            if marker_dt is not None:
                state.open_blind_since = marker_dt.isoformat()
                state.open_blind_reason = "process_gap"
                state.open_blind_detail = "previous health.json unreadable; gap starts at its mtime"
        if isinstance(prior, dict):
            marker = prior.get("open_blind_since") or prior.get("updated_at")
            if marker:
                state.open_blind_since = str(marker)
                state.open_blind_reason = "process_gap"
            if int(prior.get("sampling_interval_ms") or bucket_ms) == bucket_ms:
                state.raw_events_total = int(prior.get("raw_events_total") or 0)
                state.persisted_buckets = int(prior.get("persisted_buckets") or 0)
                state.skipped_overlap = int(prior.get("skipped_overlap") or 0)
                state.bad_messages = int(prior.get("bad_messages") or 0)
                state.reconnects = int(prior.get("reconnects") or 0)
                state.last_error = (
                    str(prior.get("last_error")) if prior.get("last_error") else None
                )
                for channel in CHANNELS:
                    state.raw_events_by_channel[channel] = int(
                        (prior.get("raw_events_by_channel") or {}).get(channel) or 0
                    )
                state.last_source_ts_ms = {
                    str(key): int(value)
                    for key, value in (prior.get("last_source_ts_ms") or {}).items()
                }

    for raw_inst_id in inst_ids:
        inst_id = normalize_inst_id(raw_inst_id)
        folder = symbol_dir(root, inst_id, state.stream)
        files = sorted(folder.glob("micro_*.jsonl")) if folder.exists() else []
        if not files:
            continue
        row = _last_jsonl_row(files[-1])
        if normalize_inst_id(row.get("inst_id")) != inst_id:
            raise OkxMicrostructureError(
                f"active WAL instId does not match directory: {files[-1]}"
            )
        state.last_persisted[inst_id] = _integer(row.get("bucket_ms"), positive=True)
    return state


def _state_health(state: WatchState, expected_subscriptions: set[str]) -> dict:
    return {
        "stream": state.stream,
        "connected_at": state.connected_at,
        "open_blind_since": state.open_blind_since,
        "open_blind_reason": state.open_blind_reason,
        "open_blind_detail": state.open_blind_detail,
        "reconnects": state.reconnects,
        "bad_messages": state.bad_messages,
        "last_error": state.last_error,
        "raw_events_total": state.raw_events_total,
        "raw_events_by_channel": state.raw_events_by_channel,
        "persisted_buckets": state.persisted_buckets,
        "skipped_overlap": state.skipped_overlap,
        "last_source_ts_ms": state.last_source_ts_ms,
        "subscriptions": sorted(state.subscriptions),
        "expected_subscriptions": sorted(expected_subscriptions),
        "subscriptions_ready": state.subscriptions == expected_subscriptions,
        "sampling_interval_ms": state.aggregator.bucket_ms,
    }


def _flush_state(root: str | Path, state: WatchState) -> None:
    stats = append_buckets(
        root,
        state.aggregator.flush_all(),
        last_persisted=state.last_persisted,
        stream=state.stream,
    )
    state.persisted_buckets += int(stats["appended"])
    state.skipped_overlap += int(stats["skipped_overlap"])


def apply_watch_event(
    root: str | Path,
    state: WatchState,
    kind: str,
    payload: object = None,
    *,
    inst_ids: Iterable[str],
    now_iso: str | None = None,
    reason: str = "",
    detail: str = "",
) -> dict:
    """Apply one collector event.

    ``now_iso`` is the event time.  A disconnect may pass an earlier time: the
    data-silence watchdog books its blind window from the last data message.
    ``detail`` is free-text forensics kept on the blind-window row.
    """
    allowed = {normalize_inst_id(item) for item in inst_ids}
    expected = {f"{item}:{channel}" for item in allowed for channel in CHANNELS}
    now_iso = now_iso or _utc_now_iso()
    if kind == "connect":
        if state.open_blind_since:
            record_blind_window(
                root,
                started_at=state.open_blind_since,
                ended_at=now_iso,
                reason=state.open_blind_reason or reason or "reconnect",
                stream=state.stream,
                detail=state.open_blind_detail,
            )
            state.open_blind_since = None
            state.open_blind_reason = ""
            state.open_blind_detail = ""
        state.connected_at = now_iso
        state.subscriptions.clear()
    elif kind == "disconnect":
        _flush_state(root, state)
        if state.open_blind_since is None:
            state.open_blind_since = now_iso
            state.open_blind_reason = reason or "disconnect"
            state.open_blind_detail = str(detail or "")[:300]
        if reason != "shutdown":
            state.reconnects += 1
        if reason not in {"shutdown", "planned_23h_reconnect"}:
            state.last_error = reason or "disconnect"
        state.connected_at = None
        state.subscriptions.clear()
    elif kind == "bad_message":
        state.bad_messages += 1
        state.last_error = reason or "bad_message"
    elif kind == "message":
        parsed = parse_public_message(payload, allowed_inst_ids=allowed)
        if parsed["kind"] == "subscribed":
            state.subscriptions.add(parsed["subscription"])
            if state.subscriptions == expected:
                state.last_error = None
                state.ever_subscriptions_ready = True
        elif parsed["kind"] == "data":
            for event in parsed["events"]:
                if state.dedupe_trade(event):
                    continue
                state.raw_events_total += 1
                channel = event["channel"]
                state.raw_events_by_channel[channel] += 1
                state.last_source_ts_ms[f"{event['inst_id']}:{channel}"] = int(event["ts_ms"])
                stats = append_buckets(
                    root,
                    state.aggregator.add(event),
                    last_persisted=state.last_persisted,
                    stream=state.stream,
                )
                state.persisted_buckets += int(stats["appended"])
                state.skipped_overlap += int(stats["skipped_overlap"])
    elif kind != "heartbeat":
        raise ValueError(f"未知 OKX watch 事件: {kind}")

    force = kind in {"connect", "disconnect", "heartbeat"}
    if force or time.monotonic() - state.last_persist_mono >= HEALTH_WRITE_MIN_INTERVAL_S:
        write_health(root, _state_health(state, expected), stream=state.stream)
        write_stream_provenance(
            root,
            inst_ids=allowed,
            bucket_ms=state.aggregator.bucket_ms,
            stream=state.stream,
        )
        state.last_persist_mono = time.monotonic()
    return _state_health(state, expected)


def run_watch_from_events(
    events: Iterable[tuple[str, object]],
    *,
    root: str | Path,
    inst_ids: Iterable[str],
    bucket_ms: int = DEFAULT_BUCKET_MS,
    stream: str = DEFAULT_STREAM_NAME,
) -> WatchState:
    state = WatchState(bucket_ms=bucket_ms, stream=stream)
    for kind, payload in events:
        reason = str(payload) if kind in {"connect", "disconnect"} and payload is not None else ""
        apply_watch_event(
            root,
            state,
            kind,
            payload if kind == "message" else None,
            inst_ids=inst_ids,
            reason=reason,
        )
    _flush_state(root, state)
    apply_watch_event(root, state, "heartbeat", inst_ids=inst_ids)
    return state


def _parse_iso(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _age_seconds(now: datetime, value: str) -> float:
    return (now - _parse_iso(str(value))).total_seconds()


def audit_okx_microstructure(
    root: str | Path = DATA_DIR,
    *,
    now: datetime | None = None,
    stale_after_s: int = HEALTH_STALE_AFTER_S,
    blind_open_after_s: int = BLIND_OPEN_AFTER_S,
    channel_silent_after_s: int = CHANNEL_SILENT_AFTER_S,
    stream: str = DEFAULT_STREAM_NAME,
) -> dict:
    """Offline watchdog: heartbeat, blind window, subscriptions and channel data."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    else:
        current = current.astimezone(timezone.utc)
    stream = normalize_stream_name(stream)
    health_path = stream_dir(root, stream) / "_stream" / "health.json"
    if not health_path.exists():
        return {
            "passed": False,
            "reason": "missing_health",
            "stream": stream,
            "health_path": str(health_path),
        }
    try:
        health = json.loads(health_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"passed": False, "reason": "invalid_health", "stream": stream, "error": str(exc)}
    age_s = _age_seconds(current, str(health.get("updated_at")))
    reason = "ok"
    silent_keys: list[str] = []
    recorded_stream = health.get("stream")
    if recorded_stream is not None and recorded_stream != stream:
        # A health file written by a differently named collector must not vouch for
        # this stream; the two evidence clocks are kept apart on purpose.
        reason = "stream_mismatch"
    elif age_s > stale_after_s:
        reason = "stale_health"
    elif health.get("open_blind_since") and _age_seconds(
        current, str(health["open_blind_since"])
    ) > blind_open_after_s:
        reason = "blind_window_open"
    elif not health.get("subscriptions_ready"):
        reason = "subscriptions_incomplete"
    else:
        for key in health.get("expected_subscriptions") or []:
            source_ms = (health.get("last_source_ts_ms") or {}).get(key)
            if source_ms is None:
                silent_keys.append(key)
                continue
            source_dt = datetime.fromtimestamp(int(source_ms) / 1000, timezone.utc)
            if (current - source_dt).total_seconds() > channel_silent_after_s:
                silent_keys.append(key)
        if silent_keys:
            reason = "channel_silent"
    return {
        "passed": reason == "ok",
        "reason": reason,
        "stream": stream,
        "age_s": round(age_s, 1),
        "silent_subscriptions": silent_keys,
        "subscriptions_ready": health.get("subscriptions_ready"),
        "open_blind_since": health.get("open_blind_since"),
        "raw_events_total": health.get("raw_events_total"),
        "persisted_buckets": health.get("persisted_buckets"),
        "sampling_interval_ms": health.get("sampling_interval_ms"),
        "last_error": health.get("last_error"),
        "health_path": str(health_path),
    }


def audit_microstructure_jsonl(
    path: str | Path,
    *,
    expected_inst_id: str | None = None,
    expected_day: date | str | None = None,
) -> dict:
    """Validate one closed append-only daily WAL before publishing or consuming."""
    file_path = Path(path)
    if file_path.is_symlink() or not file_path.is_file():
        raise ValueError(f"OKX micro JSONL 不是普通文件: {file_path}")
    match = re.fullmatch(r"micro_(\d{8})\.jsonl", file_path.name)
    if not match:
        raise ValueError(f"OKX micro JSONL 文件名非法: {file_path.name}")
    before = file_path.stat()
    file_day = datetime.strptime(match.group(1), "%Y%m%d").date()
    if expected_day is not None:
        expected = expected_day if isinstance(expected_day, date) else date.fromisoformat(str(expected_day))
        if isinstance(expected, datetime):
            expected = expected.date()
        if expected != file_day:
            raise ValueError("OKX micro JSONL 日期与 expected_day 不一致")
    expected_inst = normalize_inst_id(expected_inst_id or file_path.parent.name)
    rows = 0
    first_bucket = None
    last_bucket = None
    sampling_interval_ms = None
    min_source_ms = None
    max_source_ms = None
    with file_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                raise ValueError(f"OKX micro JSONL 空行: {file_path}:{line_no}")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"OKX micro JSONL 无法解析: {file_path}:{line_no}") from exc
            if row.get("schema_version") != SCHEMA_VERSION or row.get("kind") != BUCKET_KIND:
                raise ValueError(f"OKX micro JSONL schema/kind 非法: {file_path}:{line_no}")
            if row.get("trust_mode") != TRUST_MODE:
                raise ValueError(f"OKX micro JSONL trust_mode 非法: {file_path}:{line_no}")
            if normalize_inst_id(row.get("inst_id")) != expected_inst:
                raise ValueError(f"OKX micro JSONL instId 与目录不一致: {file_path}:{line_no}")
            interval_ms = _integer(row.get("sampling_interval_ms"), positive=True)
            if interval_ms < 1_000 or interval_ms % 1_000:
                raise ValueError(f"OKX micro JSONL 采样间隔非法: {file_path}:{line_no}")
            if sampling_interval_ms is None:
                sampling_interval_ms = interval_ms
            elif sampling_interval_ms != interval_ms:
                raise ValueError(f"OKX micro JSONL 采样间隔漂移: {file_path}:{line_no}")
            bucket_ms = _integer(row.get("bucket_ms"), positive=True)
            if bucket_ms % interval_ms:
                raise ValueError(f"OKX micro JSONL bucket 未对齐: {file_path}:{line_no}")
            if _day_key(bucket_ms) != match.group(1):
                raise ValueError(f"OKX micro JSONL bucket 跨 UTC 日: {file_path}:{line_no}")
            if last_bucket is not None and bucket_ms <= last_bucket:
                raise ValueError(f"OKX micro JSONL bucket 重复/逆序: {file_path}:{line_no}")
            if not any(row.get(channel) is not None for channel in ("bbo", "books5", "trades")):
                raise ValueError(f"OKX micro JSONL 空执行桶: {file_path}:{line_no}")
            if _integer(row.get("raw_updates"), positive=True) <= 0:
                raise ValueError(f"OKX micro JSONL raw_updates 非法: {file_path}:{line_no}")
            source_first = _integer(row.get("source_first_ts_ms"), positive=True)
            source_last = _integer(row.get("source_last_ts_ms"), positive=True)
            if not bucket_ms <= source_first <= source_last < bucket_ms + interval_ms:
                raise ValueError(f"OKX micro JSONL 来源时间越出 bucket: {file_path}:{line_no}")
            first_bucket = bucket_ms if first_bucket is None else first_bucket
            last_bucket = bucket_ms
            min_source_ms = source_first if min_source_ms is None else min(min_source_ms, source_first)
            max_source_ms = source_last if max_source_ms is None else max(max_source_ms, source_last)
            rows += 1
    if rows == 0:
        raise ValueError(f"OKX micro JSONL 无数据: {file_path}")
    after = file_path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"OKX micro JSONL 在审计期间发生变化: {file_path}")
    return {
        "passed": True,
        "inst_id": expected_inst,
        "date": file_day.isoformat(),
        "row_count": rows,
        "first_bucket_ms": first_bucket,
        "last_bucket_ms": last_bucket,
        "sampling_interval_ms": sampling_interval_ms,
        "min_timestamp": datetime.fromtimestamp(min_source_ms / 1000, timezone.utc).isoformat(),
        "max_timestamp": datetime.fromtimestamp(max_source_ms / 1000, timezone.utc).isoformat(),
        "bytes": int(after.st_size),
        "mtime_ns": int(after.st_mtime_ns),
    }


def _install_stop_signals(stop_flag: dict) -> None:
    def _handle(signum, _frame) -> None:
        stop_flag["stop"] = True
        stop_flag["signal"] = int(signum)

    signal.signal(signal.SIGINT, _handle)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle)


def _close_detail(msg: object, ws: object) -> str:
    """Best-effort forensics for a close/error frame; never raises."""
    parts = [f"type={getattr(getattr(msg, 'type', None), 'name', '?')}"]
    data = getattr(msg, "data", None)
    if data is not None:
        parts.append(f"data={data!r}")
    extra = getattr(msg, "extra", None)
    if extra:
        parts.append(f"extra={extra!r}")
    close_code = getattr(ws, "close_code", None)
    if close_code is not None:
        parts.append(f"close_code={close_code}")
    exception = getattr(ws, "exception", None)
    if callable(exception):
        try:
            observed = exception()
        except Exception:  # noqa: BLE001 - forensics must not break the collector
            observed = None
        if observed is not None:
            parts.append(f"exception={type(observed).__name__}: {observed}")
    return " ".join(parts)[:300]


async def _watch_websocket(
    *,
    root: Path,
    url: str,
    inst_ids: list[str],
    state: WatchState,
    stop_flag: dict,
    max_seconds: float,
    max_events: int,
    heartbeat_s: float,
    planned_reconnect_s: float,
    connect_factory,
    data_silence_s: float = DATA_SILENCE_RECONNECT_S,
    backoff_max_s: float = RECONNECT_BACKOFF_MAX_S,
) -> WatchState:
    import asyncio

    started = time.monotonic()
    backoff = 1.0
    args = subscription_args(inst_ids)
    while not stop_flag.get("stop"):
        if max_seconds > 0 and time.monotonic() - started >= max_seconds:
            break
        if max_events > 0 and state.raw_events_total >= max_events:
            break
        session = None
        ws = None
        connected_mono: float | None = None
        peer_closed = False
        try:
            session, ws = await connect_factory(url)
            await ws.send_str(json.dumps({"id": "quantboxmicro", "op": "subscribe", "args": args}))
            apply_watch_event(root, state, "connect", inst_ids=inst_ids, reason="connected")
            connected_mono = time.monotonic()
            last_beat = connected_mono
            # The blind window (if any) closed at connect, so a connection that never
            # delivers data is booked from here, never overlapping the previous window.
            last_data_mono = connected_mono
            last_data_iso = state.connected_at or _utc_now_iso()
            saw_data = False
            while not stop_flag.get("stop"):
                now_mono = time.monotonic()
                if max_seconds > 0 and now_mono - started >= max_seconds:
                    break
                if max_events > 0 and state.raw_events_total >= max_events:
                    break
                if planned_reconnect_s > 0 and now_mono - connected_mono >= planned_reconnect_s:
                    apply_watch_event(
                        root, state, "disconnect", inst_ids=inst_ids,
                        reason="planned_23h_reconnect",
                    )
                    break
                silent_for = now_mono - last_data_mono
                if data_silence_s > 0 and silent_for >= data_silence_s:
                    apply_watch_event(
                        root, state, "disconnect", inst_ids=inst_ids,
                        reason="data_silence",
                        detail=(
                            f"no public data for {silent_for:.1f}s "
                            f"(threshold {data_silence_s:g}s); window starts at last data"
                        ),
                        now_iso=last_data_iso,
                    )
                    break
                timeout = min(heartbeat_s, 5.0)
                if data_silence_s > 0:
                    timeout = min(timeout, max(0.05, data_silence_s - silent_for))
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=timeout)
                except asyncio.TimeoutError:
                    if time.monotonic() - last_beat >= heartbeat_s:
                        await ws.send_str("ping")
                        apply_watch_event(root, state, "heartbeat", inst_ids=inst_ids)
                        last_beat = time.monotonic()
                    continue
                if msg.type.name in {"CLOSE", "CLOSED", "ERROR"}:
                    apply_watch_event(
                        root, state, "disconnect", inst_ids=inst_ids,
                        reason=f"ws_{msg.type.name.lower()}",
                        detail=_close_detail(msg, ws),
                    )
                    peer_closed = True
                    break
                if msg.type.name != "TEXT":
                    continue
                events_before = state.raw_events_total
                try:
                    apply_watch_event(
                        root, state, "message", msg.data, inst_ids=inst_ids
                    )
                except OkxSubscriptionError:
                    raise
                except (ValueError, OkxMicrostructureError) as exc:
                    apply_watch_event(
                        root,
                        state,
                        "bad_message",
                        inst_ids=inst_ids,
                        reason=f"{type(exc).__name__}: {str(exc)[:300]}",
                    )
                last_beat = time.monotonic()
                if state.raw_events_total > events_before:
                    last_data_mono = last_beat
                    last_data_iso = _utc_now_iso()
                    if not saw_data:
                        # Only a connection that actually delivers data proves the
                        # route is healthy again; a bare handshake does not reset it.
                        saw_data = True
                        backoff = 1.0
        except Exception as exc:
            if state.connected_at is not None or state.open_blind_since is None:
                apply_watch_event(
                    root, state, "disconnect", inst_ids=inst_ids,
                    reason=f"{type(exc).__name__}: {str(exc)[:300]}",
                )
            if stop_flag.get("stop"):
                break
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, backoff_max_s)
        finally:
            if ws is not None:
                await ws.close()
            if session is not None:
                await session.close()
        if (
            peer_closed
            and not stop_flag.get("stop")
            and connected_mono is not None
            and time.monotonic() - connected_mono < SHORT_LIVED_CONNECTION_S
        ):
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2.0, backoff_max_s)
    _flush_state(root, state)
    if state.connected_at and state.open_blind_since is None:
        apply_watch_event(root, state, "disconnect", inst_ids=inst_ids, reason="shutdown")
    return state


def _default_connect_factory(url: str):
    import aiohttp

    async def _connect(target: str):
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=20)
        session = aiohttp.ClientSession(
            timeout=timeout,
            headers={"User-Agent": OKX_PUBLIC_WS_USER_AGENT},
        )
        try:
            try:
                proxies = urllib.request.getproxies()
            except Exception:  # noqa: BLE001 - direct connection remains a valid fallback
                proxies = {}
            proxy = proxies.get("https") or proxies.get("http")
            ws = await session.ws_connect(
                target,
                heartbeat=20.0,
                autoclose=True,
                autoping=True,
                proxy=proxy,
            )
            return session, ws
        except Exception:
            await session.close()
            raise

    return _connect


def run_okx_microstructure_watch(
    *,
    inst_ids: Iterable[str] = ("BTC-USDT-SWAP", "ETH-USDT-SWAP"),
    root: str | Path = DATA_DIR,
    url: str = OKX_PUBLIC_WS_URL,
    bucket_ms: int = DEFAULT_BUCKET_MS,
    max_seconds: float = 0.0,
    max_events: int = 0,
    heartbeat_s: float = 25.0,
    planned_reconnect_s: float = PLANNED_RECONNECT_S,
    connect_factory=None,
    install_signals: bool = True,
    stream: str = DEFAULT_STREAM_NAME,
    data_silence_reconnect_s: float = DATA_SILENCE_RECONNECT_S,
    reconnect_backoff_max_s: float = RECONNECT_BACKOFF_MAX_S,
) -> dict:
    """Resident public collector entry point; tests may inject a connection."""
    import asyncio

    stream = normalize_stream_name(stream)
    normalized = list(dict.fromkeys(normalize_inst_id(item) for item in inst_ids))
    stop_flag = {"stop": False}
    if install_signals:
        _install_stop_signals(stop_flag)
    state = bootstrap_state(root, inst_ids=normalized, bucket_ms=bucket_ms, stream=stream)
    initial_raw_total = state.raw_events_total
    initial_by_channel = dict(state.raw_events_by_channel)
    initial_last_source = dict(state.last_source_ts_ms)
    initial_persisted = state.persisted_buckets
    factory = connect_factory or _default_connect_factory(url)
    state = asyncio.run(_watch_websocket(
        root=Path(root),
        url=url,
        inst_ids=normalized,
        state=state,
        stop_flag=stop_flag,
        max_seconds=max_seconds,
        max_events=max_events,
        heartbeat_s=heartbeat_s,
        planned_reconnect_s=planned_reconnect_s,
        connect_factory=factory,
        data_silence_s=data_silence_reconnect_s,
        backoff_max_s=reconnect_backoff_max_s,
    ))
    run_by_channel = {
        channel: state.raw_events_by_channel[channel] - initial_by_channel[channel]
        for channel in CHANNELS
    }
    expected_subscriptions = {
        f"{inst_id}:{channel}" for inst_id in normalized for channel in CHANNELS
    }
    subscriptions_with_data = {
        key
        for key in expected_subscriptions
        if state.last_source_ts_ms.get(key) != initial_last_source.get(key)
    }
    missing_run_data = sorted(expected_subscriptions - subscriptions_with_data)
    ready = bool(
        state.ever_subscriptions_ready
        and state.last_error is None
        and not missing_run_data
    )
    return {
        "ready": ready,
        "public_market_data_only": True,
        "stream": stream,
        "inst_ids": normalized,
        "channels": list(CHANNELS),
        "sampling_interval_ms": bucket_ms,
        "raw_events_total": state.raw_events_total,
        "run_raw_events": state.raw_events_total - initial_raw_total,
        "run_raw_events_by_channel": run_by_channel,
        "run_subscriptions_with_data": sorted(subscriptions_with_data),
        "run_missing_subscriptions": missing_run_data,
        "persisted_buckets": state.persisted_buckets,
        "run_persisted_buckets": state.persisted_buckets - initial_persisted,
        "reconnects": state.reconnects,
        "bad_messages": state.bad_messages,
        "last_error": state.last_error,
        "folder": str(stream_dir(root, stream)),
    }
