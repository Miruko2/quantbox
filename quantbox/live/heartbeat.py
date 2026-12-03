"""独立定时心跳写入器（C0-B）。

与 runner 的主循环解耦：一个 daemon 线程每 interval 秒把最新内存状态原子写入
logs/live_heartbeat.json。即使主循环卡在 time.sleep（1h 策略下长达 3600s），
心跳仍每 30s 刷新，外部监测能在 90s 内发现进程死亡。

设计要点：
- 线程安全：update() 用锁保护内存状态字典；
- 原子写入：tmp + replace，读取方永远不会看到半写 JSON；
- 可选长期证据：每 5 分钟把脱敏白名单字段追加到 SHA256 哈希链 JSONL；
- 不依赖交易所：心跳线程只写 runner 喂进来的内存状态，不调任何 API；
- 不写密钥/完整请求头。
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.core.hashing import sha256_payload

SCHEMA_VERSION = 2
HEARTBEAT_STALE_SECONDS = 90.0
HISTORY_SCHEMA_VERSION = 1
HEARTBEAT_HISTORY_INTERVAL_SECONDS = 300.0

# 长期历史严格使用白名单投影。update() 接到未来新增字段时不会自动进入证据文件，
# 避免第三方异常对象、请求体或凭证被意外持久化。
_HISTORY_STATE_FIELDS = (
    "config_hash",
    "mode",
    "symbols",
    "timeframe",
    "last_exchange_sync_at",
    "last_closed_bar_at",
    "last_order_event_at",
    "managed_positions",
    "native_stop_coverage",
    "last_error",
    "state_file_ok",
    "equity",
    "position_count",
    "ws_connected",
    "last_ws_event_at",
    "last_ws_event_kind",
    "last_ws_error",
    "history_write_error",
)


class HeartbeatWriter:
    """独立 daemon 线程，定时原子写入心跳文件。"""

    def __init__(
        self,
        path: str | Path,
        interval: float = 30.0,
        pid: int | None = None,
        history_path: str | Path | None = None,
        history_interval: float = HEARTBEAT_HISTORY_INTERVAL_SECONDS,
    ) -> None:
        self.path = Path(path)
        self.interval = max(float(interval), 1.0)
        self.history_path = Path(history_path) if history_path is not None else None
        self.history_interval = max(float(history_interval), 1.0)
        self._pid = pid if pid is not None else os.getpid()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._history_active = False
        self._history_last_written_monotonic: float | None = None
        self._history_prev_sha256: str | None = None
        self._history_tail_loaded = False
        self._process_started_at = datetime.now(timezone.utc).isoformat()
        # 内存状态：runner 通过 update() 喂入，线程定时落盘。
        self._state: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "pid": self._pid,
            "process_started_at": self._process_started_at,
            "heartbeat_at": None,
            "last_exchange_sync_at": None,
            "last_closed_bar_at": None,
            "last_order_event_at": None,
            "managed_positions": [],
            "native_stop_coverage": {"covered": 0, "uncovered": 0, "details": []},
            "last_error": None,
            "config_hash": None,
            "mode": None,
            "symbols": [],
            "timeframe": None,
            "equity": None,
            "position_count": 0,
            "history_write_error": None,
        }

    def update(self, **fields: Any) -> None:
        """线程安全更新内存状态（runner 主循环调用）。"""
        with self._lock:
            self._state.update(fields)

    def set_config_hash(self, config_hash: str | None) -> None:
        with self._lock:
            self._state["config_hash"] = config_hash

    def start(self) -> None:
        """启动 daemon 心跳线程。幂等：重复调用不会创建多个线程。"""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="heartbeat", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """请求心跳线程停止并等待退出。"""
        self._stop.set()
        t = self._thread
        was_started = t is not None
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        if was_started and (t is None or not t.is_alive()):
            self._append_history_snapshot("session_stop")
            self._history_active = False
        self._thread = None

    def _loop(self) -> None:
        # 立即写一次，确保启动后心跳文件存在；之后按 interval 定时写。
        self._history_active = True
        self._write_once(history_event="session_start", force_history=True)
        while not self._stop.wait(self.interval):
            self._write_once()

    def _write_once(
        self,
        *,
        history_event: str = "heartbeat",
        force_history: bool = False,
    ) -> None:
        """原子 tmp+replace 写入当前状态快照。"""
        with self._lock:
            snapshot = dict(self._state)
        snapshot["heartbeat_at"] = datetime.now(timezone.utc).isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            tmp.write_text(
                json.dumps(snapshot, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        except OSError:
            # 写入失败（磁盘满/权限）不应终止主循环；下一轮重试。
            # tmp 残留不影响读取方（读取方读 live_heartbeat.json，不是 .tmp）。
            pass
        self._maybe_append_history(
            snapshot,
            event=history_event,
            force=force_history,
        )

    def _maybe_append_history(
        self,
        snapshot: dict[str, Any],
        *,
        event: str,
        force: bool,
    ) -> None:
        if self.history_path is None:
            return
        now_mono = time.monotonic()
        due = (
            self._history_last_written_monotonic is None
            or now_mono - self._history_last_written_monotonic >= self.history_interval
        )
        if not force and not due:
            return
        if self._append_history(snapshot, event=event):
            self._history_last_written_monotonic = now_mono

    def _append_history_snapshot(self, event: str) -> None:
        if self.history_path is None:
            return
        with self._lock:
            snapshot = dict(self._state)
        snapshot["heartbeat_at"] = datetime.now(timezone.utc).isoformat()
        self._append_history(snapshot, event=event)

    def _load_history_tail_sha(self) -> str | None:
        """读取并自校验现有尾记录；损坏尾部不得静默开启新链。"""
        if self.history_path is None or not self.history_path.exists():
            return None
        try:
            lines = self.history_path.read_text(
                encoding="utf-8", errors="strict",
            ).splitlines()
            raw = next((line for line in reversed(lines) if line.strip()), None)
            if raw is None:
                return None
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError("tail is not an object")
            recorded = row.get("record_sha256")
            payload = {k: v for k, v in row.items() if k != "record_sha256"}
            if not isinstance(recorded, str) or sha256_payload(payload) != recorded:
                raise ValueError("tail hash mismatch")
            return recorded
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            raise RuntimeError(f"heartbeat history tail invalid: {exc}") from exc

    def _append_history(self, snapshot: dict[str, Any], *, event: str) -> bool:
        """追加一条脱敏、哈希链接的长期可靠性证据。失败不终止交易。"""
        if self.history_path is None:
            return False
        try:
            if not self._history_tail_loaded:
                self._history_prev_sha256 = self._load_history_tail_sha()
                self._history_tail_loaded = True
            record: dict[str, Any] = {
                "history_schema_version": HISTORY_SCHEMA_VERSION,
                "event": event,
                "observed_at": snapshot["heartbeat_at"],
                "process_started_at": self._process_started_at,
                "pid": self._pid,
                "history_interval_seconds": self.history_interval,
                "prev_record_sha256": self._history_prev_sha256,
            }
            for field in _HISTORY_STATE_FIELDS:
                record[field] = snapshot.get(field)
            record["record_sha256"] = sha256_payload(record)
            self.history_path.parent.mkdir(parents=True, exist_ok=True)
            with self.history_path.open("a", encoding="utf-8", newline="\n") as fh:
                fh.write(json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    allow_nan=False,
                ) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            self._history_prev_sha256 = record["record_sha256"]
            with self._lock:
                self._state["history_write_error"] = None
            return True
        except (OSError, TypeError, ValueError, RuntimeError) as exc:
            with self._lock:
                self._state["history_write_error"] = str(exc)
            return False

    @property
    def state(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)


def is_heartbeat_stale(heartbeat: dict | None, now_iso: str | None = None) -> bool:
    """判断心跳是否陈旧（heartbeat_at 距今 > HEARTBEAT_STALE_SECONDS）。

    无心跳文件 / 无 heartbeat_at 字段 / 解析失败 -> True（视为陈旧/未运行）。
    """
    if not heartbeat or not isinstance(heartbeat, dict):
        return True
    hb_at = heartbeat.get("heartbeat_at")
    if not hb_at:
        return True
    try:
        hb_time = datetime.fromisoformat(str(hb_at))
    except (ValueError, TypeError):
        return True
    if hb_time.tzinfo is None:
        hb_time = hb_time.replace(tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    if now_iso:
        try:
            now = datetime.fromisoformat(now_iso)
            if now.tzinfo is None:
                now = now.replace(tzinfo=timezone.utc)
        except (ValueError, TypeError):
            pass
    age = (now - hb_time).total_seconds()
    return age > HEARTBEAT_STALE_SECONDS


def summarize_heartbeat_history(path: str | Path) -> dict[str, Any]:
    """全链校验并汇总长期 Demo 运行证据；只描述，不做 alpha/SLO 晋级判定。"""
    history_path = Path(path)
    empty = {
        "status": "no_history",
        "valid_chain": False,
        "errors": [],
        "samples": 0,
        "sessions": 0,
        "first_observed_at": None,
        "last_observed_at": None,
        "calendar_span_hours": 0.0,
        "max_intrasession_gap_seconds": None,
        "uncovered_stop_samples": 0,
        "last_error_samples": 0,
        "ws_disconnected_samples": 0,
        "history_write_error_samples": 0,
        "assessment": "descriptive_only_not_alpha_or_promotion_evidence",
    }
    if not history_path.is_file():
        return empty

    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    expected_prev: str | None = None
    try:
        lines = history_path.read_text(
            encoding="utf-8", errors="strict",
        ).splitlines()
    except (OSError, UnicodeError) as exc:
        return {**empty, "status": "invalid_chain", "errors": [f"unreadable:{exc}"]}

    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError:
            errors.append(f"line_{line_no}:invalid_json")
            break
        if not isinstance(row, dict):
            errors.append(f"line_{line_no}:not_object")
            break
        if row.get("history_schema_version") != HISTORY_SCHEMA_VERSION:
            errors.append(f"line_{line_no}:unsupported_schema")
            break
        if row.get("prev_record_sha256") != expected_prev:
            errors.append(f"line_{line_no}:prev_hash_mismatch")
            break
        recorded = row.get("record_sha256")
        payload = {k: v for k, v in row.items() if k != "record_sha256"}
        try:
            calculated = sha256_payload(payload)
        except (TypeError, ValueError):
            errors.append(f"line_{line_no}:noncanonical_payload")
            break
        if not isinstance(recorded, str) or recorded != calculated:
            errors.append(f"line_{line_no}:record_hash_mismatch")
            break
        try:
            observed = datetime.fromisoformat(str(row.get("observed_at")))
        except (TypeError, ValueError):
            errors.append(f"line_{line_no}:invalid_observed_at")
            break
        if observed.tzinfo is None:
            observed = observed.replace(tzinfo=timezone.utc)
        row["_observed"] = observed.astimezone(timezone.utc)
        rows.append(row)
        expected_prev = recorded

    if errors:
        return {
            **empty,
            "status": "invalid_chain",
            "errors": errors,
            "samples": len(rows),
        }
    if not rows:
        return empty

    session_keys = [(row.get("process_started_at"), row.get("pid")) for row in rows]
    gaps: list[float] = []
    for previous, current, prev_key, current_key in zip(
        rows, rows[1:], session_keys, session_keys[1:], strict=False,
    ):
        if prev_key == current_key:
            gaps.append((current["_observed"] - previous["_observed"]).total_seconds())
    first = rows[0]["_observed"]
    last = rows[-1]["_observed"]
    return {
        "status": "collecting",
        "valid_chain": True,
        "errors": [],
        "samples": len(rows),
        "sessions": len(set(session_keys)),
        "first_observed_at": first.isoformat(),
        "last_observed_at": last.isoformat(),
        "calendar_span_hours": round(max(0.0, (last - first).total_seconds()) / 3600, 4),
        "max_intrasession_gap_seconds": round(max(gaps), 3) if gaps else None,
        "uncovered_stop_samples": sum(
            int((row.get("native_stop_coverage") or {}).get("uncovered") or 0) > 0
            for row in rows
            if isinstance(row.get("native_stop_coverage"), dict)
        ),
        "last_error_samples": sum(bool(row.get("last_error")) for row in rows),
        "ws_disconnected_samples": sum(row.get("ws_connected") is False for row in rows),
        "history_write_error_samples": sum(
            bool(row.get("history_write_error")) for row in rows
        ),
        "assessment": "descriptive_only_not_alpha_or_promotion_evidence",
    }
