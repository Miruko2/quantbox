"""binance_force_order：解析、落盘、blind window、心跳审计。不碰网络。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from quantbox.data.binance_force_order import (
    BINANCE_FORCE_ORDER_URL,
    EVENT_FIELDS,
    TRUST_MODE,
    WatchState,
    apply_watch_event,
    audit_binance_liq,
    audit_jsonl_file,
    bootstrap_state,
    parse_force_order_payload,
    run_watch_from_events,
    stream_dir,
)


def _msg(symbol: str = "BTCUSDT", ts_ms: int = 1_787_081_200_000, side: str = "SELL") -> dict:
    return {
        "e": "forceOrder",
        "E": ts_ms + 10,
        "o": {
            "s": symbol,
            "S": side,
            "o": "LIMIT",
            "f": "IOC",
            "q": "0.5",
            "p": "100.0",
            "ap": "100.1",
            "X": "FILLED",
            "l": "0.5",
            "z": "0.5",
            "T": ts_ms,
        },
    }


def test_parse_single_and_wrapped_and_array():
    row = parse_force_order_payload(_msg())[0]
    assert row["symbol"] == "BTCUSDT"
    assert row["side"] == "SELL"
    assert row["qty"] == 0.5
    wrapped = parse_force_order_payload({"stream": "!forceOrder@arr", "data": _msg("ETHUSDT")})
    assert wrapped[0]["symbol"] == "ETHUSDT"
    arr = parse_force_order_payload([_msg("SOLUSDT"), _msg("SOLUSDT", side="BUY")])
    assert [r["side"] for r in arr] == ["SELL", "BUY"]


def test_parse_fail_closed_on_dirty():
    with pytest.raises(ValueError):
        parse_force_order_payload({"e": "trade", "o": {"s": "BTCUSDT"}})
    with pytest.raises(ValueError):
        parse_force_order_payload({"e": "forceOrder", "o": {"s": "BTCUSDT", "S": "HOLD", "q": "1", "p": "1", "T": 1}})
    with pytest.raises(ValueError):
        parse_force_order_payload({"e": "forceOrder", "o": {"s": "BTCUSDT", "S": "BUY", "q": "-1", "p": "1", "T": 1}})


def test_audit_jsonl_file_returns_bounds_and_rejects_storage_corruption(tmp_path):
    ts = int(datetime(2026, 8, 18, 12, tzinfo=timezone.utc).timestamp() * 1000)
    event = parse_force_order_payload(_msg("BTCUSDT", ts))[0]
    path = stream_dir(tmp_path) / "BTCUSDT" / "liq_20260818.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(event) + "\n", encoding="utf-8")

    audit = audit_jsonl_file(path, expected_symbol="BTCUSDT", expected_day="2026-08-18")
    assert audit["row_count"] == 1
    assert audit["date"] == "2026-08-18"
    assert audit["min_timestamp"] == audit["max_timestamp"]
    assert set(EVENT_FIELDS).issubset(event)

    path.write_text(json.dumps({**event, "symbol": "ETHUSDT"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="目录不一致"):
        audit_jsonl_file(path, expected_symbol="BTCUSDT", expected_day="2026-08-18")

    path.write_text("not-json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="无法解析"):
        audit_jsonl_file(path, expected_symbol="BTCUSDT", expected_day="2026-08-18")


def test_audit_jsonl_file_rejects_cross_day_and_empty_rows(tmp_path):
    ts = int(datetime(2026, 8, 18, 12, tzinfo=timezone.utc).timestamp() * 1000)
    event = parse_force_order_payload(_msg("BTCUSDT", ts))[0]
    path = stream_dir(tmp_path) / "BTCUSDT" / "liq_20260818.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({**event, "ts_ms": ts + 86_400_000}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="UTC 日"):
        audit_jsonl_file(path, expected_symbol="BTCUSDT", expected_day="2026-08-18")

    path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="空 JSONL 行"):
        audit_jsonl_file(path, expected_symbol="BTCUSDT", expected_day="2026-08-18")


def test_watch_appends_jsonl_and_records_blind_window(tmp_path):
    ts = 1_787_081_200_000
    state = run_watch_from_events(
        [
            ("connect", "connected"),
            ("message", _msg("BTCUSDT", ts)),
            ("message", _msg("ETHUSDT", ts + 1000)),
            ("disconnect", "ws_closed"),
            ("connect", "reconnect"),
            ("heartbeat", None),
        ],
        root=tmp_path,
    )
    assert state.events_total == 2
    assert state.reconnects == 1
    assert state.open_blind_since is None
    from quantbox.data.binance_force_order import _day_key
    btc = (stream_dir(tmp_path) / "BTCUSDT" / f"liq_{_day_key(ts)}.jsonl").read_text(encoding="utf-8")
    assert "BTCUSDT" in btc
    blinds = (stream_dir(tmp_path) / "_stream" / "blind_windows.jsonl").read_text(encoding="utf-8")
    assert "ws_closed" in blinds
    health = json.loads((stream_dir(tmp_path) / "_stream" / "health.json").read_text(encoding="utf-8"))
    assert health["trust_mode"] == TRUST_MODE
    assert health["source_url"] == BINANCE_FORCE_ORDER_URL
    assert "采样流" in health["note"]
    provenance = json.loads((stream_dir(tmp_path) / "_stream" / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["legacy_url_silent_in_probe"].endswith("/ws/!forceOrder@arr")


def test_audit_fails_when_health_missing_or_stale(tmp_path):
    now = datetime(2026, 8, 18, 19, 0, tzinfo=timezone.utc)
    missing = audit_binance_liq(tmp_path, now=now)
    assert missing["passed"] is False and missing["reason"] == "missing_health"
    run_watch_from_events([("connect", "connected"), ("heartbeat", None)], root=tmp_path)
    # health.updated_at is written with the real clock, so both judgments must be
    # taken relative to the real now. The earlier version passed a hardcoded
    # 2026-08-19 as "later than write time"; once that date went by it became
    # *earlier* than write time and the staleness assertion silently went green.
    real_now = datetime.now(timezone.utc)
    fresh = audit_binance_liq(tmp_path, now=real_now, stale_after_s=15 * 60)
    assert fresh["passed"] is True
    stale = audit_binance_liq(
        tmp_path, now=real_now + timedelta(minutes=10), stale_after_s=60,
    )
    assert stale["passed"] is False and stale["reason"] == "stale_health"


def test_watch_records_bad_message_without_dropping_stream(tmp_path):
    state = run_watch_from_events(
        [
            ("connect", "connected"),
            ("message", _msg()),
            ("bad_message", None),
        ],
        root=tmp_path,
    )
    assert state.events_total == 1
    assert state.bad_messages == 1


def test_parse_accepts_quarterly_underscore_symbols():
    """季度合约（BTCUSDT_250926）也在 forceOrder@arr 里，不得当脏消息丢弃。"""
    row = parse_force_order_payload(_msg("BTCUSDT_250926"))[0]
    assert row["symbol"] == "BTCUSDT_250926"


def test_bootstrap_recovers_process_gap_as_blind_window(tmp_path):
    """进程重启的间隙必须落账：上一份 health 的标记由下一次 connect 关窗。"""
    run_watch_from_events([("connect", "connected"), ("heartbeat", None)], root=tmp_path)
    revived = bootstrap_state(tmp_path)
    assert revived.open_blind_since is not None
    assert revived.open_blind_reason == "process_gap"
    apply_watch_event(tmp_path, revived, "connect", reason="connected")
    blinds = (stream_dir(tmp_path) / "_stream" / "blind_windows.jsonl").read_text(encoding="utf-8")
    assert "process_gap" in blinds


def test_bootstrap_without_prior_health_starts_clean(tmp_path):
    state = bootstrap_state(tmp_path)
    assert state.open_blind_since is None and state.open_blind_reason == ""


def test_audit_fails_when_blind_window_stays_open(tmp_path):
    """重连循环每次都刷 health；只查新鲜度会永远绿，盲窗开着必须红。"""
    run_watch_from_events([("connect", "c"), ("disconnect", "ws_closed")], root=tmp_path)
    now = datetime.now(timezone.utc) + timedelta(minutes=30)
    report = audit_binance_liq(
        tmp_path, now=now, stale_after_s=24 * 3600, blind_open_after_s=900,
    )
    assert report["passed"] is False and report["reason"] == "blind_window_open"


def test_audit_fails_on_silent_connected_stream(tmp_path):
    """连接活着但长时间零事件 = 静默限流（/ws/ 路径的实测形态），必须红。"""
    run_watch_from_events([("connect", "c"), ("heartbeat", None)], root=tmp_path)
    now = datetime.now(timezone.utc) + timedelta(hours=3)
    report = audit_binance_liq(
        tmp_path, now=now, stale_after_s=24 * 3600, silent_after_s=7200,
    )
    assert report["passed"] is False and report["reason"] == "silent_stream"


def test_message_health_writes_are_throttled_but_transitions_flush(tmp_path):
    """message 写盘节流（<1s 跳过），heartbeat/connect/disconnect 强制刷新。"""
    import time as _time

    state = WatchState()
    apply_watch_event(tmp_path, state, "connect", reason="c")
    health_path = stream_dir(tmp_path) / "_stream" / "health.json"
    state.last_persist_mono = _time.monotonic()  # 钉死节流锚点，避免测试机时钟抖动
    apply_watch_event(tmp_path, state, "message", _msg())
    assert json.loads(health_path.read_text(encoding="utf-8"))["events_total"] == 0  # 被节流
    assert state.events_total == 1  # 数据本身已落 jsonl，只是状态快照延后
    apply_watch_event(tmp_path, state, "heartbeat")
    assert json.loads(health_path.read_text(encoding="utf-8"))["events_total"] == 1
