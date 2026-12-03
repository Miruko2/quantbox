"""C0-B 心跳写入器与陈旧检测测试。"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quantbox.live.heartbeat import (
    HEARTBEAT_STALE_SECONDS,
    SCHEMA_VERSION,
    HeartbeatWriter,
    is_heartbeat_stale,
    summarize_heartbeat_history,
)


def test_heartbeat_writes_continuously_and_stops(tmp_path):
    """启动->写多次->停止：心跳文件持续刷新且 schema 完整。"""
    hb_path = tmp_path / "live_heartbeat.json"
    hw = HeartbeatWriter(hb_path, interval=0.1)
    hw.update(mode="futures", symbols=["BTC/USDT"], timeframe="1h", equity=5000.0)
    hw.start()
    time.sleep(0.35)  # 至少写 3 次
    hw.stop(timeout=2.0)

    data = json.loads(hb_path.read_text(encoding="utf-8"))
    assert data["schema_version"] == SCHEMA_VERSION
    assert data["mode"] == "futures"
    assert data["symbols"] == ["BTC/USDT"]
    assert data["equity"] == 5000.0
    assert data["heartbeat_at"] is not None
    assert data["pid"] > 0
    assert data["process_started_at"] is not None


def test_heartbeat_update_is_thread_safe(tmp_path):
    """update() 在线程运行时调用不报错，状态正确反映。"""
    hw = HeartbeatWriter(tmp_path / "hb.json", interval=0.05)
    hw.update(equity=0.0)  # 先设一个非 None 初始值
    hw.start()
    for i in range(10):
        hw.update(equity=float(i), position_count=i)
        time.sleep(0.01)
    hw.stop(timeout=2.0)
    data = json.loads((tmp_path / "hb.json").read_text(encoding="utf-8"))
    # equity 应是某次 update 的值（0~9 之间），不是初始 None
    assert data["equity"] is not None
    assert 0 <= data["equity"] <= 9


def test_is_heartbeat_stale_fresh():
    """刚写入的心跳不陈旧。"""
    now = datetime.now(timezone.utc).isoformat()
    hb = {"heartbeat_at": now}
    assert is_heartbeat_stale(hb) is False


def test_is_heartbeat_stale_old():
    """超过阈值的心跳陈旧。"""
    old = (datetime.now(timezone.utc) - timedelta(seconds=HEARTBEAT_STALE_SECONDS + 10)).isoformat()
    hb = {"heartbeat_at": old}
    assert is_heartbeat_stale(hb) is True


def test_is_heartbeat_stale_missing_or_broken():
    """无文件/无字段/解析失败 -> 陈旧。"""
    assert is_heartbeat_stale(None) is True
    assert is_heartbeat_stale({}) is True
    assert is_heartbeat_stale({"heartbeat_at": None}) is True
    assert is_heartbeat_stale({"heartbeat_at": "not-a-date"}) is True


def test_heartbeat_atomic_write_no_half_file(tmp_path):
    """原子 tmp+replace：读取方永远不会看到半写 JSON。"""
    hb_path = tmp_path / "live_heartbeat.json"
    hw = HeartbeatWriter(hb_path, interval=0.05)
    hw.start()
    time.sleep(0.15)
    # 在写入过程中反复读，不应抛 JSONDecodeError
    for _ in range(20):
        if hb_path.exists():
            try:
                json.loads(hb_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pytest.fail("读到半写 JSON")
        time.sleep(0.01)
    hw.stop(timeout=2.0)


def test_heartbeat_does_not_write_after_stop(tmp_path):
    """stop 后不再写入。"""
    hb_path = tmp_path / "live_heartbeat.json"
    hw = HeartbeatWriter(hb_path, interval=0.05)
    hw.start()
    time.sleep(0.12)
    hw.stop(timeout=2.0)
    mtime1 = hb_path.stat().st_mtime
    time.sleep(0.2)
    mtime2 = hb_path.stat().st_mtime
    assert mtime1 == mtime2  # 文件未再更新


def test_heartbeat_native_stop_coverage_field(tmp_path):
    """native_stop_coverage 字段能被 update 写入。"""
    hw = HeartbeatWriter(tmp_path / "hb.json", interval=0.05)
    hw.update(native_stop_coverage={"covered": 1, "uncovered": 0, "details": []})
    hw.start()
    time.sleep(0.08)
    hw.stop(timeout=2.0)
    data = json.loads((tmp_path / "hb.json").read_text(encoding="utf-8"))
    assert data["native_stop_coverage"]["covered"] == 1


def test_heartbeat_last_error_field(tmp_path):
    """last_error 字段能被 update 写入。"""
    hw = HeartbeatWriter(tmp_path / "hb.json", interval=0.05)
    hw.update(last_error="连接超时")
    hw.start()
    time.sleep(0.08)
    hw.stop(timeout=2.0)
    data = json.loads((tmp_path / "hb.json").read_text(encoding="utf-8"))
    assert data["last_error"] == "连接超时"


def test_heartbeat_no_credentials_in_output(tmp_path):
    """心跳文件不含密钥/凭证字段。"""
    hw = HeartbeatWriter(tmp_path / "hb.json", interval=0.05)
    hw.start()
    time.sleep(0.08)
    hw.stop(timeout=2.0)
    raw = (tmp_path / "hb.json").read_text(encoding="utf-8")
    assert "api_key" not in raw
    assert "secret" not in raw
    assert "passphrase" not in raw
    assert "apiKey" not in raw


def test_heartbeat_history_is_chained_across_sessions_and_descriptive_only(tmp_path):
    history_path = tmp_path / "live_heartbeat_history.jsonl"
    first = HeartbeatWriter(
        tmp_path / "hb1.json",
        interval=0.05,
        pid=101,
        history_path=history_path,
        history_interval=300,
    )
    first.update(
        mode="futures",
        symbols=["BTC/USDT"],
        native_stop_coverage={"covered": 1, "uncovered": 0, "details": []},
        api_key="must-not-be-persisted",
    )
    first.start()
    time.sleep(0.08)
    first.stop(timeout=2.0)

    second = HeartbeatWriter(
        tmp_path / "hb2.json",
        interval=0.05,
        pid=202,
        history_path=history_path,
        history_interval=300,
    )
    second.update(
        mode="futures",
        symbols=["BTC/USDT"],
        native_stop_coverage={"covered": 0, "uncovered": 1, "details": []},
    )
    second.start()
    time.sleep(0.08)
    second.stop(timeout=2.0)

    summary = summarize_heartbeat_history(history_path)
    assert summary["status"] == "collecting"
    assert summary["valid_chain"] is True
    assert summary["samples"] == 4
    assert summary["sessions"] == 2
    assert summary["uncovered_stop_samples"] == 2
    assert summary["assessment"] == "descriptive_only_not_alpha_or_promotion_evidence"
    raw = history_path.read_text(encoding="utf-8")
    assert "must-not-be-persisted" not in raw
    rows = [json.loads(line) for line in raw.splitlines()]
    assert [row["event"] for row in rows] == [
        "session_start", "session_stop", "session_start", "session_stop",
    ]
    assert rows[0]["prev_record_sha256"] is None
    assert rows[1]["prev_record_sha256"] == rows[0]["record_sha256"]
    assert rows[2]["prev_record_sha256"] == rows[1]["record_sha256"]


def test_heartbeat_history_tamper_is_fail_visible(tmp_path):
    history_path = tmp_path / "live_heartbeat_history.jsonl"
    writer = HeartbeatWriter(
        tmp_path / "hb.json",
        pid=303,
        history_path=history_path,
    )
    writer.start()
    time.sleep(0.05)
    writer.stop(timeout=2.0)
    rows = [json.loads(line) for line in history_path.read_text(
        encoding="utf-8",
    ).splitlines()]
    rows[0]["position_count"] = 999
    history_path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    summary = summarize_heartbeat_history(history_path)
    assert summary["status"] == "invalid_chain"
    assert summary["valid_chain"] is False
    assert summary["errors"] == ["line_1:record_hash_mismatch"]


def test_heartbeat_history_missing_is_not_misreported_as_valid(tmp_path):
    summary = summarize_heartbeat_history(tmp_path / "missing.jsonl")
    assert summary["status"] == "no_history"
    assert summary["valid_chain"] is False
    assert summary["samples"] == 0
