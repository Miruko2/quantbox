"""C0-B 状态查询与告警推导测试。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quantbox.live.alerts import evaluate_alerts, LocalAlertSink
from quantbox.live.heartbeat import HEARTBEAT_STALE_SECONDS
from quantbox.live.status import gather_perp_demo_status, _compute_coverage_from_status
from tests.test_okx_perp import FakeOkx, _broker


def _fresh_heartbeat() -> dict:
    return {"heartbeat_at": datetime.now(timezone.utc).isoformat()}


def _stale_heartbeat() -> dict:
    old = (datetime.now(timezone.utc) - timedelta(seconds=HEARTBEAT_STALE_SECONDS + 10)).isoformat()
    return {"heartbeat_at": old}


# ---------------- evaluate_alerts ----------------


def test_alerts_no_positions_stale_heartbeat_is_info():
    """空仓 + 心跳陈旧 -> info（进程未运行，不伪造故障）。"""
    status = {
        "ok": True, "positions": [], "heartbeat_stale": True,
        "process_running": False, "native_stop_coverage": {"covered": 0, "uncovered": 0},
        "pending_algo_stops": [],
    }
    alerts = evaluate_alerts(status)
    assert any(a["level"] == "info" for a in alerts)
    assert not any(a["level"] == "critical" for a in alerts)


def test_alerts_positions_stale_heartbeat_is_critical():
    """有仓 + 心跳陈旧 -> critical（仓位无看护）。"""
    status = {
        "ok": True, "positions": [{"symbol": "BTC/USDT"}], "heartbeat_stale": True,
        "process_running": False, "native_stop_coverage": {"covered": 1, "uncovered": 0},
        "pending_algo_stops": [],
    }
    alerts = evaluate_alerts(status)
    assert any(a["level"] == "critical" for a in alerts)


def test_alerts_uncovered_position_is_critical():
    """有仓无原生止损 -> critical。"""
    status = {
        "ok": True, "positions": [{"symbol": "BTC/USDT"}], "heartbeat_stale": False,
        "process_running": True,
        "native_stop_coverage": {"covered": 0, "uncovered": 1, "details": [{"symbol": "BTC/USDT"}]},
        "pending_algo_stops": [],
    }
    alerts = evaluate_alerts(status)
    assert any(a["level"] == "critical" and "无原生止损" in a["message"] for a in alerts)


def test_alerts_orphan_stop_is_warn():
    """有算法止损无持仓 -> warn（孤儿止损）。"""
    status = {
        "ok": True, "positions": [], "heartbeat_stale": False,
        "process_running": False, "native_stop_coverage": {"covered": 0, "uncovered": 0},
        "pending_algo_stops": [{"algoId": "x"}],
    }
    alerts = evaluate_alerts(status)
    assert any(a["level"] == "warn" and "孤儿" in a["message"] for a in alerts)


def test_alerts_query_failure_is_warn():
    """状态查询失败 -> warn（无法确认账户状态）。"""
    status = {"ok": False, "error": "连接超时"}
    alerts = evaluate_alerts(status)
    assert len(alerts) == 1
    assert alerts[0]["level"] == "warn"


def test_alerts_all_clean_no_alerts():
    """一切正常 -> 无告警。"""
    status = {
        "ok": True, "positions": [{"symbol": "BTC/USDT"}], "heartbeat_stale": False,
        "process_running": True, "native_stop_coverage": {"covered": 1, "uncovered": 0},
        "pending_algo_stops": [],
    }
    alerts = evaluate_alerts(status)
    assert alerts == []


# ---------------- _compute_coverage_from_status ----------------


def test_coverage_all_covered():
    status = {
        "positions": [{"symbol": "BTC/USDT"}],
        "managed_stops": [{"symbol": "BTC/USDT"}],
    }
    cov = _compute_coverage_from_status(status)
    assert cov["covered"] == 1
    assert cov["uncovered"] == 0


def test_coverage_uncovered():
    status = {
        "positions": [{"symbol": "BTC/USDT"}, {"symbol": "ETH/USDT"}],
        "managed_stops": [{"symbol": "BTC/USDT"}],
    }
    cov = _compute_coverage_from_status(status)
    assert cov["covered"] == 1
    assert cov["uncovered"] == 1
    assert cov["details"] == [{"symbol": "ETH/USDT"}]


# ---------------- gather_perp_demo_status (用 FakeOkx 注入) ----------------


def _broker_factory(exchange, symbols, leverage):
    broker = _broker(exchange)
    return broker, symbols


def test_gather_status_clean_account():
    """干净账户：无持仓无止损无告警(critical)。"""
    ex = FakeOkx()
    status = gather_perp_demo_status(
        Path("dummy"), ["BTC/USDT"], 5.0,
        broker_factory=lambda: (_broker(ex), ["BTC/USDT"]),
    )
    assert status["ok"] is True
    assert status["positions"] == []
    assert status["pending_algo_stops"] == []
    assert status["usdt_equity"] == pytest.approx(1000.0)  # FakeOkx total=1000
    # 空仓时不应有 critical 告警
    assert not any(a["level"] == "critical" for a in status["alerts"])


def test_gather_status_with_position_and_stop():
    """有仓+有止损：coverage covered=1。"""
    ex = FakeOkx()
    broker = _broker(ex)
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 2, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 200,
    }]
    broker.refresh_account()
    broker.place_stop_loss("BTC/USDT", 0.02, 49000.0)
    status = gather_perp_demo_status(
        Path("dummy"), ["BTC/USDT"], 5.0,
        broker_factory=lambda: (broker, ["BTC/USDT"]),
    )
    assert status["ok"] is True
    assert len(status["positions"]) == 1
    assert len(status["managed_stops"]) == 1
    assert status["native_stop_coverage"]["covered"] == 1
    assert status["native_stop_coverage"]["uncovered"] == 0


def test_gather_status_position_no_stop_is_critical():
    """有仓无止损 -> critical 告警。"""
    ex = FakeOkx()
    broker = _broker(ex)
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 2, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 200,
    }]
    broker.refresh_account()
    status = gather_perp_demo_status(
        Path("dummy"), ["BTC/USDT"], 5.0,
        broker_factory=lambda: (broker, ["BTC/USDT"]),
    )
    assert status["native_stop_coverage"]["uncovered"] == 1
    assert any(a["level"] == "critical" for a in status["alerts"])


def test_gather_status_no_credentials_returns_error():
    """无配置文件 -> 结构化错误，不崩溃。"""
    status = gather_perp_demo_status(
        Path("nonexistent.json"), ["BTC/USDT"], 5.0,
    )
    assert status["ok"] is False
    assert "缺少" in status["error"]
    assert status["alerts"] is not None


def test_gather_status_does_not_leak_credentials():
    """状态输出不含密钥字段。"""
    ex = FakeOkx()
    status = gather_perp_demo_status(
        Path("dummy"), ["BTC/USDT"], 5.0,
        broker_factory=lambda: (_broker(ex), ["BTC/USDT"]),
    )
    blob = json.dumps(status, default=str)
    assert "demo-key" not in blob
    assert "demo-secret" not in blob
    assert "demo-passphrase" not in blob


def test_gather_status_includes_ws_and_execution_metrics(tmp_path, monkeypatch):
    import quantbox.live.status as status_module

    monkeypatch.setattr(status_module, "LOGS_DIR", tmp_path)
    (tmp_path / "ws_status.json").write_text(
        json.dumps({"connected": True, "reconnect_count": 2}), encoding="utf-8"
    )
    (tmp_path / "execution_metrics.jsonl").write_text(
        json.dumps({
            "outcome": "filled", "signal_to_submit_ms": 1.0,
            "submit_to_ack_ms": 2.0, "ack_to_fill_ms": 3.0,
            "total_ms": 6.0, "slippage_bps": 0.5,
        }) + "\n",
        encoding="utf-8",
    )
    ex = FakeOkx()
    status = gather_perp_demo_status(
        Path("dummy"), ["BTC/USDT"], 5.0,
        broker_factory=lambda: (_broker(ex), ["BTC/USDT"]),
    )
    assert status["websocket"]["connected"] is True
    assert status["execution_metrics"]["filled"] == 1
    assert status["execution_metrics"]["total_ms"]["p95"] == 6.0
    assert status["reliability_history"]["status"] == "no_history"
    assert status["reliability_history"]["valid_chain"] is False


def test_gather_status_exchange_failure_returns_error_not_fake_empty():
    """交易所查询失败 -> 结构化错误，不返回假空仓。"""

    class _FailingExchange(FakeOkx):
        def fetch_balance(self):
            raise ConnectionError("network down")

    ex = _FailingExchange()
    status = gather_perp_demo_status(
        Path("dummy"), ["BTC/USDT"], 5.0,
        broker_factory=lambda: (_broker(ex), ["BTC/USDT"]),
    )
    # broker 初始化就会失败（fetch_balance 在 refresh_account 里）
    assert status["ok"] is False
    assert "network down" in status["error"] or "broker连接失败" in status["error"]


# ---------------- LocalAlertSink ----------------


def test_local_alert_sink_writes_jsonl(tmp_path):
    """告警写 logs/alerts.jsonl，可被状态页读取。"""
    sink = LocalAlertSink(tmp_path / "alerts.jsonl")
    sink.emit("critical", "BTC/USDT", "有仓无止损")
    sink.emit("warn", "", "孤儿止损")
    lines = (tmp_path / "alerts.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    rec1 = json.loads(lines[0])
    assert rec1["level"] == "critical"
    assert rec1["symbol"] == "BTC/USDT"
    assert "api_key" not in lines[0]
