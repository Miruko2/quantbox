"""OKX Demo 只读状态汇总纯函数（C0-B）。

CLI perp-demo-status 和 Web /api/perp-demo-status 共用。
无凭证/断网给结构化错误，绝不误报空仓。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.live.alerts import evaluate_alerts
from quantbox.live.heartbeat import is_heartbeat_stale, summarize_heartbeat_history
from quantbox.live.execution_metrics import summarize_execution_metrics
from quantbox.paths import LOGS_DIR


def _read_heartbeat() -> dict | None:
    """读 logs/live_heartbeat.json，半写/损坏返回 None。"""
    hb_path = LOGS_DIR / "live_heartbeat.json"
    if not hb_path.exists():
        return None
    try:
        return json.loads(hb_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 半写保护
        return {"error": "心跳文件损坏或半写"}


def _read_json_status(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {"error": "状态格式错误"}
    except Exception:  # noqa: BLE001
        return {"error": "状态文件损坏或半写"}


def _check_process_running() -> bool:
    """通过进程锁判断 perp-demo 是否在运行。"""
    from quantbox.live.process_lock import AlreadyRunningError, ProcessLock

    lock = ProcessLock(LOGS_DIR / "perp_demo.lock")
    try:
        lock.acquire()
        lock.release()
        return False
    except AlreadyRunningError:
        return True
    except Exception:  # noqa: BLE001 锁文件异常保守认为未运行
        return False


def gather_perp_demo_status(
    config_path: Path,
    symbols: list[str],
    leverage: float,
    *,
    broker_factory: Any | None = None,
) -> dict:
    """只读汇总 OKX Demo 状态。脱敏。无凭证/断网给结构化错误，不误报空仓。

    broker_factory: 可选的可调用对象，返回 (broker, symbol_list)。
    用于测试注入 FakeOkx。生产路径走 OkxPerpDemoBroker。
    """
    status: dict[str, Any] = {"ok": True, "error": None}

    # 心跳与进程锁（不依赖交易所连接）
    status["heartbeat"] = _read_heartbeat()
    status["heartbeat_stale"] = is_heartbeat_stale(status["heartbeat"])
    status["process_running"] = _check_process_running()
    status["websocket"] = _read_json_status(LOGS_DIR / "ws_status.json")
    status["execution_metrics"] = summarize_execution_metrics(
        LOGS_DIR / "execution_metrics.jsonl"
    )
    status["reliability_history"] = summarize_heartbeat_history(
        LOGS_DIR / "live_heartbeat_history.jsonl"
    )

    # 连接交易所（可能失败）
    try:
        if broker_factory is not None:
            broker, symbol_list = broker_factory()
        else:
            from quantbox.live.okx_perp import OkxPerpDemoBroker

            if not config_path.exists():
                status.update(ok=False, error=f"缺少 {config_path}")
                status["alerts"] = evaluate_alerts(status)
                return status
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            required = [k for k in ("api_key", "secret", "passphrase") if not cfg.get(k)]
            if required:
                status.update(ok=False, error=f"Demo配置缺少字段: {', '.join(required)}")
                status["alerts"] = evaluate_alerts(status)
                return status
            broker = OkxPerpDemoBroker(
                cfg["api_key"], cfg["secret"], cfg["passphrase"],
                symbols, leverage=leverage, configure_account=False,
            )
            symbol_list = symbols
    except Exception as exc:  # noqa: BLE001 连接/凭证失败给结构化错误
        status.update(ok=False, error=f"broker连接失败: {exc}")
        status["alerts"] = evaluate_alerts(status)
        return status

    # 交易所只读查询（每项独立 try，部分失败不掩盖其余）
    try:
        positions = []
        for sym in symbol_list:
            q = broker.position_qty(sym)
            if abs(q) > 1e-12:
                pos = broker.portfolio.positions.get(sym)
                positions.append({
                    "symbol": sym,
                    "qty": q,
                    "entry": pos.entry if pos else 0.0,
                    "margin": pos.margin if pos else 0.0,
                })
        status["positions"] = positions
    except Exception as exc:  # noqa: BLE001
        status["positions"] = {"error": str(exc)}

    try:
        open_orders = broker.exchange.fetch_open_orders()
        status["open_orders"] = [
            {"id_tail": str(o.get("id", ""))[-8:], "symbol": o.get("symbol")}
            for o in (open_orders or [])
        ]
    except Exception as exc:  # noqa: BLE001
        status["open_orders"] = {"error": str(exc)}

    try:
        pending = broker.fetch_pending_algo_stops()
        status["pending_algo_stops"] = [broker._algo_stop_to_view(r) for r in pending]
    except Exception as exc:  # noqa: BLE001
        status["pending_algo_stops"] = {"error": str(exc)}

    # 状态进程独立于交易进程，不能依赖 broker._native_stops 内存视图；
    # 以交易所 pending algo 作为保护覆盖事实来源。
    managed = getattr(broker, "_native_stops", {})
    in_process_stops = [
        {"symbol": s, "algo_id_tail": st.algo_id[-8:], "side": st.side,
         "trigger_px": st.trigger_px, "qty_contracts": st.qty_contracts}
        for s, st in managed.items()
    ] if isinstance(managed, dict) else []
    pending_views = status.get("pending_algo_stops")
    status["managed_stops"] = (
        pending_views if isinstance(pending_views, list) else in_process_stops
    )

    # 原生止损覆盖统计（有仓且有匹配止损 = covered）
    status["native_stop_coverage"] = _compute_coverage_from_status(status)

    try:
        status["usdt_equity"] = broker.equity({})
        status["usdt_cash"] = broker.cash()
    except Exception as exc:  # noqa: BLE001
        status["usdt_equity"] = {"error": str(exc)}
        status["usdt_cash"] = {"error": str(exc)}

    status["alerts"] = evaluate_alerts(status)
    return status


def _compute_coverage_from_status(status: dict) -> dict:
    """从 status 的 positions + managed_stops 推导止损覆盖统计。"""
    positions = status.get("positions") or []
    managed = status.get("managed_stops") or []
    if not isinstance(positions, list):
        positions = []
    if not isinstance(managed, list):
        managed = []
    managed_syms = {m.get("symbol") for m in managed if isinstance(m, dict)}
    covered = []
    uncovered = []
    for p in positions:
        if not isinstance(p, dict):
            continue
        sym = p.get("symbol", "?")
        if sym in managed_syms:
            covered.append({"symbol": sym})
        else:
            uncovered.append({"symbol": sym})
    return {
        "covered": len(covered),
        "uncovered": len(uncovered),
        "details": uncovered,
    }
