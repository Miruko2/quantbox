"""告警接口抽象 + 本地实现（C0-B）。

当前只实现本地日志 sink（写 logs/alerts.jsonl，状态页可读）。
消息推送（Webhook/邮件）后接：实现 AlertSink 协议即可。

告警内容只含脱敏标的、方向、风险状态，不含凭证。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from quantbox.paths import LOGS_DIR

ALERT_LEVELS = ("info", "warn", "critical")


@runtime_checkable
class AlertSink(Protocol):
    def emit(self, level: str, symbol: str, message: str, **details: Any) -> None: ...


class LocalAlertSink:
    """写 logs/alerts.jsonl，状态页可读取。不含凭证。"""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else LOGS_DIR / "alerts.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def emit(self, level: str, symbol: str, message: str, **details: Any) -> None:
        if level not in ALERT_LEVELS:
            level = "info"
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "symbol": symbol,
            "message": message,
            **details,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def evaluate_alerts(status: dict) -> list[dict]:
    """从状态字典推导告警列表。

    规则（保守优先，宁可多报不漏报）：
    - 有仓 + 心跳陈旧/进程未运行 -> critical（进程死了仓位无看护）
    - 有仓 + native_stop_coverage.uncovered > 0 -> critical（有仓无原生止损）
    - 心跳陈旧 + 无仓 -> info（进程未运行，不伪造故障）
    - 状态查询失败 -> warn（无法确认账户状态）
    - 有 pending 算法止损但无对应仓位 -> warn（孤儿止损）
    """
    alerts: list[dict] = []
    ok = status.get("ok", False)
    if not ok:
        alerts.append({
            "level": "warn",
            "symbol": "",
            "message": f"状态查询失败: {status.get('error', '未知错误')}",
        })
        return alerts

    positions = status.get("positions") or []
    has_positions = isinstance(positions, list) and len(positions) > 0
    heartbeat_stale = bool(status.get("heartbeat_stale", False))
    process_running = status.get("process_running")

    if has_positions and (heartbeat_stale or not process_running):
        syms = ", ".join(p.get("symbol", "?") for p in positions) if isinstance(positions, list) else "?"
        alerts.append({
            "level": "critical",
            "symbol": syms,
            "message": "有持仓但进程未运行或心跳陈旧，仓位可能无看护",
        })

    coverage = status.get("native_stop_coverage") or {}
    if isinstance(coverage, dict):
        uncovered = int(coverage.get("uncovered", 0))
        if uncovered > 0:
            details = coverage.get("details", [])
            syms = ", ".join(d.get("symbol", "?") for d in details if isinstance(d, dict)) if isinstance(details, list) else "?"
            alerts.append({
                "level": "critical",
                "symbol": syms,
                "message": f"{uncovered} 个持仓无原生止损覆盖",
            })

    pending_stops = status.get("pending_algo_stops") or []
    if isinstance(pending_stops, list) and len(pending_stops) > 0 and not has_positions:
        alerts.append({
            "level": "warn",
            "symbol": "",
            "message": f"账户有 {len(pending_stops)} 个 pending 算法止损但无持仓（孤儿止损）",
        })

    if heartbeat_stale and not has_positions:
        alerts.append({
            "level": "info",
            "symbol": "",
            "message": "进程未运行（心跳陈旧且无持仓）",
        })

    return alerts
