"""数据源健康记录: 把每个外呼的成功/失败时间戳落盘 logs/datasource_health.json。

设计原则:
- 埋点本身用 try/except 包住, 健康记录失败绝不影响业务流程
- 线程安全(threading.Lock 保护读改写)
- /api/health 读取后汇总成 green/yellow/red 级别

级别判定:
- green: 快照与日线 24h 内成功且事件源失败 ≤2
- yellow: 部分失败(事件源失败 3-5 个, 或快照/日线降级但仍有数据)
- red: 快照或日线不可用(基础数据无保障)
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from threading import Lock

from quantbox.paths import LOGS_DIR

_HEALTH_PATH = LOGS_DIR / "datasource_health.json"
_lock = Lock()


def record(source: str, ok: bool, detail: str = "") -> None:
    """记录某次外呼结果。source 用稳定标识如 'spot_em'/'daily_em'/'event.holder_changes'。

    埋点失败只吞异常, 业务绝不因此受影响。
    """
    try:
        with _lock:
            data = _read_unsafe()
            now = datetime.now().isoformat(timespec="seconds")
            entry = data.setdefault(source, {})
            if ok:
                entry["last_ok"] = now
            else:
                entry["last_fail"] = now
            if detail:
                # 失败原因只保留最近一条(防文件膨胀)
                entry["last_error"] = detail[:200]
            _write_unsafe(data)
    except Exception:  # noqa: BLE001 埋点失败不影响业务
        pass


def _read_unsafe() -> dict:
    if not _HEALTH_PATH.exists():
        return {}
    try:
        return json.loads(_HEALTH_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_unsafe(data: dict) -> None:
    _HEALTH_PATH.parent.mkdir(parents=True, exist_ok=True)
    _HEALTH_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def load_all() -> dict:
    """读取全部数据源健康记录(线程安全)。"""
    with _lock:
        return _read_unsafe()


def _within(iso_ts: str, hours: float) -> bool:
    """判断 ISO 时间戳是否在最近 N 小时内。"""
    try:
        t = datetime.fromisoformat(iso_ts)
        return datetime.now() - t <= timedelta(hours=hours)
    except Exception:
        return False


def summary() -> dict:
    """汇总各源状态 + 总体级别 green/yellow/red。

    返回:
      {
        "sources": {source: {last_ok, last_fail, last_error, status}},
        "level": "green"|"yellow"|"red",
        "note": "一句话说明",
        "updated_at": ISO时间,
      }
    """
    data = load_all()
    sources: dict[str, dict] = {}
    spot_ok_24h = False
    daily_ok_24h = False
    event_failures = 0
    for src, entry in data.items():
        last_ok = entry.get("last_ok")
        last_fail = entry.get("last_fail")
        last_error = entry.get("last_error", "")
        is_spot = src.startswith("spot")
        is_daily = src.startswith("daily") or src.startswith("index")
        is_event = src.startswith("event.")
        if last_ok and _within(last_ok, 24):
            status = "ok"
            if is_spot:
                spot_ok_24h = True
            if is_daily:
                daily_ok_24h = True
        elif last_fail and _within(last_fail, 24):
            status = "fail"
            if is_event:
                event_failures += 1
        elif last_ok:
            # 成功过但超过 24h, 视为 stale
            status = "stale"
        else:
            status = "unknown"
        sources[src] = {
            "last_ok": last_ok,
            "last_fail": last_fail,
            "last_error": last_error,
            "status": status,
        }
    if not spot_ok_24h and not daily_ok_24h:
        level, note = "red", "快照与日线均不可用, 榜单不可信"
    elif (not spot_ok_24h) or (not daily_ok_24h):
        level, note = "yellow", "快照或日线部分降级, 风险过滤可能退化"
    elif event_failures >= 3:
        level, note = "yellow", f"{event_failures} 个事件源失败, 事件分不完整"
    else:
        level, note = "green", f"数据源正常(事件源失败 {event_failures} 个)"
    return {
        "sources": sources,
        "level": level,
        "note": note,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
