"""健康度 / 面板汇总 / 治理只读端点。

从 quantbox/web/app.py 拆出。这里**只搬迁**：路径、方法、返回结构全不变。

`REPORT_DIR` **不搬**：全局共享且被 `tests/test_dashboard_confidence.py` monkeypatch。
处理函数体内 `from quantbox.web.app import REPORT_DIR`——函数内的 from-import 每次调用
重新读属性，所以 monkeypatch 依然生效，也不产生模块级循环导入。

`health` 会被 `tests/test_web_smoke.py` 用 `monkeypatch.setattr(web, "health", ...)`
替换成抛异常的版本，以验证冒烟框架能抓到坏端点。app.py 再导出本模块的 `health`，
而 `smoke.py` 是在**调用时**才查 `web.health`，所以该测试语义不变。

`backlog_history` / `data_contract_schedule` 是**只读**端点，`tests/test_governance.py`
专门断言它们不提供任何写操作。搬迁没有改变这一点。
"""

from __future__ import annotations

import json

from fastapi import APIRouter

router = APIRouter()

@router.get("/api/health")
def health():
    """数据源健康汇总: 各源状态 + 总体级别 green/yellow/red + 一句话说明。"""
    from quantbox.data import health as _health_mod
    return _health_mod.summary()

@router.get("/api/public-data-status")
def public_data_status_api():
    """公开数据闭合(server canonical)与本机导入(local snapshot)状态；只读、失败关闭。

    只读取轻量状态文件与 current.json/active manifest，不在请求路径重算 Parquet SHA256。
    """
    from quantbox.data.public_data_status import public_data_status

    return public_data_status()

@router.get("/api/dashboard-summary")
def dashboard_summary():
    """决策驾驶舱聚合: 最新screen、经验证交集、四榜Top5、健康与追踪摘要。

    各区块独立降级: 任一数据源失败返回该区块的null/空, 不阻塞其他区块。
    只有当前环境存在有效 ML 冠军，且报告本身未标记 unvalidated 时，
    聪明钱∩ML 才能进入 intersection；其余重合项只属于 research_intersection。
    """
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    out: dict = {
        "intersection": [],
        "research_intersection": [],
        "intersection_status": {
            "state": "no_screen",
            "validated": False,
            "reason": "尚无选股报告，无法计算聪明钱榜与ML榜交集",
        },
        "ml_status": {
            "state": "no_screen",
            "model_present": False,
            "track_present": False,
            "rows": 0,
            "validated": False,
            "champion_id": None,
        },
        "top5": {},
        "health": None,
        "regime": None,
        "track_recent": None,
        "screen_date": None,
        "screen_stale": False,
    }

    # 1. 最新 screen 报告
    try:
        files = sorted(REPORT_DIR.glob("screen_*.json"), reverse=True)
        if files:
            rep = json.loads(files[0].read_text(encoding="utf-8"))
            out["screen_date"] = rep.get("date")
            # 日期过旧判断(>1 交易日≈3天, 含周末缓冲)
            from datetime import datetime as _dt
            try:
                d = _dt.strptime(rep["date"], "%Y-%m-%d").date()
                out["screen_stale"] = (_dt.now().date() - d).days > 3
            except Exception:  # noqa: BLE001
                pass
            tracks = rep.get("tracks") or {}
            smart_rows = ((tracks.get("smart") or {}).get("rows") or [])[:10]
            ml_track = tracks.get("ml") if isinstance(tracks.get("ml"), dict) else None
            ml_rows = ((ml_track or {}).get("rows") or [])[:10]
            forecast_rows = ((tracks.get("forecast") or {}).get("rows") or [])[:10]
            tech_rows = ((tracks.get("tech") or {}).get("rows") or [])[:10]

            # 模型/冠军三态。不能因旧 model 文件或旧报告里有 ML 行，就把交集
            # 冒充成经验证结论；当前 registry 和报告生成时状态必须同时允许。
            from quantbox.paths import ML_MODEL_PATH
            from quantbox.research import registry as _registry

            champion = _registry.get_champion("ml")
            champion_valid = _registry.has_valid_champion("ml")
            model_present = ML_MODEL_PATH.exists()
            report_unvalidated = bool((ml_track or {}).get("unvalidated", True))
            ml_validated = bool(
                model_present and ml_rows and champion_valid and not report_unvalidated
            )
            if not model_present:
                ml_state = "missing_model"
            elif not ml_track or not ml_rows:
                ml_state = "unavailable"
            elif not ml_validated:
                ml_state = "unvalidated"
            else:
                ml_state = "champion"
            out["ml_status"] = {
                "state": ml_state,
                "model_present": model_present,
                "track_present": bool(ml_track),
                "rows": len(ml_rows),
                "validated": ml_validated,
                "champion_id": champion.get("id") if isinstance(champion, dict) else None,
                "report_unvalidated": report_unvalidated if ml_track else None,
            }

            # 交集先按报告原始行计算，再由冠军闸门决定能否称为高置信度。
            ml_syms = {r["symbol"]: r for r in ml_rows}
            raw_intersection = [
                {"symbol": r["symbol"], "name": r.get("name", ""),
                 "close": r.get("close"), "score": r.get("score"),
                 "event_score": r.get("event_score"), "action": r.get("action"),
                 "action_note": r.get("action_note", ""), "detail": r.get("detail", ""),
                 "ml_score": (ml_syms.get(r["symbol"]) or {}).get("score")}
                for r in smart_rows if r["symbol"] in ml_syms
            ]
            if ml_state == "champion":
                out["intersection"] = raw_intersection
                out["intersection_status"] = {
                    "state": "validated_overlap" if raw_intersection else "no_overlap",
                    "validated": True,
                    "reason": (
                        "有效ML冠军与聪明钱榜存在交集"
                        if raw_intersection else
                        "有效ML冠军榜与聪明钱榜今日无交集"
                    ),
                }
            elif ml_state == "unvalidated":
                out["research_intersection"] = raw_intersection
                out["intersection_status"] = {
                    "state": "unvalidated",
                    "validated": False,
                    "reason": "ML榜没有有效冠军，重合项仅为未验证研究观察，不是高置信度标的",
                }
            elif ml_state == "missing_model":
                out["intersection_status"] = {
                    "state": "missing_model",
                    "validated": False,
                    "reason": "当前环境未部署ML模型，无法计算聪明钱榜与ML榜交集",
                }
            else:
                out["intersection_status"] = {
                    "state": "ml_unavailable",
                    "validated": False,
                    "reason": "本期报告没有可用ML榜，无法计算聪明钱榜与ML榜交集",
                }
            out["top5"] = {
                "smart": smart_rows[:5],
                "ml": ml_rows[:5],
                "forecast": forecast_rows[:5],
                "tech": tech_rows[:5],
            }
    except Exception:  # noqa: BLE001 驾驶舱不因任一区块失败白屏
        pass

    # 2. 健康徽章
    try:
        from quantbox.data import health as _health_mod
        out["health"] = _health_mod.summary()
    except Exception:  # noqa: BLE001
        pass

    # 3. regime(从最新 screen json 读, screen 时已计算)
    try:
        out["regime"] = rep.get("regime")
    except Exception:  # noqa: BLE001 rep 未定义或其他异常
        out["regime"] = None

    # 4. track_record 最近 3 期摘要(B8 已完成, 读 json)
    try:
        tr_path = REPORT_DIR / "track_record.json"
        if tr_path.exists():
            tr = json.loads(tr_path.read_text(encoding="utf-8"))
            by_period = tr.get("by_period") or []
            out["track_recent"] = by_period[-3:] if by_period else []
    except Exception:  # noqa: BLE001
        pass

    return out

@router.get("/api/backlog-history")
def backlog_history():
    """A0: 只读 backlog history API。

    只暴露日期、resolution、superseded_by、记录时间和阶段/原因摘要。
    不提供删除、改写或强制补跑入口；不泄露本地路径或凭据。
    """
    from quantbox.production.ashare_observer import (
        _load_observation_backlog,
        backlog_document_state,
    )

    try:
        _pending, history = _load_observation_backlog()
    except Exception:
        return {"status": "unavailable", "history": []}

    # 损坏/未来 schema 会被只读 loader 降级成空列表；这里必须区分"确实没有历史"
    # 和"读不懂这份文档"，不能把后者报成绿色空表。
    try:
        doc_state = backlog_document_state()
    except Exception:
        doc_state = {"status": "unreadable"}
    if doc_state.get("status") in ("unreadable", "unsupported_schema") and not history:
        return {
            "status": "degraded",
            "document_state": doc_state,
            "history": [],
            "history_count": 0,
            "read_only": True,
            "write_operations_available": False,
        }

    sanitized = []
    for row in history:
        if not isinstance(row, dict):
            continue
        sanitized.append({
            "date": row.get("date"),
            "resolution": row.get("resolution"),
            "superseded_by": row.get("superseded_by"),
            "archived_at": row.get("archived_at"),
            "stage": row.get("stage"),
            "reason": row.get("reason"),
        })
    return {
        "status": "ok",
        "schema_version": 2,
        "document_state": doc_state,
        "history_count": len(sanitized),
        "history": sanitized,
        "read_only": True,
        "write_operations_available": False,
    }

@router.get("/api/data-contract-schedule")
def data_contract_schedule():
    """每周契约任务是否真的执行过（只读）。

    `timer active` / `Result=success` 默认值 / `list-timers` 的启用时间都不能证明
    service 跑过；这里只认自己写出的 evidence，逾期或从未执行都主动报 alert。
    """
    from quantbox.production.data_contract_check import data_contract_schedule_state

    try:
        state = data_contract_schedule_state()
    except Exception as exc:  # noqa: BLE001 只读端点失败也必须诚实
        return {"status": "unavailable", "alert": True, "reason": type(exc).__name__}
    return state
