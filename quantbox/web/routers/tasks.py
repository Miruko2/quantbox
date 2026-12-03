"""任务中心 / 自动运行 / 启动数据补齐端点。

从 quantbox/web/app.py 拆出。这里**只搬迁**：路径、方法、选项、返回结构全不变。

## 这是六个域里最难的一刀

13 个 monkeypatch 目标里有 9 个属于本域（`TASK_LOG_DIR`、`_trigger_task`、
`_load_task_history`、`_append_task_history`、`_crypto_radar_due`、
`_latest_market_date_cached`、`_observation_recovery_state`、`auto_run_check`、
`startup_data_check`），helper 依赖图也最密。所以**一个 helper 都不搬**，
全部留在 app.py，由处理函数体内 `from quantbox.web.app import ...` 取用。

## 路由之间互相调用的那一层

`auto_run_trigger` 调 `auto_run_check`，`startup_data_trigger` 调 `startup_data_check`。
这两个被调者也搬到了本模块，但**调用方必须经 app.py 解析**——因为
`tests/test_autorun.py` 会 `monkeypatch.setattr(app_mod, "auto_run_check", ...)`
再调 `app_mod.auto_run_trigger()`。若调用方直接用本模块的全局量，patch 就打在幻影上，
测试会因为错误的原因通过。所以它们同时列在 shared 里，调用点是函数体内导入。

## 安全边界没有被搬动

`_RESEARCH_ONLY_TASKS` 硬过滤（研究/训练任务绝不进入自动队列，`auto_run_trigger` 里
那道"失败关闭的最后一道闸"）仍从 app.py 读取，`tests/test_autorun.py:290/439` 的两条
断言（调度表 + trigger 里的过滤）继续有效。
"""

from __future__ import annotations

import json
import time

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

router = APIRouter()

@router.get("/api/tasks")
def tasks_status():
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import TASKS, _est_seconds, _latest_closed_snapshot_date, _load_task_history, _task_procs

    hist = _load_task_history()
    out = []
    for kind, spec in TASKS.items():
        if spec.get("hidden"):
            continue
        running = kind in _task_procs and _task_procs[kind]["proc"].poll() is None
        elapsed = int(time.time() - _task_procs[kind]["started_at"]) if running else 0
        last = next((h for h in reversed(hist) if h.get("kind") == kind), None)
        out.append(
            {
                "kind": kind,
                "label": spec["label"],
                "desc": spec["desc"],
                "hint": spec["hint"],
                "est_s": _est_seconds(kind),
                "running": running,
                "elapsed_s": elapsed,
                "last": last,
                "latest_data_date": _latest_closed_snapshot_date(kind),
                "research_only": bool(spec.get("research_only")),
            }
        )
    return out

@router.post("/api/tasks/run")
def tasks_run(payload: dict):
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import TASKS, _est_seconds, _trigger_task

    kind = str(payload.get("kind") or "")
    if kind not in TASKS:
        raise HTTPException(400, f"未知任务: {kind}")
    if not _trigger_task(kind):
        raise HTTPException(409, "该任务正在运行")
    return {"ok": True, "est_s": _est_seconds(kind)}

@router.get("/api/startup-data/check")
def startup_data_check():
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _STARTUP_DATA_AFTER, _est_seconds, _latest_market_date_cached, _observation_recovery_state, _startup_data_decision, datetime

    now = datetime.now()
    recovery = _observation_recovery_state(now)
    if recovery is not None and recovery.get("preempts_startup"):
        reason = "recovery_running" if recovery["running"] else "missed_trading_day"
        return {
            "eligible": bool(recovery["eligible"]),
            "reason": reason,
            "due": ([{
                "kind": "ashare-recover",
                "label": f"补跑 {recovery['target_date']} 收盘数据",
                "est_s": _est_seconds("ashare-recover"),
                "target_date": recovery["target_date"],
            }] if recovery["eligible"] else []),
            "running": ["ashare-recover"] if recovery["running"] else [],
            "recovery": recovery,
        }
    latest = None
    if now.weekday() < 5 and now.time() >= _STARTUP_DATA_AFTER:
        latest = _latest_market_date_cached()
    decision = _startup_data_decision(now, latest)
    if recovery is not None:
        # Keep an immutable, visible audit clue without allowing an impossible
        # historical PIT retry to replace today's normal readiness decision.
        decision["backlog_audit"] = recovery
    return decision

@router.post("/api/startup-data/trigger")
def startup_data_trigger():
    """启动器/网页首次打开时调用：只串行运行PIT和事件快照。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _auto_run_state, _run_startup_queue, _startup_queue_lock, _startup_queue_state, _th, _trigger_task, startup_data_check

    with _startup_queue_lock:
        if _startup_queue_state["active"]:
            return {
                "triggered": list(_auto_run_state["triggered"]),
                "reason": "running",
                "sequential": True,
            }
        check = startup_data_check()
        recovery = check.get("recovery") or {}
        if recovery:
            if not check.get("eligible"):
                return {
                    "triggered": [],
                    "reason": check["reason"],
                    "target_date": recovery.get("target_date"),
                    "sequential": True,
                }
            target = str(recovery["target_date"])
            started = _trigger_task(
                "ashare-recover",
                extra_args=["--date", target],
                history_meta={"target_date": target, "recovery": True},
            )
            return {
                "triggered": ["ashare-recover"] if started else [],
                "reason": "started" if started else "running",
                "target_date": target,
                "sequential": True,
            }
        ordered = [item["kind"] for item in check["due"]] if check["eligible"] else []
        if not ordered:
            return {"triggered": [], "reason": check["reason"], "sequential": True}
        _startup_queue_state["active"] = True
        _auto_run_state.update({"triggered": ordered, "done": [], "failed": []})
        _th.Thread(target=_run_startup_queue, args=(ordered,), daemon=True).start()
    return {"triggered": ordered, "reason": "started", "sequential": True}

@router.get("/api/auto-run/check")
def auto_run_check():
    """懒人模式: 返回今天该跑(due)的任务列表(已去重+排除运行中)。

    前端首次加载调此接口, 对 due 列表逐个触发 /api/tasks/run。
    返回 {due: [{kind, label, period, est_s}], running: [kind]}。
    """
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import TASKS, _AUTO_RUN_SCHEDULE, _RESEARCH_ONLY_TASKS, _est_seconds, _is_due, _last_ok_run, _task_procs

    due = []
    for kind, period in _AUTO_RUN_SCHEDULE.items():
        if kind not in TASKS:
            continue
        # 纵深防御: 研究/训练任务绝不进自动 due 列表, 即便配置漂移也拦住。
        if kind in _RESEARCH_ONLY_TASKS or TASKS[kind].get("research_only"):
            continue
        # 已在运行中 -> 不算 due(避免重复)
        if kind in _task_procs and _task_procs[kind]["proc"].poll() is None:
            continue
        last_ok = _last_ok_run(kind)
        if _is_due(period, last_ok):
            due.append({
                "kind": kind,
                "label": TASKS[kind]["label"],
                "period": period,
                "est_s": _est_seconds(kind),
                "last_ok": last_ok,
            })
    running = [k for k, v in _task_procs.items() if v["proc"].poll() is None]
    return {"due": due, "running": running}

@router.post("/api/auto-run/trigger")
def auto_run_trigger():
    """触发所有 due 任务, 串行执行(后台队列), 避免并发争抢数据源导致 screen 失败。

    启动后更新 _auto_run_state, 供 /api/auto-run/status 跟踪。
    返回 {triggered: [有序的kind列表], sequential: True}。
    """
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import TASKS, _AUTO_RUN_PRIORITY, _RESEARCH_ONLY_TASKS, _auto_run_state, _run_auto_queue, _th, auto_run_check

    check = auto_run_check()
    due_kinds = [item["kind"] for item in check["due"]]
    # 按优先级排序; 未列入优先级表的排最后(保持 check 返回顺序)
    ordered = [k for k in _AUTO_RUN_PRIORITY if k in due_kinds]
    ordered += [k for k in due_kinds if k not in ordered]
    # 硬过滤: 任何研究/训练任务都不得进入自动执行队列(失败关闭的最后一道闸)。
    ordered = [
        k for k in ordered
        if k not in _RESEARCH_ONLY_TASKS and not TASKS.get(k, {}).get("research_only")
    ]
    # 一次性登记全部 triggered(供提醒条显示总进度), done/failed 由 _trigger_task 的 waiter 追加
    _auto_run_state["triggered"] = list(ordered)
    _auto_run_state["done"] = []
    _auto_run_state["failed"] = []
    if ordered:
        _th.Thread(target=_run_auto_queue, args=(ordered,), daemon=True).start()
    return {"triggered": ordered, "skipped": [], "sequential": True}

@router.get("/api/auto-run/status")
def auto_run_status():
    """自动运行状态(供提醒条轮询)。

    返回 {running: bool, current: [运行中的kind], triggered: [...], done: [...], failed: [...]}。
    """
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _auto_run_state, _task_procs

    running_kinds = [k for k, v in _task_procs.items() if v["proc"].poll() is None]
    auto_running = [k for k in running_kinds if k in _auto_run_state["triggered"]]
    return {
        "running": bool(auto_running),
        "current": auto_running,
        "triggered": list(_auto_run_state["triggered"]),
        "done": list(_auto_run_state["done"]),
        "failed": list(_auto_run_state["failed"]),
    }

@router.get("/api/tasks/log/{kind}")
def tasks_log(kind: str, lines: int = 40):
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import TASKS, TASK_LOG_DIR

    if kind not in TASKS:
        raise HTTPException(400, "未知任务")
    p = TASK_LOG_DIR / f"{kind}.log"
    if not p.exists():
        return {"lines": []}
    try:
        content = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return {"lines": []}
    return {"lines": content[-lines:]}

@router.get("/api/task-stream/{kind}")
def task_stream(kind: str, request: Request):
    """D4: 任务日志 SSE 实时流(tail -f 风格)。

    - 先发送日志文件已有行(每行一条 SSE message)
    - 然后每 0.8s 轮询文件增量, 新行即时推送
    - 任务结束(proc.poll() is not None)且追上文件末尾后, 推送一条
      `{"event":"done", data: exit_code}` 并关闭流
    - 客户端断开 → 生成器抛出 → 自动停轮询
    无 SSE 时前端用 /api/tasks/log 轮询兜底, 此端点是增强项。
    """
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import TASKS, TASK_LOG_DIR, _task_procs

    if kind not in TASKS:
        raise HTTPException(400, "未知任务")
    import asyncio as _aio

    log_path = TASK_LOG_DIR / f"{kind}.log"

    def _is_running() -> bool:
        return kind in _task_procs and _task_procs[kind]["proc"].poll() is None

    def _sse(data: str, event: str | None = None) -> bytes:
        # SSE: 每行以 "data: " 前缀, 末尾 \n\n 分隔事件
        payload = ""
        if event:
            payload += f"event: {event}\n"
        # data 内可能含换行, 每行都加 data: 前缀
        for line in data.split("\n"):
            payload += f"data: {line}\n"
        payload += "\n"
        return payload.encode("utf-8")

    async def _gen():
        pos = 0  # 文件读取偏移
        # 首次: 读取已有内容(最多回溯 200 行, 避免历史过长)
        if log_path.exists():
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
                    lines = fh.readlines()
                pos = sum(len(x.encode("utf-8")) for x in lines)
                for ln in lines[-200:]:
                    yield _sse(ln.rstrip("\n"))
            except Exception:
                pass
        # 追加模式: 轮询增量
        done_emitted = False
        while True:
            # 客户端断开检查
            if await request.is_disconnected():
                break
            # 读增量
            if log_path.exists():
                try:
                    with open(log_path, "rb") as fh:
                        fh.seek(pos)
                        chunk = fh.read()
                    if chunk:
                        pos += len(chunk)
                        text = chunk.decode("utf-8", errors="replace")
                        # 按行拆分推送(末尾可能是不完整行, 仍推送, 前端按行显示)
                        for ln in text.split("\n"):
                            if ln:
                                yield _sse(ln)
                except Exception:
                    pass
            # 任务结束判断
            if not _is_running():
                # 再扫一次确保读到进程关闭前的最后输出
                if log_path.exists():
                    try:
                        with open(log_path, "rb") as fh:
                            fh.seek(pos)
                            chunk = fh.read()
                        if chunk:
                            pos += len(chunk)
                            for ln in chunk.decode("utf-8", errors="replace").split("\n"):
                                if ln:
                                    yield _sse(ln)
                    except Exception:
                        pass
                if not done_emitted:
                    code = _task_procs[kind]["proc"].poll() if kind in _task_procs else None
                    yield _sse(str(code if code is not None else "unknown"), event="done")
                    done_emitted = True
                break
            await _aio.sleep(0.8)

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

@router.get("/api/tasks/history/{kind}")
def tasks_history(kind: str):
    """历届结果对比(从reports/的产物文件组装, 含关键指标排名)。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR, TASKS, _STARTUP_DATA_TASKS, _load_task_history

    def _pct(v):
        return f"{v:+.1%}" if isinstance(v, (int, float)) else "-"

    if kind in _STARTUP_DATA_TASKS:
        rows = []
        for item in reversed(_load_task_history()):
            if item.get("kind") != kind:
                continue
            rows.append({
                "开始": item.get("started_at"),
                "结束": item.get("ended_at"),
                "结果": "成功" if item.get("ok") else "失败",
                "耗时": f"{item.get('duration_s', 0)}秒",
            })
            if len(rows) >= 10:
                break
        return {"title": f"{TASKS[kind]['label']}运行历史", "rows": rows}

    if kind == "data-check":
        labels = {
            "passed": "全部通过",
            "degraded_skipped": "降级（存在skip）",
            "failed": "契约失败",
            "runner_error": "运行器错误",
        }
        rows = []
        for item in reversed(_load_task_history()):
            if item.get("kind") != kind:
                continue
            rows.append({
                "结束时间": item.get("ended_at"),
                "触发": "每周timer" if item.get("scheduled") else "手动",
                "结果": labels.get(item.get("status"), "成功" if item.get("ok") else "失败"),
                "通过": item.get("passed", "-"),
                "跳过": item.get("skipped", "-"),
                "失败/错误": (
                    item.get("failed", 0) + item.get("errors", 0)
                    if isinstance(item.get("failed", 0), int) and isinstance(item.get("errors", 0), int)
                    else "-"
                ),
                "耗时": f"{item.get('duration_s', 0)}秒",
            })
            if len(rows) >= 10:
                break
        return {"title": "数据契约体检历史（skip不算通过）", "rows": rows}

    if kind == "ml-train":
        raw = []
        for f in sorted(REPORT_DIR.glob("ml_eval_*.json"), reverse=True)[:10]:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            raw.append(d)
        best_ic = max((d.get("ic", {}).get("ic_mean") or -9) for d in raw) if raw else None
        rows = []
        for d in raw:
            ic = d.get("ic", {})
            m = d.get("oos_topk", {})
            rows.append(
                {
                    "生成时间": d.get("generated_at"),
                    "目标函数": d.get("objective", "regression"),  # B9: 标注 regression/lambdarank
                    "样本外IC": f"{ic['ic_mean']:+.4f}" if ic.get("ic_mean") is not None else "-",
                    "ICIR": f"{ic['icir']:.2f}" if ic.get("icir") is not None else "-",
                    "OOS组合收益": _pct(m.get("total_return")),
                    "OOS夏普": f"{m['sharpe']:.2f}" if m.get("sharpe") is not None else "-",
                    "同期基准": _pct(d.get("oos_benchmark_return")),
                    "排名": "★最佳" if ic.get("ic_mean") == best_ic else "",
                }
            )
        return {"title": "ML训练历史(按时间倒序, ★=历届最佳IC)", "rows": rows}

    if kind == "screen-backtest":
        labels = {"smart": "聪明钱", "event": "纯事件", "tech": "纯技术", "combined": "综合"}
        rows = []
        for f in sorted(REPORT_DIR.glob("screener_*_full.json"), reverse=True)[:10]:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            cfgs = d.get("configs", {})
            ordered = sorted(cfgs.items(), key=lambda kv: -(kv[1].get("total_return") or -9))
            rows.append(
                {
                    "窗口": " ~ ".join(d.get("window", [])),
                    "最优配置": labels.get(ordered[0][0], ordered[0][0]) if ordered else "-",
                    "聪明钱": _pct((cfgs.get("smart") or {}).get("total_return")),
                    "纯事件": _pct((cfgs.get("event") or {}).get("total_return")),
                    "纯技术": _pct((cfgs.get("tech") or {}).get("total_return")),
                    "综合": _pct((cfgs.get("combined") or {}).get("total_return")),
                    "沪深300": _pct(d.get("benchmark_return")),
                }
            )
        return {"title": "选股回测历史(各配置总收益)", "rows": rows}

    if kind == "screen":
        rows = []
        for f in sorted(REPORT_DIR.glob("screen_*.json"), reverse=True)[:10]:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            picks = d.get("picks") or []
            smart = ((d.get("tracks") or {}).get("smart") or {}).get("rows") or []
            rows.append(
                {
                    "日期": d.get("date"),
                    "综合榜": len(picks),
                    "聪明钱榜": len(smart),
                    "聪明钱Top1": f"{smart[0]['symbol']} {smart[0]['name']}" if smart else "-",
                    "权重已校准": "是" if d.get("calibrated") else "否",
                }
            )
        return {"title": "选股历史", "rows": rows}

    if kind == "event-study":
        rows = []
        for f in sorted(REPORT_DIR.glob("event_study_*.json"), reverse=True)[:10]:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            weights = d.get("derived_weights") or {}
            top_pos = max(weights.items(), key=lambda kv: kv[1], default=("-", 0))
            top_neg = min(weights.items(), key=lambda kv: kv[1], default=("-", 0))
            rows.append(
                {
                    "生成时间": d.get("generated_at"),
                    "事件样本": d.get("num_events"),
                    "校准信号数": len(weights),
                    "最强正信号": f"{top_pos[0]}({top_pos[1]:+g})",
                    "最强负信号": f"{top_neg[0]}({top_neg[1]:+g})",
                }
            )
        return {"title": "事件研究历史", "rows": rows}

    raise HTTPException(400, "未知任务")
