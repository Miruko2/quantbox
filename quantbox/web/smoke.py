"""面板后端冒烟测试 —— 无视觉 AI 验证"网页功能"的正解。

直接调用 FastAPI 路由处理函数(它们就是普通 Python 函数, 返回 dict), 断言返回
schema + 状态语义。不依赖 httpx/TestClient(保持"去框架税"轻量原则), 完全无头,
所有结果是布尔/数字, 供 `qeval smoke` 判定退出码。面板后端坏 -> passed=False -> 退出非0。

覆盖 AI_SELF_IMPROVE.md 2.3 列出的关键端点。数据/网络依赖型端点(如 kline)接受
"结构正确" 或 "友好 4xx(HTTPException, 数据缺失)", 但真 bug(其他异常)判失败。
"""

from __future__ import annotations

from datetime import datetime


def _check(name: str, fn) -> dict:
    try:
        ok, detail = fn()
        return {"name": name, "passed": bool(ok), "detail": detail}
    except Exception as e:  # noqa: BLE001 冒烟测试要捕获一切并如实报告
        return {"name": name, "passed": False, "detail": f"异常: {type(e).__name__}: {e}"}


def run_smoke() -> dict:
    from fastapi import HTTPException

    from quantbox.web import app as web

    checks: list[dict] = []

    def health():
        j = web.health()
        return (isinstance(j, dict) and j.get("level") in ("green", "yellow", "red"),
                f"level={j.get('level')}")
    checks.append(_check("GET /api/health", health))

    def crypto_data_maturity():
        j = web.crypto_data_maturity_api()
        symbols = j.get("symbols") if isinstance(j, dict) else None
        ok = (
            isinstance(symbols, list)
            and len(symbols) == 2
            and j.get("trade_permission") == "NONE"
            and j.get("public_market_data_only") is True
            and all("effective_complete_days" in row for row in symbols)
        )
        return ok, f"status={j.get('status')}, days={j.get('effective_complete_days')}/90"
    checks.append(_check("GET /api/crypto-data-maturity", crypto_data_maturity))

    def crypto_radar():
        j = web.crypto_radar_api()
        ok = (
            isinstance(j, dict)
            and j.get("status") in {"absent", "ok", "degraded", "empty", "failed", "stale", "invalid"}
            and isinstance(j.get("rows"), list)
            and isinstance(j.get("coverage"), dict)
            and j.get("public_market_data_only") is True
            and j.get("account_access") is False
            and j.get("order_entry") is False
        )
        return ok, f"status={j.get('status')}, rows={len(j.get('rows') or [])}"
    checks.append(_check("GET /api/crypto-radar", crypto_radar))

    def crypto_radar_forward():
        j = web.crypto_radar_forward_api()
        ok = (
            isinstance(j, dict)
            and j.get("status") in {"absent", "empty", "ok", "stale", "invalid", "failed"}
            and isinstance(j.get("ledger"), dict)
            and isinstance(j.get("outcomes"), dict)
            and isinstance(j.get("maturity"), dict)
            and isinstance(j.get("recent_events"), list)
            and j.get("observation_only") is True
            and j.get("alpha_validated") is False
            and isinstance(j.get("reliability"), dict)
            and j.get("reliability", {}).get("status") in {
                "unknown", "not_started", "healthy", "degraded", "failed"
            }
            and j.get("account_access") is False
            and j.get("order_entry") is False
        )
        return ok, (
            f"status={j.get('status')}, events={j.get('ledger', {}).get('events', 0)}, "
            f"mature={j.get('outcomes', {}).get('mature', 0)}, "
            f"pipeline={j.get('reliability', {}).get('status')}"
        )
    checks.append(_check("GET /api/crypto-radar-forward", crypto_radar_forward))

    def crypto_radar_forward_analysis():
        j = web.crypto_radar_forward_analysis_api()
        ok = (
            isinstance(j, dict)
            and j.get("status") in {
                "absent", "not_ready", "data_quality_blocked",
                "ready_pass", "ready_reject", "stale", "invalid",
            }
            and j.get("decision") in {
                "inconclusive_not_ready", "inconclusive_data_quality",
                "pass", "reject_not_demonstrated",
            }
            and isinstance(j.get("readiness"), dict)
            and isinstance(j.get("primary_protocol"), dict)
            and j.get("champion_promotion") is False
            and j.get("account_access") is False
            and j.get("order_entry") is False
        )
        readiness = j.get("readiness", {}) if isinstance(j, dict) else {}
        return ok, (
            f"status={j.get('status')}, decision={j.get('decision')}, "
            f"starts={readiness.get('starting_episode_starts', 0)}"
        )
    checks.append(_check("GET /api/crypto-radar-forward-analysis", crypto_radar_forward_analysis))

    def crypto_experiment_lab():
        j = web.crypto_experiment_lab_api()
        ok = (
            isinstance(j, dict)
            and j.get("status") in {
                "locked_structural_only", "ready_for_controlled_real_experiments", "invalid"
            }
            and isinstance(j.get("allowed_actions"), list)
            and isinstance(j.get("blockers"), list)
            and isinstance(j.get("registry"), dict)
            and isinstance(j.get("executor"), dict)
            and j.get("executor", {}).get("status") in {"ready_synthetic_only", "invalid"}
            and j.get("executor", {}).get("real_market_data_consumption") is False
            and j.get("executor", {}).get("automatic_parameter_search") is False
            and j.get("champion_promotion") is False
            and j.get("okx_demo_enablement") is False
            and j.get("account_access") is False
            and j.get("order_entry") is False
        )
        return ok, (
            f"status={j.get('status')}, real={j.get('real_data_experiments_allowed')}, "
            f"specs={j.get('registry', {}).get('specs', 0)}"
        )
    checks.append(_check("GET /api/crypto-experiment-lab", crypto_experiment_lab))

    def ashare_observation():
        j = web.ashare_observation_api()
        ok = (
            isinstance(j, dict)
            and isinstance(j.get("run"), dict)
            and isinstance(j.get("latest_observation"), dict)
            and j.get("account_access") is False
            and j.get("order_entry") is False
            and isinstance(j.get("errors"), list)
        )
        return ok, f"run={j.get('run', {}).get('status')}, obs={j.get('latest_observation', {}).get('status')}"
    checks.append(_check("GET /api/ashare-observation", ashare_observation))

    def ashare_track_outcomes():
        j = web.ashare_track_outcomes_api()
        ok = (
            isinstance(j, dict)
            and isinstance(j.get("outcomes"), dict)
            and isinstance(j.get("by_track"), dict)
            and isinstance(j.get("latest_outcomes"), list)
            and j.get("account_access") is False
            and j.get("order_entry") is False
            and isinstance(j.get("errors"), list)
        )
        oc = j.get("outcomes", {}) if isinstance(j, dict) else {}
        return ok, f"total={oc.get('total')}, matured={oc.get('matured')}"
    checks.append(_check("GET /api/ashare-track-outcomes", ashare_track_outcomes))

    def public_data_status():
        j = web.public_data_status_api()
        ok = (
            isinstance(j, dict)
            and isinstance(j.get("server_canonical"), dict)
            and isinstance(j.get("local_snapshot"), dict)
            and j.get("context") in ("server", "local")
            and j.get("account_access") is False
            and j.get("order_entry") is False
            and isinstance(j.get("errors"), list)
        )
        return ok, (
            f"ctx={j.get('context')}, "
            f"server={j.get('server_canonical', {}).get('status')}, "
            f"local={j.get('local_snapshot', {}).get('status')}"
        )
    checks.append(_check("GET /api/public-data-status", public_data_status))

    def tasks():
        j = web.tasks_status()
        ok = isinstance(j, list) and all("kind" in t and "label" in t for t in j)
        return ok, f"n_tasks={len(j) if isinstance(j, list) else 'n/a'}"
    checks.append(_check("GET /api/tasks", tasks))

    def dashboard_summary():
        j = web.dashboard_summary()
        ok = (
            isinstance(j, dict)
            and "top5" in j
            and "intersection" in j
            and "research_intersection" in j
            and "intersection_status" in j
            and "ml_status" in j
        )
        return ok, f"screen_date={j.get('screen_date')}"
    checks.append(_check("GET /api/dashboard-summary", dashboard_summary))

    def track_record():
        web.track_record()  # 无文件返回 null 也算通过, 只要不抛
        return True, "ok"
    checks.append(_check("GET /api/track-record", track_record))

    def startup_data_check():
        # 固定在收盘前调用纯判定，避免 smoke 因当前时间而联网查询交易日。
        j = web._startup_data_decision(datetime(2026, 7, 10, 10, 0), None)
        kinds = [item.get("kind") for item in j.get("due", [])]
        ok = (
            j.get("reason") == "before_close"
            and isinstance(j.get("running"), list)
            and web.TASKS.get("snapshot-pit", {}).get("args") == ["snapshot-pit"]
            and web.TASKS.get("snapshot-events", {}).get("args") == ["snapshot-events"]
        )
        return ok, f"reason={j.get('reason')}, due={kinds}"
    checks.append(_check("GET /api/startup-data/check", startup_data_check))

    def screens():
        j = web.screens()
        ok = isinstance(j, dict) and "dates" in j
        return ok, f"n_reports={len(j.get('dates', []))}"
    checks.append(_check("GET /api/screens", screens))

    def screen_latest():
        j = web.screens()
        dates = j.get("dates") or []
        if not dates:
            return True, "无历史 screen 报告, 跳过 (可接受)"
        date = dates[0]
        try:
            rep = web.screen_by_date(date)
        except HTTPException as ex:
            return False, f"screen_by_date({date}) -> HTTP {ex.status_code}"
        ok = isinstance(rep, dict) and ("picks" in rep or "tracks" in rep)
        return ok, f"date={date}, keys={list(rep)[:5]}"
    checks.append(_check("GET /api/screen/{date}", screen_latest))

    def kline():
        try:
            j = web.kline(market="ashare", symbol="600519", timeframe="1d", bars=300)
        except HTTPException as ex:
            return (400 <= ex.status_code < 500), f"友好 HTTP {ex.status_code}(数据缺失, 可接受)"
        bars = j.get("bars") if isinstance(j, dict) else None
        return isinstance(bars, list), f"n_bars={len(bars) if bars else 0}"
    checks.append(_check("GET /api/kline", kline))

    def index_html():
        # index() 返回 FileResponse; 直接校验静态文件存在 + 含关键 tab 元素
        html = (web.STATIC_DIR / "index.html")
        if not html.exists():
            return False, "static/index.html 不存在"
        text = html.read_text(encoding="utf-8", errors="replace")
        ok = "<" in text and "id=" in text and len(text) > 500
        return ok, f"len={len(text)}"
    checks.append(_check("static index.html", index_html))

    passed = all(c["passed"] for c in checks)
    return {
        "passed": passed,
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "checks": checks,
    }
