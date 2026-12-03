"""quantbox Web面板 (FastAPI + ECharts本地静态资源)。

只读展示层: 读取 paper_account.json / logs/*.jsonl / reports/ / data/,
不直接触碰交易逻辑。
"""

from __future__ import annotations

import json
import time
from datetime import datetime, time as _dt_time, timedelta as _td
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from quantbox.core.models import Market
from quantbox.data import crypto
from quantbox.data.store import DataStore
from quantbox.paths import DATA_DIR, LOGS_DIR, REPORTS_DIR
from quantbox.web.public_entrance import (
    PublicEntranceGate,
    is_public_request,
    public_index_html,
)

ROOT = DATA_DIR.parent  # 仓库根(供"根目录账户文件"路径用)
LOG_DIR = LOGS_DIR
REPORT_DIR = REPORTS_DIR
HOLDINGS_PATH = ROOT / "ashare_holdings.json"
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="quantbox dashboard")


def iter_routes(root: object | None = None) -> list:
    """扁平化路由表，展开 `include_router` 产生的延迟占位对象。

    FastAPI 0.139 的 `include_router` 是**延迟**的：它只往 `app.routes` 里放一个
    `fastapi.routing._IncludedRouter` 占位对象，真正的 `APIRoute` 要到匹配时才展开。
    实测过：把 7 个 crypto 路由搬进 router 后，它们经真实 ASGI 请求全部返回 200，
    但 `app.routes` 仍是 47 条且不含任何 crypto 路径——**跑完 lifespan 也一样**。

    所以直接 `for route in app.routes` 枚举会静默漏报，看起来就像路由丢了。
    凡是要"列出全部路由"的地方（治理检查、契约测试）都该走这里。

    保持相对顺序：被包含的路由就地展开在占位对象原来的位置上。
    """
    out: list = []
    stack = list(getattr(root if root is not None else app, "routes", []))
    while stack:
        item = stack.pop(0)
        inner = getattr(item, "original_router", None)
        if inner is not None:  # _IncludedRouter 占位对象
            stack = list(getattr(inner, "routes", [])) + stack
            continue
        out.append(item)
    return out

# 面板设计上只允许 loopback（systemd unit 也写死 --host 127.0.0.1），但此前没有任何
# 代码强制这一点：`dashboard --host 0.0.0.0` 会静默把 46 个路由（含 POST 触发类）
# 暴露到网络上。这里补一道执行期闸门：非 loopback 客户端必须带 token。
DASHBOARD_TOKEN_ENV = "QUANTBOX_DASHBOARD_TOKEN"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost", "testclient"})


def _is_loopback(request: Request) -> bool:
    client = request.client
    host = (client.host if client else "") or ""
    if host.startswith("::ffff:"):
        host = host.split("::ffff:", 1)[1]
    return host in _LOOPBACK_HOSTS


@app.middleware("http")
async def _require_token_off_loopback(request: Request, call_next):
    import os

    from fastapi.responses import JSONResponse

    if not _is_loopback(request):
        token = os.environ.get(DASHBOARD_TOKEN_ENV) or ""
        presented = (
            request.headers.get("x-quantbox-token")
            or request.query_params.get("token")
            or ""
        )
        if not token or presented != token:
            return JSONResponse(
                status_code=403,
                content={
                    "error": "dashboard_is_loopback_only",
                    "detail": (
                        "non-loopback access requires a matching "
                        f"{DASHBOARD_TOKEN_ENV}; prefer an SSH tunnel"
                    ),
                },
            )
    return await call_next(request)


# 公网只读入口的 App 侧闸门（见 quantbox/web/public_entrance.py）。必须在上面的 token
# 中间件之后注册：Starlette 的 add_middleware 把它插到 user_middleware 第 0 位，于是它是
# 最外层、最先执行。只拦带 X-Quantbox-Public-Entrance 头的请求，不带头的请求行为不变。
app.add_middleware(PublicEntranceGate)


_exchange = None
_price_cache: dict = {"ts": 0.0, "prices": {}}
_kline_cache: dict[str, tuple[float, list]] = {}


def _get_exchange():
    global _exchange
    if _exchange is None:
        _exchange = crypto.make_exchange()
    return _exchange


def _read_jsonl(path: Path, limit: int = 0) -> list[dict]:
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    if limit > 0:
        lines = lines[-limit:]
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def _load_account() -> dict:
    """读取模拟盘账户: 现货和期货文件都存在时取最近修改的。"""
    spot = ROOT / "paper_account.json"
    futures = ROOT / "paper_futures_account.json"
    candidates = [p for p in (spot, futures) if p.exists()]
    if not candidates:
        return {"mode": "spot", "cash": 0.0, "positions": {}, "history": []}
    newest = max(candidates, key=lambda p: p.stat().st_mtime)
    state = json.loads(newest.read_text(encoding="utf-8"))
    state.setdefault("mode", "spot")
    return state


def _live_prices(syms: list[str]) -> dict[str, float]:
    """带30s缓存的最新价, 网络失败时退回旧缓存。"""
    now = time.time()
    cached = _price_cache["prices"]
    if now - _price_cache["ts"] < 30 and all(s in cached for s in syms):
        return cached
    try:
        tickers = _get_exchange().fetch_tickers(syms)
        prices = {s: float(t["last"]) for s, t in tickers.items() if t.get("last")}
        _price_cache.update(ts=now, prices={**cached, **prices})
    except Exception:
        pass
    return _price_cache["prices"]


def _cost_basis(history: list[dict]) -> dict[str, dict]:
    """从成交历史推算每个symbol的平均成本与已实现盈亏(平均成本法)。"""
    book: dict[str, dict] = {}
    for f in history:
        sym = f["symbol"]
        b = book.setdefault(sym, {"qty": 0.0, "avg": 0.0, "realized": 0.0, "commission": 0.0})
        b["commission"] += f.get("commission", 0.0)
        if f["side"] == "buy":
            total = b["avg"] * b["qty"] + f["price"] * f["qty"]
            b["qty"] += f["qty"]
            b["avg"] = total / b["qty"] if b["qty"] > 0 else 0.0
        else:
            b["realized"] += (f["price"] - b["avg"]) * f["qty"] - f.get("commission", 0.0)
            b["qty"] = max(b["qty"] - f["qty"], 0.0)
            if b["qty"] == 0:
                b["avg"] = 0.0
    return book


# ---------------- API ----------------


@app.get("/")
def index(request: Request):
    # index.html 永不缓存: 它持有 ?v= 缓存破坏查询串, 缓存了旧的就拿不到新 JS。
    headers = {"Cache-Control": "no-cache, no-store, must-revalidate"}
    if is_public_request(request.scope["headers"]):
        # 公网入口: 只返回模拟交易页(删掉 full-only 块); 标记出错时失败关闭。
        try:
            html = public_index_html((STATIC_DIR / "index.html").read_text(encoding="utf-8"))
        except ValueError as exc:
            import logging

            logging.getLogger(__name__).error("公网版首页生成失败: %s", exc)
            from fastapi.responses import PlainTextResponse

            return PlainTextResponse("public index unavailable", status_code=500,
                                     headers=headers)
        return HTMLResponse(html, headers=headers)
    return FileResponse(STATIC_DIR / "index.html", headers=headers)


# C0-B: OKX Demo 只读状态端点（5秒缓存，避免高频点击打爆交易所 API）
# ---------------- D3: 个股详情聚合 ----------------
# ---------------- D2: 我的持仓(手动记账 + 止损提醒) ----------------
# 现价 24h 内存缓存, 避免每次刷新都读 parquet
_price_cache_holdings: dict = {"ts": 0.0, "prices": {}}


def _load_holdings() -> list[dict]:
    if not HOLDINGS_PATH.exists():
        return []
    try:
        return json.loads(HOLDINGS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def _save_holdings(data: list[dict]) -> None:
    HOLDINGS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _parse_stop_from_screen(symbol: str) -> float | None:
    """从最新 screen json 该股的 action_note 解析止损参考位(如"跌破1180.50(60日线)")。"""
    try:
        files = sorted(REPORT_DIR.glob("screen_*.json"), reverse=True)
        if not files:
            return None
        rep = json.loads(files[0].read_text(encoding="utf-8"))
        # 在 picks 和各 track rows 里找该股的 action_note
        notes = []
        for p in (rep.get("picks") or []):
            if str(p.get("symbol")) == symbol:
                notes.append(str(p.get("action_note", "")))
        for tr in (rep.get("tracks") or {}).values():
            for r in (tr.get("rows") or []):
                if str(r.get("symbol")) == symbol:
                    notes.append(str(r.get("action_note", "")))
        import re
        for note in notes:
            m = re.search(r"(\d{2,6}\.?\d*)", note)
            if m:
                return float(m.group(1))
    except Exception:  # noqa: BLE001
        pass
    return None


def _get_holding_prices(syms: list[str]) -> dict[str, float]:
    """取持仓股票现价(读日线最后 bar, 24h 缓存)。"""
    now = time.time()
    if now - _price_cache_holdings["ts"] > 86400:
        _price_cache_holdings["prices"] = {}
        _price_cache_holdings["ts"] = now
    cache = _price_cache_holdings["prices"]
    out = {}
    for sym in syms:
        if sym in cache:
            out[sym] = cache[sym]
            continue
        try:
            df = DataStore(DATA_DIR).load(Market.ASHARE, sym, "1d")
            if df is not None and not df.empty:
                px = float(df["close"].iloc[-1])
                cache[sym] = px
                out[sym] = px
        except Exception:  # noqa: BLE001
            pass
    return out


# 搜索接口用的 PIT 快照缓存(symbol+name 全市场名单), 避免每次搜索都读 parquet
_pit_symbols_cache: dict = {"date": None, "rows": []}
# crypto markets 缓存(1 小时), 供搜索按币名匹配
_crypto_markets_cache: dict = {"ts": 0.0, "symbols": []}


def _load_pit_symbols() -> list[dict]:
    """读最新一份 data/pit/spot_*.parquet 取全市场 symbol+name。无 PIT 文件时退化为缓存文件名。"""
    import pandas as _pd
    pit_dir = DATA_DIR / "pit"
    if not pit_dir.exists():
        return []
    files = sorted(pit_dir.glob("spot_*.parquet"))
    if not files:
        return []
    latest = files[-1]
    date_str = latest.stem.replace("spot_", "")
    if _pit_symbols_cache["date"] == date_str and _pit_symbols_cache["rows"]:
        return _pit_symbols_cache["rows"]
    try:
        df = _pd.read_parquet(latest, columns=["symbol", "name"])
        rows = [{"symbol": str(s), "name": str(n)} for s, n in zip(df["symbol"], df["name"]) if str(s).strip()]
        _pit_symbols_cache["date"] = date_str
        _pit_symbols_cache["rows"] = rows
        return rows
    except Exception:  # noqa: BLE001 PIT 读取失败不阻塞搜索
        return []


def _load_crypto_symbols_for_search() -> list[str]:
    """crypto markets 缓存 1 小时, 只返回 /USDT 现货对。失败返回常见兜底。"""
    if time.time() - _crypto_markets_cache["ts"] < 3600 and _crypto_markets_cache["symbols"]:
        return _crypto_markets_cache["symbols"]
    try:
        markets = _get_exchange().load_markets()
        syms = sorted({s for s in markets.keys() if s.endswith("/USDT")})
    except Exception:  # noqa: BLE001
        syms = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "DOGE/USDT", "XRP/USDT", "BNB/USDT"]
    _crypto_markets_cache["ts"] = time.time()
    _crypto_markets_cache["symbols"] = syms
    return syms


# ---------------- 任务中心 ----------------

import os as _os
import subprocess as _sp
import sys as _sys
import threading as _th

TASK_LOG_DIR = LOG_DIR / "tasks"
TASK_HISTORY_PATH = LOG_DIR / "task_history.json"

TASKS: dict[str, dict] = {
    "snapshot-pit": {
        "label": "今日PIT快照",
        "desc": "收盘后拉取全市场点时快照并保存真实可交易池，供无幸存者偏差回测使用",
        "args": ["snapshot-pit"],
        "est_s": 45,
        "hint": "启动器会在确认今天是交易日且15:40后自动跑一次；失败可在这里手动重试",
    },
    "snapshot-events": {
        "label": "今日事件快照",
        "desc": "归档可回溯事件和未来45天解禁安排，记录known_at并并入事件深史",
        "args": ["snapshot-events"],
        "est_s": 180,
        "hint": "自动排在PIT快照之后；任一数据源失败会明确标红，不伪装成功",
    },
    "ashare-recover": {
        "label": "漏采交易日恢复",
        "desc": "仅在下一交易时段开始前，按明确日期补采PIT/事件并运行固定配置观察",
        "args": ["ashare-observe-daily"],
        "est_s": 480,
        "hint": "系统内部恢复任务；禁止把盘中实时行情改标成历史PIT快照",
        "hidden": True,
    },
    "screen": {
        "label": "每日选股",
        "desc": "全市场快照 → 风险过滤 → 事件+技术+ML打分 → 多榜报告(聪明钱[主榜]/预增/ML/技术, 综合榜已退役)",
        "args": ["screen", "--top", "20"],
        "est_s": 420,
        "hint": "建议交易日17:00后跑(日线与事件数据更新完毕)",
    },
    "crypto-radar": {
        "label": "Crypto启动雷达",
        "desc": "受预算公开行情快照 → 固定v1评分 → 不可变雷达报告 → 1/4/24/72h前向结果",
        "args": ["crypto-radar", "run"],
        "est_s": 90,
        "hint": "Dashboard每个UTC小时自动运行并增量结算前向结果；此按钮仅供补跑。不读账户、不启Demo、不下单、不自动搜索阈值",
    },
    "screen-backtest": {
        "label": "选股回测验证（人工研究）",
        "desc": "qlib式验证: Rank IC + 分层收益 + Top10轮动净值 vs 沪深300, 四配置消融对比",
        "args": ["screen-backtest"],
        "est_s": 240,
        "hint": "仅人工研究; 绝不进入任何自动/启动/生产队列, 只能在此手动运行",
        "research_only": True,
    },
    "ml-train": {
        "label": "ML模型重训（人工研究）",
        "desc": "LightGBM 19因子截面排序器, walk-forward样本外评估后保存新模型",
        "args": ["ml-train"],
        "est_s": 120,
        "hint": "仅人工研究; 训练只产 candidate, 不自动晋级/部署, 绝不进自动队列",
        "research_only": True,
    },
    "event-study": {
        "label": "事件权重校准（人工研究）",
        "desc": "用近12个月历史行情实测各事件信号的超额收益, 自动校准选股权重",
        "args": ["event-study"],
        "est_s": 900,
        "hint": "仅人工研究; 会改选股权重, 绝不进自动/生产队列, 只能在此手动运行",
        "research_only": True,
    },
    "data-check": {
        "label": "数据源体检",
        "desc": "跑契约测试(列名/单位断言), 检查每个数据源是否仍正常返回; 不可验证源记为降级/skip",
        "args": ["data-contract-check", "--trigger", "dashboard"],
        "est_s": 60,
        "hint": "每周由独立 systemd timer 运行; 页面按钮仅手动补跑。skip≠通过, 失败的源需要排查",
        "writes_own_history": True,
    },
    "track-record": {
        "label": "榜单追踪",
        "desc": "系统自我审计: 对历史 screen 报告的每期每榜 Top10 算 T+5/T+20 超额收益 vs 沪深300",
        "args": ["track-record"],
        "est_s": 30,
        "hint": "建议每周跑一次; 期数<5 时结论仅供参考",
    },
    "track-outcomes": {
        "label": "刷新前向盯市",
        "desc": "重算不可变前向追踪: 未到期仅显示诊断盯市，到期后才结算T+5/T+20",
        "args": ["track-outcomes"],
        "est_s": 60,
        "hint": "可在发布后手动点一次刷新；盯市不计入独立样本、不参与策略晋级，也不会下单",
    },
    "refresh-industry": {
        "label": "刷新行业映射",
        "desc": "拉取申万一级行业板块成分(约90个板块), 更新 data/industry_map.parquet; 失败用旧文件",
        "args": ["refresh-industry"],
        "est_s": 120,
        "hint": "建议每月跑一次; 行业映射用于榜单行业列和每行业限额",
    },
}

_task_procs: dict[str, dict] = {}  # kind -> {proc, started_at}
_task_lock = _th.Lock()
# 自动运行态: 由 /api/auto-run/check 触发的任务跟踪(供提醒条显示进度)
# {triggered: [kind], done: [kind], failed: [kind]}
_auto_run_state: dict = {"triggered": [], "done": [], "failed": []}

# 每日启动器只自动准备数据，不自动跑选股/回测/ML等研究任务。
_STARTUP_DATA_TASKS = ("snapshot-pit", "snapshot-events")
_STARTUP_DATA_AFTER = _dt_time(15, 40)
_market_day_cache: dict = {"checked_at": 0.0, "date": None}
_startup_queue_lock = _th.Lock()
_startup_queue_state: dict = {"active": False}


def _load_task_history() -> list[dict]:
    from quantbox.production.task_history import load_task_history

    return load_task_history(TASK_HISTORY_PATH)


def _append_task_history(rec: dict) -> None:
    from quantbox.production.task_history import append_task_history

    append_task_history(TASK_HISTORY_PATH, rec)


def _est_seconds(kind: str) -> int:
    """预计耗时: 最近3次成功运行的平均, 无历史用静态默认。"""
    # 用 .get() 防御旧历史记录缺 duration_s 字段（外部持久化 JSON 可能混入不完整记录）
    runs = [
        h.get("duration_s", 0)
        for h in _load_task_history()
        if h.get("kind") == kind and h.get("ok")
    ]
    runs = [r for r in runs if r and r > 0]
    if runs:
        return int(sum(runs[-3:]) / len(runs[-3:]))
    return TASKS[kind]["est_s"]


def _latest_closed_snapshot_date(kind: str) -> str | None:
    """Read the latest audited data date, independent of dashboard task history."""
    from quantbox.data.sync_manifest import sidecar_path

    if kind == "snapshot-pit":
        files = sorted((DATA_DIR / "pit").glob("spot_????????.parquet"), reverse=True)
    elif kind == "snapshot-events":
        files = sorted((DATA_DIR / "events" / "daily").glob("????????.parquet"), reverse=True)
    else:
        return None
    for path in files:
        try:
            spec = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if spec.get("closed") is True and spec.get("audit_passed") is True:
            raw = str(spec.get("date") or "")
            if len(raw) == 8 and raw.isdigit():
                return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
    return None


def _trigger_task(
    kind: str,
    *,
    extra_args: list[str] | None = None,
    history_meta: dict | None = None,
) -> bool:
    """触发一个任务(子进程), 供 tasks_run(手动) 和 auto-run(自动) 复用。

    返回 True=已启动, False=已在运行中(不重复启动)。
    调用方须已校验 kind in TASKS。
    """
    with _task_lock:
        if kind in _task_procs and _task_procs[kind]["proc"].poll() is None:
            return False  # 已在运行
        TASK_LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = TASK_LOG_DIR / f"{kind}.log"
        env = {**_os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "TQDM_DISABLE": "1"}
        fh = open(log_path, "w", encoding="utf-8")  # noqa: SIM115 由waiter线程负责关闭
        cmd = [
            _sys.executable, "-m", "quantbox.cli",
            *TASKS[kind]["args"], *(extra_args or []),
        ]
        proc = _sp.Popen(
            cmd,
            stdout=fh, stderr=_sp.STDOUT, cwd=str(ROOT.resolve()), env=env,
            creationflags=0x08000000 if _os.name == "nt" else 0,  # CREATE_NO_WINDOW
        )
        started = time.time()
        _task_procs[kind] = {"proc": proc, "started_at": started}

        def _wait() -> None:
            code = proc.wait()
            fh.close()
            ok = code == 0
            rec = {
                    "kind": kind,
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started)),
                    "ended_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "duration_s": int(time.time() - started),
                    "ok": ok,
                }
            rec.update(history_meta or {})
            if not TASKS[kind].get("writes_own_history"):
                _append_task_history(rec)
            # 更新自动运行态(若该任务是 auto-run 触发的)
            if kind in _auto_run_state["triggered"] and kind not in _auto_run_state["done"] + _auto_run_state["failed"]:
                (_auto_run_state["done"] if ok else _auto_run_state["failed"]).append(kind)

        _th.Thread(target=_wait, daemon=True).start()
    return True


# S4: lightweight hourly public-data radar scheduler.  This is deliberately
# separate from startup/A-share/research queues: it can only launch the frozen
# crypto-radar command, once per closed UTC hour, and never reads an account.
_crypto_radar_scheduler_stop = _th.Event()
_crypto_radar_scheduler_thread: _th.Thread | None = None
_crypto_radar_scheduler_last_close: str | None = None


def _crypto_radar_due(now: datetime | None = None) -> tuple[bool, str]:
    from quantbox.market.crypto_radar import read_latest_report, signal_bar_close

    current = now or datetime.now().astimezone()
    close = signal_bar_close(current).isoformat().replace("+00:00", "Z")
    try:
        latest = read_latest_report(reports_root=REPORT_DIR)
    except Exception:  # noqa: BLE001 invalid latest gets one bounded repair attempt per process/hour
        return True, close
    latest_close = str((latest or {}).get("signal_bar_close") or "")
    return latest_close < close, close


def _crypto_radar_scheduler_tick(now: datetime | None = None) -> bool:
    global _crypto_radar_scheduler_last_close

    due, close = _crypto_radar_due(now)
    if not due or _crypto_radar_scheduler_last_close == close:
        return False
    # Reserve this hour before spawning so a fast failure cannot cause a
    # minute-by-minute retry storm.  The next UTC hour is probed normally.
    _crypto_radar_scheduler_last_close = close
    return _trigger_task(
        "crypto-radar",
        history_meta={"scheduled": True, "signal_bar_close": close},
    )


def _crypto_radar_scheduler_loop() -> None:
    while not _crypto_radar_scheduler_stop.is_set():
        try:
            _crypto_radar_scheduler_tick()
        except Exception:  # noqa: BLE001 scheduler must not affect dashboard availability
            pass
        _crypto_radar_scheduler_stop.wait(60)


def _start_crypto_radar_scheduler() -> None:
    global _crypto_radar_scheduler_thread

    if _crypto_radar_scheduler_thread is not None and _crypto_radar_scheduler_thread.is_alive():
        return
    _crypto_radar_scheduler_stop.clear()
    _crypto_radar_scheduler_thread = _th.Thread(
        target=_crypto_radar_scheduler_loop,
        name="crypto-radar-scheduler",
        daemon=True,
    )
    _crypto_radar_scheduler_thread.start()


def _stop_crypto_radar_scheduler() -> None:
    global _crypto_radar_scheduler_thread

    _crypto_radar_scheduler_stop.set()
    thread = _crypto_radar_scheduler_thread
    if thread is not None and thread.is_alive():
        thread.join(timeout=2)
    _crypto_radar_scheduler_thread = None


app.router.add_event_handler("startup", _start_crypto_radar_scheduler)
app.router.add_event_handler("shutdown", _stop_crypto_radar_scheduler)


# ---------------- 自动运行(懒人模式: 首次打开面板触发) ----------------

# 研究/训练类任务: 会改策略权重、重训模型或消费评估资源, 绝不允许被 startup/auto/
# production 队列自动触发; 只能在任务中心由人工显式点击运行(见 research_only 标记)。
# 这是 S2 安全边界的单一事实来源: auto_run_check / trigger / queue 都以它做硬过滤。
_RESEARCH_ONLY_TASKS: frozenset[str] = frozenset({
    "screen-backtest", "ml-train", "event-study",
})

# 周期规则: kind -> ("daily"|"weekly"|"monthly"|"quarterly")
# 只列非研究类的固定观察/数据准备任务; 研究任务一律不得出现在此表(契约测试强制)。
_AUTO_RUN_SCHEDULE: dict[str, str] = {
    "screen": "daily",
    "track-record": "daily",
    "refresh-industry": "monthly",
}


def _last_ok_run(kind: str) -> str | None:
    """该 kind 最近一次成功运行的 started_at(YYYY-MM-DD ...), 无则 None。"""
    for h in reversed(_load_task_history()):
        if h.get("kind") == kind and h.get("ok"):
            return h.get("started_at")
    return None


def _is_due(period: str, last_ok: str | None) -> bool:
    """按周期规则判断今天是否该跑。last_ok=None 视为从未跑过(该跑)。

    - daily: 今天没跑过
    - weekly: 本周(周一起)没跑过
    - monthly: 本月没跑过
    - quarterly: 本季度没跑过
    """
    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    if last_ok is None:
        return True
    last_date = last_ok[:10]  # YYYY-MM-DD
    if period == "daily":
        return last_date < today
    if period == "weekly":
        # 本周一的日期
        monday = (now - _td(days=now.weekday())).strftime("%Y-%m-%d")
        return last_date < monday
    if period == "monthly":
        month_start = now.strftime("%Y-%m-01")
        return last_date < month_start
    if period == "quarterly":
        q_month = ((now.month - 1) // 3) * 3 + 1  # 季度首月(1/4/7/10)
        q_start = f"{now.year}-{q_month:02d}-01"
        return last_date < q_start
    return False


def _latest_market_date_cached(*, max_age_s: int = 600) -> str | None:
    """用沪深300最新交易日确认今天是否开市；短缓存避免页面轮询反复打新浪。"""
    now_ts = time.time()
    if now_ts - float(_market_day_cache.get("checked_at") or 0.0) < max_age_s:
        return _market_day_cache.get("date")
    from quantbox.data import ashare

    try:
        frame = ashare.fetch_index_daily("sh000300", bars=5)
        latest = str(frame.index[-1].date()) if frame is not None and not frame.empty else None
    except Exception:  # noqa: BLE001 数据源临时失败时宁可不跑，也不把非交易日误判成交易日
        latest = None
    _market_day_cache.update({"checked_at": now_ts, "date": latest})
    return latest


_RECOVERY_CUTOFF = _dt_time(9, 15)


def _observation_recovery_state(
    now: datetime,
    *,
    status_payload: dict | None = None,
    backlog_rows: list[dict] | None = None,
    readiness_fn=None,
) -> dict | None:
    """Describe a persisted missed observation without ever relabelling live quotes.

    A failed prior session is recoverable only before 09:15 and only when an
    independent close source says that exact date is still the latest close.
    """
    from quantbox.production.ashare_observer import observation_backlog

    if status_payload is None:
        from quantbox.web.observer_status import ashare_observation_status

        status_payload = ashare_observation_status()
    rows = observation_backlog() if backlog_rows is None else backlog_rows
    if not rows:
        run = (status_payload or {}).get("run") or {}
        latest = (status_payload or {}).get("latest_observation") or {}
        run_date = str(run.get("report_date") or "")
        latest_date = str(latest.get("report_date") or "")
        if run.get("status") == "failed" and run_date and latest_date < run_date:
            rows = [{
                "date": run_date,
                "stage": run.get("stage"),
                "reason": run.get("reason"),
                "last_attempt_at": run.get("ended_at"),
            }]
    valid = [row for row in rows if isinstance(row, dict) and row.get("date")]
    if not valid:
        return None
    target_row = max(valid, key=lambda row: str(row["date"]))
    target = str(target_row["date"])
    today = now.strftime("%Y-%m-%d")
    running = (
        "ashare-recover" in _task_procs
        and _task_procs["ashare-recover"]["proc"].poll() is None
    )
    window_open = (
        (target < today and now.time() < _RECOVERY_CUTOFF)
        or (target == today and now.time() >= _STARTUP_DATA_AFTER)
    )
    result = {
        "target_date": target,
        "pending_dates": sorted(str(row["date"]) for row in valid),
        "pending_count": len(valid),
        "failure_stage": target_row.get("stage"),
        "failure_reason": target_row.get("reason"),
        "window_open": window_open,
        "cutoff": _RECOVERY_CUTOFF.strftime("%H:%M"),
        "running": running,
        "eligible": False,
        "readiness": None,
        "preempts_startup": False,
        "disposition": "waiting_for_safe_window",
    }
    if running:
        result["preempts_startup"] = True
        result["disposition"] = "recovery_running"
        return result
    if not window_open:
        result["disposition"] = "audit_only_window_closed"
        return result
    if readiness_fn is None:
        from quantbox.data import ashare

        readiness_fn = ashare.ashare_market_readiness
    try:
        readiness = readiness_fn(target)
    except Exception as exc:  # noqa: BLE001 fail closed; UI still exposes the missed date
        readiness = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
    result["readiness"] = readiness
    result["eligible"] = (
        readiness.get("status") == "ready"
        and readiness.get("market_date") == target
    )
    result["preempts_startup"] = bool(result["eligible"])
    if result["eligible"]:
        result["disposition"] = "recoverable_now"
    elif readiness.get("status") == "ready" and readiness.get("market_date") != target:
        result["disposition"] = "audit_only_market_advanced"
    else:
        result["disposition"] = "waiting_for_readiness"
    return result


def _startup_data_decision(now: datetime, latest_market_date: str | None) -> dict:
    """纯判定：仅交易日收盘后，把今天尚未成功的数据快照列为 due。"""
    today = now.strftime("%Y-%m-%d")
    running = [
        kind for kind in _STARTUP_DATA_TASKS
        if kind in _task_procs and _task_procs[kind]["proc"].poll() is None
    ]
    due = []
    for kind in _STARTUP_DATA_TASKS:
        if kind in running:
            continue
        last_ok = _last_ok_run(kind)
        if last_ok is None or last_ok[:10] < today:
            due.append({
                "kind": kind,
                "label": TASKS[kind]["label"],
                "est_s": _est_seconds(kind),
                "last_ok": last_ok,
            })
    if now.weekday() >= 5:
        return {"eligible": False, "reason": "weekend", "due": due, "running": running}
    if now.time() < _STARTUP_DATA_AFTER:
        return {
            "eligible": False,
            "reason": "before_close",
            "after": _STARTUP_DATA_AFTER.strftime("%H:%M"),
            "due": due,
            "running": running,
        }
    if latest_market_date is None:
        return {
            "eligible": False,
            "reason": "market_calendar_unavailable",
            "due": due,
            "running": running,
        }
    if latest_market_date != today:
        return {
            "eligible": False,
            "reason": "non_trading_day",
            "market_date": latest_market_date,
            "due": due,
            "running": running,
        }
    return {
        "eligible": True,
        "reason": "due" if due else "complete",
        "market_date": latest_market_date,
        "due": due,
        "running": running,
    }


# 自动运行的执行顺序(串行执行的优先级): 先跑快的数据准备(行业映射), 再跑主输出(screen),
# 然后是依赖 screen 历史的轻任务(track-record), 最后才是重的验证/训练任务。
# 未列入此表的到期任务按原顺序排在最后。
_AUTO_RUN_PRIORITY = [
    "refresh-industry", "screen", "track-record", "data-check",
]


def _run_auto_queue(ordered: list[str]) -> None:
    """串行执行 auto-run 到期任务: 一个跑完再启下一个。

    关键: 多个数据密集任务(screen/screen-backtest/event-study 都猛拉 akshare/东财)
    并发启动会把本就不稳的数据源+代理打爆, 导致 screen 拉全市场快照失败。
    串行执行让每个任务独占数据源, 之间留缓冲释放连接。
    """
    for kind in ordered:
        # 纵深防御: 即使有人绕过 trigger 直接塞队列, 研究/训练任务也拒绝执行。
        if kind in _RESEARCH_ONLY_TASKS or TASKS.get(kind, {}).get("research_only"):
            continue
        _trigger_task(kind)  # 已在运行则返回 False, 下面仍等待其结束
        info = _task_procs.get(kind)
        if info is not None:
            try:
                info["proc"].wait()
            except Exception:  # noqa: BLE001 进程异常不应中断队列
                pass
        time.sleep(3)  # 给数据源/代理连接释放的缓冲


def _run_startup_queue(ordered: list[str]) -> None:
    """运行每日数据队列并可靠释放单实例占位。"""
    try:
        _run_auto_queue(ordered)
    finally:
        with _startup_queue_lock:
            _startup_queue_state["active"] = False


# ---------------- AI复核 ----------------

import re as _re
import threading as _threading

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# ---------------- crypto 域路由（已拆到 quantbox/web/routers/crypto.py）
#
# 再导出这些名字是**必须的**, 不是风格问题: smoke.py 与多个测试按 `web.X` 直接调用
# 处理函数(routes 就是普通函数, 这是本项目刻意的"去框架税"约定), 还有测试直接改
# `web._perp_status_cache` 这类状态。再导出保证拿到的是同一个对象。
from quantbox.web.routers.crypto import (  # noqa: E402,F401 - 兼容 web.X 直接访问
    router as _crypto_router,
    crypto_data_maturity_api,
    crypto_experiment_lab_api,
    crypto_market_structure_api,
    crypto_radar_api,
    crypto_radar_forward_analysis_api,
    crypto_radar_forward_api,
    crypto_radar_replay_research_api,
    paper_trading_api,
    perp_demo_status_api,
    _PERP_STATUS_CACHE_TTL,
    _perp_status_cache,
)

app.include_router(_crypto_router)

# ---------------- ai 域路由（已拆到 quantbox/web/routers/ai.py）
#
# 再导出这些名字是**必须的**, 不是风格问题: smoke.py 与多个测试按 `web.X` 直接调用
# 处理函数(routes 就是普通函数, 这是本项目刻意的"去框架税"约定), 也有测试直接读改
# 模块级状态。再导出保证拿到的是同一个对象。
from quantbox.web.routers.ai import (  # noqa: E402,F401 - 兼容 web.X 直接访问
    router as _ai_router,
    ai_config_get,
    ai_config_post,
    ai_models,
    ai_review_content,
    ai_reviews,
    ai_run,
    _AI_NAME_RE,
    _ai_lock,
)

app.include_router(_ai_router)

# ---------------- portfolio 域路由（已拆到 quantbox/web/routers/portfolio.py）
#
# 再导出这些名字是**必须的**, 不是风格问题: smoke.py 与多个测试按 `web.X` 直接调用
# 处理函数(routes 就是普通函数, 这是本项目刻意的"去框架税"约定), 也有测试直接读改
# 模块级状态。再导出保证拿到的是同一个对象。
from quantbox.web.routers.portfolio import (  # noqa: E402,F401 - 兼容 web.X 直接访问
    router as _portfolio_router,
    backtest_detail,
    backtests,
    equity_curve,
    summary,
    track_record,
    trades,
    _summary_futures,
    _summary_spot,
)

app.include_router(_portfolio_router)

# ---------------- governance 域路由（已拆到 quantbox/web/routers/governance.py）
#
# 再导出这些名字是**必须的**, 不是风格问题: smoke.py 与多个测试按 `web.X` 直接调用
# 处理函数(routes 就是普通函数, 这是本项目刻意的"去框架税"约定), 也有测试直接读改
# 模块级状态。再导出保证拿到的是同一个对象。
from quantbox.web.routers.governance import (  # noqa: E402,F401 - 兼容 web.X 直接访问
    router as _governance_router,
    backlog_history,
    dashboard_summary,
    data_contract_schedule,
    health,
    public_data_status_api,
)

app.include_router(_governance_router)

# ---------------- ashare 域路由（已拆到 quantbox/web/routers/ashare.py）
#
# 再导出这些名字是**必须的**, 不是风格问题: smoke.py 与多个测试按 `web.X` 直接调用
# 处理函数(routes 就是普通函数, 这是本项目刻意的"去框架税"约定), 也有测试直接读改
# 模块级状态。再导出保证拿到的是同一个对象。
from quantbox.web.routers.ashare import (  # noqa: E402,F401 - 兼容 web.X 直接访问
    router as _ashare_router,
    ashare_observation_api,
    ashare_track_outcomes_api,
    etf_paper_api,
    events,
    holdings_delete,
    holdings_get,
    holdings_post,
    kline,
    ml_ic_history,
    screen_by_date,
    screens,
    stock_detail,
    symbols,
    symbols_search,
)

app.include_router(_ashare_router)

# ---------------- tasks 域路由（已拆到 quantbox/web/routers/tasks.py）
#
# 再导出这些名字是**必须的**, 不是风格问题: smoke.py 与多个测试按 `web.X` 直接调用
# 处理函数(routes 就是普通函数, 这是本项目刻意的"去框架税"约定), 也有测试直接读改
# 模块级状态。再导出保证拿到的是同一个对象。
from quantbox.web.routers.tasks import (  # noqa: E402,F401 - 兼容 web.X 直接访问
    router as _tasks_router,
    auto_run_check,
    auto_run_status,
    auto_run_trigger,
    startup_data_check,
    startup_data_trigger,
    task_stream,
    tasks_history,
    tasks_log,
    tasks_run,
    tasks_status,
)

app.include_router(_tasks_router)

# ---------------- ui 域路由（quantbox/web/routers/ui.py：背景壁纸）
#
# 再导出这些名字是**必须的**, 不是风格问题: 测试按 `web.X` 直接调用处理函数
# (routes 就是普通函数, 这是本项目刻意的"去框架税"约定)。壁纸端点联网并写盘, 不进 smoke。
from quantbox.web.routers.ui import (  # noqa: E402,F401 - 兼容 web.X 直接访问
    router as _ui_router,
    wallpaper_api,
)

app.include_router(_ui_router)