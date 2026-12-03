"""A 股观察 / 持仓 / 选股 / 行情查询端点。

从 quantbox/web/app.py 拆出。这里**只搬迁**：路径、方法、选项、返回结构全不变。

## 为什么一个 helper 都没随迁

本域的 helper 互相咬得很紧，而且好几个是 monkeypatch 目标或已被**搬走的其它域**
通过函数内导入引用：

- `_price_cache_holdings` 被留在 app.py 的 `_get_holding_prices` 读写；
- `_get_holding_prices`、`HOLDINGS_PATH` 是 `tests/test_web_contracts.py` 的 patch 目标；
- `_load_account`、`_read_jsonl` 已被 `routers/portfolio.py` 通过函数内导入使用；
- `_get_exchange` 被 `_live_prices`（app.py）使用。

任何一个搬走都会让某处的 `monkeypatch.setattr(web, ...)` 打在幻影上——测试会因为错误的
原因通过。所以本模块只搬**路由函数本体**（约 380 行），helper 全留 app.py，
由处理函数体内 `from quantbox.web.app import ...` 取用（函数内 from-import 每次调用
重新读属性，patch 仍生效，也不产生模块级循环导入）。

## 注意

`stock_detail` 会通过 `call_with_timeout` 现查 akshare（增减持/业绩预告/解禁），
是**联网**路径，各部分独立降级；`tests/test_web_contracts.py` 里对它的测试把
`call_with_timeout` 打桩成必定失败，断言的正是这个降级契约。
"""

from __future__ import annotations

import json
import time

from fastapi import APIRouter, HTTPException

from quantbox.core.models import Market
from quantbox.data.store import DataStore
from quantbox.paths import DATA_DIR

router = APIRouter()

@router.get("/api/events")
def events(limit: int = 300, kind: str = ""):
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import LOG_DIR, _read_jsonl

    rows = _read_jsonl(LOG_DIR / "events.jsonl", limit=2000)
    if kind:
        rows = [r for r in rows if r.get("kind") == kind]
    return list(reversed(rows[-limit:]))

@router.get("/api/ashare-observation")
def ashare_observation_api():
    """A股固定配置观察流水线状态: 最近运行 + 最新已发布观察; 只读、失败关闭。"""
    from quantbox.web.observer_status import ashare_observation_status

    return ashare_observation_status()

@router.get("/api/ashare-track-outcomes")
def ashare_track_outcomes_api():
    """A股 T+5/T+20 前向追踪 outcome 状态: pending/matured 计数 + 按 track 覆盖率/胜率; 只读、失败关闭。

    只读取 reports/automation/outcomes/ 下的不可变 artifact 与 track_record.json 聚合,
    不重算、不读账户、不下单。少样本(<5)时统计字段为 null, 不下'有效/无效'结论。
    """
    from quantbox.web.track_outcomes import ashare_track_outcomes_status

    return ashare_track_outcomes_status()


@router.get("/api/etf-paper")
def etf_paper_api():
    """A股跨资产场内 ETF 前向纸面追踪状态（只读、哈希链 fail-closed、零下单）。"""
    from quantbox.research.etf_paper import paper_status

    return paper_status()

@router.get("/api/stock-detail")
def stock_detail(symbol: str):
    """个股详情聚合: 事件时间线 + 入选历史 + 近7日新闻。各部分独立降级。

    K线前端复用 /api/kline, 这里不重复返回。
    """
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    sym = symbol.strip()
    out: dict = {"symbol": sym, "events": [], "picks_history": [], "news": []}

    # 1. 入选历史: 遍历 screen_*.json 找该股
    try:
        for f in sorted(REPORT_DIR.glob("screen_*.json"), reverse=True):
            try:
                rep = json.loads(f.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                continue
            date = rep.get("date", f.stem.replace("screen_", ""))
            # 在 picks 和各 track rows 里找
            found_in: list[dict] = []
            for p in (rep.get("picks") or []):
                if str(p.get("symbol")) == sym:
                    found_in.append({"track": "picks(主榜)", "score": p.get("score"),
                                     "action": p.get("action"), "event_tags": p.get("event_tags", "")})
            for tkey, tr in (rep.get("tracks") or {}).items():
                for r in (tr.get("rows") or []):
                    if str(r.get("symbol")) == sym:
                        found_in.append({"track": tkey, "score": r.get("score"),
                                         "action": r.get("action"), "detail": r.get("detail", "")})
            if found_in:
                out["picks_history"].append({"date": date, "entries": found_in})
    except Exception:  # noqa: BLE001
        pass

    # 2. 事件时间线: 从最新 screen 的 radar 找该股事件标签
    try:
        files = sorted(REPORT_DIR.glob("screen_*.json"), reverse=True)
        if files:
            rep = json.loads(files[0].read_text(encoding="utf-8"))
            # radar 的各 section rows 里找该股
            for sec in (rep.get("radar") or {}).get("sections", []):
                for r in (sec.get("rows") or []):
                    if str(r.get("symbol")) == sym:
                        out["events"].append({
                            "source": sec.get("title", ""),
                            "tag": str(r.get("detail") or r.get("tag") or ""),
                            "date": rep.get("date", ""),
                        })
    except Exception:  # noqa: BLE001
        pass

    # 3. 现查个股事件(带超时, 失败只显示榜单已有标签)
    try:
        from quantbox.data._util import call_with_timeout as _cwt
        from quantbox.data.events import holder_changes, earnings_forecast, restricted_release
        from quantbox.config import get_config
        _cfg = get_config().data_source
        norm = sym.zfill(6)

        def _fetch_events():
            out_events = []
            # 增减持
            try:
                df = holder_changes(days=45)
                if df is not None and not df.empty:
                    for _, r in df[df["symbol"] == norm].iterrows():
                        out_events.append({"source": "股东增减持", "tag": f'{r.get("direction","")} {r.get("ratio_float",0):.2f}%',
                                           "date": str(r.get("notice_date",""))[:10]})
            except Exception:  # noqa: BLE001
                pass
            # 业绩预告
            try:
                df = earnings_forecast(days=45)
                if df is not None and not df.empty:
                    for _, r in df[df["symbol"] == norm].iterrows():
                        out_events.append({"source": "业绩预告", "tag": f'{r.get("ftype","")} {r.get("change_pct",0):+.0f}%',
                                           "date": str(r.get("notice_date",""))[:10]})
            except Exception:  # noqa: BLE001
                pass
            # 解禁
            try:
                df = restricted_release(days_ahead=45)
                if df is not None and not df.empty:
                    for _, r in df[df["symbol"] == norm].iterrows():
                        out_events.append({"source": "解禁", "tag": f'解禁 {r.get("ratio_float",0):.1f}%',
                                           "date": str(r.get("release_date",""))[:10]})
            except Exception:  # noqa: BLE001
                pass
            return out_events

        live_events = _cwt(_fetch_events, timeout=20)
        if live_events:
            out["events"].extend(live_events)
    except Exception:  # noqa: BLE001 现查失败不阻塞
        pass

    # 4. 近7日新闻
    try:
        from quantbox.data.news import stock_news
        df = stock_news(sym, limit=7)
        if df is not None and not df.empty:
            out["news"] = [
                {"dt": str(r.get("dt", ""))[:10], "title": str(r.get("title", "")),
                 "source": str(r.get("source", ""))}
                for _, r in df.head(7).iterrows()
            ]
    except Exception:  # noqa: BLE001 新闻失败隐藏
        pass

    return out

@router.get("/api/holdings")
def holdings_get():
    """读取持仓列表, 附现价/浮盈%/距止损%。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _get_holding_prices, _load_holdings, datetime

    items = _load_holdings()
    syms = [h["symbol"] for h in items]
    prices = _get_holding_prices(syms) if syms else {}
    today = datetime.now().strftime("%Y-%m-%d")
    broken_stops = 0
    for h in items:
        px = prices.get(h["symbol"])
        h["current_price"] = px
        buy = h.get("buy_price")
        qty = h.get("qty")
        if px and buy and buy > 0 and qty:
            h["value"] = round(px * qty, 2)
            h["upnl"] = round((px - buy) * qty, 2)
            h["upnl_pct"] = round((px / buy - 1), 4)
        stop = h.get("stop_price")
        if px and stop and stop > 0:
            dist = (px - stop) / stop
            h["dist_to_stop"] = round(dist, 4)
            if px <= stop:
                broken_stops += 1
        # 持有天数
        buy_date = h.get("buy_date")
        if buy_date:
            try:
                from datetime import datetime as _dt
                h["hold_days"] = (_dt.strptime(today, "%Y-%m-%d") - _dt.strptime(buy_date, "%Y-%m-%d")).days
            except Exception:  # noqa: BLE001
                h["hold_days"] = None
    return {"holdings": items, "broken_stops": broken_stops}

@router.post("/api/holdings")
def holdings_post(payload: dict):
    """添加持仓。止损价未提供时从最新 screen 的 action_note 解析。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _load_holdings, _parse_stop_from_screen, _price_cache_holdings, _save_holdings, datetime

    symbol = str(payload.get("symbol") or "").strip()
    if not symbol:
        raise HTTPException(400, "symbol 不能为空")
    name = str(payload.get("name") or "").strip()
    buy_price = float(payload.get("buy_price") or 0)
    qty = float(payload.get("qty") or 0)
    if buy_price <= 0 or qty <= 0:
        raise HTTPException(400, "买入价和数量必须 >0")
    stop_price = payload.get("stop_price")
    stop_price = float(stop_price) if stop_price else _parse_stop_from_screen(symbol)
    item = {
        "symbol": symbol,
        "name": name,
        "buy_price": buy_price,
        "qty": qty,
        "buy_date": str(payload.get("buy_date") or datetime.now().strftime("%Y-%m-%d")),
        "stop_price": stop_price if stop_price else None,
        "note": str(payload.get("note") or ""),
    }
    items = _load_holdings()
    items.append(item)
    _save_holdings(items)
    # 清现价缓存让下次 get 重取
    _price_cache_holdings["prices"] = {}
    return {"ok": True, "holding": item}

@router.delete("/api/holdings")
def holdings_delete(payload: dict):
    """删除持仓(按 symbol + buy_date 唯一定位)。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _load_holdings, _price_cache_holdings, _save_holdings

    symbol = str(payload.get("symbol") or "")
    buy_date = str(payload.get("buy_date") or "")
    items = _load_holdings()
    before = len(items)
    items = [h for h in items if not (h["symbol"] == symbol and h.get("buy_date") == buy_date)]
    _save_holdings(items)
    _price_cache_holdings["prices"] = {}
    return {"ok": True, "removed": before - len(items)}

@router.get("/api/ml-ic-history")
def ml_ic_history():
    """B9: ML 模型 RankIC 衰减历史(读 reports/ml_ic_history.csv)。

    返回 {dates, ics, ns, suggest_retrain}。
    suggest_retrain = 最近4期 IC 全 <0(建议重训)。
    无文件返回空结构。
    """
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    p = REPORT_DIR / "ml_ic_history.csv"
    if not p.exists():
        return {"dates": [], "ics": [], "ns": [], "suggest_retrain": False}
    try:
        import pandas as _pd
        df = _pd.read_csv(p)
        if "date" not in df.columns or "rank_ic" not in df.columns:
            return {"dates": [], "ics": [], "ns": [], "suggest_retrain": False}
        df = df.sort_values("date")
        ics = [float(x) if _pd.notna(x) else None for x in df["rank_ic"]]
        last4 = [x for x in ics[-4:] if x is not None]
        suggest = len(last4) == 4 and all(x < 0 for x in last4)
        return {
            "dates": [str(x) for x in df["date"]],
            "ics": ics,
            "ns": [int(x) if _pd.notna(x) else 0 for x in df.get("n", [0] * len(df))],
            "suggest_retrain": bool(suggest),
        }
    except Exception:
        return {"dates": [], "ics": [], "ns": [], "suggest_retrain": False}

@router.get("/api/symbols")
def symbols():
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _load_account

    store_dir = DATA_DIR
    crypto_syms = set()
    ashare_syms = set()
    crypto_dir = store_dir / "crypto"
    if crypto_dir.exists():
        for f in crypto_dir.glob("*.parquet"):
            sym = f.stem.rsplit("_", 1)[0].replace("_", "/")
            crypto_syms.add(sym)
    ashare_dir = store_dir / "ashare"
    if ashare_dir.exists():
        for f in ashare_dir.glob("*.parquet"):
            ashare_syms.add(f.stem.rsplit("_", 1)[0])
    crypto_syms.update(_load_account().get("positions", {}).keys())
    crypto_syms.update(["BTC/USDT", "ETH/USDT", "SOL/USDT"])
    return {"crypto": sorted(crypto_syms), "ashare": sorted(ashare_syms)}

@router.get("/api/symbols/search")
def symbols_search(market: str, q: str):
    """按代码前缀或名称子串匹配返回前 20 条 {symbol, name}。market=ashare 用 PIT 快照, crypto 用 exchange.markets(1h 缓存)。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _load_crypto_symbols_for_search, _load_pit_symbols

    q = (q or "").strip().upper()
    if len(q) < 2:
        return {"results": []}
    out: list[dict] = []
    if market == "ashare":
        rows = _load_pit_symbols()
        if not rows:
            # 退化为本地缓存文件名
            ashare_dir = DATA_DIR / "ashare"
            if ashare_dir.exists():
                seen = set()
                for f in ashare_dir.glob("*.parquet"):
                    sym = f.stem.rsplit("_", 1)[0]
                    if sym.startswith(q) and sym not in seen:
                        out.append({"symbol": sym, "name": ""})
                        seen.add(sym)
                    if len(out) >= 20:
                        break
        else:
            for r in rows:
                sym = r["symbol"]
                name = r.get("name", "")
                if sym.startswith(q) or q in name.upper():
                    out.append({"symbol": sym, "name": name})
                    if len(out) >= 20:
                        break
    elif market == "crypto":
        syms = _load_crypto_symbols_for_search()
        for s in syms:
            base = s.replace("/USDT", "")
            if q in s.upper() or q in base.upper():
                out.append({"symbol": s, "name": base})
                if len(out) >= 20:
                    break
    else:
        raise HTTPException(400, "market必须是crypto或ashare")
    return {"results": out}

@router.get("/api/kline")
def kline(market: str, symbol: str, timeframe: str = "15m", bars: int = 300):
    """K线 + 成交标记。crypto实时拉取(60s缓存), ashare读本地parquet(无缓存或过期则现场拉取)。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _get_exchange, _kline_cache, _load_account

    key = f"{market}|{symbol}|{timeframe}"
    now = time.time()
    last_dt: str | None = None
    stale = False

    if market == "crypto":
        cached = _kline_cache.get(key)
        if cached and now - cached[0] < 60:
            rows = cached[1]
        else:
            try:
                raw = _get_exchange().fetch_ohlcv(symbol, timeframe=timeframe, limit=min(bars, 300))
            except Exception as exc:
                raise HTTPException(502, f"行情拉取失败: {exc}")
            rows = [
                {
                    "dt": time.strftime("%Y-%m-%d %H:%M", time.gmtime(r[0] / 1000)),
                    "open": r[1], "high": r[2], "low": r[3], "close": r[4], "volume": r[5],
                }
                for r in raw
            ]
            _kline_cache[key] = (now, rows)
    elif market == "ashare":
        store = DataStore(DATA_DIR)
        df = store.load(Market.ASHARE, symbol, "1d")
        # 缓存 miss 或过期(最后一根 bar 距今 > 4 天)时现场拉取
        need_fetch = df is None or df.empty
        if not need_fetch:
            from datetime import datetime as _dt, timedelta as _td
            try:
                last_bar = df.index[-1]
                # parquet 索引可能是 Timestamp 或字符串, 统一转成日期比较
                last_date = _dt.strptime(str(last_bar)[:10], "%Y-%m-%d").date()
                if (_dt.now().date() - last_date).days > 4:
                    need_fetch = True
                    stale = True  # 拉取前先标记, 失败时仍能返回旧缓存
            except Exception:  # noqa: BLE001 日期解析失败不阻塞展示
                pass
        if need_fetch:
            from datetime import datetime as _dt, timedelta as _td
            from quantbox.data._util import call_with_timeout as _cwt
            from quantbox.config import get_config as _get_cfg
            try:
                fresh = _cwt(
                    store.update, Market.ASHARE, symbol, "1d",
                    start=_dt.now() - _td(days=500),
                    timeout=_get_cfg().data_source.web_kline_fetch_timeout_s,
                )
                if fresh is not None and not fresh.empty:
                    df = fresh
                    stale = False
            except Exception:  # noqa: BLE001 数据源失败: 有旧缓存则降级返回, 无则 404
                if df is None or df.empty:
                    raise HTTPException(504, f"数据源暂不可用, 稍后重试: {symbol}")
                stale = True
        if df is None or df.empty:
            raise HTTPException(404, f"{symbol} 无本地数据, 且数据源暂不可用")
        last_dt = str(df.index[-1])[:10]
        df = df.tail(bars)
        rows = [
            {
                "dt": idx.strftime("%Y-%m-%d"),
                "open": float(r["open"]), "high": float(r["high"]),
                "low": float(r["low"]), "close": float(r["close"]),
                "volume": float(r["volume"]),
            }
            for idx, r in df.iterrows()
        ]
    else:
        raise HTTPException(400, "market必须是crypto或ashare")

    fills = [
        {"dt": f["dt"], "side": f["side"], "price": f["price"], "qty": f["qty"], "note": f.get("note", "")}
        for f in _load_account().get("history", [])
        if f["symbol"] == symbol
    ]
    return {"bars": rows, "fills": fills, "last_dt": last_dt, "stale": stale}

@router.get("/api/screens")
def screens():
    """A股选股历史报告列表 + 最新一期内容。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    files = sorted(REPORT_DIR.glob("screen_*.json"), reverse=True)
    if not files:
        return {"dates": [], "latest": None}
    latest = json.loads(files[0].read_text(encoding="utf-8"))
    return {"dates": [f.stem.replace("screen_", "") for f in files], "latest": latest}

@router.get("/api/screen/{date}")
def screen_by_date(date: str):
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    p = REPORT_DIR / f"screen_{date}.json"
    if not p.exists():
        raise HTTPException(404, "该日期无选股报告")
    return json.loads(p.read_text(encoding="utf-8"))
