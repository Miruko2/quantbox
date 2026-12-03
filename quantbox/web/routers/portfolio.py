"""账户 / 权益 / 回测结果面板端点。

从 quantbox/web/app.py 拆出。这里**只搬迁**：路径、方法、返回结构全不变。

`_summary_spot` / `_summary_futures` 随迁——只被本域使用。

`_load_account`、`_read_jsonl`、`_cost_basis`、`_live_prices`、`LOG_DIR`、`REPORT_DIR`
**不搬**：它们被其它域共用（`_load_account` 还被 `kline`/`symbols` 用，`_read_jsonl`
还被 `events` 用），且是 monkeypatch 目标。处理函数体内
`from quantbox.web.app import ...`——函数内的 from-import 每次调用重新读属性，
monkeypatch 依然生效，也不产生模块级循环导入。

注意 `summary()` 经 `_summary_spot` → `_live_prices` 会**拉实时价（联网）**，
有持仓时才触发；`tests/test_web_contracts.py` 因此不直接冒烟它。
"""

from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException

router = APIRouter()

@router.get("/api/summary")
def summary():
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _load_account

    account = _load_account()
    if account.get("mode") == "futures":
        return _summary_futures(account)
    return _summary_spot(account)

def _summary_spot(account: dict) -> dict:
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _cost_basis, _live_prices

    positions_raw = account.get("positions", {})
    history = account.get("history", [])
    basis = _cost_basis(history)

    prices = _live_prices(list(positions_raw)) if positions_raw else {}
    positions = []
    market_value = 0.0
    unrealized = 0.0
    for sym, qty in positions_raw.items():
        px = prices.get(sym, 0.0)
        avg = basis.get(sym, {}).get("avg", 0.0)
        value = qty * px
        upnl = (px - avg) * qty if avg > 0 and px > 0 else 0.0
        market_value += value
        unrealized += upnl
        positions.append(
            {
                "symbol": sym,
                "qty": qty,
                "avg_cost": avg,
                "price": px,
                "value": value,
                "upnl": upnl,
                "upnl_pct": (px / avg - 1) if avg > 0 and px > 0 else 0.0,
            }
        )

    realized = sum(b["realized"] for b in basis.values())
    commission = sum(b["commission"] for b in basis.values())
    cash = account.get("cash", 0.0)
    return {
        "mode": "spot",
        "cash": cash,
        "market_value": market_value,
        "equity": cash + market_value,
        "unrealized_pnl": unrealized,
        "realized_pnl": realized,
        "total_commission": commission,
        "positions": sorted(positions, key=lambda p: -p["value"]),
        "trade_count": len(history),
    }

def _summary_futures(account: dict) -> dict:
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _live_prices

    positions_raw = account.get("positions", {})
    history = account.get("history", [])
    cash = account.get("cash", 0.0)

    prices = _live_prices(list(positions_raw)) if positions_raw else {}
    positions = []
    margin_total = 0.0
    unrealized = 0.0
    for sym, p in positions_raw.items():
        qty, entry, margin = float(p["qty"]), float(p["entry"]), float(p["margin"])
        px = prices.get(sym, entry)
        upnl = (px - entry) * qty
        margin_total += margin
        unrealized += upnl
        positions.append(
            {
                "symbol": sym,
                "side": "long" if qty > 0 else "short",
                "qty": abs(qty),
                "avg_cost": entry,
                "price": px,
                "notional": abs(qty) * px,
                "margin": margin,
                "value": margin + upnl,
                "upnl": upnl,
                "upnl_pct": (upnl / margin) if margin > 0 else 0.0,
            }
        )

    commission = sum(h.get("commission", 0.0) for h in history)
    return {
        "mode": "futures",
        "leverage": account.get("leverage", 0),
        "cash": cash,
        "market_value": margin_total + unrealized,
        "equity": cash + margin_total + unrealized,
        "unrealized_pnl": unrealized,
        "realized_pnl": account.get("realized_pnl", 0.0),
        "total_commission": commission,
        "total_funding": account.get("total_funding", 0.0),
        "liquidations": account.get("liquidation_count", 0),
        "positions": sorted(positions, key=lambda p: -p["notional"]),
        "trade_count": len(history),
    }

@router.get("/api/equity")
def equity_curve():
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import LOG_DIR, _read_jsonl

    rows = _read_jsonl(LOG_DIR / "equity.jsonl")
    return [{"ts": r["ts"], "equity": r["equity"], "cash": r["cash"]} for r in rows]

@router.get("/api/trades")
def trades(limit: int = 200):
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import _load_account

    history = _load_account().get("history", [])
    return list(reversed(history[-limit:]))

@router.get("/api/track-record")
def track_record():
    """榜单追踪结果(只读 reports/track_record.json)。无文件返回 null。"""
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    p = REPORT_DIR / "track_record.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None

@router.get("/api/backtests")
def backtests():
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    metas = []
    for f in sorted(REPORT_DIR.glob("*_meta.json"), reverse=True):
        try:
            metas.append(json.loads(f.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return metas

@router.get("/api/backtest/{tag}")
def backtest_detail(tag: str):
    # 函数体内导入：这些名字留在 app.py（被别处共用/被 monkeypatch），函数内 from-import 每次调用重新读属性，patch 仍生效
    from quantbox.web.app import REPORT_DIR

    meta_path = REPORT_DIR / f"{tag}_meta.json"
    if not meta_path.exists():
        raise HTTPException(404, "回测不存在")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    equity = []
    eq_path = REPORT_DIR / f"{tag}_equity.csv"
    if eq_path.exists():
        import csv

        with eq_path.open(encoding="utf-8") as fh:
            for row in csv.reader(fh):
                if len(row) >= 2 and row[0] != "" and not row[0].startswith("Unnamed"):
                    try:
                        equity.append({"ts": row[0], "equity": float(row[1])})
                    except ValueError:
                        continue

    trades_rows = []
    tr_path = REPORT_DIR / f"{tag}_trades.csv"
    if tr_path.exists():
        import csv

        with tr_path.open(encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            trades_rows = list(reader)

    return {"meta": meta, "equity": equity, "trades": trades_rows}
