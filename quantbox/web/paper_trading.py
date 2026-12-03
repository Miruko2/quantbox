"""M1 模拟盘（protocols/paper_m1_v1.json）的 web 投影：只读、不联网、不重算信号。

数据全部来自 `v2-paper` 已经写下的东西，web 只读：

- ``reports/v2_paper_ledger.jsonl``：哈希链纸面账本（每次读取先记账）；
- ``reports/v2_paper/m1/read_<idx>_<as_of>.json``：最近一次成功读数的完整制品，
  其 SHA-256 必须等于账本 ``read_result`` 条目里记下的值，否则整页判 invalid。

这里只做展示用的派生量：资金曲线、回撤、每日盈亏、盈利集中度、按虚拟本金折算的收益率。
它们全部由制品里已结算的逐笔数字算出（每笔保证金 = 协议的 ``notional_margin_usdt``），
不改变协议的主/副指标，不触发读取，也不是交易建议。持仓中的浮动盈亏单列，从不并入
已平仓统计（与协议 ``open_positions`` 的口径一致）。
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.paths import REPORTS_DIR

SCHEMA_VERSION = 1
LEDGER_NAME = "v2_paper_ledger.jsonl"
ARTIFACT_SUBDIR = ("v2_paper", "m1")
DEFAULT_CAPITAL_USDT = 10_000.0
MIN_CAPITAL_USDT = 100.0
MAX_CAPITAL_USDT = 10_000_000.0
# 服务器每天两次更新；Binance Vision 日归档本身晚约一天，所以 as_of 落后 1~2 天是常态。
STALE_AFTER_HOURS = 72.0
FINAL_READ_EARLIEST = "2027-03-22 01:00 UTC"

SEMANTICS_LABEL = (
    "模拟交易（纸面记账），不下单、不接账户、不构成交易建议；"
    "中途读数只供展示，协议规定的唯一判决在终读（最早 2027-03-22）"
)
RULE_SUMMARY_ZH = (
    "某币过去 24 小时涨跌幅进入它自身历史的前 10%，且 Binance 持仓量 24 小时在减少时，"
    "下一小时开盘反向开仓，固定持有 24 小时；同币 24 小时内不重复开仓。"
    "5 倍杠杆、无止损；按冻结口径扣 taker 手续费、逐币滑点与实际资金费。"
)
EXIT_REASON_ZH = {
    "fixed_24h": "到期平仓（24h）",
    "wick_liquidation": "盘中插针强平",
    "gap_liquidation": "跳空强平",
    "marked_at_last_close": "按最新收盘估值",
}

_cache_lock = threading.Lock()
_cache: dict[tuple, dict[str, Any]] = {}
_CACHE_MAX = 16


def _now_utc(now: datetime | None) -> datetime:
    current = now or datetime.now(timezone.utc)
    return current if current.tzinfo else current.replace(tzinfo=timezone.utc)


def _parse_naive_utc(value: Any) -> datetime | None:
    """制品里的时间是无时区 UTC（"2026-08-23 02:00:00"）；带 Z/偏移的也接受。"""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _hours_between(later: datetime | None, earlier: datetime | None) -> float | None:
    if later is None or earlier is None:
        return None
    return round((later - earlier).total_seconds() / 3600.0, 2)


def _round(value: Any, digits: int = 2) -> float | None:
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def _side(direction: Any) -> str:
    try:
        return "long" if int(direction) > 0 else "short"
    except (TypeError, ValueError):
        return "unknown"


def _base(status: str, *, errors: list[str] | None = None, warnings: list[str] | None = None,
          **extra: Any) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "errors": list(errors or []),
        "warnings": list(warnings or []),
        "semantics": {"label": SEMANTICS_LABEL, "paper_only": True, "orders": False},
        "strategy": {
            "id": "paper_m1_v1",
            "name": "M1 去杠杆反转（模拟盘）",
            "rule_summary": RULE_SUMMARY_ZH,
            "final_read_earliest": FINAL_READ_EARLIEST,
        },
        **extra,
    }


def _profit_factor(values: list[float]) -> float | None:
    gains = sum(v for v in values if v > 0)
    losses = -sum(v for v in values if v < 0)
    if losses <= 0:
        return None
    return round(gains / losses, 3)


def _equity_curve(
    trades: list[dict[str, Any]], *, start: str, capital: float, margin: float
) -> tuple[list[dict[str, Any]], dict[str, float | None]]:
    """按平仓时刻累计的资金曲线（5x 与 1x 同一批成交），附 5x 回撤。"""
    by_exit: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trade in trades:
        by_exit[str(trade["exit_ts"])].append(trade)
    points = [{
        "t": start, "equity_5x": round(capital, 2), "equity_1x": round(capital, 2),
        "drawdown_5x_usdt": 0.0, "drawdown_5x_pct": 0.0, "n_closed": 0,
    }]
    eq5 = eq1 = peak = capital
    max_dd_usdt = 0.0
    max_dd_pct = 0.0
    n_closed = 0
    for stamp in sorted(by_exit):
        batch = by_exit[stamp]
        eq5 += sum(float(t["net_margin_ret"]) for t in batch) * margin
        eq1 += sum(float(t["net_margin_ret_1x"]) for t in batch) * margin
        n_closed += len(batch)
        peak = max(peak, eq5)
        dd_usdt = eq5 - peak
        dd_pct = dd_usdt / peak if peak > 0 else 0.0
        max_dd_usdt = min(max_dd_usdt, dd_usdt)
        max_dd_pct = min(max_dd_pct, dd_pct)
        points.append({
            "t": stamp, "equity_5x": round(eq5, 2), "equity_1x": round(eq1, 2),
            "drawdown_5x_usdt": round(dd_usdt, 2), "drawdown_5x_pct": round(dd_pct, 6),
            "n_closed": n_closed,
        })
    return points, {
        "max_drawdown_usdt": round(max_dd_usdt, 2),
        "max_drawdown_pct": round(max_dd_pct, 6),
    }


def _daily(trades: list[dict[str, Any]], margin: float) -> list[dict[str, Any]]:
    days: dict[str, dict[str, Any]] = {}
    for trade in trades:
        day = str(trade["exit_ts"])[:10]
        slot = days.setdefault(day, {"date": day, "pnl_5x_usdt": 0.0, "pnl_1x_usdt": 0.0,
                                     "n": 0, "liquidations": 0})
        slot["pnl_5x_usdt"] += float(trade["net_margin_ret"]) * margin
        slot["pnl_1x_usdt"] += float(trade["net_margin_ret_1x"]) * margin
        slot["n"] += 1
        slot["liquidations"] += int(bool(trade.get("liquidated")))
    out = []
    for day in sorted(days):
        slot = days[day]
        out.append({**slot, "pnl_5x_usdt": round(slot["pnl_5x_usdt"], 2),
                    "pnl_1x_usdt": round(slot["pnl_1x_usdt"], 2)})
    return out


def _top_days_share(daily: list[dict[str, Any]], key: str, k: int = 3) -> float | None:
    """最好 k 天占全部净利的比例；净利不为正时没有意义，返回 None。"""
    total = sum(d[key] for d in daily)
    if total <= 0:
        return None
    top = sorted((d[key] for d in daily), reverse=True)[:k]
    return round(sum(top) / total, 4)


def _metrics(summary: dict[str, Any], values: list[float], *, liquidations: int | None,
             dsr: dict[str, Any] | None, daily: list[dict[str, Any]], key: str) -> dict[str, Any]:
    out = {
        "n": summary.get("n", 0),
        "mean": summary.get("mean"),
        "median": summary.get("median"),
        "positive_rate": summary.get("positive_rate"),
        "per_event_sr": summary.get("per_event_sr"),
        "t": summary.get("t"),
        "mean_ci95": summary.get("mean_ci95"),
        "sum": summary.get("sum"),
        "min": summary.get("min"),
        "max": summary.get("max"),
        "profit_factor": _profit_factor(values),
        "top3_days_share": _top_days_share(daily, key),
        "active_days": len(daily),
    }
    if liquidations is not None:
        out["liquidations"] = liquidations
    if dsr:
        out["dsr_interim"] = {
            "dsr": dsr.get("dsr"),
            "passed": dsr.get("passed"),
            "n_events": dsr.get("n_events"),
            "label": "中途读数，仅展示，不是判决",
        }
    return out


def _trade_row(trade: dict[str, Any], margin: float) -> dict[str, Any]:
    entry = _parse_naive_utc(trade.get("entry_ts"))
    exit_ = _parse_naive_utc(trade.get("exit_ts"))
    net = float(trade["net_margin_ret"])
    net_1x = float(trade["net_margin_ret_1x"])
    reason = str(trade.get("exit_reason") or "")
    return {
        "symbol": trade.get("symbol"),
        "side": _side(trade.get("direction")),
        "decision_ts": trade.get("decision_ts"),
        "entry_ts": trade.get("entry_ts"),
        "exit_ts": trade.get("exit_ts"),
        "planned_exit_ts": trade.get("planned_exit_ts"),
        "hold_hours": _hours_between(exit_, entry),
        "entry_price": trade.get("entry_price"),
        "exit_price": trade.get("exit_price"),
        "exit_reason": reason,
        "exit_reason_zh": EXIT_REASON_ZH.get(reason, reason),
        "r24": _round(trade.get("r24"), 6),
        "oi24": _round(trade.get("oi24"), 6),
        "gross_margin_ret": _round(trade.get("gross_margin_ret"), 6),
        "funding_margin_ret": _round(trade.get("funding_margin_ret"), 6),
        "cost_margin_ret": _round(trade.get("cost_margin_ret"), 6),
        "net_margin_ret": round(net, 6),
        "pnl_usdt": round(net * margin, 2),
        "net_margin_ret_1x": round(net_1x, 6),
        "pnl_1x_usdt": round(net_1x * margin, 2),
        "liquidated": bool(trade.get("liquidated")),
    }


def _open_row(position: dict[str, Any], margin: float, as_of: datetime | None) -> dict[str, Any]:
    entry = _parse_naive_utc(position.get("entry_ts"))
    marked = _parse_naive_utc(position.get("marked_at"))
    planned = _parse_naive_utc(position.get("planned_exit_ts"))
    mark_ret = position.get("mark_net_margin_ret_if_closed")
    status = str(position.get("status") or "")
    status_zh = {
        "open": "持仓中",
        "liquidated": "已触及强平价",
        "entry_bar_after_the_data_horizon": "待入场（入场 K 线尚未收盘）",
    }.get(status, status)
    return {
        "symbol": position.get("symbol"),
        "side": _side(position.get("direction")),
        "status": status,
        "status_zh": status_zh,
        "decision_ts": position.get("decision_ts"),
        "entry_ts": position.get("entry_ts"),
        "planned_exit_ts": position.get("planned_exit_ts"),
        "entry_price": position.get("entry_price"),
        "marked_at": position.get("marked_at"),
        "mark_price": position.get("mark_price"),
        "mark_net_margin_ret": _round(mark_ret, 6),
        "mark_pnl_usdt": round(float(mark_ret) * margin, 2) if mark_ret is not None else None,
        "hours_held": _hours_between(marked or as_of, entry),
        "hours_to_planned_exit": _hours_between(planned, marked or as_of),
    }


def build_view(
    artifact: dict[str, Any],
    *,
    state: dict[str, Any],
    entries: int,
    artifact_name: str,
    artifact_sha256: str,
    capital_usdt: float,
    now: datetime | None = None,
) -> dict[str, Any]:
    """把一份读数制品投影成页面所需的全部数字（纯函数，便于测试）。"""
    current = _now_utc(now)
    account_doc = artifact.get("paper_account") or {}
    margin = float(account_doc.get("margin_per_trade_usdt") or 100.0)
    notional = float(account_doc.get("notional_per_trade_usdt") or margin * 5)
    leverage = round(notional / margin, 4) if margin else None
    capital = float(capital_usdt)
    trades = sorted(
        artifact.get("trades") or [], key=lambda t: (str(t["exit_ts"]), str(t["symbol"]))
    )
    membership = artifact.get("membership") or {}
    start = str(membership.get("start") or "2026-08-23 00:00:00")
    as_of = _parse_naive_utc(artifact.get("as_of"))
    written = _parse_naive_utc(artifact.get("written_at"))

    curve, drawdown = _equity_curve(trades, start=start, capital=capital, margin=margin)
    daily = _daily(trades, margin)
    nets = [float(t["net_margin_ret"]) for t in trades]
    nets_1x = [float(t["net_margin_ret_1x"]) for t in trades]
    primary = artifact.get("primary") or {}
    secondary = artifact.get("secondary_1x") or {}
    metrics_5x = _metrics(
        primary.get("summary") or {}, nets, liquidations=primary.get("liquidations"),
        dsr=primary.get("dsr_n1"), daily=daily, key="pnl_5x_usdt",
    )
    metrics_1x = _metrics(
        secondary.get("summary") or {}, nets_1x, liquidations=None,
        dsr=secondary.get("dsr_n1"), daily=daily, key="pnl_1x_usdt",
    )
    closed_pnl = round(sum(nets) * margin, 2)
    closed_pnl_1x = round(sum(nets_1x) * margin, 2)
    peak_margin = float(account_doc.get("peak_margin_in_use_usdt") or 0.0)
    open_rows = [
        _open_row(p, margin, as_of) for p in (artifact.get("open_positions") or [])
    ]
    open_marks = round(sum(r["mark_pnl_usdt"] or 0.0 for r in open_rows), 2)

    warnings: list[str] = []
    status = "ok"
    data_age = _hours_between(current, as_of)
    if data_age is not None and data_age > STALE_AFTER_HOURS:
        status = "stale"
        warnings.append(f"数据截至 {artifact.get('as_of')} UTC，已落后 {data_age:.0f} 小时")
    if peak_margin and capital < peak_margin:
        warnings.append(
            f"虚拟本金 {capital:,.0f} USDT 小于峰值占用保证金 {peak_margin:,.0f} USDT；"
            "协议账户不跳过信号，这个本金在真实账户里装不下全部仓位"
        )
    last_failure = state.get("last_failure")
    last_result = state.get("last_result") or {}
    if last_failure and int(last_failure.get("index", -1)) > int(last_result.get("index", -1)):
        warnings.append(
            f"最近一次读取失败（第 {last_failure.get('read_index')} 次）："
            f"{str(last_failure.get('error') or '')[:160]}；页面显示的是此前最后一次成功读数"
        )

    by_symbol = []
    for symbol, slot in sorted((artifact.get("per_symbol") or {}).items()):
        by_symbol.append({
            "symbol": symbol,
            "n": slot.get("n"),
            "pnl_usdt": round(float(slot.get("sum_net") or 0.0) * margin, 2),
            "liquidations": slot.get("liquidations"),
        })
    by_symbol.sort(key=lambda r: r["pnl_usdt"], reverse=True)

    start_dt = _parse_naive_utc(start)
    elapsed_days = (
        max((as_of - start_dt).total_seconds() / 86400.0, 0.0)
        if as_of is not None and start_dt is not None else None
    )
    in_sample = dict(artifact.get("in_sample_formal_look") or {})
    forward_rate = (
        round(len(trades) / elapsed_days, 3) if elapsed_days and elapsed_days > 0 else None
    )
    code = artifact.get("code") or {}
    coverage = artifact.get("coverage") or {}
    verdict = state.get("verdict")
    return _base(
        status,
        warnings=warnings,
        read={
            "index": artifact.get("read_index"),
            "as_of": artifact.get("as_of"),
            "written_at": artifact.get("written_at"),
            "final_read": bool(artifact.get("final_read")),
            "label": artifact.get("label"),
            "artifact": artifact_name,
            "artifact_sha256": artifact_sha256,
            "code_commit": code.get("commit"),
            "code_source": code.get("source"),
            "data_age_hours": data_age,
            "artifact_age_hours": _hours_between(current, written),
        },
        ledger={
            "entries": entries,
            "reads": state.get("reads"),
            "results": state.get("results"),
            "failures": state.get("failures"),
            "tip": state.get("tip"),
            "chain_ok": True,
            "verdict": (
                {k: verdict.get(k) for k in ("verdict", "reasons", "n", "mean_net_margin_ret", "dsr")}
                if verdict else None
            ),
        },
        membership=membership,
        account={
            "capital_usdt": round(capital, 2),
            "margin_per_trade_usdt": margin,
            "notional_per_trade_usdt": notional,
            "leverage": leverage,
            "closed_pnl_usdt": closed_pnl,
            "equity_usdt": round(capital + closed_pnl, 2),
            "return_on_capital": round(closed_pnl / capital, 6) if capital else None,
            "max_drawdown_usdt": drawdown["max_drawdown_usdt"],
            "max_drawdown_pct": drawdown["max_drawdown_pct"],
            "open_positions": len(open_rows),
            "open_marks_usdt": open_marks,
            "peak_positions_open": account_doc.get("peak_positions_open"),
            "peak_margin_in_use_usdt": peak_margin,
            "peak_margin_share_of_capital": round(peak_margin / capital, 4) if capital else None,
            "closed_pnl_1x_usdt": closed_pnl_1x,
            "return_on_capital_1x": round(closed_pnl_1x / capital, 6) if capital else None,
            "note": (
                f"每笔 {margin:,.0f} USDT 保证金（5x 名义 {notional:,.0f} USDT），协议账户不跳过信号；"
                "收益率与回撤按所选虚拟本金折算，只反映已平仓成交"
            ),
        },
        metrics={"5x": metrics_5x, "1x": metrics_1x},
        in_sample={**in_sample, "forward_events_per_day": forward_rate},
        equity_curve=curve,
        daily=daily,
        per_symbol=by_symbol,
        exit_reasons={
            EXIT_REASON_ZH.get(k, k): v for k, v in (primary.get("exit_reasons") or {}).items()
        },
        open_positions=open_rows,
        trades=[_trade_row(t, margin) for t in reversed(trades)],
        data={
            "metrics_panel_end": coverage.get("metrics_panel_end"),
            "min_horizon": coverage.get("min_horizon"),
            "max_horizon": coverage.get("max_horizon"),
            "problems": coverage.get("problems") or [],
        },
    )


def _ledger_signature(path: Path) -> tuple[int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def paper_trading_status(
    *,
    capital_usdt: float = DEFAULT_CAPITAL_USDT,
    reports_root: Path | str | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """页面数据。请求内只读两份本地文件；账本未变时直接用缓存。"""
    try:
        requested = float(capital_usdt)
    except (TypeError, ValueError):
        requested = DEFAULT_CAPITAL_USDT
    if requested != requested:  # NaN：夹取挡不住它，JSON 也编码不了
        requested = DEFAULT_CAPITAL_USDT
    capital = min(max(requested, MIN_CAPITAL_USDT), MAX_CAPITAL_USDT)
    root = Path(reports_root) if reports_root is not None else Path(REPORTS_DIR)
    ledger_path = root / LEDGER_NAME
    signature = _ledger_signature(ledger_path)
    if signature is None:
        return _base("absent", errors=["no_paper_ledger"], ledger=None)

    key = (str(ledger_path), signature, capital)
    with _cache_lock:
        cached = _cache.get(key)
    if cached is not None and now is None:
        return _refresh_ages(cached)

    from quantbox.core.hashing import sha256_bytes
    from quantbox.research import v2_paper_m1 as m1

    try:
        entries = m1.read_ledger(ledger_path)
        state = m1.ledger_state(entries, m1.PROTOCOL_SHA256)
    except m1.PaperTestError as exc:
        return _base("invalid", errors=[f"ledger: {exc}"], ledger={"chain_ok": False})

    last = state.get("last_result")
    ledger_doc = {
        "entries": len(entries), "reads": state["reads"], "results": state["results"],
        "failures": state["failures"], "tip": state["tip"], "chain_ok": True,
    }
    if not last:
        failure = state.get("last_failure")
        return _base(
            "absent",
            errors=["no_successful_read_yet"],
            warnings=[f"最近一次读取失败：{failure.get('error')}"] if failure else [],
            ledger=ledger_doc,
        )
    artifact_path = root.joinpath(*ARTIFACT_SUBDIR) / str(last["artifact"])
    try:
        payload = artifact_path.read_bytes()
    except OSError as exc:
        return _base("invalid", errors=[f"artifact unreadable: {exc}"], ledger=ledger_doc)
    digest = sha256_bytes(payload)
    if digest != last.get("artifact_sha256"):
        return _base(
            "invalid",
            errors=["artifact_sha256_mismatch: 制品与账本记录不符，可能被改写或损坏"],
            ledger=ledger_doc,
        )
    try:
        artifact = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return _base("invalid", errors=[f"artifact not JSON: {exc}"], ledger=ledger_doc)
    if artifact.get("kind") != "v2_paper_read" or artifact.get("protocol_id") != "paper_m1_v1":
        return _base("invalid", errors=["artifact kind/protocol mismatch"], ledger=ledger_doc)

    view = build_view(
        artifact, state=state, entries=len(entries), artifact_name=str(last["artifact"]),
        artifact_sha256=digest, capital_usdt=capital, now=now,
    )
    if now is None:
        view["_computed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with _cache_lock:
            if len(_cache) >= _CACHE_MAX:
                _cache.clear()
            _cache[key] = view
    return view


def _refresh_ages(view: dict[str, Any]) -> dict[str, Any]:
    """缓存命中时只更新"距今多久"，其余数字不变（制品不可变）。"""
    out = dict(view)
    read = dict(out.get("read") or {})
    current = datetime.now(timezone.utc)
    read["data_age_hours"] = _hours_between(current, _parse_naive_utc(read.get("as_of")))
    read["artifact_age_hours"] = _hours_between(current, _parse_naive_utc(read.get("written_at")))
    out["read"] = read
    age = read["data_age_hours"]
    if out.get("status") == "ok" and age is not None and age > STALE_AFTER_HOURS:
        out["status"] = "stale"
        out["warnings"] = [
            *out.get("warnings", []),
            f"数据截至 {read.get('as_of')} UTC，已落后 {age:.0f} 小时",
        ]
    return out


__all__ = [
    "DEFAULT_CAPITAL_USDT",
    "build_view",
    "paper_trading_status",
]
