"""模拟交易页的 web 投影（quantbox/web/paper_trading.py）。

只用临时目录里的合成账本与合成读数制品；账本条目由真实的 `_append_entry` 写出，
所以哈希链与生产同一套规则。不联网、不碰真实 reports/。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from quantbox.core.hashing import sha256_bytes
from quantbox.research import v2_paper_m1 as paper
from quantbox.web import paper_trading as pt

NOW = datetime(2026, 9, 3, 12, 0, tzinfo=timezone.utc)


def _trade(symbol, entry, exit_, net, net1, *, direction=1, liquidated=False, reason="fixed_24h"):
    return {
        "symbol": symbol, "decision_ts": entry, "entry_ts": entry, "planned_exit_ts": exit_,
        "direction": direction, "r24": -0.1, "oi24": -0.2, "entry_price": 10.0,
        "exit_ts": exit_, "exit_price": 10.5, "exit_reason": reason,
        "gross_margin_ret": net + 0.01, "funding_margin_ret": -0.001, "cost_margin_ret": -0.01,
        "net_margin_ret": net, "liquidated": liquidated, "net_margin_ret_1x": net1,
        "exit_reason_1x": "fixed_24h",
    }


TRADES = [
    _trade("BTC", "2026-08-24 01:00:00", "2026-08-25 01:00:00", 0.20, 0.04),
    _trade("ETH", "2026-08-24 02:00:00", "2026-08-25 02:00:00", -0.10, -0.02, direction=-1),
    _trade("SOL", "2026-08-30 05:00:00", "2026-08-31 05:00:00", 0.05, 0.01),
    _trade("ADA", "2026-08-30 06:00:00", "2026-08-30 09:00:00", -0.99, -0.20,
           liquidated=True, reason="wick_liquidation"),
]


def _artifact(as_of="2026-09-02 23:00:00") -> dict:
    nets = [t["net_margin_ret"] for t in TRADES]
    return {
        "kind": "v2_paper_read",
        "schema_version": 1,
        "protocol_id": "paper_m1_v1",
        "read_index": 0,
        "as_of": as_of,
        "written_at": "2026-09-03T02:00:00Z",
        "final_read": False,
        "label": "interim read: display only; no claim, no early verdict",
        "membership": {"start": "2026-08-23 00:00:00", "end": "2027-03-21 00:00:00"},
        "coverage": {"metrics_panel_end": as_of, "min_horizon": "2026-09-03 00:00:00",
                     "max_horizon": "2026-09-03 01:00:00", "problems": []},
        "code": {"commit": "c" * 40, "source": "release_dir", "dirty": []},
        "primary": {
            "summary": {"n": 4, "mean": sum(nets) / 4, "median": -0.025, "positive_rate": 0.5,
                        "sum": sum(nets), "min": -0.99, "max": 0.2},
            "liquidations": 1,
            "exit_reasons": {"fixed_24h": 3, "wick_liquidation": 1},
            "dsr_n1": {"dsr": 0.1, "passed": False, "n_events": 4},
        },
        "secondary_1x": {"summary": {"n": 4, "mean": -0.0425}, "dsr_n1": {"dsr": 0.2}},
        "in_sample_formal_look": {"n_events": 2451, "avg_net_margin_ret": 0.033308,
                                  "events_per_day": 1.904429},
        "paper_account": {"margin_per_trade_usdt": 100.0, "notional_per_trade_usdt": 500.0,
                          "closed_pnl_usdt": round(sum(nets) * 100, 2),
                          "open_marks_usdt_if_closed_now": 3.0,
                          "peak_positions_open": 2, "peak_margin_in_use_usdt": 200.0},
        "per_symbol": {"BTC": {"n": 1, "sum_net": 0.2, "liquidations": 0},
                       "ADA": {"n": 1, "sum_net": -0.99, "liquidations": 1}},
        "trades": TRADES,
        "open_positions": [{
            "symbol": "XRP", "decision_ts": "2026-09-02 10:00:00", "entry_ts": "2026-09-02 11:00:00",
            "planned_exit_ts": "2026-09-03 11:00:00", "direction": -1, "status": "open",
            "entry_price": 0.5, "marked_at": "2026-09-02 23:00:00", "mark_price": 0.49,
            "mark_net_margin_ret_if_closed": 0.03,
        }],
    }


def _write_world(root: Path, artifact: dict, *, tamper: bool = False) -> Path:
    ledger = root / "v2_paper_ledger.jsonl"
    folder = root / "v2_paper" / "m1"
    folder.mkdir(parents=True)
    name = "read_0000_20260902T2300Z.json"
    payload = (json.dumps(artifact, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (folder / name).write_bytes(payload + (b" " if tamper else b""))
    paper._append_entry(ledger, "register", {"protocol_sha256": paper.PROTOCOL_SHA256})
    opened = paper._append_entry(ledger, "read_open", {"read_index": 0})
    paper._append_entry(ledger, "read_result", {
        "read_index": 0, "read_open_hash": opened["entry_hash"], "artifact": name,
        "artifact_sha256": sha256_bytes(payload), "headline": {"as_of": artifact["as_of"]},
    })
    return ledger


def test_view_numbers_come_from_the_settled_trades(tmp_path):
    _write_world(tmp_path, _artifact())
    view = pt.paper_trading_status(reports_root=tmp_path, capital_usdt=10_000, now=NOW)
    assert view["status"] == "ok", view
    acct = view["account"]
    # 每笔 100 USDT 保证金：(0.20 - 0.10 + 0.05 - 0.99) * 100
    assert acct["closed_pnl_usdt"] == pytest.approx(-84.0)
    assert acct["equity_usdt"] == pytest.approx(9_916.0)
    assert acct["return_on_capital"] == pytest.approx(-0.0084)
    assert acct["closed_pnl_1x_usdt"] == pytest.approx(-17.0)
    assert acct["leverage"] == 5
    assert acct["open_marks_usdt"] == pytest.approx(3.0)

    curve = view["equity_curve"]
    assert curve[0]["t"] == "2026-08-23 00:00:00" and curve[0]["equity_5x"] == 10_000
    assert [p["t"] for p in curve[1:]] == [
        "2026-08-25 01:00:00", "2026-08-25 02:00:00", "2026-08-30 09:00:00", "2026-08-31 05:00:00",
    ]
    assert curve[-1]["equity_5x"] == pytest.approx(9_916.0)
    # 峰值 10,020（BTC 之后），谷底 9,911（ADA 强平之后）
    assert acct["max_drawdown_usdt"] == pytest.approx(-109.0)
    assert acct["max_drawdown_pct"] == pytest.approx(-109.0 / 10_020, rel=1e-4)

    daily = {d["date"]: d for d in view["daily"]}
    assert daily["2026-08-25"]["pnl_5x_usdt"] == pytest.approx(10.0)
    assert daily["2026-08-30"]["liquidations"] == 1
    assert view["metrics"]["5x"]["top3_days_share"] is None, "净利为负时集中度没有意义"
    assert view["metrics"]["5x"]["profit_factor"] == pytest.approx(25.0 / 109.0, abs=1e-3)
    assert view["metrics"]["5x"]["dsr_interim"]["label"].startswith("中途读数")

    trades = view["trades"]
    assert [t["symbol"] for t in trades] == ["SOL", "ADA", "ETH", "BTC"], "最新平仓在前"
    ada = trades[1]
    assert ada["liquidated"] and ada["pnl_usdt"] == pytest.approx(-99.0)
    assert ada["exit_reason_zh"] == "盘中插针强平"
    assert trades[2]["side"] == "short"

    (open_row,) = view["open_positions"]
    assert open_row["mark_pnl_usdt"] == pytest.approx(3.0)
    assert open_row["hours_held"] == pytest.approx(12.0)
    assert open_row["status_zh"] == "持仓中"
    assert view["ledger"]["chain_ok"] is True and view["ledger"]["results"] == 1
    assert view["semantics"]["paper_only"] is True and view["semantics"]["orders"] is False


def test_capital_only_rescales_returns_and_warns_when_it_cannot_hold_the_positions(tmp_path):
    _write_world(tmp_path, _artifact())
    small = pt.paper_trading_status(reports_root=tmp_path, capital_usdt=150, now=NOW)
    assert small["account"]["closed_pnl_usdt"] == pytest.approx(-84.0)
    assert small["account"]["return_on_capital"] == pytest.approx(-84.0 / 150)
    assert any("峰值占用保证金" in w for w in small["warnings"])
    clamped = pt.paper_trading_status(reports_root=tmp_path, capital_usdt=1, now=NOW)
    assert clamped["account"]["capital_usdt"] == pt.MIN_CAPITAL_USDT


def test_a_tampered_artifact_makes_the_page_invalid(tmp_path):
    _write_world(tmp_path, _artifact(), tamper=True)
    view = pt.paper_trading_status(reports_root=tmp_path, now=NOW)
    assert view["status"] == "invalid"
    assert any("artifact_sha256_mismatch" in e for e in view["errors"])
    assert "trades" not in view


def test_a_broken_ledger_chain_makes_the_page_invalid(tmp_path):
    ledger = _write_world(tmp_path, _artifact())
    lines = ledger.read_text(encoding="utf-8").splitlines()
    doc = json.loads(lines[1])
    doc["read_index"] = 7
    lines[1] = json.dumps(doc, ensure_ascii=False, sort_keys=True)
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
    view = pt.paper_trading_status(reports_root=tmp_path, now=NOW)
    assert view["status"] == "invalid" and view["ledger"]["chain_ok"] is False


def test_old_data_is_stale_and_no_ledger_is_absent(tmp_path):
    _write_world(tmp_path, _artifact(as_of="2026-08-29 23:00:00"))
    view = pt.paper_trading_status(reports_root=tmp_path, now=NOW)
    assert view["status"] == "stale"
    assert any("已落后" in w for w in view["warnings"])
    empty = pt.paper_trading_status(reports_root=tmp_path / "nothing", now=NOW)
    assert empty["status"] == "absent" and empty["errors"] == ["no_paper_ledger"]


def test_the_route_reads_the_reports_directory(tmp_path, monkeypatch):
    from quantbox.web import app as web

    _write_world(tmp_path, _artifact())
    monkeypatch.setattr(pt, "REPORTS_DIR", tmp_path)
    view = web.paper_trading_api(capital_usdt=20_000)
    assert view["account"]["capital_usdt"] == 20_000
    assert view["read"]["artifact"] == "read_0000_20260902T2300Z.json"
    # 路由也被当普通函数调用（smoke 的约定）：无参调用必须可用
    assert web.paper_trading_api()["account"]["capital_usdt"] == pt.DEFAULT_CAPITAL_USDT
    # 越界与 NaN 一律夹回合法范围，不会把 NaN 写进 JSON
    assert web.paper_trading_api(capital_usdt=float("nan"))["account"]["capital_usdt"] == 10_000
    assert web.paper_trading_api(capital_usdt=1e12)["account"]["capital_usdt"] == pt.MAX_CAPITAL_USDT


def test_the_page_is_wired_into_the_dashboard_and_has_no_trigger_buttons():
    static = Path(pt.__file__).resolve().parent / "static"
    index = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "js" / "paper.js").read_text(encoding="utf-8")
    assert 'data-group="paper"' in index and 'id="page-paper"' in index
    assert "/static/js/paper.js" in index
    assert "/api/paper-trading" in script
    # 只读页：不得 POST、不得调用任务/读取接口
    for forbidden in ("method: \"POST\"", "method:'POST'", "/api/tasks/run", "--confirm",
                      "/api/startup-data/trigger"):
        assert forbidden not in script
    manifest = json.loads((static / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["start_url"] == "/#paper"
