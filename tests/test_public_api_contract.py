"""安卓 App 依赖的接口契约 v1（D/design.md 3.7）。

冻结 `/api/paper-trading` 的字段集合与状态码，以及 `/api/wallpaper` 的状态码和缓存头。要改这里，必须先改契约（删字段、改名、改类型
或改含义时 `schema_version` 升到 2），并通知 App 一侧。只用临时目录里的合成数据，不联网。
"""

from __future__ import annotations

import asyncio
import json
import re

import pytest

from quantbox.research import v2_paper_m1 as paper
from quantbox.web import app as web
from quantbox.web import paper_trading as pt
from quantbox.web import wallpaper as wp
from tests.test_public_entrance import _asgi_call, parse_messages, request
from tests.test_web_paper_trading import NOW, _artifact, _write_world
from tests.test_web_wallpaper import FakeSession, image_resp

TOP_KEYS = {
    "schema_version", "status", "errors", "warnings", "semantics", "strategy", "read",
    "ledger", "membership", "account", "metrics", "in_sample", "equity_curve", "daily",
    "per_symbol", "exit_reasons", "open_positions", "trades", "data",
}
OPTIONAL_TOP = {"_computed_at"}
MIN_KEYS = {"schema_version", "status", "errors", "warnings", "semantics", "strategy", "ledger"}
SEMANTICS = {"label", "paper_only", "orders"}
STRATEGY = {"id", "name", "rule_summary", "final_read_earliest"}
READ = {
    "index", "as_of", "written_at", "final_read", "label", "artifact", "artifact_sha256",
    "code_commit", "code_source", "data_age_hours", "artifact_age_hours",
}
LEDGER_FULL = {"entries", "reads", "results", "failures", "tip", "chain_ok", "verdict"}
LEDGER_NO_VERDICT = LEDGER_FULL - {"verdict"}
VERDICT = {"verdict", "reasons", "n", "mean_net_margin_ret", "dsr"}
ACCOUNT = {
    "capital_usdt", "margin_per_trade_usdt", "notional_per_trade_usdt", "leverage",
    "closed_pnl_usdt", "equity_usdt", "return_on_capital", "max_drawdown_usdt",
    "max_drawdown_pct", "open_positions", "open_marks_usdt", "peak_positions_open",
    "peak_margin_in_use_usdt", "peak_margin_share_of_capital", "closed_pnl_1x_usdt",
    "return_on_capital_1x", "note",
}
METRICS = {
    "n", "mean", "median", "positive_rate", "per_event_sr", "t", "mean_ci95", "sum", "min",
    "max", "profit_factor", "top3_days_share", "active_days",
}
DSR_INTERIM = {"dsr", "passed", "n_events", "label"}
EQUITY_POINT = {"t", "equity_5x", "equity_1x", "drawdown_5x_usdt", "drawdown_5x_pct", "n_closed"}
DAILY = {"date", "pnl_5x_usdt", "pnl_1x_usdt", "n", "liquidations"}
PER_SYMBOL = {"symbol", "n", "pnl_usdt", "liquidations"}
OPEN_POSITION = {
    "symbol", "side", "status", "status_zh", "decision_ts", "entry_ts", "planned_exit_ts",
    "entry_price", "marked_at", "mark_price", "mark_net_margin_ret", "mark_pnl_usdt",
    "hours_held", "hours_to_planned_exit",
}
TRADE = {
    "symbol", "side", "decision_ts", "entry_ts", "exit_ts", "planned_exit_ts", "hold_hours",
    "entry_price", "exit_price", "exit_reason", "exit_reason_zh", "r24", "oi24",
    "gross_margin_ret", "funding_margin_ret", "cost_margin_ret", "net_margin_ret", "pnl_usdt",
    "net_margin_ret_1x", "pnl_1x_usdt", "liquidated",
}
DATA = {"metrics_panel_end", "min_horizon", "max_horizon", "problems"}


def _assert_metrics(block: dict, *, five_x: bool) -> None:
    keys = set(block)
    assert METRICS <= keys, METRICS - keys
    optional = {"dsr_interim"} | ({"liquidations"} if five_x else set())
    assert keys - METRICS <= optional, keys - METRICS
    if "dsr_interim" in block and block["dsr_interim"] is not None:
        assert set(block["dsr_interim"]) == DSR_INTERIM


def _assert_full_contract(view: dict) -> None:
    assert TOP_KEYS <= set(view), TOP_KEYS - set(view)
    assert set(view) - TOP_KEYS <= OPTIONAL_TOP, set(view) - TOP_KEYS
    assert view["schema_version"] == 1
    assert set(view["semantics"]) == SEMANTICS
    assert set(view["strategy"]) == STRATEGY
    assert set(view["read"]) == READ
    assert set(view["ledger"]) == LEDGER_FULL
    if view["ledger"]["verdict"] is not None:
        assert set(view["ledger"]["verdict"]) == VERDICT
    assert set(view["account"]) == ACCOUNT
    assert isinstance(view["account"]["open_positions"], int)
    assert set(view["metrics"]) == {"5x", "1x"}
    _assert_metrics(view["metrics"]["5x"], five_x=True)
    _assert_metrics(view["metrics"]["1x"], five_x=False)
    assert set(view["equity_curve"][0]) == EQUITY_POINT
    assert set(view["daily"][0]) == DAILY
    assert set(view["per_symbol"][0]) == PER_SYMBOL
    assert set(view["open_positions"][0]) == OPEN_POSITION
    assert set(view["trades"][0]) == TRADE
    assert set(view["data"]) == DATA
    for day in view["daily"]:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", day["date"]), day["date"]
    assert {t["side"] for t in view["trades"]} <= {"long", "short", "unknown"}


class TestPaperTradingFields:
    def test_ok_view_matches_the_contract(self, tmp_path):
        _write_world(tmp_path, _artifact())
        view = pt.paper_trading_status(reports_root=tmp_path, capital_usdt=10_000, now=NOW)
        assert view["status"] == "ok", view.get("errors")
        _assert_full_contract(view)

    def test_stale_view_has_the_same_structure(self, tmp_path):
        _write_world(tmp_path, _artifact(as_of="2026-08-29 23:00:00"))
        view = pt.paper_trading_status(reports_root=tmp_path, capital_usdt=10_000, now=NOW)
        assert view["status"] == "stale"
        _assert_full_contract(view)


class TestPaperTradingLedgerShapes:
    """absent/invalid 只保证 7 个键；ledger 是三种形状之一（评审 r2-#1）。"""

    @staticmethod
    def _min_contract(view: dict, status: str) -> None:
        assert view["status"] == status, view
        assert MIN_KEYS <= set(view), MIN_KEYS - set(view)
        assert view["schema_version"] == 1
        assert set(view["semantics"]) == SEMANTICS
        assert set(view["strategy"]) == STRATEGY

    def test_no_ledger_gives_null(self, tmp_path):
        view = pt.paper_trading_status(reports_root=tmp_path / "nothing", now=NOW)
        self._min_contract(view, "absent")
        assert view["ledger"] is None

    def test_no_successful_read_gives_six_keys_without_verdict(self, tmp_path):
        ledger = tmp_path / "v2_paper_ledger.jsonl"
        paper._append_entry(ledger, "register", {"protocol_sha256": paper.PROTOCOL_SHA256})
        paper._append_entry(ledger, "read_open", {"read_index": 0})
        view = pt.paper_trading_status(reports_root=tmp_path, now=NOW)
        self._min_contract(view, "absent")
        assert set(view["ledger"]) == LEDGER_NO_VERDICT

    def test_broken_chain_gives_chain_ok_false_only(self, tmp_path):
        ledger = _write_world(tmp_path, _artifact())
        lines = ledger.read_text(encoding="utf-8").splitlines()
        doc = json.loads(lines[1])
        doc["read_index"] = 7
        lines[1] = json.dumps(doc, ensure_ascii=False, sort_keys=True)
        ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
        view = pt.paper_trading_status(reports_root=tmp_path, now=NOW)
        self._min_contract(view, "invalid")
        assert view["ledger"] == {"chain_ok": False}

    def test_tampered_artifact_gives_six_keys_without_verdict(self, tmp_path):
        _write_world(tmp_path, _artifact(), tamper=True)
        view = pt.paper_trading_status(reports_root=tmp_path, now=NOW)
        self._min_contract(view, "invalid")
        assert set(view["ledger"]) == LEDGER_NO_VERDICT


class TestPaperTradingOverAsgi:
    def test_get_is_200_json(self, tmp_path, monkeypatch):
        _write_world(tmp_path, _artifact())
        monkeypatch.setattr(pt, "REPORTS_DIR", tmp_path)
        status, hdrs, body = request("GET", "/api/paper-trading", query=b"capital_usdt=20000")
        assert status == 200
        assert hdrs["content-type"].split(";")[0] == "application/json"
        view = json.loads(body)
        assert view["schema_version"] == 1 and view["account"]["capital_usdt"] == 20_000

    def test_non_numeric_capital_is_422(self, tmp_path, monkeypatch):
        monkeypatch.setattr(pt, "REPORTS_DIR", tmp_path)
        status, hdrs, body = request("GET", "/api/paper-trading", query=b"capital_usdt=abc")
        assert status == 422
        assert hdrs["content-type"].split(";")[0] == "application/json"
        assert "detail" in json.loads(body)

    def test_head_is_405(self):
        status, _, _ = request("HEAD", "/api/paper-trading")
        assert status == 405

    def test_internal_error_is_500_text_plain(self, monkeypatch):
        def boom(**_kw):
            raise RuntimeError("synthetic failure")

        monkeypatch.setattr(pt, "paper_trading_status", boom)
        seen: list[dict] = []
        # Starlette 的 ServerErrorMiddleware 发完 500 后会把异常再抛出；消息已写进 sink。
        with pytest.raises(RuntimeError, match="synthetic failure"):
            asyncio.run(_asgi_call("GET", "/api/paper-trading", sink=seen))
        status, hdrs, _ = parse_messages(seen)
        assert status == 500
        assert hdrs["content-type"].split(";")[0] == "text/plain"


WP_ALCY = "https://t.alcy.cc/mp"


class TestWallpaperOverAsgi:
    """`GET /api/wallpaper` 的状态码与头（3.7）。假 session，不联网；缓存写到 tmp_path。"""

    @pytest.fixture(autouse=True)
    def _isolate(self, tmp_path, monkeypatch):
        wp._NEG_CACHE.clear()
        wp._KEY_LOCKS.clear()
        monkeypatch.setattr(web, "LOG_DIR", tmp_path / "logs")
        yield
        wp._NEG_CACHE.clear()
        wp._KEY_LOCKS.clear()

    @staticmethod
    def _use(monkeypatch, routes: dict) -> FakeSession:
        session = FakeSession(routes)
        monkeypatch.setattr(wp, "_SESSION_FACTORY", lambda: session)
        return session

    @pytest.mark.parametrize("query", [b"", b"kind=xx", b"kind=PC&slot=0"])
    def test_missing_or_bad_kind_is_400_with_detail(self, query, monkeypatch):
        session = self._use(monkeypatch, {})
        status, hdrs, body = request("GET", "/api/wallpaper", query=query)
        assert status == 400
        assert "detail" in json.loads(body)
        assert session.calls == []

    def test_non_integer_slot_is_422(self, monkeypatch):
        self._use(monkeypatch, {})
        status, _, body = request("GET", "/api/wallpaper", query=b"kind=mp&slot=abc")
        assert status == 422 and "detail" in json.loads(body)

    @pytest.mark.parametrize("slot", [b"4", b"-1"])
    def test_slot_out_of_range_is_400(self, slot, monkeypatch):
        self._use(monkeypatch, {})
        status, _, body = request("GET", "/api/wallpaper", query=b"kind=mp&slot=" + slot)
        assert status == 400 and "detail" in json.loads(body)

    def test_200_image_headers(self, monkeypatch):
        self._use(monkeypatch, {WP_ALCY: image_resp("image/jpeg")})
        status, hdrs, body = request("GET", "/api/wallpaper", query=b"kind=mp&slot=2")
        assert status == 200
        assert hdrs["content-type"] in ("image/webp", "image/jpeg", "image/png")
        assert hdrs["content-type"] == "image/jpeg"
        m = re.fullmatch(r"private, max-age=(\d+)", hdrs["cache-control"])
        assert m and 300 <= int(m.group(1)) <= 86400
        assert hdrs["x-content-type-options"] == "nosniff"
        assert "etag" not in hdrs and "last-modified" not in hdrs
        assert 0 < len(body) <= 3 * 1024 * 1024
        assert (web.LOG_DIR / "wallpaper_cache").is_dir()

    def test_cache_write_failure_is_200_no_store(self, tmp_path, monkeypatch):
        blocker = tmp_path / "logs_is_a_file"
        blocker.write_text("x", encoding="utf-8")
        monkeypatch.setattr(web, "LOG_DIR", blocker)
        self._use(monkeypatch, {WP_ALCY: image_resp("image/webp")})
        status, hdrs, _ = request("GET", "/api/wallpaper", query=b"kind=mp")
        assert status == 200
        assert hdrs["content-type"] == "image/webp"
        assert hdrs["cache-control"] == "no-store"

    def test_204_when_unavailable(self, monkeypatch):
        session = self._use(monkeypatch, {})
        status, hdrs, body = request("GET", "/api/wallpaper", query=b"kind=mp&slot=1")
        assert status == 204
        assert body == b""
        assert hdrs["cache-control"] == "no-store"
        assert hdrs["x-qb-wallpaper"] == "unavailable"
        assert len(session.calls) == 3

    def test_head_is_405(self, monkeypatch):
        session = self._use(monkeypatch, {})
        status, _, _ = request("HEAD", "/api/wallpaper", query=b"kind=mp")
        assert status == 405
        assert session.calls == []