"""面板端点契约测试 —— 覆盖 run_smoke() 之外那 21 个没人盯的路由。

## 为什么不是 response_model

`web/app.py` 有 48 个路由、0 个 Pydantic 模型。给它们加 FastAPI `response_model`
是错的：这些端点返回的是**带动态键的审计载荷**（SHA 映射、逐日字典、blocker 列表），
`response_model` 会把未声明字段静默过滤掉——正好是这个项目最怕的"静默错数据"。
所以契约靠测试断言，不靠序列化器。

## 为什么不放进 smoke.py

`run_smoke()` 是运维健康检查（`qeval smoke` 会以它的 passed 决定退出码），
只该放**只读且本地**的检查。本文件里这些不能放进去：

- `ai_models` 会 `requests` 打 `{base_url}/models`；
- `ai_run` 会真跑 LLM 复核（有成本，最长约 3 分钟）；
- `perp_demo_status_api` 会调 `gather_perp_demo_status` 打 OKX（5s 超时）；
- `tasks_run` / `auto_run_trigger` 会 `Popen` / 起线程真跑任务；
- `holdings_post` / `holdings_delete` / `ai_config_post` 会写盘；
- `task_stream` 是 SSE 长连接。

把它们放进运维冒烟，就等于让健康检查去打交易所 API、写真实数据——v78 事故那一类。
这里的做法是：**联网的 monkeypatch 掉、写盘的重定向到 tmp_path、启动任务的只测拒绝路径**，
真正的副作用一次都不触发。
"""

from __future__ import annotations

import json

import pytest
from fastapi import HTTPException

from quantbox.web import app as web

# ---------------------------------------------------------------- 只读形状契约


class TestReadOnlyShapes:
    """只读端点：断言返回结构，容忍"本地没数据"但不容忍抛异常。

    这些端点在缺数据时必须优雅降级（返回空结构或 HTTPException 4xx），
    而不是 500/未捕获异常——面板上一个红框比一个空表难查得多。
    """

    def test_ai_config_get_shape(self):
        j = web.ai_config_get()
        assert isinstance(j, dict)
        assert set(j) >= {"configured", "base_url", "model", "key_masked"}
        assert isinstance(j["configured"], bool)

    def test_ai_reviews_is_list(self):
        assert isinstance(web.ai_reviews(), list)

    def test_auto_run_status_shape(self):
        j = web.auto_run_status()
        assert isinstance(j, dict)
        assert set(j) >= {"running", "triggered", "done", "failed"}
        for k in ("triggered", "done", "failed"):
            assert isinstance(j[k], list), f"{k} 应为 list, 便于前端算进度"

    def test_backtests_is_list(self):
        assert isinstance(web.backtests(), list)

    def test_equity_curve_is_list_of_points(self):
        rows = web.equity_curve()
        assert isinstance(rows, list)
        for r in rows[:5]:
            assert {"ts", "equity", "cash"} <= set(r)

    def test_ml_ic_history_shape(self):
        j = web.ml_ic_history()
        assert isinstance(j, dict)
        assert set(j) >= {"dates", "ics", "ns", "suggest_retrain"}
        assert len(j["dates"]) == len(j["ics"]) == len(j["ns"]), (
            "dates/ics/ns 必须等长, 否则前端画出的 IC 曲线会把日期和数值错位对齐"
        )

    def test_crypto_radar_replay_research_shape(self):
        j = web.crypto_radar_replay_research_api()
        assert isinstance(j, dict)
        assert "status" in j

    def test_crypto_market_structure_shape(self):
        j = web.crypto_market_structure_api()
        assert isinstance(j, dict)
        assert j.get("status") in {"ok", "stale", "absent", "invalid"}
        assert "不构成交易建议" in j["semantics"]["label"]

    def test_holdings_get_shape(self, tmp_path, monkeypatch):
        """`holdings_get` 有持仓时会调 `_get_holding_prices` 拉现价(联网),
        所以这里把 HOLDINGS_PATH 指到空文件: 只验结构, 不触发取价。

        注意 `broken_stops` 是**计数 int**(跌破止损的条数), 不是列表 ——
        照名字猜成 list 会写出一个永远为假的断言。
        """
        monkeypatch.setattr(web, "HOLDINGS_PATH", tmp_path / "empty.json")
        j = web.holdings_get()
        assert isinstance(j, dict)
        assert j["holdings"] == []
        assert isinstance(j["broken_stops"], int)
        assert not isinstance(j["broken_stops"], bool), "计数不该是 bool"

    def test_stock_detail_degrades_per_section(self, monkeypatch):
        """各部分独立降级：现查事件失败时仍须返回骨架, 不能抛。

        `stock_detail` 会用 `call_with_timeout` 现查增减持/业绩预告/解禁 ——
        那是 akshare **联网**调用（实测直接调用耗时 10.3s，全是超时兜底）。
        测试里把它换成"必定失败"，这样断言的正是文档承诺的降级行为，
        而且确定、快速、不打外网。
        """
        def _always_fails(*a, **k):
            raise TimeoutError("模拟数据源超时")

        monkeypatch.setattr("quantbox.data._util.call_with_timeout", _always_fails)
        j = web.stock_detail(symbol="000000")
        assert j["symbol"] == "000000"
        for k in ("events", "picks_history", "news"):
            assert isinstance(j[k], list), f"{k} 缺数据时应为空 list 而非 None"


# ------------------------------------------------------- 拒绝路径（零副作用）


class TestRefusalsHaveNoSideEffects:
    """会启动任务 / 联网 / 写盘的端点, 只测它们**拒绝**得对。

    拒绝路径必须在任何副作用之前发生。这里断言的正是"守卫在前"这一点：
    如果哪天有人把 Popen 挪到 allowlist 检查之前, 这些测试会红。
    """

    def test_tasks_run_rejects_unknown_kind(self):
        with pytest.raises(HTTPException) as ei:
            web.tasks_run({"kind": "rm -rf /"})
        assert ei.value.status_code == 400

    def test_tasks_run_allowlist_is_the_tasks_table(self):
        """任务只能从 TASKS 白名单里挑, 不接受任意命令。"""
        for bad in ("", "unknown", "screen; echo hi", "../../bin/sh"):
            with pytest.raises(HTTPException) as ei:
                web.tasks_run({"kind": bad})
            assert ei.value.status_code == 400, f"{bad!r} 应被拒"

    def test_tasks_log_rejects_unknown_kind(self):
        with pytest.raises(HTTPException) as ei:
            web.tasks_log(kind="nope", lines=5)
        assert ei.value.status_code == 400

    def test_task_stream_rejects_unknown_kind_before_streaming(self):
        """SSE 端点也要先过白名单, 否则会为任意 kind 开一条长连接。"""
        with pytest.raises(HTTPException) as ei:
            web.task_stream(kind="nope", request=None)
        assert ei.value.status_code == 400

    def test_symbols_search_rejects_bad_market(self):
        with pytest.raises(HTTPException) as ei:
            web.symbols_search(market="forex", q="EUR")
        assert ei.value.status_code == 400

    def test_backtest_detail_missing_tag_is_404_not_500(self):
        with pytest.raises(HTTPException) as ei:
            web.backtest_detail(tag="不存在的回测标签")
        assert ei.value.status_code == 404

    def test_ai_config_post_requires_base_url(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            "quantbox.ai.review.save_config",
            lambda *a, **k: calls.append(a),
        )
        with pytest.raises(HTTPException) as ei:
            web.ai_config_post({"base_url": "", "api_key": "k", "model": "m"})
        assert ei.value.status_code == 400
        assert not calls, "校验失败仍写了配置"

    def test_ai_config_post_first_time_requires_key(self, monkeypatch):
        calls = []
        monkeypatch.setattr("quantbox.ai.review.load_config", lambda: None)
        monkeypatch.setattr(
            "quantbox.ai.review.save_config", lambda *a, **k: calls.append(a)
        )
        with pytest.raises(HTTPException) as ei:
            web.ai_config_post({"base_url": "https://x", "api_key": "", "model": "m"})
        assert ei.value.status_code == 400
        assert not calls

    def test_ai_models_without_config_is_400_not_network(self, monkeypatch):
        """未配置就该 400；绝不能带着空 base_url 去发请求。"""
        monkeypatch.setattr("quantbox.ai.review.load_config", lambda: None)

        def _boom(*a, **k):
            raise AssertionError("未配置时不该发起网络请求")

        monkeypatch.setattr("requests.get", _boom)
        with pytest.raises(HTTPException) as ei:
            web.ai_models()
        assert ei.value.status_code == 400


# --------------------------------------------------------------- 安全相关契约


class TestSecurityContracts:
    def test_ai_config_never_returns_the_raw_key(self, monkeypatch):
        """/api/ai/config 是面板可读端点, 绝不能把 api_key 原文吐回前端。"""
        secret = "sk-abcdefghijklmnopqrstuvwxyz0123456789"
        monkeypatch.setattr(
            "quantbox.ai.review.load_config",
            lambda: {"api_key": secret, "base_url": "https://x", "model": "m"},
        )
        j = web.ai_config_get()
        blob = json.dumps(j, ensure_ascii=False)
        assert "api_key" not in j, "不该有 api_key 字段"
        assert secret not in blob, "响应里出现了 key 原文"
        assert "****" in j["key_masked"]
        assert secret[4:-4] not in blob, "中段未被遮蔽"

    def test_ai_config_masks_short_keys_entirely(self, monkeypatch):
        """短 key 走 else 分支, 必须整条遮蔽而不是露出大半。"""
        monkeypatch.setattr(
            "quantbox.ai.review.load_config",
            lambda: {"api_key": "short", "base_url": "https://x", "model": "m"},
        )
        j = web.ai_config_get()
        assert j["key_masked"] == "****"
        assert "short" not in json.dumps(j)

    @pytest.mark.parametrize(
        "name",
        [
            "../../../etc/passwd",
            "..\\..\\windows\\system32\\config\\sam",
            "ai_review_2026/../../secret.md",
            "/etc/passwd",
            "ai_review_.md.exe",
            "screen_20260727.json",
            "",
        ],
    )
    def test_ai_review_content_rejects_path_traversal(self, name):
        """文件名走白名单正则 ^ai_(review|prompt)_[0-9_]+\\.md$ , 双端锚定。

        这个端点直接 `REPORT_DIR / name` 再 read_text, 正则是唯一的闸门。
        """
        with pytest.raises(HTTPException) as ei:
            web.ai_review_content(name=name)
        assert ei.value.status_code == 400, f"{name!r} 应被判非法文件名"

    def test_ai_review_content_allows_wellformed_but_missing_as_404(self):
        """合法名但文件不存在 -> 404, 用来区分"名字被拒"和"文件没有"。"""
        with pytest.raises(HTTPException) as ei:
            web.ai_review_content(name="ai_review_19700101_000000.md")
        assert ei.value.status_code == 404

    def test_ai_name_regex_is_anchored_both_ends(self):
        """直接钉住正则本身: 少了 ^ 或 $ 就会放过前后缀攻击。"""
        pat = web._AI_NAME_RE.pattern
        assert pat.startswith("^") and pat.endswith("$"), f"正则未双端锚定: {pat}"


# ---------------------------------------------- 写端点（重定向到 tmp_path）


class TestHoldingsWritesStayInTmp:
    """持仓读写端点会落盘。测试把 HOLDINGS_PATH 指到 tmp_path, 真实文件一次不碰。"""

    @pytest.fixture
    def holdings_file(self, tmp_path, monkeypatch):
        p = tmp_path / "ashare_holdings.json"
        monkeypatch.setattr(web, "HOLDINGS_PATH", p)
        web._price_cache_holdings["prices"] = {}
        return p

    def test_post_rejects_empty_symbol(self, holdings_file):
        with pytest.raises(HTTPException) as ei:
            web.holdings_post({"symbol": "", "buy_price": 10, "qty": 100})
        assert ei.value.status_code == 400
        assert not holdings_file.exists(), "校验失败仍写了文件"

    @pytest.mark.parametrize(
        "payload",
        [
            {"symbol": "600519", "buy_price": 0, "qty": 100},
            {"symbol": "600519", "buy_price": 10, "qty": 0},
            {"symbol": "600519", "buy_price": -1, "qty": 100},
            {"symbol": "600519", "buy_price": 10, "qty": -5},
        ],
    )
    def test_post_rejects_nonpositive_price_or_qty(self, holdings_file, payload):
        with pytest.raises(HTTPException) as ei:
            web.holdings_post(payload)
        assert ei.value.status_code == 400
        assert not holdings_file.exists()

    def test_post_then_get_roundtrip(self, holdings_file):
        web.holdings_post(
            {"symbol": "600519", "buy_price": 1500.0, "qty": 100,
             "buy_date": "2026-07-01"}
        )
        assert holdings_file.exists()
        items = json.loads(holdings_file.read_text("utf-8"))
        assert len(items) == 1
        assert items[0]["symbol"] == "600519"

    def test_broken_stops_counts_positions_below_stop(self, holdings_file,
                                                      monkeypatch):
        """`broken_stops` 是计数。跌破止损必须被数出来 ——

        面板靠这个数字弹提醒；数错了等于止损提醒失效，而界面上看不出任何异常。
        取价 monkeypatch 掉，避免联网。
        """
        web.holdings_post(
            {"symbol": "600519", "buy_price": 1500.0, "qty": 100,
             "stop_price": 1400.0, "buy_date": "2026-07-01"}
        )
        web.holdings_post(
            {"symbol": "000001", "buy_price": 10.0, "qty": 1000,
             "stop_price": 9.0, "buy_date": "2026-07-01"}
        )
        # 600519 跌到 1300(破 1400), 000001 还在 9.5(未破 9.0)
        monkeypatch.setattr(
            web, "_get_holding_prices",
            lambda syms: {"600519": 1300.0, "000001": 9.5},
        )
        j = web.holdings_get()
        assert j["broken_stops"] == 1, f"应只有 1 条跌破止损, 实得 {j['broken_stops']}"
        by_sym = {h["symbol"]: h for h in j["holdings"]}
        assert by_sym["600519"]["dist_to_stop"] < 0
        assert by_sym["000001"]["dist_to_stop"] > 0

    def test_delete_is_scoped_by_symbol_and_date(self, holdings_file):
        """删除按 symbol + buy_date 唯一定位: 同一只股票的另一笔不该被连带删掉。"""
        web.holdings_post(
            {"symbol": "600519", "buy_price": 1500.0, "qty": 100,
             "buy_date": "2026-07-01"}
        )
        web.holdings_post(
            {"symbol": "600519", "buy_price": 1600.0, "qty": 200,
             "buy_date": "2026-07-15"}
        )
        res = web.holdings_delete({"symbol": "600519", "buy_date": "2026-07-01"})
        assert res["removed"] == 1
        left = json.loads(holdings_file.read_text("utf-8"))
        assert len(left) == 1
        assert left[0]["buy_date"] == "2026-07-15"

    def test_delete_missing_entry_removes_nothing(self, holdings_file):
        web.holdings_post(
            {"symbol": "600519", "buy_price": 1500.0, "qty": 100,
             "buy_date": "2026-07-01"}
        )
        res = web.holdings_delete({"symbol": "000001", "buy_date": "2026-07-01"})
        assert res["removed"] == 0
        assert len(json.loads(holdings_file.read_text("utf-8"))) == 1


# ------------------------------------------------- 联网端点（一律 monkeypatch）


class TestPerpStatusNeverHitsNetworkInTests:
    """`perp_demo_status_api` 会调 gather_perp_demo_status 打 OKX(5s 超时)。

    这里把它换成哨兵, 顺便测那个 TTL 缓存 —— 缓存返回陈旧数据是真实 bug 面,
    而"面板显示的仓位其实是几分钟前的"这种错在界面上完全看不出来。
    """

    @pytest.fixture(autouse=True)
    def _reset_cache(self):
        web._perp_status_cache["data"] = None
        web._perp_status_cache["ts"] = 0.0
        yield
        web._perp_status_cache["data"] = None
        web._perp_status_cache["ts"] = 0.0

    def test_returns_gathered_status_and_caches_it(self, monkeypatch):
        calls = []

        def _fake(cfg, symbols, timeout):
            calls.append((cfg, tuple(symbols), timeout))
            return {"ok": True, "n": len(calls)}

        monkeypatch.setattr("quantbox.live.status.gather_perp_demo_status", _fake)

        first = web.perp_demo_status_api()
        assert first == {"ok": True, "n": 1}
        assert len(calls) == 1

        second = web.perp_demo_status_api()
        assert second == {"ok": True, "n": 1}, "第二次应命中缓存"
        assert len(calls) == 1, "TTL 内不该重复请求 OKX"

    def test_cache_expires_after_ttl(self, monkeypatch):
        monkeypatch.setattr(
            "quantbox.live.status.gather_perp_demo_status",
            lambda cfg, symbols, timeout: {"fresh": True},
        )
        web._perp_status_cache["data"] = {"stale": True}
        web._perp_status_cache["ts"] = 0.0  # 远古时间戳 -> 必过期
        assert web.perp_demo_status_api() == {"fresh": True}, (
            "过期缓存被当成新数据返回了"
        )


class TestSmokeStillCoversWhatItClaims:
    """smoke.py 与本文件是分工关系, 别让它悄悄退化。"""

    @pytest.mark.slow
    def test_run_smoke_reports_every_check(self):
        """计数字段必须自洽。

        标 slow: run_smoke 会走 kline 等数据/网络路径, 而 test_web_smoke.py 已经跑了
        两次, 这是第三次。`pytest -m "not slow"` 时跳过。
        """
        from quantbox.web.smoke import run_smoke

        rep = run_smoke()
        assert rep["n_checks"] == len(rep["checks"])
        assert rep["n_passed"] == sum(1 for c in rep["checks"] if c["passed"])
        assert rep["passed"] is (rep["n_passed"] == rep["n_checks"])

    def test_no_network_or_write_endpoint_leaked_into_smoke(self):
        """运维冒烟里绝不该出现联网/写盘/起任务的端点。"""
        from pathlib import Path

        src = Path("quantbox/web/smoke.py").read_text("utf-8")
        forbidden = [
            "ai_models", "ai_run", "ai_config_post", "perp_demo_status_api",
            "tasks_run", "auto_run_trigger", "holdings_post", "holdings_delete",
            "task_stream",
            "wallpaper_api",  # 联网取图并写盘缓存（评审 r2-#13）
        ]
        leaked = [f for f in forbidden if f"web.{f}(" in src]
        assert not leaked, (
            f"这些端点有副作用(联网/写盘/起任务), 不能进运维冒烟: {leaked}"
        )
