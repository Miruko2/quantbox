"""按域拆分 web/app.py 的安全网。

## 为什么需要专门一份

`web/app.py` 曾是 2258 行 / 48 路由的上帝模块，正在按域拆成
`quantbox/web/routers/*.py`。这一刀比拆 CLI 危险，因为外部**伸进**这个模块：

- `smoke.py` 直接调 `web.health()`——路由就是普通函数，这是本项目刻意的"去框架税"约定；
- 58 个模块级名字被 7 个文件按 `web.X` 引用；
- 其中 **13 个被 monkeypatch**（`web.HOLDINGS_PATH`、`web._trigger_task` …）。

处理函数一旦搬走却仍读自己模块的全局量，`monkeypatch.setattr(web, "X", ...)` 就打在
幻影上——测试于是因为错误的原因通过或失败。所以拆分必须保住这个 reach-in 面，
而"保住了"这件事需要被断言，不能靠记性。

## FastAPI 0.139 的延迟包含（本轮真踩到）

`include_router` **不会**把 `APIRoute` 拷进 `app.routes`，只放一个
`fastapi.routing._IncludedRouter` 占位对象，真正的路由到匹配时才展开。
实测：7 个 crypto 路由搬进 router 后经真实 ASGI 请求全部返回 200，
而 `app.routes` 仍是 47 条且不含任何 crypto 路径——**跑完 lifespan 也一样**。
所以凡是要列举路由的地方都必须走 `app.iter_routes()`，直接遍历 `app.routes` 会静默漏报，
看起来就像路由丢了。
"""

from __future__ import annotations

import asyncio

import pytest

from quantbox.web import app as web

# ---- 拆出的域：模块名 -> (路由函数名, ...) ----
SPLIT_DOMAINS: dict[str, tuple[str, ...]] = {
    "crypto": (
        "crypto_data_maturity_api",
        "crypto_radar_api",
        "crypto_radar_forward_api",
        "crypto_radar_forward_analysis_api",
        "crypto_radar_replay_research_api",
        "crypto_experiment_lab_api",
        "crypto_market_structure_api",
        "paper_trading_api",
        "perp_demo_status_api",
    ),
    "ai": (
        "ai_config_get", "ai_config_post", "ai_models",
        "ai_reviews", "ai_review_content", "ai_run",
    ),
    "portfolio": (
        "summary", "equity_curve", "trades", "track_record",
        "backtests", "backtest_detail",
    ),
    "governance": (
        "health", "dashboard_summary", "backlog_history",
        "data_contract_schedule", "public_data_status_api",
    ),
    "ashare": (
        "ashare_observation_api", "ashare_track_outcomes_api", "etf_paper_api", "stock_detail",
        "holdings_get", "holdings_post", "holdings_delete", "ml_ic_history",
        "symbols", "symbols_search", "kline", "screens", "screen_by_date", "events",
    ),
    "tasks": (
        "tasks_status", "tasks_run", "tasks_log", "tasks_history", "task_stream",
        "auto_run_check", "auto_run_trigger", "auto_run_status",
        "startup_data_check", "startup_data_trigger",
    ),
    "ui": ("wallpaper_api",),
}

# 拆出的域顺带带走的模块级状态；app.py 必须再导出**同一个对象**
MOVED_STATE: dict[str, tuple[str, ...]] = {
    "crypto": ("_perp_status_cache", "_PERP_STATUS_CACHE_TTL"),
    "ai": ("_AI_NAME_RE", "_ai_lock"),
    "portfolio": ("_summary_spot", "_summary_futures"),
}

# 刻意**留在** app.py 的共享名字：被多个域共用，或是 monkeypatch 目标。
# 拆出的处理函数要用它们，必须在**函数体内**导入。
SHARED_STAYS_IN_APP = (
    "REPORT_DIR", "LOG_DIR", "HOLDINGS_PATH", "TASK_LOG_DIR",
    "_load_account", "_read_jsonl", "_cost_basis", "_live_prices",
    "_get_holding_prices", "_trigger_task", "_load_task_history",
)

# 已知 API 路径快照。有意新增必须登记，防止拆分/搬迁静默丢路由。
EXPECTED_API_PATHS = {
    "/", "/api/ai/config", "/api/ai/models", "/api/ai/review/{name}",
    "/api/ai/reviews", "/api/ai/run", "/api/ashare-observation",
    "/api/ashare-track-outcomes", "/api/auto-run/check", "/api/auto-run/status",
    "/api/auto-run/trigger", "/api/backlog-history", "/api/backtest/{tag}",
    "/api/backtests", "/api/crypto-data-maturity", "/api/crypto-experiment-lab",
    "/api/crypto-market-structure",
    "/api/crypto-radar", "/api/crypto-radar-forward",
    "/api/crypto-radar-forward-analysis", "/api/crypto-radar-replay-research",
    "/api/dashboard-summary", "/api/data-contract-schedule", "/api/equity",
    "/api/etf-paper", "/api/events", "/api/health", "/api/holdings", "/api/kline", "/api/ml-ic-history",
    "/api/paper-trading", "/api/perp-demo-status", "/api/public-data-status", "/api/screen/{date}",
    "/api/screens", "/api/startup-data/check", "/api/startup-data/trigger",
    "/api/stock-detail", "/api/summary", "/api/symbols", "/api/symbols/search",
    "/api/task-stream/{kind}", "/api/tasks", "/api/tasks/history/{kind}",
    "/api/tasks/log/{kind}", "/api/tasks/run", "/api/track-record", "/api/trades",
    "/api/wallpaper",
}


def _api_paths() -> set[str]:
    return {
        r.path for r in web.iter_routes()
        if getattr(r, "path", "").startswith("/api/") or getattr(r, "path", "") == "/"
    }


class TestRouteTableIntact:
    def test_no_api_path_lost(self):
        missing = EXPECTED_API_PATHS - _api_paths()
        assert not missing, f"路由消失了（很可能是按域拆分的副作用）: {sorted(missing)}"

    def test_new_api_paths_are_declared(self):
        extra = _api_paths() - EXPECTED_API_PATHS
        assert not extra, (
            f"新增了路由但没登记进快照: {sorted(extra)}。"
            "确认是有意新增后加进 EXPECTED_API_PATHS。"
        )

    def test_iter_routes_sees_more_than_raw_routes(self):
        """钉住延迟包含这件事本身。

        只要有域被拆出去，`iter_routes()` 就必须比 `app.routes` 多——否则说明
        `include_router` 的展开逻辑变了（FastAPI 升级），所有靠 `app.routes`
        列举路由的代码都会开始静默漏报。
        """
        assert SPLIT_DOMAINS, "还没有域被拆出, 本断言无意义"
        assert len(web.iter_routes()) > len(web.app.routes), (
            "iter_routes() 没有比 app.routes 多: include_router 可能不再是延迟的, "
            "请复查所有列举路由的代码"
        )

    def test_每个拆出的路由都能被匹配到(self):
        paths = _api_paths()
        for domain, handlers in SPLIT_DOMAINS.items():
            for fn_name in handlers:
                fn = getattr(web, fn_name)
                hit = [r for r in web.iter_routes() if getattr(r, "endpoint", None) is fn]
                assert hit, f"{domain}.{fn_name} 不在路由表里"
                assert hit[0].path in paths


class TestReachInSurfacePreserved:
    """`smoke.py` 与多个测试按 `web.X` 直接用这些名字。搬走后必须仍从 app.py 拿到。"""

    @pytest.mark.parametrize(
        "name",
        sorted({n for names in SPLIT_DOMAINS.values() for n in names}),
    )
    def test_moved_handler_still_on_app_module(self, name):
        assert callable(getattr(web, name, None)), f"web.{name} 不再可用"

    @pytest.mark.parametrize(
        "domain,name",
        [(d, n) for d, names in MOVED_STATE.items() for n in names],
    )
    def test_moved_state_is_the_same_object(self, domain, name):
        """必须是**同一个对象**，不是拷贝。

        `tests/test_web_contracts.py` 直接改 `web._perp_status_cache` 来测 TTL 缓存；
        如果 app.py 再导出的是副本，那测试就在改一个没人读的字典，仍然"通过"。
        """
        import importlib

        mod = importlib.import_module(f"quantbox.web.routers.{domain}")
        assert getattr(web, name) is getattr(mod, name), (
            f"web.{name} 与 routers.{domain}.{name} 不是同一个对象"
        )

    def test_smoke_still_resolves_every_endpoint_it_calls(self):
        """smoke.py 里写的每个 `web.xxx(` 都必须仍在 app 模块上。"""
        import re
        from pathlib import Path

        src = Path("quantbox/web/smoke.py").read_text("utf-8")
        called = set(re.findall(r"\bweb\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", src))
        missing = [n for n in sorted(called) if not hasattr(web, n)]
        assert not missing, f"smoke.py 调用了 app 模块上不存在的名字: {missing}"


class TestRoutersDoNotImportAppAtModuleLevel:
    """router 模块在**导入时**不得引用 app.py，否则循环导入。

    需要共享状态时在处理函数体内 `from quantbox.web.app import X`——`from ... import`
    每次调用都重新读属性，所以 monkeypatch 依然生效，且不产生模块级环。
    """

    @pytest.mark.parametrize("domain", sorted(SPLIT_DOMAINS))
    def test_no_module_level_app_import(self, domain):
        import ast
        from pathlib import Path

        src = Path(f"quantbox/web/routers/{domain}.py").read_text("utf-8")
        tree = ast.parse(src)
        for node in tree.body:  # 只看模块顶层
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "quantbox.web.app"
            ):
                pytest.fail(f"routers/{domain}.py:{node.lineno} 在模块级导入了 app")
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert not a.name.startswith("quantbox.web.app"), (
                        f"routers/{domain}.py:{node.lineno} 在模块级导入了 app"
                    )

    @pytest.mark.parametrize("name", SHARED_STAYS_IN_APP)
    def test_shared_names_still_live_in_app(self, name):
        """这些名字必须留在 app.py 的命名空间里。

        它们被多个域共用或是 monkeypatch 目标。一旦被搬进某个 router，
        `monkeypatch.setattr(web, name, ...)` 就打在幻影上——测试会因为错误的原因通过。
        """
        assert hasattr(web, name), f"web.{name} 不在了；共享名字不该被搬走"

    @pytest.mark.parametrize("domain", sorted(SPLIT_DOMAINS))
    def test_shared_names_are_imported_inside_functions(self, domain):
        """若 router 用到共享名字，必须是函数体内导入。

        用 AST 判断而不是看行首缩进：第一版按文本匹配，结果匹配到了**模块文档字符串
        里解释这件事的散文**（那行以 `from quantbox.web.app import` 开头且在列 0），
        于是 ai / portfolio 两个域被误判。
        """
        import ast
        from pathlib import Path

        src = Path(f"quantbox/web/routers/{domain}.py").read_text("utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "quantbox.web.app":
                assert node.col_offset > 0, (
                    f"routers/{domain}.py:{node.lineno} 在模块级导入了 app 的名字，"
                    "会形成循环导入且让 monkeypatch 失效"
                )


class TestMonkeypatchTargetsAreNotShadowed:
    """全套测试 patch 到 app 模块上的每个名字，都不许被任何 router 的模块级绑定遮蔽。

    ## 这条测试是为什么存在的

    拆 `tasks` 域时踩了一次：`tests/test_autorun.py:195` 会
    `monkeypatch.setattr(app_mod, "datetime", FixedDateTime)` 冻结时钟，而
    `routers/tasks.py` 第一版自己 `from datetime import datetime`——于是
    `startup_data_check` 读的是**真实时钟**，patch 打在幻影上，测试红了一条。

    更糟的是我最初的清点漏掉了这类目标：那次只统计了 app.py 里**定义**的名字
    （函数/类/赋值），把 **import 进来的**名字排除在外，所以 `datetime` 根本没进
    候选集合。实测目标是 20 个而不是 13 个。

    所以这里改为**从测试源码里扫**出所有 patch 目标，而不是维护一份手写清单——
    手写清单正是上次出错的原因。
    """

    ALIASES = ("web", "app_mod", "webapp", "mod")

    @classmethod
    def _patch_targets(cls) -> set[str]:
        import re
        from pathlib import Path

        pat = re.compile(
            r"setattr\(\s*(?:" + "|".join(cls.ALIASES) + r")\s*,\s*"
            r"[\"']([A-Za-z_][A-Za-z0-9_]*)[\"']"
        )
        names: set[str] = set()
        for p in sorted(Path("tests").glob("test_*.py")):
            text = p.read_text("utf-8-sig")
            if "web.app" not in text and "web import app" not in text:
                continue
            names.update(pat.findall(text))
        return names

    def test_scan_finds_targets(self):
        """先证明扫描本身有效——空集合会让下面两条变成永真。"""
        targets = self._patch_targets()
        assert len(targets) >= 15, f"patch 目标扫描结果可疑: {sorted(targets)}"
        assert "datetime" in targets, "应当扫到 datetime（当初漏掉的那个）"

    def test_every_target_resolves_on_app_module(self):
        missing = sorted(n for n in self._patch_targets() if not hasattr(web, n))
        # `X` 之类来自文档示例的占位名要排除
        missing = [n for n in missing if len(n) > 2]
        assert not missing, f"这些 patch 目标不在 app 模块上: {missing}"

    @pytest.mark.parametrize("domain", sorted(SPLIT_DOMAINS))
    def test_router_does_not_shadow_a_patch_target(self, domain):
        """router 的**模块级**绑定不得与 patch 目标同名。

        同名即遮蔽：handler 会读 router 自己的那份，patch app.py 上的那份就没有效果。
        需要用这些名字时必须在函数体内 `from quantbox.web.app import ...`。
        """
        import ast
        from pathlib import Path

        targets = self._patch_targets()
        src = Path(f"quantbox/web/routers/{domain}.py").read_text("utf-8")
        tree = ast.parse(src)
        bound: dict[str, int] = {}
        for node in tree.body:  # 只看模块顶层
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for a in node.names:
                    bound[(a.asname or a.name).split(".")[0]] = node.lineno
            elif isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        bound[t.id] = node.lineno
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                bound[node.target.id] = node.lineno

        clash = sorted(
            f"{n}@L{bound[n]}" for n in bound
            if n in targets and n not in MOVED_STATE.get(domain, ())
        )
        assert not clash, (
            f"routers/{domain}.py 的模块级绑定遮蔽了 monkeypatch 目标: {clash}。"
            "改为在处理函数体内 `from quantbox.web.app import ...`。"
        )


class TestRoutesActuallyResolveOverAsgi:
    """真实 ASGI 请求验证 —— 唯一能区分"延迟占位"和"路由真丢了"的办法。

    不用 `TestClient`: starlette 1.3.1 的 testclient 需要 `httpx2`，而它不是本项目声明的
    依赖；本项目也刻意不吃框架税。手搓 ASGI scope 零依赖，还顺带把鉴权中间件一起走一遍。
    """

    @staticmethod
    async def _get(path: str) -> int:
        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "GET",
            "scheme": "http",
            "path": path,
            "raw_path": path.encode(),
            "query_string": b"",
            "root_path": "",
            "headers": [(b"host", b"127.0.0.1:8000")],
            "client": ("127.0.0.1", 51234),  # 环回, 以通过 token 中间件
            "server": ("127.0.0.1", 8000),
        }
        seen: list[dict] = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            seen.append(msg)

        await web.app(scope, receive, send)
        return next(
            (m["status"] for m in seen if m["type"] == "http.response.start"), -1
        )

    @pytest.mark.parametrize(
        "path",
        [
            "/api/crypto-data-maturity",
            "/api/crypto-radar",
            "/api/crypto-radar-forward",
            "/api/crypto-radar-forward-analysis",
            "/api/crypto-radar-replay-research",
            "/api/crypto-experiment-lab", "/api/crypto-market-structure",
            "/api/ai/config",
            "/api/ai/reviews",
            "/api/summary",
            "/api/equity",
            "/api/trades",
            "/api/track-record",
            "/api/backtests",
            "/api/health",
            "/api/dashboard-summary",
            "/api/backlog-history",
            "/api/data-contract-schedule",
            "/api/public-data-status",
            "/api/holdings",
            "/api/symbols",
            "/api/screens",
            "/api/ml-ic-history",
            "/api/ashare-observation",
        ],
    )
    def test_moved_route_is_reachable(self, path):
        status = asyncio.run(self._get(path))
        assert status not in (404, 405, -1), f"{path} 没被路由到（{status}）"

    def test_monkeypatched_shared_name_still_reaches_moved_handler(self, tmp_path,
                                                                  monkeypatch):
        """核心回归：patch app.py 上的共享名字，必须影响已搬走的处理函数。

        这是整个拆分方案成立与否的关键。若 router 在模块级导入了 `REPORT_DIR`，
        这条会红——而其它测试都不会。
        """
        marker = tmp_path / "ai_review_19700101_000000.md"
        marker.write_text("patched", encoding="utf-8")
        monkeypatch.setattr(web, "REPORT_DIR", tmp_path)
        payload = web.ai_review_content(name="ai_review_19700101_000000.md")
        assert payload["content"] == "patched", (
            "patch web.REPORT_DIR 没能影响搬到 routers/ai.py 的处理函数——"
            "共享名字很可能被模块级导入定死了"
        )

    def test_a_route_left_in_app_still_reachable(self):
        """对照组：留在 app.py 的路由不受影响。"""
        assert asyncio.run(self._get("/api/tasks")) not in (404, 405, -1)

    def test_unknown_path_is_404(self):
        """反向验证：这套 ASGI 驱动确实能区分"路由到了"和"没路由到"。"""
        assert asyncio.run(self._get("/api/definitely-not-a-route")) == 404
