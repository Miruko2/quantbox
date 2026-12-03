"""公网只读入口的 App 侧闸门（quantbox/web/public_entrance.py）。

带 `X-Quantbox-Public-Entrance` 头的请求只能 GET/HEAD 11 个精确路径，`/` 只返回模拟交易页；
不带头的请求行为不变。ASGI 请求手搓 scope（参照 tests/test_web_router_split.py 的 `_get`），
不用 TestClient（需要未声明的 httpx2）。不联网、不写真实目录。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from quantbox.web import app as web
from quantbox.web import paper_trading as pt
from quantbox.web.public_entrance import (
    DENIED_BODY,
    PUBLIC_HEADER,
    PUBLIC_METHODS,
    PUBLIC_PATHS,
    PublicEntranceGate,
    is_public_request,
    public_denial,
    public_index_html,
)

STATIC = Path(web.STATIC_DIR)
REPO = Path(__file__).resolve().parents[1]
KIT = REPO / "deploy" / "linux" / "public_entrance"
TEMPLATE = KIT / "Caddyfile.template"
INSTALLER = KIT / "install_public_entrance.sh"
PUBLIC_HDR = (PUBLIC_HEADER.encode(), b"1")
INDEX_CACHE_CONTROL = "no-cache, no-store, must-revalidate"

OTHER_PAGES = (
    "cockpit", "screen", "holdings", "ai", "track", "backtest", "crypto-radar",
    "crypto-market-structure", "chart", "overview", "orders", "tasks", "crypto-data", "perp",
)
PAGE_SCRIPTS = (
    "cockpit.js", "overview.js", "chart.js", "drawer.js", "orders.js", "screen.js",
    "holdings.js", "tasks.js", "crypto_data.js", "crypto_radar.js",
    "crypto_market_structure.js", "perp.js", "ai.js", "backtest.js", "track.js",
)


async def _asgi_call(method: str, path: str, *, headers=(), client=("127.0.0.1", 51234),
                     query: bytes = b"", sink: list[dict] | None = None) -> list[dict]:
    """手搓一次 ASGI 请求，返回 send 收到的消息；传入 sink 时消息也写进 sink（异常时仍可检查）。"""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": query,
        "root_path": "",
        "headers": [(b"host", b"127.0.0.1:8000"), *headers],
        "client": client,
        "server": ("127.0.0.1", 8000),
    }
    seen: list[dict] = sink if sink is not None else []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        seen.append(msg)

    await web.app(scope, receive, send)
    return seen


def parse_messages(seen: list[dict]) -> tuple[int, dict[str, str], bytes]:
    start = next((m for m in seen if m["type"] == "http.response.start"), None)
    status = start["status"] if start else -1
    hdrs = {k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in (start or {}).get("headers", [])}
    body = b"".join(m.get("body", b"") for m in seen if m["type"] == "http.response.body")
    return status, hdrs, body


def request(method: str, path: str, **kw) -> tuple[int, dict[str, str], bytes]:
    return parse_messages(asyncio.run(_asgi_call(method, path, **kw)))


def _public_html() -> str:
    status, hdrs, body = request("GET", "/", headers=[PUBLIC_HDR])
    assert status == 200, body[:200]
    return body.decode("utf-8")


def _local_refs(html: str) -> list[str]:
    return re.findall(r'(?:src|href)="([^"]*)"', html)


def _maybe_prepare_body(src: str) -> str:
    start = src.index("async function maybePrepareDailyData()")
    end = src.index("\n}\n", start)
    return src[start:end]


class TestPublicDenial:
    @pytest.mark.parametrize("path", sorted(PUBLIC_PATHS))
    @pytest.mark.parametrize("method", ["GET", "HEAD"])
    def test_whitelisted_paths_pass_for_get_and_head(self, method, path):
        assert public_denial(method, path) is False

    @pytest.mark.parametrize("path", sorted(PUBLIC_PATHS))
    @pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE", "OPTIONS"])
    def test_write_methods_are_denied_everywhere(self, method, path):
        assert public_denial(method, path) is True

    def test_every_other_route_is_denied(self):
        paths = set()
        for route in web.iter_routes():
            path = getattr(route, "path", None)
            if path is None:
                continue
            paths.add(re.sub(r"\{[^}]+\}", "sample", path) or "/")
        assert {"/docs", "/redoc", "/openapi.json", "/static"} <= paths
        assert "/api/holdings" in paths and "/api/perp-demo-status" in paths
        leaked = sorted(p for p in paths - PUBLIC_PATHS if not public_denial("GET", p))
        assert not leaked, f"公网闸门放行了不在白名单里的路由: {leaked}"

    @pytest.mark.parametrize("path", [
        "/API/paper-trading", "/api/paper-trading/", "//api/paper-trading",
        "/static/js/../js/paper.js", "/static/js/tasks.js", "/api/ai/config",
        "/api/perp-demo-status", "/api/health", "",
    ])
    def test_path_variants_are_denied(self, path):
        assert public_denial("GET", path) is True

    def test_header_detection_ignores_value_and_case(self):
        assert is_public_request([(b"x-quantbox-public-entrance", b"")])
        assert is_public_request([(b"X-QUANTBOX-PUBLIC-ENTRANCE", b"1")])
        assert not is_public_request([(b"host", b"x"), (b"x-quantbox-public", b"1")])


class TestGateOverAsgi:
    def test_gate_is_the_outermost_user_middleware(self):
        assert web.app.user_middleware[0].cls is PublicEntranceGate

    def test_public_get_reaches_the_paper_route(self, monkeypatch):
        monkeypatch.setattr(pt, "paper_trading_status",
                            lambda **kw: {"status": "ok", "marker": "reached"})
        status, _, body = request("GET", "/api/paper-trading", headers=[PUBLIC_HDR])
        assert status == 200
        assert json.loads(body)["marker"] == "reached"

    def test_public_get_of_holdings_is_403_with_denied_body(self):
        status, hdrs, body = request("GET", "/api/holdings", headers=[PUBLIC_HDR])
        assert status == 403
        assert json.loads(body) == DENIED_BODY
        assert hdrs.get("cache-control") == "no-store"

    def test_public_post_never_reaches_the_task_trigger(self, monkeypatch):
        calls: list = []
        monkeypatch.setattr(web, "_trigger_task", lambda *a, **k: calls.append((a, k)) or True)
        status, _, body = request("POST", "/api/tasks/run", headers=[PUBLIC_HDR],
                                  query=b"kind=screen")
        assert status == 403
        assert json.loads(body) == DENIED_BODY
        assert calls == []

    @pytest.mark.parametrize("hdr", [
        (b"x-quantbox-public-entrance", b""),
        (b"X-QUANTBOX-PUBLIC-ENTRANCE", b"1"),
    ])
    def test_empty_value_or_uppercase_name_still_counts_as_public(self, hdr):
        status, _, body = request("GET", "/api/holdings", headers=[hdr])
        assert status == 403
        assert json.loads(body)["error"] == "public_read_only"

    def test_without_header_holdings_still_works(self, tmp_path, monkeypatch):
        monkeypatch.setattr(web, "HOLDINGS_PATH", tmp_path / "no_holdings.json")
        status, _, _ = request("GET", "/api/holdings")
        assert status == 200

    def test_token_middleware_still_applies_to_public_requests(self, monkeypatch):
        monkeypatch.delenv(web.DASHBOARD_TOKEN_ENV, raising=False)
        status, _, body = request("GET", "/api/paper-trading", headers=[PUBLIC_HDR],
                                  client=("10.0.0.5", 40000))
        assert status == 403
        assert json.loads(body)["error"] == "dashboard_is_loopback_only"

    def test_public_head_passes_the_gate_and_the_route_answers_405(self):
        status, _, _ = request("HEAD", "/api/paper-trading", headers=[PUBLIC_HDR])
        assert status == 405

    @pytest.mark.parametrize("query", [b"capital_usdt=123", b"capital_usdt=abc", b"x=1&capital_usdt=99999"])
    def test_public_paper_request_always_uses_the_default_capital(self, monkeypatch, query):
        seen: list[dict] = []
        monkeypatch.setattr(pt, "paper_trading_status", lambda **kw: seen.append(kw) or {"status": "ok"})
        status, _, _ = request("GET", "/api/paper-trading", headers=[PUBLIC_HDR], query=query)
        assert status == 200
        assert seen == [{"capital_usdt": 10000.0}]

    def test_local_paper_request_keeps_its_capital(self, monkeypatch):
        seen: list[dict] = []
        monkeypatch.setattr(pt, "paper_trading_status", lambda **kw: seen.append(kw) or {"status": "ok"})
        status, _, _ = request("GET", "/api/paper-trading", query=b"capital_usdt=123")
        assert status == 200
        assert seen == [{"capital_usdt": 123.0}]

    def test_public_wallpaper_request_keeps_its_query(self, monkeypatch):
        from starlette.responses import Response

        from quantbox.web import wallpaper as wp

        seen: list[tuple] = []

        def fake_response(kind, slot, **_kw):
            seen.append((kind, slot))
            return Response(status_code=204)

        monkeypatch.setattr(wp, "wallpaper_response", fake_response)  # 路由在函数体内导入，不联网
        status, _, _ = request("GET", "/api/wallpaper", headers=[PUBLIC_HDR], query=b"kind=mp&slot=2")
        assert status == 204
        assert seen == [("mp", 2)]


class TestPublicIndex:
    def test_public_index_is_html_with_the_same_cache_header(self):
        status, hdrs, _ = request("GET", "/", headers=[PUBLIC_HDR])
        assert status == 200
        assert hdrs["content-type"].startswith("text/html")
        assert hdrs["cache-control"] == INDEX_CACHE_CONTROL

    def test_public_index_only_contains_the_paper_page(self):
        html = _public_html()
        assert 'data-qb-access="public"' in html and 'data-qb-access="full"' not in html
        assert 'id="page-paper"' in html
        for page in OTHER_PAGES:
            assert f'id="page-{page}"' not in html, page
        for needle in ("hd-form", "stock-drawer", 'data-group="today"', "<!--qb:",
                       'id="alert-bar"'):
            assert needle not in html, needle
        for script in PAGE_SCRIPTS:
            assert f"/static/js/{script}" not in html, script
        # 元素本身保留（api.js 加载时绑事件），由 CSS 隐藏
        for kept in ('id="nav"', 'id="subnav-wrap"', 'id="health-badge"', 'id="qb-ro-pill"'):
            assert kept in html, kept

    def test_every_local_reference_is_whitelisted(self):
        refs = _local_refs(_public_html())
        assert refs
        for ref in refs:
            assert not ref.startswith(("http://", "https://", "//")), ref
            if ref.startswith("/"):
                assert ref.split("?", 1)[0] in PUBLIC_PATHS, ref

    def test_without_header_index_bytes_equal_the_file(self):
        status, hdrs, body = request("GET", "/")
        assert status == 200
        assert body == (STATIC / "index.html").read_bytes()
        assert hdrs["cache-control"] == INDEX_CACHE_CONTROL

    def test_index_markers_are_paired(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        assert html.count("<!--qb:full-only-->") == html.count("<!--/qb:full-only-->") >= 7
        assert html.count('data-qb-access="full"') == 1
        public_index_html(html)  # 不抛

    @pytest.mark.parametrize("bad", [
        '<html data-qb-access="full"><!--qb:full-only-->x',
        '<html data-qb-access="full">x<!--/qb:full-only-->',
        '<html data-qb-access="full"><!--qb:full-only--><!--qb:full-only-->x'
        '<!--/qb:full-only--><!--/qb:full-only-->',
        "<html>no flag</html>",
        '<html data-qb-access="full"><p data-qb-access="full"></p>',
    ])
    def test_malformed_markers_fail_closed(self, bad):
        with pytest.raises(ValueError):
            public_index_html(bad)

    def test_well_formed_blocks_are_removed(self):
        html = ('<html data-qb-access="full">a<!--qb:full-only-->SECRET<!--/qb:full-only-->'
                'b<!--qb:full-only-->X<!--/qb:full-only-->c')
        assert public_index_html(html) == '<html data-qb-access="public">abc'


class TestPublicFrontendStatic:
    def test_main_js_boot_is_gated(self):
        src = (STATIC / "js" / "main.js").read_text(encoding="utf-8")
        lines = [ln.strip() for ln in src.splitlines() if ln.strip()]
        assert lines[-1] == "if (!QB_PUBLIC) qbBootFull();"
        assert re.search(r"async function maybePrepareDailyData\(\) \{\s*\n\s*if \(QB_PUBLIC\) return;",
                         src)

    def test_api_js_opens_the_paper_group_in_public_mode(self):
        src = (STATIC / "js" / "api.js").read_text(encoding="utf-8")
        assert 'const QB_PUBLIC = document.documentElement.dataset.qbAccess === "public";' in src
        assert 'QB_PUBLIC ? "paper" : "today"' in src
        assert 'if (QB_PUBLIC) { _openGroup("paper"); return; }' in src

    def test_public_scripts_send_no_writes(self):
        scripts = [ref.split("?", 1)[0] for ref in
                   re.findall(r'<script\b[^>]*\bsrc="([^"]+)"', _public_html())]
        assert "/static/js/paper.js" in scripts and "/static/js/main.js" in scripts
        for ref in scripts:
            assert ref.startswith("/static/"), ref
            src = (STATIC / ref[len("/static/"):]).read_text(encoding="utf-8")
            for verb in ("DELETE", "PUT", "PATCH"):
                assert f'"{verb}"' not in src and f"'{verb}'" not in src, (ref, verb)
            posts = src.count('"POST"') + src.count("'POST'")
            if ref == "/static/js/main.js":
                body = _maybe_prepare_body(src)
                assert posts == body.count('"POST"') + body.count("'POST'") == 1
            else:
                assert posts == 0, ref

    def test_public_html_has_no_write_or_trigger_controls(self):
        html = _public_html()
        for needle in ("tk-startup-run", "hd-add-btn", "hd-save", "ai-save", "ai-run",
                       "ai-fetch-models", "sd-goto-chart", "runStartupData", "runTask"):
            assert needle not in html, needle

    def test_manifest_is_fetched_with_credentials(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        assert re.search(r'<link rel="manifest"[^>]*crossorigin="use-credentials"', html)


class TestThemeStatic:
    """主题底座（qb.css、qb_ui.js）的静态约束。"""

    def test_kpi_dots_take_their_colour_from_the_computed_style(self):
        assert "getComputedStyle" in (STATIC / "js" / "qb_ui.js").read_text(encoding="utf-8")

    def test_stylesheet_references_no_external_files(self):
        css = (STATIC / "css" / "qb.css").read_text(encoding="utf-8")
        # url( 只能是 SVG 滤镜引用 url(#…) 或内嵌的 data: 地址（交易周报卡片的毛笔字子集、墨色笔刷）
        assert "url(" not in re.sub(r'url\((?:#|"data:)', "", css)
        assert "@import" not in css

    def test_index_has_no_inline_style_block(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        assert "<style" not in html
        assert '<link rel="stylesheet" href="/static/css/qb.css?v=7">' in html

    def test_theme_color_matches_the_manifest(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        manifest = json.loads((STATIC / "manifest.json").read_text(encoding="utf-8"))
        assert '<meta name="theme-color" content="#070a11">' in html
        assert manifest["theme_color"] == "#070a11"
        assert manifest["start_url"] == "/#paper"

    def test_qb_ui_script_follows_api_js_outside_full_only_blocks(self):
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        tags = re.findall(r"<script\b[^>]*>", html)
        srcs = [re.search(r'src="([^"?]+)', t).group(1) for t in tags]
        i = srcs.index("/static/js/api.js")
        assert srcs[i + 1] == "/static/js/qb_ui.js"
        assert 'defer src="/static/js/qb_ui.js?v=6"' in html
        stripped = re.sub(r"<!--qb:full-only-->.*?<!--/qb:full-only-->", "", html, flags=re.S)
        assert "/static/js/qb_ui.js" in stripped

    def test_public_html_loads_the_theme(self):
        html = _public_html()
        assert "/static/css/qb.css" in html
        assert "/static/js/qb_ui.js" in html


# ---------------- 公网入口安装件（deploy/linux/public_entrance） ----------------


def _function_body(src: str, name: str) -> str:
    start = src.index(f"\n{name}() {{")
    end = src.index("\n}\n", start)
    return src[start:end]


def _git_bash() -> str | None:
    """本机测试用的 bash：Windows 上只用 Git 自带的（不能落到 WSL 的 System32\\bash.exe）。"""
    if os.name != "nt":
        return shutil.which("bash")
    git = shutil.which("git")
    if not git:
        return None
    cand = Path(git).resolve().parent.parent / "bin" / "bash.exe"
    return str(cand) if cand.is_file() else None


class TestCaddyTemplate:
    def _text(self) -> str:
        raw = TEMPLATE.read_bytes()
        assert b"\r" not in raw, "模板必须是 LF（.gitattributes: deploy/linux/public_entrance/** eol=lf）"
        return raw.decode("utf-8")

    def test_public_matcher_equals_the_app_whitelist(self):
        blocks = re.findall(r"\t@public \{\n\t\tmethod ([^\n]+)\n\t\tpath ([^\n]+)\n\t\}\n", self._text())
        assert len(blocks) == 1
        methods, paths = blocks[0]
        assert set(methods.split()) == set(PUBLIC_METHODS)
        assert set(paths.split()) == set(PUBLIC_PATHS)
        assert len(paths.split()) == len(PUBLIC_PATHS) == 11

    def test_only_the_whitelist_is_proxied_with_the_marker_header(self):
        tpl = self._text()
        handle = (
            "\thandle @public {\n"
            "\t\treverse_proxy 127.0.0.1:8321 {\n"
            '\t\t\theader_up X-Quantbox-Public-Entrance "1"\n'
            "\t\t\theader_up -X-Forwarded-For\n"
            "\t\t\theader_up -Authorization\n"
            "\t\t}\n"
            "\t}\n"
            "\thandle {\n"
            "\t\trespond 403\n"
            "\t}\n"
        )
        assert handle in tpl
        assert tpl.count("reverse_proxy") == 1
        assert tpl.count("handle") == 2

    def test_no_password_and_one_placeholder(self):
        tpl = self._text()
        assert "basic_auth" not in tpl and "basicauth" not in tpl
        assert set(re.findall(r"__QB_[A-Z_]+__", tpl)) == {"__QB_PUBLIC_HOST__"}
        assert "private-prod.example" not in tpl

    def test_one_host_https_only_and_locked_down(self):
        tpl = self._text()
        for needle in (
            "\tadmin off\n",
            "\tpersist_config off\n",
            "\t\tprotocols h1 h2\n",
            "http://__QB_PUBLIC_HOST__ {\n\tredir https://{host}{uri} permanent\n}\n",
            "http:// {\n\tabort\n}\n",
            "\t\t\tdir https://acme-v02.api.letsencrypt.org/directory\n",
            '\t\tX-Robots-Tag "noindex, nofollow"\n',
            "\t\t-Server\n",
            "\t\t\t\trequest>headers delete\n",
            "\t\t\troll_keep_for 336h\n",
        ):
            assert needle in tpl, needle


class TestInstaller:
    def _text(self) -> str:
        raw = INSTALLER.read_bytes()
        assert b"\r" not in raw, "安装脚本必须是 LF"
        return raw.decode("utf-8")

    def test_strict_shell_and_pinned_caddy_key(self):
        sh = self._text()
        assert sh.startswith("#!/usr/bin/env bash\n")
        for needle in ("set -Eeuo pipefail\n", "umask 077\n", "export LC_ALL=C\n",
                       "CADDY_KEY_FPR=65760C51EDEA2017CEA2CA15155B6D79CA56EA34\n"):
            assert needle in sh, needle
        # 指纹核对在写 keyring 之前
        assert sh.index('[[ $fpr == "$CADDY_KEY_FPR" ]]') < sh.index(
            'install -m 0644 "$WORK/caddy.gpg" "$CADDY_KEYRING"')
        assert "(?=" not in sh, "bash 的 =~ 是 POSIX ERE，不支持前瞻"

    def test_fails_closed_and_never_bare_stops(self):
        sh = self._text()
        assert "systemctl disable --now caddy" in _function_body(sh, "on_exit")
        assert "systemctl disable --now caddy" in _function_body(sh, "disable_cmd")
        assert "systemctl stop caddy" not in sh
        install = _function_body(sh, "install_cmd")
        # Caddy 只有在等到证书、自检全部通过之后才算成功
        assert install.index("CADDY_TOUCHED=1") < install.index("apt-get -o DPkg::Lock::Timeout=120 install")
        assert install.index('self_check "$host"') < install.index("CADDY_OK=1")
        assert 'rm -f -- "$POLICY_RC"' in _function_body(sh, "on_exit")

    def test_preflight_is_read_only(self):
        body = _function_body(self._text(), "preflight")
        for forbidden in ("apt-get", "install -", "ufw ", "systemctl enable", "systemctl restart",
                          "systemctl disable", "rm -", "mv ", "chown", "chmod", ">"):
            quiet = body.replace("2>/dev/null", "").replace(">/dev/null", "").replace("2>&1", "")
            assert forbidden not in quiet, forbidden

    def test_install_and_disable_require_root(self):
        sh = self._text()
        for fn in ("install_cmd", "disable_cmd"):
            assert "[[ $EUID -eq 0 ]] ||" in _function_body(sh, fn), fn

    def test_self_check_covers_the_public_contract(self):
        body = _function_body(self._text(), "self_check")
        for needle in ('data-qb-access="public"', '"schema_version"', "/api/holdings", "/static/js/tasks.js",
                       "/docs", '"POST /api/tasks/run"', '"POST /api/paper-trading"', "check_code 301",
                       "http://127.0.0.1/", "https://127.0.0.1/"):
            assert needle in body, needle

    def test_no_password_no_fail2ban_no_real_host(self):
        sh = self._text()
        for forbidden in ("basic_auth", "hash-password", "fail2ban", "private-prod.example"):
            assert forbidden not in sh, forbidden
        assert set(re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", sh)) <= {"127.0.0.1"}

    def test_bash_syntax_and_validators(self):
        bash = _git_bash()
        if bash is None:
            pytest.skip("本机没有可用的 bash")
        path = INSTALLER.as_posix()
        syntax = subprocess.run([bash, "-n", path], capture_output=True, text=True, timeout=60)
        assert syntax.returncode == 0, syntax.stderr
        probe = (
            'QB_LIB_ONLY=1 source "$1"; set +e; shift\n'
            'for h in "$@"; do if qb_valid_host "$h"; then echo "host:$h:ok"; else echo "host:$h:bad"; fi; done\n'
            'for ip in 203.0.113.7 0.0.0.0 256.1.1.1 01.2.3.4 1.2.3; do '
            'if qb_valid_ipv4 "$ip"; then echo "ip:$ip:ok"; else echo "ip:$ip:bad"; fi; done\n'
            'qb_version_ge 2.11.7 2.10.0 && echo "ver:a:ok"; qb_version_ge 2.9.9 2.10.0 || echo "ver:b:ok"\n'
        )
        hosts = ["trade.example.com", "a-1.example.org", "TRADE.example.com", "203.0.113.7",
                 "-bad.example.com", "example", "trade.example.com."]
        out = subprocess.run([bash, "-c", probe, "bash", path, *hosts],
                             capture_output=True, text=True, timeout=60)
        assert out.returncode == 0, out.stderr
        lines = set(out.stdout.split())
        assert {"host:trade.example.com:ok", "host:a-1.example.org:ok"} <= lines
        for bad in hosts[2:]:
            assert f"host:{bad}:bad" in lines, bad
        assert {"ip:203.0.113.7:ok", "ip:0.0.0.0:ok", "ip:256.1.1.1:bad", "ip:01.2.3.4:bad",
                "ip:1.2.3:bad"} <= lines
        assert {"ver:a:ok", "ver:b:ok"} <= lines


class TestReadmes:
    def test_linux_readme_allows_only_the_read_only_public_page(self):
        text = (REPO / "deploy" / "linux" / "README.md").read_text(encoding="utf-8")
        assert "No public dashboard exposure" not in text
        assert "or add a public reverse proxy" not in text
        for needle in ("`public_entrance/`", "no password", "never proxy the full console",
                       "sudo systemctl disable --now caddy", "b6c7b86", "release the app, then run "
                       "`install_public_entrance.bat` again"):
            assert needle in text, needle

    def test_windows_readme_documents_the_three_bats(self):
        text = (REPO / "deploy" / "windows" / "README.md").read_text(encoding="utf-8")
        assert "不会开放公网端口" not in text
        for needle in ("## 公网只读页", "不要密码", "install_public_entrance.bat", "check_public_entrance.bat",
                       "disable_public_entrance.bat", "public-entrance.json", "b6c7b86", "先发布，再重跑"):
            assert needle in text, needle
