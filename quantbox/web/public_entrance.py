"""公网只读入口在 App 侧的第二层闸门（唯一白名单）。

服务器上的 Caddy 只为一个主机名提供 HTTPS，按同一份白名单分流（不要密码，谁拿到链接都能看），
并给转发的每个请求设上 `X-Quantbox-Public-Entrance` 头。App 见到这个头，就再执行一遍
同样的白名单和 GET/HEAD 限制，`/` 只返回模拟交易页。

- 不带头的请求（本机、SSH 隧道）完全不经闸门，行为不变；token 中间件照旧。
- 头只能收紧权限：客户端自带、删掉或改写这个头都拿不到更多东西。
- 精确匹配 `scope["path"]`，区分大小写、不做规范化；`/API/...`、尾斜杠、`//`、`..`
  这类变体一律拒绝，与 Caddy 的失败方向一致。
- 公网的 `/api/paper-trading` 去掉查询串，本金固定用默认的 1 万（网页和 App 本来就只用 1 万）：
  不要密码以后，陌生人换着本金请求也只命中同一份缓存，逼不出重算。
- 两层白名单一致由 `tests/test_public_entrance.py` 锁住；改这里必须同步 Caddyfile 模板
  （`deploy/linux/public_entrance/Caddyfile.template`），并在服务器上重跑公网入口的 install。
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from starlette.responses import JSONResponse

PUBLIC_HEADER = "x-quantbox-public-entrance"
PUBLIC_METHODS: frozenset[str] = frozenset({"GET", "HEAD"})
PUBLIC_PATHS: frozenset[str] = frozenset({  # 精确匹配，不含查询串，共 11 个
    "/",
    "/api/paper-trading",
    "/api/wallpaper",
    "/static/css/qb.css",
    "/static/js/api.js",
    "/static/js/qb_ui.js",
    "/static/js/paper.js",
    "/static/js/main.js",
    "/static/echarts.min.js",
    "/static/manifest.json",
    "/static/icon.svg",
})
DENIED_BODY = {"error": "public_read_only", "detail": "公网入口只读，仅开放模拟交易页"}
PAPER_PATH = "/api/paper-trading"  # 公网请求到这里时去掉查询串（本金用默认值）

_PUBLIC_HEADER_BYTES = PUBLIC_HEADER.encode("latin-1")
_FULL_ONLY_OPEN = "<!--qb:full-only-->"
_FULL_ONLY_CLOSE = "<!--/qb:full-only-->"
_FULL_FLAG = 'data-qb-access="full"'
_PUBLIC_FLAG = 'data-qb-access="public"'
_MARKER_RE = re.compile(re.escape(_FULL_ONLY_OPEN) + "|" + re.escape(_FULL_ONLY_CLOSE))


def is_public_request(headers: Iterable[tuple[bytes, bytes]]) -> bool:
    """ASGI 原始头里有公网标记头（名字不分大小写）即为公网请求，不看取值。"""
    return any(name.lower() == _PUBLIC_HEADER_BYTES for name, _ in headers)


def public_denial(method: str, path: str) -> bool:
    """True 表示公网请求应被拒绝（403）。"""
    return method not in PUBLIC_METHODS or path not in PUBLIC_PATHS


def public_index_html(html: str) -> str:
    """删掉全部 full-only 块，把访问标志换成 public。

    标记不成对或嵌套、`data-qb-access="full"` 不是恰好出现 1 次时抛 ValueError（失败关闭）。
    """
    if html.count(_FULL_FLAG) != 1:
        raise ValueError(f"{_FULL_FLAG} 应恰好出现 1 次，实际 {html.count(_FULL_FLAG)} 次")
    out: list[str] = []
    pos = 0
    depth_open_at = -1
    for m in _MARKER_RE.finditer(html):
        if m.group(0) == _FULL_ONLY_OPEN:
            if depth_open_at >= 0:
                raise ValueError(f"full-only 标记嵌套（位置 {m.start()}）")
            out.append(html[pos:m.start()])
            depth_open_at = m.start()
        else:
            if depth_open_at < 0:
                raise ValueError(f"full-only 结束标记没有对应的开始标记（位置 {m.start()}）")
            depth_open_at = -1
            pos = m.end()
    if depth_open_at >= 0:
        raise ValueError(f"full-only 开始标记没有闭合（位置 {depth_open_at}）")
    out.append(html[pos:])
    return "".join(out).replace(_FULL_FLAG, _PUBLIC_FLAG)


class PublicEntranceGate:
    """纯 ASGI 中间件：带公网标记头且方法或路径不在白名单时直接 403。

    放行的公网 `/api/paper-trading` 请求去掉查询串再往下传（本金固定用默认值）。
    不用 BaseHTTPMiddleware，免得多包一层影响 `/api/task-stream` 的流式响应。
    不写日志（访问记录在 Caddy）。
    """

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") == "http" and is_public_request(scope.get("headers") or ()):
            if public_denial(scope.get("method", ""), scope.get("path", "")):
                response = JSONResponse(
                    DENIED_BODY, status_code=403, headers={"Cache-Control": "no-store"},
                )
                await response(scope, receive, send)
                return
            if scope.get("path") == PAPER_PATH and scope.get("query_string"):
                scope = dict(scope, query_string=b"")
        await self.app(scope, receive, send)


__all__ = [
    "DENIED_BODY",
    "PAPER_PATH",
    "PUBLIC_HEADER",
    "PUBLIC_METHODS",
    "PUBLIC_PATHS",
    "PublicEntranceGate",
    "is_public_request",
    "public_denial",
    "public_index_html",
]
