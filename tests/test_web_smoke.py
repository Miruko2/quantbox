"""面板后端冒烟测试(无视觉 AI 验证网页功能的正解)。

用 FastAPI TestClient 打关键端点, 断言状态码+schema。这套通过 = 面板后端功能正常。
同时验证冒烟框架能抓到坏端点(故意打不存在的路由 -> 非 200)。
"""

from __future__ import annotations

from quantbox.web.smoke import run_smoke


def test_smoke_all_endpoints_pass():
    report = run_smoke()
    # 逐项打印便于定位(pytest -s 可见)
    for c in report["checks"]:
        print(c["name"], c["passed"], c["detail"])
    assert report["passed"], f"面板后端冒烟失败: {[c for c in report['checks'] if not c['passed']]}"


def test_smoke_detects_broken_endpoint(monkeypatch):
    """故意把一个端点改坏(抛异常), run_smoke 应捕获并判该项 failed, 整体 passed=False。"""
    from quantbox.web import app as web
    from quantbox.web.smoke import run_smoke

    def _boom():
        raise RuntimeError("模拟端点崩溃")

    monkeypatch.setattr(web, "health", _boom)
    report = run_smoke()
    assert report["passed"] is False
    health_check = next(c for c in report["checks"] if c["name"] == "GET /api/health")
    assert health_check["passed"] is False
    assert "异常" in health_check["detail"]
