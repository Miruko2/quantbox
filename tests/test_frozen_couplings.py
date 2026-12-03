"""两个易复发的耦合守卫：冻结费率 与 前端静态资源契约。

## 为什么费率不能"去重"

审计建议把 `strict_evidence.PROTOCOL_EXPECTED_FEES` 改成从 `core.fees.ASHARE_FEES`
派生，理由是"同一组数字声明了两遍"。**这个建议是错的**，照做会削弱保护：

`PROTOCOL_EXPECTED_FEES` 不是配置的副本，而是**冻结协议对代码的期望值**。
`strict_runner.py` 从 `ASHARE_FEES` 构造 `parameters["fees"]`，
`strict_evidence.check_protocol_conformance()` 再拿它和 `PROTOCOL_EXPECTED_FEES`
比对。若改成派生，比对就退化成 `ASHARE_FEES == ASHARE_FEES` 的恒真式，
"有人偷偷改了研究费率"这件事再也不会被发现。

正确的做法是保留两份、并让耦合显式可见：本测试断言两者仍一致。改 `ASHARE_FEES`
会让这里先红，逼人回答"这是要修改已冻结的 A2/A3 协议口径吗"——而不是让下一次
A2 运行以一句含混的 fees mismatch 失败。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "quantbox" / "web" / "static"


# ==================== 1. 冻结费率漂移守卫 ====================


class TestFrozenFeeCoupling:
    def test_ashare_fees_still_match_frozen_protocol_expectation(self):
        from quantbox.core.fees import ASHARE_FEES
        from quantbox.research.strict_evidence import PROTOCOL_EXPECTED_FEES

        actual = {
            "slippage_bps": float(ASHARE_FEES.slippage_bps),
            "commission_rate": float(ASHARE_FEES.commission_rate),
            "min_commission": float(ASHARE_FEES.min_commission),
            "stamp_tax_sell": float(ASHARE_FEES.stamp_tax_sell),
        }
        assert actual == {k: float(v) for k, v in PROTOCOL_EXPECTED_FEES.items()}, (
            "ASHARE_FEES 与 ashare_strict_pit_decision_v1 冻结的费率不再一致。"
            "这会让 A2/A3 的 check_protocol_conformance 以 fees mismatch 失败。"
            "若确实要改协议口径，需走预注册变更，不要只改常量。"
        )

    def test_expected_fees_are_not_derived_from_the_constant(self):
        """守卫这份守卫：`PROTOCOL_EXPECTED_FEES` 必须是字面值。

        一旦有人把它改成从 ASHARE_FEES 派生，上面那条断言就恒真、失去意义。
        """
        src = (
            Path(__file__).resolve().parents[1]
            / "quantbox" / "research" / "strict_evidence.py"
        ).read_text("utf-8")
        block = src.split("PROTOCOL_EXPECTED_FEES", 1)[1].split("}", 1)[0]
        assert "ASHARE_FEES" not in block, (
            "PROTOCOL_EXPECTED_FEES 不能从 ASHARE_FEES 派生——那会让协议一致性检查恒真。"
        )
        assert re.search(r"\d", block), "PROTOCOL_EXPECTED_FEES 应为字面数值"

    def test_strict_runner_sources_fees_from_the_constant(self):
        """另一半耦合：strict_runner 必须用 ASHARE_FEES 构造参数，才有比对的意义。"""
        src = (
            Path(__file__).resolve().parents[1]
            / "quantbox" / "research" / "strict_runner.py"
        ).read_text("utf-8")
        assert "ASHARE_FEES" in src


# ==================== 2. 前端静态资源契约 ====================


def _index_html() -> str:
    return (STATIC / "index.html").read_text("utf-8")


class TestStaticAssetContract:
    def test_all_script_tags_are_deferred(self):
        """1MB 的 echarts 曾在 <head> 同步加载，阻塞解析与首屏。

        全部 script 加 defer 才能既不阻塞、又保住相对执行顺序
        （main.js 顶层就调 loadCockpit()，而 cockpit 渲染依赖 echarts）。
        """
        tags = re.findall(r"<script\b[^>]*>", _index_html())
        assert tags, "index.html 没有 script 标签？"
        missing = [t for t in tags if "defer" not in t]
        assert not missing, f"这些 script 未加 defer，会阻塞首屏: {missing}"

    def test_no_inline_script_blocks(self):
        """内联 script 会先于 defer 脚本执行，破坏顺序假设——不允许新增。"""
        tags = re.findall(r"<script\b[^>]*>", _index_html())
        inline = [t for t in tags if "src=" not in t]
        assert not inline, f"出现内联 script，defer 顺序不再成立: {inline}"

    def test_echarts_loads_before_app_scripts(self):
        html = _index_html()
        pos_echarts = html.find("echarts.min.js")
        first_app = min(
            (html.find(f"js/{name}") for name in ("api.js",) if html.find(f"js/{name}") >= 0),
            default=-1,
        )
        assert pos_echarts >= 0 and first_app > pos_echarts, (
            "echarts 必须排在应用脚本之前，否则 cockpit 首次渲染拿不到 echarts"
        )

    @pytest.mark.parametrize("path", sorted((STATIC / "js").glob("*.js")), ids=lambda p: p.name)
    def test_no_unescaped_error_interpolation(self, path):
        """`${e.message}` 直接进 innerHTML 是注入面；全项目必须走 esc()。"""
        offenders = []
        for i, line in enumerate(path.read_text("utf-8").splitlines(), 1):
            for m in re.finditer(r"\$\{(e\.[A-Za-z_]+)\}", line):
                if f"esc({m.group(1)})" not in line:
                    offenders.append(f"{path.name}:{i}: {m.group(0)}")
        assert not offenders, "未转义就注入 innerHTML:\n" + "\n".join(offenders)
