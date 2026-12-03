"""面板 JS 的语法与契约可见性守卫。

## 为什么需要语法守卫

本仓库没有前端构建步骤，`static/js/*.js` 是直接被浏览器加载的裸文件——**任何语法
错误都不会在测试里出现，只会在用户打开页面时白屏**。本轮改 `cockpit.js` 时就真的
写坏过一次：插入位置用了 `find("function ")`，结果匹配到 `async function loadCockpit`
里的 `function`，把 `async` 和 `function` 劈开了。是 `node --check` 抓到的，
没有它这个错会一路进仓库。

`node` 不是本项目的依赖，所以缺 node 时这些用例 skip（与联网契约测试同样的口径：
skip 不等于通过）。

## 为什么需要契约可见性守卫

`cockpit.js` 原来用 `cpData.intersection_status || {state:"no_screen", ...}`。
方向是**保守**的（永远 validated:false，绝不宣称高置信度），所以它 fail-safe；
但它 **不 fail-visible**——后端改名/漏字段时长得和"今天确实没交集"一模一样，
运维看不出来。后端侧该字段已由 `quantbox/web/smoke.py` 守卫，这里补页面侧。
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parents[1] / "quantbox" / "web" / "static"
JS_DIR = STATIC / "js"

node = shutil.which("node")
requires_node = pytest.mark.skipif(node is None, reason="node 不可用；skip 不等于通过")


@requires_node
@pytest.mark.parametrize("path", sorted(JS_DIR.glob("*.js")), ids=lambda p: p.name)
def test_js_file_parses(path):
    """裸 JS 没有构建步骤兜底，语法错误只会在浏览器里白屏。"""
    r = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, f"{path.name} 语法错误:\n{r.stderr[:600]}"


class TestCockpitContractVisibility:
    def _src(self) -> str:
        return (JS_DIR / "cockpit.js").read_text("utf-8")

    def test_helper_exists(self):
        src = self._src()
        assert "function cockpitContract(" in src
        assert "function cockpitContractWarning(" in src

    def test_no_bare_or_fallback_fabricates_a_state(self):
        """禁止的是"用裸 || 伪造业务状态"，不是所有 || 兜底。

        `(cpData.intersection_status || {}).reason || ""` 这类只兜一个空字符串的
        展示默认值是无害的：它不声称任何状态。危险的是
        `|| {state:"no_screen", validated:false}` —— 那会造出一个看起来正常的结论。
        """
        src = self._src()
        assert 'cpData.intersection_status || {state:' not in src
        assert 'cpData.ml_status || {state:' not in src

    def test_benign_display_default_is_still_allowed(self):
        """对照组：确认上一条没有把无害的展示默认值也一起禁掉。"""
        src = self._src()
        assert '(cpData.intersection_status || {}).reason' in src

    def test_all_three_sites_routed_through_the_helper(self):
        src = self._src()
        assert src.count("cockpitContract(cpData,") == 3

    def test_fallback_stays_conservative(self):
        """可见性不能换来"更乐观"：替代值必须仍是 validated:false / no_screen。"""
        src = self._src()
        assert "validated:false" in src
        assert 'state:"no_screen"' in src
        # 绝不允许把缺字段替换成"已验证"
        assert "validated:true" not in src.replace(" ", "")
        assert 'state:"champion"' not in src

    def test_warning_is_rendered_into_a_real_container(self):
        src = self._src()
        assert 'cockpitContractWarning(interStatus, mlStatus)' in src
        assert '$("#cp-contract-warn")' in src
        html = (STATIC / "index.html").read_text("utf-8")
        assert 'id="cp-contract-warn"' in html, "容器不存在，告警会静默丢弃"

    def test_warning_text_says_it_is_not_a_normal_state(self):
        """措辞必须明确"这不是今天没有交集"，否则等于换个说法继续误导。"""
        src = self._src()
        assert "接口契约异常" in src
        assert "不是" in src

    def test_cache_key_bumped_so_browsers_pick_it_up(self):
        html = (STATIC / "index.html").read_text("utf-8")
        assert "js/cockpit.js?v=10" in html
        assert "js/cockpit.js?v=9" not in html

    def test_helper_uses_hasownproperty_not_truthiness_only(self):
        """区分"字段不存在"与"字段存在但是 falsy"，后者不该报契约异常。"""
        src = self._src()
        assert "hasOwnProperty.call(obj, key)" in src


class TestBackendStillGuardsTheSameField:
    def test_smoke_asserts_intersection_status_present(self):
        """页面侧可见性不替代后端侧守卫，两边都要在。"""
        smoke = (
            Path(__file__).resolve().parents[1] / "quantbox" / "web" / "smoke.py"
        ).read_text("utf-8")
        assert '"intersection_status" in j' in smoke


class TestPerpReliabilityVisibility:
    def _src(self) -> str:
        return (JS_DIR / "perp.js").read_text("utf-8")

    def test_reliability_history_is_rendered(self):
        src = self._src()
        assert "s.reliability_history" in src
        assert "长期 Demo 可靠性证据" in src
        assert "uncovered_stop_samples" in src
        assert "max_intrasession_gap_seconds" in src

    def test_invalid_chain_is_fail_visible(self):
        src = self._src()
        assert 'reliability.status === "invalid_chain"' in src
        assert "链校验失败" in src
        assert "链错误" in src

    def test_page_does_not_mislabel_reliability_as_alpha_or_promotion(self):
        src = self._src()
        assert "不代表 alpha、SLO 达标、策略晋级或真实资金许可" in src

    def test_cache_key_bumped(self):
        html = (STATIC / "index.html").read_text("utf-8")
        assert "js/perp.js?v=5" in html
        assert "js/perp.js?v=4" not in html
