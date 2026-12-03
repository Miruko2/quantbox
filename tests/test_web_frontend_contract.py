"""前端契约快照：换样式不许改动页面的数据逻辑。

冻结 quantbox/web/static/js/ 下每个 JS 的 5 个指标：API 路径字面量集合、setInterval 次数、
setTimeout 次数、loaders 键集合、`method:` 出现次数。BASELINE 由过程脚本从
`git show b020a46:quantbox/web/static/js/<文件>` 一次性算出后写成字面量；测试运行时只读
当前文件，不调用 git（发布包和离线包里没有 .git）。路径按原文扫描，注释里的路径也算，
所以含 `/api/` 的注释不要删。

唯一允许的新文件是 qb_ui.js（壁纸与点阵组件）：API 路径只能是 /api/wallpaper，
不注册 loaders，不出现 `method:`，定时器不限。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

JS_DIR = Path(__file__).resolve().parents[1] / "quantbox" / "web" / "static" / "js"

BASELINE = {
    "ai.js": {
        "api": {"/api/ai/config", "/api/ai/models", "/api/ai/review/", "/api/ai/reviews", "/api/ai/run", "/api/screens"},
        "setInterval": 0, "setTimeout": 1,
        "loaders": {"ai"}, "method": 2,
    },
    "api.js": {
        "api": {"/api/auto-run/status", "/api/chart/GRID/AXIS/calcMA", "/api/health", "/api/holdings"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": set(), "method": 0,
    },
    "backtest.js": {
        "api": {"/api/backtest/", "/api/backtests"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"backtest"}, "method": 0,
    },
    "chart.js": {
        "api": {"/api/kline", "/api/symbols", "/api/symbols/search"},
        "setInterval": 0, "setTimeout": 2,
        "loaders": {"chart"}, "method": 0,
    },
    "cockpit.js": {
        "api": {"/api/ashare-observation", "/api/ashare-track-outcomes", "/api/dashboard-summary"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"cockpit"}, "method": 0,
    },
    "crypto_data.js": {
        "api": {"/api/crypto-data-maturity", "/api/public-data-status"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"crypto-data"}, "method": 0,
    },
    "crypto_market_structure.js": {
        "api": {"/api/crypto-market-structure"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"crypto-market-structure"}, "method": 0,
    },
    "crypto_radar.js": {
        "api": {"/api/crypto-experiment-lab", "/api/crypto-radar", "/api/crypto-radar-forward",
                "/api/crypto-radar-forward-analysis"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"crypto-radar"}, "method": 0,
    },
    "drawer.js": {
        "api": {"/api/kline", "/api/stock-detail"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": set(), "method": 0,
    },
    "holdings.js": {
        "api": {"/api/holdings"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"holdings"}, "method": 2,
    },
    "main.js": {
        "api": {"/api/startup-data/check", "/api/startup-data/trigger"},
        "setInterval": 3, "setTimeout": 0,
        "loaders": set(), "method": 1,
    },
    "orders.js": {
        "api": {"/api/events", "/api/trades"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"orders"}, "method": 0,
    },
    "overview.js": {
        "api": {"/api/equity", "/api/summary"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"overview"}, "method": 0,
    },
    "paper.js": {
        "api": {"/api/chart/GRID/AXIS/loaders", "/api/paper-trading"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"paper"}, "method": 0,
    },
    "perp.js": {
        "api": {"/api/perp-demo-status"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"perp"}, "method": 0,
    },
    "screen.js": {
        "api": {"/api/screen/", "/api/screens"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"screen"}, "method": 0,
    },
    "tasks.js": {
        "api": {"/api/startup-data/check", "/api/startup-data/trigger", "/api/task-stream/", "/api/tasks",
                "/api/tasks/history/", "/api/tasks/log/", "/api/tasks/run"},
        "setInterval": 1, "setTimeout": 0,
        "loaders": {"tasks"}, "method": 2,
    },
    "track.js": {
        "api": {"/api/ml-ic-history", "/api/track-record"},
        "setInterval": 0, "setTimeout": 0,
        "loaders": {"track"}, "method": 0,
    },
}

NEW_FILES = {"qb_ui.js": {"/api/wallpaper"}}


def metrics(src: str) -> dict:
    """与生成 BASELINE 的过程脚本用同一套正则。"""
    keys = set(re.findall(r"loaders\[\s*[\"']([\w\-]+)[\"']\s*\]\s*=(?!=)", src))
    keys |= set(re.findall(r"loaders\.(\w+)\s*=(?!=)", src))
    return {
        "api": set(re.findall(r"/api/[\w\-/]+", src)),
        "setInterval": len(re.findall(r"setInterval\s*\(", src)),
        "setTimeout": len(re.findall(r"setTimeout\s*\(", src)),
        "loaders": keys,
        "method": len(re.findall(r"\bmethod\s*:", src)),
    }


def _read(name: str) -> str:
    return (JS_DIR / name).read_text(encoding="utf-8")


def test_js_file_set_is_baseline_plus_allowed_new_files():
    present = {p.name for p in JS_DIR.glob("*.js")}
    assert present == set(BASELINE) | set(NEW_FILES)


@pytest.mark.parametrize("name", sorted(BASELINE))
def test_page_script_data_logic_is_unchanged(name):
    assert metrics(_read(name)) == BASELINE[name]


@pytest.mark.parametrize("name", sorted(NEW_FILES))
def test_new_script_only_talks_to_allowed_endpoints(name):
    m = metrics(_read(name))
    assert m["api"] <= NEW_FILES[name]
    assert m["loaders"] == set()
    assert m["method"] == 0


def test_metrics_regexes_still_see_what_they_are_meant_to_see():
    """对照组：确认正则没有失效成"什么都匹配不到"。"""
    src = ('loaders["crypto-data"] = loadX; loaders.ai = loadAi; if (loaders.ai == null) {}\n'
           'api("/api/paper-trading?x=1"); fetch("/api/tasks/run", {method: "POST"});\n'
           'setInterval(f, 1); setTimeout (g, 2);')
    m = metrics(src)
    assert m["loaders"] == {"crypto-data", "ai"}
    assert m["api"] == {"/api/paper-trading", "/api/tasks/run"}
    assert (m["setInterval"], m["setTimeout"], m["method"]) == (1, 1, 1)
