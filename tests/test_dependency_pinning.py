"""依赖声明的守卫。

这套系统的失败模式是"静默错数据"：akshare 的解析层与具体版本强耦合，pandas /
numpy / pyarrow 的行为变化会安静地改变回测结果与不可变制品的哈希。所以直接依赖
必须精确 pin —— 否则换台机器重装就可能拿到不同的数字，而仓库里每份证据包都绑了
内容摘要。

另有一条实测出来的真实缺口：`requests` 在 `data/ashare.py` / `data/events.py` /
`data/news.py` / `ai/review.py` / `research/index_rebalance.py` / `web/app.py`
共 6 处被直接 import，却从未声明——一直靠 akshare 的传递依赖带进来。akshare 哪天
不再依赖它，数据层就断，而且是在联网抓数时才炸。
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REQ = REPO / "requirements.txt"
REQ_DEV = REPO / "requirements-dev.txt"
LOCK = REPO / "requirements-lock.txt"

PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(==|>=|~=|>|<)\s*([^\s#]+)")


def _requirements(path: Path) -> dict[str, tuple[str, str]]:
    out: dict[str, tuple[str, str]] = {}
    for line in path.read_text("utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if not s:
            continue
        m = PIN_RE.match(s)
        assert m, f"无法解析依赖行: {line!r}"
        out[m.group(1).lower()] = (m.group(2), m.group(3))
    return out


class TestFilesExist:
    def test_all_three_files_present(self):
        assert REQ.is_file()
        assert REQ_DEV.is_file(), "开发工具应与运行时依赖分开声明"
        assert LOCK.is_file(), "缺少传递闭包锁文件，环境不可精确重建"


class TestRuntimePinning:
    def test_every_runtime_dep_is_exactly_pinned(self):
        loose = {n: v for n, v in _requirements(REQ).items() if v[0] != "=="}
        assert not loose, f"这些运行时依赖不是精确 pin: {loose}"

    def test_no_unpinned_operators_anywhere_in_the_file(self):
        """连注释外的 `>=` 也不该有——历史上 12/14 个包是 `>=`。"""
        body = "\n".join(
            line.split("#", 1)[0] for line in REQ.read_text("utf-8").splitlines()
        )
        for op in (">=", "~=", ">", "<"):
            assert op not in body, f"requirements.txt 仍出现 {op}"

    def test_requests_is_declared(self):
        """6 处直接 import 却未声明，是实测出来的真实缺口。"""
        assert "requests" in _requirements(REQ), (
            "requests 未声明；它此前仅靠 akshare 传递依赖带进来"
        )

    @pytest.mark.parametrize(
        "pkg",
        ["pandas", "numpy", "pyarrow", "akshare", "baostock", "ccxt", "requests",
         "fastapi", "uvicorn", "typer", "rich", "lightgbm", "matplotlib", "pdfplumber"],
    )
    def test_expected_runtime_dep_present(self, pkg):
        assert pkg in _requirements(REQ)

    def test_only_ruff_is_dev_only(self):
        """只有 ruff 是纯开发工具；pytest **不是**。

        2026-07-27 真实事故：这条断言原本写的是"服务器运行时不需要 pytest / ruff"，
        于是 pytest 被拆进 `requirements-dev.txt`，部署随即以
        `No module named pytest` 失败——因为发布助手会在 release venv 里跑 pytest
        作为切换前的硬门槛（`deploy/linux/quantbox-release`），而那个 venv 只按
        `requirements.txt` 构建。

        错的不是拆分本身，是把一个**部署门槛依赖**归类成了开发便利品。
        判定依据留在 `tests/test_deploy_release_scripts.py`：那里从发布脚本本身推导
        "release venv 会调起哪些模块"，比在这里写死包名更耐改。
        """
        runtime = _requirements(REQ)
        assert "ruff" not in runtime, "服务器不跑 lint，ruff 不该进运行时"
        assert runtime.get("pytest", ("", ""))[0] == "==", (
            "pytest 必须留在 requirements.txt：服务器发布门槛要在 release venv 里跑它"
        )

    def test_dev_file_pins_only_ruff(self):
        dev = _requirements(REQ_DEV)
        assert dev.get("ruff", ("", ""))[0] == "=="
        assert "pytest" not in dev, (
            "pytest 又被挪回 dev 了；它是部署门槛依赖，"
            "见 tests/test_deploy_release_scripts.py 的守卫"
        )


class TestPinsMatchInstalledEnvironment:
    """pin 的版本必须就是当前跑通全量测试的那一组，否则 pin 是假的。"""

    def test_runtime_pins_match_installed(self):
        import importlib.metadata as md

        mismatched = []
        for name, (_op, want) in _requirements(REQ).items():
            try:
                got = md.version(name)
            except md.PackageNotFoundError:
                mismatched.append(f"{name}: 未安装 (声明 {want})")
                continue
            if got != want:
                mismatched.append(f"{name}: 已安装 {got} != 声明 {want}")
        assert not mismatched, "\n".join(mismatched)

    def test_lock_contains_the_direct_deps(self):
        locked = _requirements(LOCK)
        for name in _requirements(REQ):
            assert name in locked, f"{name} 不在锁文件里，闭包不完整"

    def test_lock_is_fully_pinned(self):
        loose = {n: v for n, v in _requirements(LOCK).items() if v[0] != "=="}
        assert not loose, f"锁文件应全为 ==: {loose}"


class TestUpgradeProcedureDocumented:
    def test_requirements_documents_the_contract_test_step(self):
        """升级 akshare 不跑契约测试就等于放行静默错数据。"""
        txt = REQ.read_text("utf-8")
        assert "test_data_contracts.py" in txt
        assert "requirements-lock.txt" in txt, "升级流程需说明如何刷新锁文件"

    def test_readme_points_at_the_dev_file(self):
        readme = (REPO / "README.md").read_text("utf-8")
        assert "requirements-dev.txt" in readme
        assert "requirements-lock.txt" in readme
