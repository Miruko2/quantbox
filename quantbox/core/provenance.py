"""代码血缘（code_commit）解析的唯一实现。

为什么需要这个模块：`git rev-parse HEAD` 此前被逐字复制到 3 个模块里
（`research/strict_evidence.get_code_commit`、`production/ashare_observer._current_commit`、
`market/crypto_radar._current_code_commit`），而三份实现的行为并不一致：

  * 只有 `crypto_radar` 那份认得"原子 release 目录名就是 40 位 commit"这件事。
    服务器 release 由 `git archive` 部署，目录里**没有 .git**，因此另外两份在
    服务器上一律返回 ``"unknown"``。`strict_evidence.build_evidence()` 与
    `strict_adjudicator` 对 unknown 是 fail-closed 的，于是**即使 8/9 月语料齐全，
    A3 也会在证据落盘阶段失败**；而 `ashare_observer` 不 fail-closed，它会把
    ``code_commit="unknown"`` 写进每一份日观察制品，边采集边污染血缘台账。
  * 另外两份都**不校验返回值格式**，只看 ``returncode == 0``。而 `git rev-parse`
    会向父目录搜索：release 目录若落在某个无关 git 仓库下面，会拿到一个
    **格式正确但归属错误**的 commit，然后顺利通过 ``!= "unknown"`` 那道门。
    这比返回 unknown 危险——unknown 会停，错 commit 会静默把不可变证据绑到
    一个不存在的代码状态上。

解析顺序（固定，改动会改变证据的信任语义）：
  1. 受信任的原子 release 路径：根目录名本身是 40 位小写十六进制 -> 直接采用；
  2. 否则确认 ``git rev-parse --show-toplevel`` 就是**预期的仓库根**
     （逐路径归一化比较，不是字符串比较，见下）；
  3. 再读 ``git rev-parse HEAD`` 并校验为 40 位小写十六进制；
  4. 其余情况返回 ``"unknown"``，由调用方 fail-closed。

Windows 上第 2 步有一个必须归一化的坑：``--show-toplevel`` 返回的是正斜杠路径
（例如 ``C:/workspace/quantbox``），而 ``Path(__file__).parents[2]`` 是
反斜杠，盘符大小写也可能不同。直接用字符串 ``==`` 会永远不相等，于是**本机每一次
严格证据落盘都会 fail-closed**，包括复现 A2。因此比较走 ``resolve()`` +
``os.path.normcase``，并有测试钉住。

同时返回 ``source``：``release_dir`` 与 ``git_head`` 的信任程度不同（前者是部署
产物，后者是工作树状态），把两条路径压成一个"可解析"布尔值会让排查失去方向。
``source`` 属于**非绑定**字段——不得加进任何已落盘制品的哈希载荷，否则会改变
既有摘要并让封存的证据校验失败。
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from quantbox.paths import ROOT

__all__ = [
    "COMMIT_RE",
    "SOURCE_GIT_HEAD",
    "SOURCE_INJECTED",
    "SOURCE_RELEASE_DIR",
    "SOURCE_UNKNOWN",
    "UNKNOWN_COMMIT",
    "describe_code_commit_source",
    "is_commit_sha",
    "resolve_code_commit",
    "resolve_code_commit_str",
]

# 40 位小写十六进制。大写/短 SHA/带后缀一律不接受：制品之间要能逐字比对。
COMMIT_RE = re.compile(r"[0-9a-f]{40}")

UNKNOWN_COMMIT = "unknown"

SOURCE_RELEASE_DIR = "release_dir"
SOURCE_GIT_HEAD = "git_head"
SOURCE_UNKNOWN = "unknown"
# 被绑定的 commit 不等于解析器当下算出来的那个（测试注入、或调用方自带 commit）。
# 这种情况下**不得**声称它来自 git_head/release_dir——留痕的价值就在于不说谎。
SOURCE_INJECTED = "unverified_injected"

_GIT_TIMEOUT_SECONDS = 10


def is_commit_sha(value: object) -> bool:
    """是否为 40 位小写十六进制 commit。"""
    return isinstance(value, str) and COMMIT_RE.fullmatch(value) is not None


def _same_path(left: Path | str, right: Path | str) -> bool:
    """跨平台路径等价比较：先 resolve 再 normcase。

    Windows 上 ``git rev-parse --show-toplevel`` 返回正斜杠且盘符大小写不定，
    字符串比较会给出假阴性（-> 全部 fail-closed）。
    """
    try:
        a = Path(left).resolve()
        b = Path(right).resolve()
    except OSError:
        return False
    return os.path.normcase(str(a)) == os.path.normcase(str(b))


def _git(args: list[str], cwd: Path) -> tuple[int, str]:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
        )
    except (OSError, subprocess.SubprocessError):
        return -1, ""
    return out.returncode, (out.stdout or "").strip()


def resolve_code_commit(root: Path | str | None = None) -> dict:
    """解析当前代码血缘。

    返回 ``{"commit", "source", "root", "detail"}``。``commit`` 为
    ``UNKNOWN_COMMIT`` 时 ``source`` 也是 ``SOURCE_UNKNOWN``，``detail`` 给出
    为什么解析不出来——不可解析的原因本身就是排查线索，不能吞掉。
    """
    expected = Path(root) if root is not None else ROOT
    try:
        expected = expected.resolve()
    except OSError:
        return {
            "commit": UNKNOWN_COMMIT,
            "source": SOURCE_UNKNOWN,
            "root": str(expected),
            "detail": "root_path_unresolvable",
        }

    # 1. 原子 release：目录名就是完整 commit，且目录里没有 .git。
    if COMMIT_RE.fullmatch(expected.name):
        return {
            "commit": expected.name,
            "source": SOURCE_RELEASE_DIR,
            "root": str(expected),
            "detail": "release_directory_name_is_the_commit",
        }

    # 2. 必须是**这个**仓库的 git 树，而不是某个无关的父级仓库。
    rc, toplevel = _git(["rev-parse", "--show-toplevel"], expected)
    if rc != 0 or not toplevel:
        return {
            "commit": UNKNOWN_COMMIT,
            "source": SOURCE_UNKNOWN,
            "root": str(expected),
            "detail": "git_unavailable_or_not_a_repository",
        }
    if not _same_path(toplevel, expected):
        return {
            "commit": UNKNOWN_COMMIT,
            "source": SOURCE_UNKNOWN,
            "root": str(expected),
            "detail": (
                "git_toplevel_is_not_the_expected_root; "
                f"toplevel={toplevel} expected={expected}"
            ),
        }

    # 3. HEAD 必须是 40 位小写十六进制，格式不符不接受。
    rc, head = _git(["rev-parse", "HEAD"], expected)
    if rc != 0 or not is_commit_sha(head):
        return {
            "commit": UNKNOWN_COMMIT,
            "source": SOURCE_UNKNOWN,
            "root": str(expected),
            "detail": f"git_head_not_a_full_commit_sha; head={head!r}",
        }
    return {
        "commit": head,
        "source": SOURCE_GIT_HEAD,
        "root": str(expected),
        "detail": "git_rev_parse_head_in_expected_repository",
    }


def resolve_code_commit_str(root: Path | str | None = None) -> str:
    """只要 commit 字符串；解析不出来时返回 ``"unknown"``（调用方 fail-closed）。"""
    return resolve_code_commit(root)["commit"]


def describe_code_commit_source(
    commit: str, root: Path | str | None = None,
) -> str:
    """给**已经被绑定**的 commit 标注它的来源标签（非绑定字段）。

    刻意不改变绑定值本身：制品里的 ``code_commit`` 仍由调用方各自的
    ``get_code_commit()`` 决定，这样既有的 monkeypatch 面（8 个测试文件按模块名
    patch 那个函数）完全不变——v81 拆 `web/app.py` 时的教训是：动了 patch 目标
    就会让测试因为**错误的原因**通过或失败。

    若传入的 commit 与解析器当下算出来的不一致（测试注入、或调用方自带），返回
    ``SOURCE_INJECTED`` 而不是硬报 git_head。
    """
    if not commit or commit == UNKNOWN_COMMIT:
        return SOURCE_UNKNOWN
    resolved = resolve_code_commit(root)
    if resolved["commit"] == commit:
        return resolved["source"]
    return SOURCE_INJECTED
