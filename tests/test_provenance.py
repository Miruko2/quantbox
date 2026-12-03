"""code_commit 解析的唯一实现（quantbox/core/provenance.py）的回归。

为什么这些测试值得存在：`code_commit` 是每一份不可变制品的血缘绑定，而
`strict_evidence` / `strict_adjudicator` 对 ``"unknown"`` 是 fail-closed 的。
解析器过严 -> 本机每次落盘都失败；过松 -> 把证据绑到错误的代码状态上。
两个方向都要钉住。
"""

from __future__ import annotations

import subprocess

import pytest

from quantbox.core import provenance as prov
from quantbox.core.provenance import (
    SOURCE_GIT_HEAD,
    SOURCE_INJECTED,
    SOURCE_RELEASE_DIR,
    SOURCE_UNKNOWN,
    UNKNOWN_COMMIT,
    describe_code_commit_source,
    is_commit_sha,
    resolve_code_commit,
    resolve_code_commit_str,
)

FAKE = "0" * 39 + "a"


class TestCommitFormat:
    def test_accepts_40_lowercase_hex(self):
        assert is_commit_sha(FAKE)

    @pytest.mark.parametrize("bad", [
        "",
        None,
        "abc1234",                       # 短 SHA
        FAKE.upper(),                    # 大写
        FAKE + "0",                      # 41 位
        FAKE[:-1] + "g",                 # 非十六进制
        f" {FAKE}",                      # 带空白
    ])
    def test_rejects_everything_else(self, bad):
        assert not is_commit_sha(bad)


class TestReleaseDirectory:
    def test_release_dir_name_is_the_commit(self, tmp_path):
        release = tmp_path / FAKE
        release.mkdir()
        out = resolve_code_commit(release)
        assert out["commit"] == FAKE
        assert out["source"] == SOURCE_RELEASE_DIR

    def test_release_dir_wins_without_calling_git(self, tmp_path, monkeypatch):
        """服务器 release 里没有 .git；这条路径不得依赖 git 可用。"""
        release = tmp_path / FAKE
        release.mkdir()

        def boom(*_a, **_k):  # pragma: no cover - 被调用即失败
            raise AssertionError("git must not be invoked for a release directory")

        monkeypatch.setattr(prov.subprocess, "run", boom)
        assert resolve_code_commit(release)["source"] == SOURCE_RELEASE_DIR

    def test_uppercase_dir_name_is_not_a_release(self, tmp_path):
        release = tmp_path / FAKE.upper()
        release.mkdir()
        assert resolve_code_commit(release)["commit"] == UNKNOWN_COMMIT


class TestGitHead:
    def test_real_repository_resolves_to_head(self):
        """本机（有 .git）必须解析成功。

        这条同时是"Windows 上 --show-toplevel 归一化"的回归：git 返回正斜杠
        路径，若用字符串比较，本机每次严格证据落盘都会 fail-closed。
        """
        out = resolve_code_commit()
        assert out["source"] == SOURCE_GIT_HEAD
        assert is_commit_sha(out["commit"])

    def test_toplevel_path_is_compared_normalized(self):
        """显式核对：git 给的字面量与预期根的字面量确实不同，只有归一化后才相等。"""
        expected = str(prov.ROOT)
        toplevel = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=expected, capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        assert toplevel  # 本机确实在 git 仓库内
        assert prov._same_path(toplevel, expected)

    def test_foreign_git_toplevel_is_rejected(self, monkeypatch, tmp_path):
        """release 落在无关父级仓库下时，格式正确但归属错误的 commit 必须被拒。"""
        other = tmp_path / "someone-elses-repo"
        other.mkdir()
        root = tmp_path / "quantbox-release"
        root.mkdir()

        def fake_git(args, cwd):
            if args[:2] == ["rev-parse", "--show-toplevel"]:
                return 0, str(other)
            return 0, FAKE

        monkeypatch.setattr(prov, "_git", fake_git)
        out = resolve_code_commit(root)
        assert out["commit"] == UNKNOWN_COMMIT
        assert "git_toplevel_is_not_the_expected_root" in out["detail"]

    def test_head_must_be_a_full_sha(self, monkeypatch, tmp_path):
        root = tmp_path / "repo"
        root.mkdir()

        def fake_git(args, cwd):
            if args[:2] == ["rev-parse", "--show-toplevel"]:
                return 0, str(root)
            return 0, "abc1234"  # 短 SHA，旧实现会直接返回它

        monkeypatch.setattr(prov, "_git", fake_git)
        out = resolve_code_commit(root)
        assert out["commit"] == UNKNOWN_COMMIT
        assert "git_head_not_a_full_commit_sha" in out["detail"]

    def test_missing_git_returns_unknown_not_raise(self, monkeypatch, tmp_path):
        root = tmp_path / "repo"
        root.mkdir()
        monkeypatch.setattr(prov, "_git", lambda args, cwd: (-1, ""))
        out = resolve_code_commit(root)
        assert out["commit"] == UNKNOWN_COMMIT
        assert out["source"] == SOURCE_UNKNOWN
        assert out["detail"] == "git_unavailable_or_not_a_repository"

    def test_str_helper_matches_dict(self):
        assert resolve_code_commit_str() == resolve_code_commit()["commit"]


class TestSourceLabel:
    def test_labels_real_resolution(self):
        commit = resolve_code_commit_str()
        assert describe_code_commit_source(commit) == SOURCE_GIT_HEAD

    def test_injected_commit_is_not_claimed_as_git_head(self):
        """测试注入/调用方自带的 commit 不得被标成 git_head。"""
        assert describe_code_commit_source(FAKE) == SOURCE_INJECTED

    def test_unknown_stays_unknown(self):
        assert describe_code_commit_source(UNKNOWN_COMMIT) == SOURCE_UNKNOWN
        assert describe_code_commit_source("") == SOURCE_UNKNOWN


class TestSingleImplementation:
    """三个旧副本必须都委托给共享实现，且各自的公开名字不变。"""

    def test_all_three_call_sites_agree(self):
        from quantbox.market.crypto_radar import _current_code_commit
        from quantbox.production.ashare_observer import _current_commit
        from quantbox.research.strict_evidence import get_code_commit

        expected = resolve_code_commit_str()
        assert get_code_commit() == expected
        assert _current_commit() == expected
        assert _current_code_commit() == expected

    def test_no_module_still_shells_out_to_git_rev_parse(self):
        """除共享实现与本测试外，仓库里不得再出现 git rev-parse 副本。"""
        import re
        from pathlib import Path

        root = Path(prov.__file__).resolve().parents[1]
        offenders = []
        for path in root.rglob("*.py"):
            if path.name == "provenance.py":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if re.search(r'"rev-parse"', text):
                offenders.append(path.relative_to(root).as_posix())
        assert offenders == [], f"duplicate commit resolvers: {offenders}"


class TestNonBindingSourceField:
    """``code_commit_source`` 必须是非绑定字段：加进哈希载荷会让封存的 A2 失效。"""

    def test_sealed_evidence_on_disk_still_verifies(self):
        """已封存的 A2 证据包必须继续校验通过。

        这是"新增字段不得进哈希载荷"最直接的证伪手段：若它被绑进
        content_sha / evidence_logical_sha，旧文件缺这个键就会立刻校验失败。
        """
        from pathlib import Path

        from quantbox.research.strict_evidence import verify_evidence

        root = Path(prov.ROOT)
        sealed = sorted(
            (root / "reports" / "automation" / "strict_pit_evidence").rglob(
                "evidence.json",
            ),
        )
        if not sealed:
            pytest.skip("no sealed evidence on this machine")
        for path in sealed:
            out = verify_evidence(path)
            assert out["valid"], f"{path}: {out['errors']}"

    def test_source_field_does_not_change_the_logical_sha(self):
        """逐位证明：删掉该字段后重算，两个摘要都不变。"""
        from pathlib import Path

        from quantbox.research.strict_evidence import verify_evidence

        root = Path(prov.ROOT)
        sealed = sorted(
            (root / "reports" / "automation" / "strict_pit_evidence").rglob(
                "evidence.json",
            ),
        )
        if not sealed:
            pytest.skip("no sealed evidence on this machine")
        import json
        import tempfile

        obj = json.loads(sealed[0].read_text(encoding="utf-8"))
        obj["code_commit_source"] = SOURCE_INJECTED  # 任意值都不该影响校验
        with tempfile.TemporaryDirectory() as td:
            probe = Path(td) / "evidence.json"
            probe.write_text(
                json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8",
            )
            out = verify_evidence(probe)
        assert out["valid"], out["errors"]
