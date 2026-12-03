"""不可重建数据归档测试。

重点是"备份成功"这件事本身不能撒谎：空归档、被改过的归档、缺成员、内容不符都必须报错。
"""

from __future__ import annotations

import json
import os
import tarfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from quantbox.production.data_archive import (
    EXCLUDED_WITH_REASON,
    IRREPLACEABLE,
    DataArchiveError,
    build_archive,
    build_manifest,
    collect_files,
    list_archives,
    verify_archive,
)


def _make_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    (root / "data" / "pit").mkdir(parents=True)
    (root / "data" / "pit" / "spot_20260713.parquet").write_bytes(b"pit-snapshot")
    (root / "data" / "pit" / "spot_20260713.parquet.sync.json").write_text(
        '{"closed": true}', encoding="utf-8",
    )
    (root / "data" / "events").mkdir(parents=True)
    (root / "data" / "events" / "hist_events.parquet").write_bytes(b"events")
    (root / "data" / "events" / "daily").mkdir()
    (root / "data" / "events" / "daily" / "20260713.parquet").write_bytes(b"daily")
    (root / "data" / "crypto_perp").mkdir(parents=True)
    (root / "data" / "crypto_perp" / "btc_1m.parquet").write_bytes(b"exec-track")
    # 交易日历快照：完整月判定的基准尺，丢了完整性断言无法复现。
    (root / "data" / "calendar").mkdir(parents=True)
    (root / "data" / "calendar" / "ashare_trading_days_20260801T010203Z.parquet").write_bytes(
        b"calendar",
    )
    (
        root / "data" / "calendar"
        / "ashare_trading_days_20260801T010203Z.parquet.sync.json"
    ).write_text('{"kind": "ashare_trading_calendar_snapshot"}', encoding="utf-8")
    (root / "reports" / "automation" / "observations" / "2026-07-13").mkdir(parents=True)
    (
        root / "reports" / "automation" / "observations" / "2026-07-13" / "obs.json"
    ).write_text('{"observation_sha256": "x"}', encoding="utf-8")
    (root / "reports" / "experiments").mkdir(parents=True)
    (root / "reports" / "experiments" / "holdout_lock.json").write_text(
        '{"consumed": []}', encoding="utf-8",
    )
    # 可重下的行情必须被排除
    (root / "data" / "ashare").mkdir(parents=True)
    (root / "data" / "ashare" / "600000_1d.parquet").write_bytes(b"x" * 4096)
    return root


class TestSelection:
    def test_irreplaceable_categories_are_declared(self):
        assert set(IRREPLACEABLE) == {
            "pit_and_events", "forward_ledgers", "governance",
            "daily_reports", "execution_tracks",
        }
        assert EXCLUDED_WITH_REASON, "排除项必须带理由，避免被当成漏备份"

    def test_collect_includes_pit_and_excludes_redownloadable(self, tmp_path):
        root = _make_root(tmp_path)
        found = collect_files(root)
        flat = {p.as_posix() for paths in found.values() for p in paths}
        assert "data/pit/spot_20260713.parquet" in flat
        assert "data/pit/spot_20260713.parquet.sync.json" in flat
        assert "data/events/daily/20260713.parquet" in flat
        assert "reports/automation/observations/2026-07-13/obs.json" in flat
        assert "reports/experiments/holdout_lock.json" in flat
        assert "data/crypto_perp/btc_1m.parquet" in flat
        assert not any(p.startswith("data/ashare/") for p in flat)

    def test_calendar_snapshot_and_sidecar_are_archived(self, tmp_path):
        """交易日历快照必须进归档：它是完整月判定的基准尺。

        不进归档的话，它会成为整个体系里唯一没有备份的制品，而且后果最不对称：
        所有 parquet 一个字节不丢，但 8/9 月的完整性断言无法复现。
        """
        root = _make_root(tmp_path)
        flat = {p.as_posix() for paths in collect_files(root).values() for p in paths}
        stem = "data/calendar/ashare_trading_days_20260801T010203Z.parquet"
        assert stem in flat
        assert f"{stem}.sync.json" in flat

    def test_server_scope_includes_the_calendar(self):
        from quantbox.production.data_archive import SERVER_IRREPLACEABLE

        assert "data/calendar" in SERVER_IRREPLACEABLE

    def test_unknown_category_fails_closed(self, tmp_path):
        with pytest.raises(DataArchiveError, match="unknown categories"):
            collect_files(tmp_path, ("not_a_category",))

    def test_manifest_hashes_every_file(self, tmp_path):
        root = _make_root(tmp_path)
        manifest = build_manifest(root)
        assert manifest["file_count"] == sum(
            t["files"] for t in manifest["totals"].values()
        )
        for item in manifest["files"].values():
            assert len(item["sha256"]) == 64
            assert item["bytes"] > 0
        assert len(manifest["manifest_sha256"]) == 64

    def test_manifest_is_content_addressed(self, tmp_path):
        root = _make_root(tmp_path)
        first = build_manifest(root)["manifest_sha256"]
        (root / "data" / "pit" / "spot_20260713.parquet").write_bytes(b"tampered")
        assert build_manifest(root)["manifest_sha256"] != first


class TestArchive:
    def test_create_and_verify(self, tmp_path):
        root = _make_root(tmp_path)
        out = tmp_path / "backups"
        result = build_archive(root, out)
        archive = result["archive"]
        assert archive.exists()
        assert result["manifest_path"].exists()
        assert not list(out.glob("*.tmp"))

        check = verify_archive(archive)
        assert check["valid"] is True, check["errors"]
        assert check["checked_files"] == result["manifest"]["file_count"]

    def test_create_and_verify_preserved_hardlink(self, tmp_path):
        root = _make_root(tmp_path)
        source = root / "data" / "pit" / "spot_20260713.parquet"
        alias = root / "data" / "pit" / "spot_20260713-copy.parquet"
        os.link(source, alias)

        result = build_archive(root, tmp_path / "backups")
        check = verify_archive(result["archive"])

        assert check["valid"] is True, check["errors"]
        assert check["checked_files"] == result["manifest"]["file_count"]
        with tarfile.open(result["archive"], "r:gz") as tar:
            archived_source = tar.getmember(source.relative_to(root).as_posix())
            archived_alias = tar.getmember(alias.relative_to(root).as_posix())
            assert sum((archived_source.islnk(), archived_alias.islnk())) == 1

    def test_failed_self_check_removes_new_artifacts(self, tmp_path, monkeypatch):
        root = _make_root(tmp_path)
        out = tmp_path / "backups"
        monkeypatch.setattr(
            "quantbox.production.data_archive.verify_archive",
            lambda _path: {
                "valid": False,
                "errors": ["simulated verification failure"],
                "checked_files": 0,
            },
        )

        with pytest.raises(DataArchiveError, match="failed its own verification"):
            build_archive(root, out)

        assert not list(out.glob("*.tar.gz"))
        assert not list(out.glob("*.manifest.json"))

    def test_empty_source_refuses_to_write_a_fake_backup(self, tmp_path):
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(DataArchiveError, match="nothing to archive"):
            build_archive(empty, tmp_path / "backups")

    def test_never_overwrites_existing_archive(self, tmp_path):
        root = _make_root(tmp_path)
        out = tmp_path / "backups"
        now = datetime(2026, 7, 25, 12, 0, tzinfo=timezone.utc)
        build_archive(root, out, now=now)
        with pytest.raises(DataArchiveError, match="already exists"):
            build_archive(root, out, now=now)

    def test_modified_archive_is_detected(self, tmp_path):
        root = _make_root(tmp_path)
        out = tmp_path / "backups"
        archive = build_archive(root, out)["archive"]
        archive.write_bytes(archive.read_bytes() + b"junk")
        check = verify_archive(archive)
        assert check["valid"] is False
        assert any("archive sha256 mismatch" in e for e in check["errors"])

    def test_content_mismatch_is_detected(self, tmp_path):
        root = _make_root(tmp_path)
        out = tmp_path / "backups"
        result = build_archive(root, out)
        archive = result["archive"]
        manifest_path = result["manifest_path"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        # 伪造某个文件的期望 hash：归档内容与清单不符必须报出来
        target = "data/pit/spot_20260713.parquet"
        manifest["files"][target]["sha256"] = "0" * 64
        manifest["archive_sha256"] = __import__("hashlib").sha256(
            archive.read_bytes()
        ).hexdigest()
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        check = verify_archive(archive)
        assert check["valid"] is False
        assert any(target in e for e in check["errors"])

    def test_missing_member_is_detected(self, tmp_path):
        root = _make_root(tmp_path)
        out = tmp_path / "backups"
        result = build_archive(root, out)
        archive = result["archive"]
        # 重新打一个缺文件的包，但沿用原清单 -> 必须报 missing member
        with tarfile.open(archive, "r:gz") as tar:
            members = [m for m in tar.getmembers() if m.isfile()]
            keep = members[1:]
            payloads = [(m, tar.extractfile(m).read()) for m in keep]
        archive.unlink()
        with tarfile.open(archive, "w:gz") as tar:
            for member, payload in payloads:
                import io

                info = tarfile.TarInfo(member.name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        manifest_path = result["manifest_path"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["archive_sha256"] = __import__("hashlib").sha256(
            archive.read_bytes()
        ).hexdigest()
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        check = verify_archive(archive)
        assert check["valid"] is False
        assert any("missing member" in e for e in check["errors"])

    def test_verify_missing_sidecar(self, tmp_path):
        root = _make_root(tmp_path)
        out = tmp_path / "backups"
        result = build_archive(root, out)
        result["manifest_path"].unlink()
        check = verify_archive(result["archive"])
        assert check["valid"] is False
        assert "manifest sidecar missing" in check["errors"]

    def test_list_reports_age(self, tmp_path):
        root = _make_root(tmp_path)
        out = tmp_path / "backups"
        build_archive(root, out)
        rows = list_archives(out)
        assert len(rows) == 1
        assert rows[0]["manifest_present"] is True
        assert rows[0]["age_days"] == 0

    def test_list_empty_dir(self, tmp_path):
        assert list_archives(tmp_path / "nope") == []


# ==================== 服务器拉取 ====================


class _FakeCompleted:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class TestServerPull:
    """服务器侧拉取：清单来自服务器自己算的 sha256sum，两端不一致必须 fail-closed。"""

    def _fake_runner(self, root: Path, *, corrupt: bool = False):
        import io

        rels = sorted(
            p.relative_to(root).as_posix()
            for p in root.rglob("*") if p.is_file()
        )

        def runner(cmd, **kwargs):
            command = cmd[-1]
            if "sha256sum" in command:
                lines = []
                for rel in rels:
                    digest = __import__("hashlib").sha256(
                        (root / rel).read_bytes()
                    ).hexdigest()
                    if corrupt and rel == rels[0]:
                        digest = "1" * 64
                    lines.append(f"{digest}  {rel}")
                return _FakeCompleted(stdout="\n".join(lines) + "\n")
            if "tar" in command:
                sink = kwargs["stdout"]
                with tarfile.open(fileobj=sink, mode="w:gz") as tar:
                    for rel in rels:
                        payload = (root / rel).read_bytes()
                        info = tarfile.TarInfo(rel)
                        info.size = len(payload)
                        tar.addfile(info, io.BytesIO(payload))
                return _FakeCompleted()
            raise AssertionError(f"unexpected command: {command}")

        return runner

    def test_pull_writes_verified_archive(self, tmp_path):
        from quantbox.production.data_archive import pull_server_archive

        remote = tmp_path / "remote"
        (remote / "data" / "pit").mkdir(parents=True)
        (remote / "data" / "pit" / "spot_20260721.parquet").write_bytes(b"server-pit")
        (remote / "reports" / "automation" / "outcomes").mkdir(parents=True)
        (remote / "reports" / "automation" / "outcomes" / "o.json").write_text(
            "{}", encoding="utf-8",
        )
        out = tmp_path / "backups"

        result = pull_server_archive(
            ssh_target="quantops@example", identity="key", out_dir=out,
            remote_root="/opt/quantbox", runner=self._fake_runner(remote),
        )
        assert result["self_check"]["valid"] is True
        assert result["manifest"]["file_count"] == 2
        assert result["manifest"]["source_kind"] == "server_pull"
        assert verify_archive(result["archive"])["valid"] is True

    def test_stable_hash_disagreement_fails_closed(self, tmp_path):
        """前后两次清单一致却与归档不符 = 传输损坏，必须拒绝并且不留归档。"""
        from quantbox.production.data_archive import pull_server_archive

        remote = tmp_path / "remote"
        (remote / "data" / "pit").mkdir(parents=True)
        (remote / "data" / "pit" / "a.parquet").write_bytes(b"one")
        (remote / "data" / "pit" / "b.parquet").write_bytes(b"two")
        out = tmp_path / "backups"
        with pytest.raises(DataArchiveError, match="failed integrity check"):
            pull_server_archive(
                ssh_target="quantops@example", identity="key", out_dir=out,
                runner=self._fake_runner(remote, corrupt=True),
            )
        assert not list(out.glob("*.tar.gz"))
        assert not list(out.glob("*.tmp"))

    def test_file_appended_while_copying_is_recorded_not_failed(self, tmp_path):
        """常驻采集器边写边拷：不是损坏，如实记为拷贝中途时点。"""
        import io

        from quantbox.production.data_archive import pull_server_archive

        remote = tmp_path / "remote"
        (remote / "data" / "crypto_perp").mkdir(parents=True)
        live = remote / "data" / "crypto_perp" / "exec.jsonl"
        live.write_bytes(b"line1\n")
        stable = remote / "data" / "crypto_perp" / "stable.parquet"
        stable.write_bytes(b"stable-bytes")
        calls = {"listing": 0}

        def runner(cmd, **kwargs):
            command = cmd[-1]
            rels = ["data/crypto_perp/exec.jsonl", "data/crypto_perp/stable.parquet"]
            if "sha256sum" in command:
                calls["listing"] += 1
                lines = []
                for rel in rels:
                    payload = (remote / rel).read_bytes()
                    if rel.endswith("exec.jsonl") and calls["listing"] == 2:
                        payload = payload + b"line2\n"  # 第二次清单时文件已增长
                    lines.append(
                        __import__("hashlib").sha256(payload).hexdigest() + "  " + rel
                    )
                return _FakeCompleted(stdout="\n".join(lines) + "\n")
            if "tar" in command:
                sink = kwargs["stdout"]
                with tarfile.open(fileobj=sink, mode="w:gz") as tar:
                    for rel in rels:
                        payload = (remote / rel).read_bytes()
                        if rel.endswith("exec.jsonl"):
                            payload = payload + b"partial"  # 拷到一半的尾部
                        info = tarfile.TarInfo(rel)
                        info.size = len(payload)
                        tar.addfile(info, io.BytesIO(payload))
                return _FakeCompleted()
            raise AssertionError(command)

        result = pull_server_archive(
            ssh_target="quantops@example", identity="key",
            out_dir=tmp_path / "backups", runner=runner,
        )
        manifest = result["manifest"]
        assert manifest["appended_while_copying"] == ["data/crypto_perp/exec.jsonl"]
        assert manifest["server_verified_files"] == 1
        assert manifest["file_count"] == 2
        # 归档自身仍然可校验（清单记录的是归档内实际字节）
        assert verify_archive(result["archive"])["valid"] is True

    def test_stable_file_missing_from_stream_fails_closed(self, tmp_path):
        from quantbox.production.data_archive import pull_server_archive

        remote = tmp_path / "remote"
        (remote / "data" / "pit").mkdir(parents=True)
        (remote / "data" / "pit" / "a.parquet").write_bytes(b"one")
        (remote / "data" / "pit" / "b.parquet").write_bytes(b"two")

        def runner(cmd, **kwargs):
            import io

            command = cmd[-1]
            rels = ["data/pit/a.parquet", "data/pit/b.parquet"]
            if "sha256sum" in command:
                lines = [
                    __import__("hashlib").sha256(
                        (remote / rel).read_bytes()
                    ).hexdigest() + "  " + rel
                    for rel in rels
                ]
                return _FakeCompleted(stdout="\n".join(lines) + "\n")
            sink = kwargs["stdout"]
            with tarfile.open(fileobj=sink, mode="w:gz") as tar:
                payload = (remote / rels[0]).read_bytes()
                info = tarfile.TarInfo(rels[0])
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
            return _FakeCompleted()

        with pytest.raises(DataArchiveError, match="failed integrity check"):
            pull_server_archive(
                ssh_target="quantops@example", identity="key",
                out_dir=tmp_path / "backups", runner=runner,
            )

    def test_empty_remote_listing_fails_closed(self, tmp_path):
        from quantbox.production.data_archive import pull_server_archive

        def runner(cmd, **kwargs):
            return _FakeCompleted(stdout="")

        with pytest.raises(DataArchiveError, match="remote listing is empty"):
            pull_server_archive(
                ssh_target="quantops@example", identity="key",
                out_dir=tmp_path / "backups", runner=runner,
            )

    def test_remote_command_failure_fails_closed(self, tmp_path):
        from quantbox.production.data_archive import pull_server_archive

        def runner(cmd, **kwargs):
            return _FakeCompleted(returncode=255, stderr="permission denied")

        with pytest.raises(DataArchiveError, match="remote sha256sum failed"):
            pull_server_archive(
                ssh_target="quantops@example", identity="key",
                out_dir=tmp_path / "backups", runner=runner,
            )

    def test_parse_sha256sum_rejects_garbage(self):
        from quantbox.production.data_archive import parse_sha256sum

        assert parse_sha256sum("") == {}
        with pytest.raises(DataArchiveError, match="unparsable"):
            parse_sha256sum("not-a-hash  file.txt")
