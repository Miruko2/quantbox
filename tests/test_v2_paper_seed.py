"""M1 纸面账本交接（quantbox/research/v2_paper_seed.py）：本机打包 -> 服务器导入。

全部在临时目录里：一棵假的"本机"树（纸面语料、冻结 v1 输入、真实规则写出的哈希链账本、
读数制品）和一棵空的"服务器"树。不联网、不碰真实 data/ 与 reports/。
"""
from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from quantbox.core.hashing import sha256_file
from quantbox.research import v2_paper_m1 as paper
from quantbox.research import v2_paper_seed as seed


def _local_tree(root: Path) -> dict:
    paper_root = root / "data" / "crypto_paper"
    (paper_root / "okx" / "BTC-USDT-SWAP").mkdir(parents=True)
    (paper_root / "okx" / "BTC-USDT-SWAP" / "ohlcv_1h.parquet").write_bytes(b"bars" * 100)
    (paper_root / "PAPER_CORPUS.json").write_text('{"kind": "v2_paper_corpus"}', encoding="utf-8")
    (paper_root / "okx_state.json").write_text("{}", encoding="utf-8")
    (paper_root / "pit").mkdir()
    (paper_root / "pit" / "binance_metrics_okx_pit_paper.parquet").write_bytes(b"rebuilt each read")
    (paper_root / "okx_state.json.lock").write_text("123", encoding="utf-8")
    research = root / "data" / "crypto_research"
    research.mkdir(parents=True)
    v1_panel = research / "binance_metrics_hourly_v1.parquet"
    v1_panel.write_bytes(b"v1 panel")
    v1_panel.with_suffix(".provenance.json").write_text("{}", encoding="utf-8")
    v1_join = research / "binance_metrics_okx_pit_v1.parquet"
    v1_join.write_bytes(b"v1 join")
    v1_join.with_suffix(".provenance.json").write_text("{}", encoding="utf-8")
    v1_join.with_suffix(".slice_binding.json").write_text("{}", encoding="utf-8")
    (research / "unrelated_research_file.parquet").write_bytes(b"must not travel")
    reports = root / "reports"
    ledger = reports / "v2_paper_ledger.jsonl"
    paper._append_entry(ledger, "register", {"protocol_sha256": paper.PROTOCOL_SHA256})
    paper._append_entry(ledger, "read_open", {"read_index": 0})
    artifacts = reports / "v2_paper" / "m1"
    artifacts.mkdir(parents=True)
    (artifacts / "read_0000_20260926T2300Z.json").write_text('{"kind": "v2_paper_read"}', encoding="utf-8")
    return {
        "root": root, "paper_root": paper_root, "v1_panel_path": v1_panel,
        "v1_join_path": v1_join, "ledger_path": ledger, "artifact_dir": artifacts,
    }


def _export(tree: dict, out: Path, **kw) -> dict:
    return seed.export_seed(
        out_dir=out, root=tree["root"], paper_root=tree["paper_root"],
        v1_panel_path=tree["v1_panel_path"], v1_join_path=tree["v1_join_path"],
        ledger_path=tree["ledger_path"], artifact_dir=tree["artifact_dir"], **kw,
    )


def test_export_then_import_moves_exactly_the_listed_files(tmp_path):
    tree = _local_tree(tmp_path / "local")
    report = _export(tree, tmp_path / "out")
    assert report["ledger_entries"] == 2
    archive = Path(report["archive"])
    assert sha256_file(archive) == report["archive_sha256"]
    with tarfile.open(archive, "r:gz") as tf:
        names = set(tf.getnames())
    assert seed.MANIFEST_NAME in names
    assert "data/crypto_paper/okx/BTC-USDT-SWAP/ohlcv_1h.parquet" in names
    assert "reports/v2_paper_ledger.jsonl" in names
    assert "data/crypto_research/binance_metrics_okx_pit_v1.slice_binding.json" in names
    assert not any(n.startswith("data/crypto_paper/pit/") for n in names), "paper join is rebuilt"
    assert not any(n.endswith(".lock") for n in names)
    assert "data/crypto_research/unrelated_research_file.parquet" not in names

    marker = seed.read_marker(tree["ledger_path"])
    assert marker["archive_sha256"] == report["archive_sha256"]

    server = tmp_path / "server"
    done = seed.import_seed(archive, expected_sha256=report["archive_sha256"], root=server)
    assert done["moved"] == report["files"] and done["already_present"] == 0
    assert done["ledger_tip"] == report["ledger_tip"]
    for rel in names - {seed.MANIFEST_NAME}:
        assert sha256_file(server / rel) == sha256_file(tree["root"] / rel)
    assert len(paper.read_ledger(server / "reports" / "v2_paper_ledger.jsonl")) == 2
    assert not list((server / "data").glob(".paper_seed_staging-*"))

    again = seed.import_seed(archive, expected_sha256=report["archive_sha256"], root=server)
    assert again["moved"] == 0 and again["already_present"] == report["files"]


def test_import_refuses_a_wrong_hash_and_any_different_existing_file(tmp_path):
    tree = _local_tree(tmp_path / "local")
    report = _export(tree, tmp_path / "out")
    archive = Path(report["archive"])
    server = tmp_path / "server"
    with pytest.raises(seed.PaperSeedError, match="differs from the expected"):
        seed.import_seed(archive, expected_sha256="0" * 64, root=server)
    assert not server.exists()

    clash = server / "reports" / "v2_paper_ledger.jsonl"
    clash.parent.mkdir(parents=True)
    clash.write_text("a different chain\n", encoding="utf-8")
    with pytest.raises(seed.PaperSeedError, match="not overwritten"):
        seed.import_seed(archive, expected_sha256=report["archive_sha256"], root=server)
    assert clash.read_text(encoding="utf-8") == "a different chain\n"
    assert not (server / "data" / "crypto_paper").exists(), "nothing moves before every check passes"


def test_a_second_export_needs_the_marker_gone(tmp_path):
    tree = _local_tree(tmp_path / "local")
    _export(tree, tmp_path / "out")
    with pytest.raises(seed.PaperSeedError, match="already handed over"):
        _export(tree, tmp_path / "out2")


def test_import_refuses_unsafe_members_and_a_manifest_mismatch(tmp_path):
    def _archive(path: Path, members: dict[str, bytes]) -> str:
        with tarfile.open(path, "w:gz") as tf:
            for name, data in members.items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        return sha256_file(path)

    evil = tmp_path / "evil.tar.gz"
    digest = _archive(evil, {seed.MANIFEST_NAME: b"{}", "../outside.txt": b"x"})
    with pytest.raises(seed.PaperSeedError, match="unsafe path"):
        seed.import_seed(evil, expected_sha256=digest, root=tmp_path / "server")

    files = [{"path": "data/crypto_paper/a.json", "size": 1, "sha256": "0" * 64}]
    manifest = {"kind": seed.SEED_KIND, "protocol_sha256": paper.PROTOCOL_SHA256,
                "files": files, "files_sha256": seed.files_digest(files),
                "ledger": {"path": "reports/v2_paper_ledger.jsonl", "entries": 1, "tip": "x"}}
    lying = tmp_path / "lying.tar.gz"
    digest = _archive(lying, {
        seed.MANIFEST_NAME: json.dumps(manifest).encode(), "data/crypto_paper/b.json": b"y",
    })
    with pytest.raises(seed.PaperSeedError, match="differ from the manifest"):
        seed.import_seed(lying, expected_sha256=digest, root=tmp_path / "server")

    elsewhere = [{"path": "data/pit/spot_20261021.parquet", "size": 1, "sha256": "0" * 64}]
    manifest = {**manifest, "files": elsewhere, "files_sha256": seed.files_digest(elsewhere)}
    wide = tmp_path / "wide.tar.gz"
    digest = _archive(wide, {
        seed.MANIFEST_NAME: json.dumps(manifest).encode(), "data/pit/spot_20261021.parquet": b"z",
    })
    with pytest.raises(seed.PaperSeedError, match="unexpected path"):
        seed.import_seed(wide, expected_sha256=digest, root=tmp_path / "server")
