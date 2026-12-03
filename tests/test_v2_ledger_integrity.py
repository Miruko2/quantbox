# -*- coding: utf-8 -*-
"""账本完整性链 / 见证副本 / 锚点 / 备份导出。

这些测试钉的是一件事：**审计制品的静默失效必须变成硬失败**。账本是整个
反 p-hacking 保证的唯一物证，而它躺在 gitignore 的 `reports/` 里、只有一台机器上
有、自己没有任何机制能证明"当前这些条目就是历史上登记过的那些"。
"""
from __future__ import annotations

import copy
import json

import pytest

from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK
from quantbox.research.v2_ledger_integrity import (
    ANCHOR_KIND,
    LedgerIntegrityError,
    chain_hashes,
    chain_tip,
    entry_hash,
    export_backup,
    genesis_hash,
    load_witness,
    verify_ledger_integrity,
    witness_path_for,
    write_anchor,
)
from quantbox.research.v2_trial_ledger import (
    GlobalTrialLedger,
    TrialLedgerError,
)


def _spec(seed: str) -> dict:
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    spec["spec_id"] = f"calib_{seed}"
    spec["entry_rule"] = {**spec["entry_rule"], "z_threshold": 2.0 + len(seed)}
    return spec


def _seeded_ledger(tmp_path, n: int = 3):
    ledger = GlobalTrialLedger(path=tmp_path / "ledger.json")
    for i in range(n):
        ledger.record(
            _spec("x" * (i + 1)), source="manual", stats={"i": i},
            blockers=[f"REJECT_{i}"],
        )
    return ledger


# --- 链本身 ---


def test_chain_is_deterministic_and_order_sensitive():
    a = {"trial_id": "aaa", "blockers": []}
    b = {"trial_id": "bbb", "blockers": ["x"]}
    assert chain_hashes([a, b]) == chain_hashes([a, b])
    assert chain_tip([a, b]) != chain_tip([b, a]), "顺序是审计内容，换序必须换 tip"
    assert chain_tip([]) == genesis_hash()
    # 每一步都把前一步的哈希吃进去 -> 改第 k 条会改 k 之后的所有哈希
    assert chain_hashes([a, b])[0] == entry_hash(a, genesis_hash())


def test_chain_ignores_key_order_but_not_values():
    a = {"trial_id": "aaa", "blockers": ["x"]}
    reordered = {"blockers": ["x"], "trial_id": "aaa"}
    assert chain_tip([a]) == chain_tip([reordered]), "键顺序是序列化细节"
    changed = {"trial_id": "aaa", "blockers": []}
    assert chain_tip([a]) != chain_tip([changed]), "改 blockers 必须改 tip"


# --- 见证副本 ---


def test_record_seals_witness_alongside_the_ledger(tmp_path):
    ledger = _seeded_ledger(tmp_path, n=2)
    witness = load_witness(ledger.path)
    assert witness is not None
    assert witness["n_records"] == 2
    assert witness["tip"] == chain_tip(ledger.entries)
    assert [r["index"] for r in witness["records"]] == [0, 1]
    assert witness_path_for(ledger.path).name == "ledger.chain.json"


def test_editing_a_past_entry_is_caught_on_next_record(tmp_path):
    """事后修饰历史条目 -> 下一次登记 fail-closed。

    这是本模块的核心场景：把某条已判死记录的 blockers 删短、或把 stats 改好看，
    文件依然是合法 JSON、`load()` 依然能读、N 依然是个正常数字。没有链的话
    这件事永远不会被发现。
    """
    ledger = _seeded_ledger(tmp_path, n=2)
    doc = json.loads(ledger.path.read_text(encoding="utf-8"))
    doc["entries"][0]["blockers"] = []          # 修饰：把 blocker 抹掉
    ledger.path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    reloaded = GlobalTrialLedger.load(ledger.path)
    with pytest.raises(TrialLedgerError, match="tampered ledger"):
        reloaded.record(_spec("new"), source="manual", stats={}, blockers=[])


def test_deleting_an_entry_is_caught(tmp_path):
    """删条目 = append-only 被破坏，同样必须硬失败（N 会凭空变小）。"""
    ledger = _seeded_ledger(tmp_path, n=3)
    doc = json.loads(ledger.path.read_text(encoding="utf-8"))
    doc["entries"] = doc["entries"][:2]
    ledger.path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    report = verify_ledger_integrity(ledger.path)
    assert report["passed"] is False
    assert report["witness_status"] == "diverged"
    assert "removed" in report["reason"]


def test_verify_accepts_a_healthy_ledger_and_absent_witness(tmp_path):
    ledger = _seeded_ledger(tmp_path, n=2)
    report = verify_ledger_integrity(ledger.path)
    assert report["passed"] is True
    assert report["witness_status"] == "consistent"
    assert report["n_entries"] == 2

    # 见证副本还没建（旧账本首次接入）不是失败，只是 absent
    witness_path_for(ledger.path).unlink()
    fresh = verify_ledger_integrity(ledger.path)
    assert fresh["witness_status"] == "absent"
    assert fresh["passed"] is True


# --- 锚点 ---


def test_anchor_survives_losing_reports_and_detects_rewritten_history(tmp_path):
    """锚点是 `reports/` 整个消失后唯一的见证，且必须能识破被重写的历史。"""
    ledger = _seeded_ledger(tmp_path, n=3)
    anchor_path = tmp_path / "V2_LEDGER_ANCHOR.json"
    anchor = write_anchor(ledger.path, anchor_path=anchor_path)
    assert anchor["kind"] == ANCHOR_KIND
    assert anchor["n_entries"] == 3
    assert anchor["tip"] == chain_tip(ledger.entries)

    ok = verify_ledger_integrity(ledger.path, anchor_path=anchor_path)
    assert ok["anchor_status"] == "current"
    assert ok["passed"] is True

    # 场景：reports/ 丢了，有人拿一份"看起来正常"的账本来顶
    # （同样 3 条、合法 JSON、有自洽的链），但内容不是原来那份
    forged = json.loads(ledger.path.read_text(encoding="utf-8"))
    forged["entries"][1]["stats"] = {"i": 999}
    ledger.path.write_text(json.dumps(forged, ensure_ascii=False), encoding="utf-8")
    witness_path_for(ledger.path).unlink()      # 见证副本也一起丢了

    caught = verify_ledger_integrity(ledger.path, anchor_path=anchor_path)
    assert caught["passed"] is False
    assert caught["anchor_status"] == "diverged"
    assert "rewritten" in caught["reason"]


def test_anchor_is_allowed_to_lag_but_never_to_contradict(tmp_path):
    ledger = _seeded_ledger(tmp_path, n=2)
    anchor_path = tmp_path / "anchor.json"
    write_anchor(ledger.path, anchor_path=anchor_path)
    ledger.record(_spec("later"), source="manual", stats={}, blockers=[])

    report = verify_ledger_integrity(ledger.path, anchor_path=anchor_path)
    assert report["anchor_status"] == "behind", "锚点由人显式发布，落后是正常的"
    assert report["passed"] is True


def test_anchor_catches_a_truncated_ledger(tmp_path):
    ledger = _seeded_ledger(tmp_path, n=3)
    anchor_path = tmp_path / "anchor.json"
    write_anchor(ledger.path, anchor_path=anchor_path)

    doc = json.loads(ledger.path.read_text(encoding="utf-8"))
    doc["entries"] = doc["entries"][:1]
    ledger.path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    witness_path_for(ledger.path).unlink()

    report = verify_ledger_integrity(ledger.path, anchor_path=anchor_path)
    assert report["passed"] is False
    assert report["anchor_status"] == "diverged"
    assert "lost history" in report["reason"]


# --- 备份导出 ---


def test_export_backup_writes_verifiable_manifest(tmp_path):
    ledger = _seeded_ledger(tmp_path, n=2)
    dest = tmp_path / "offsite"
    manifest = export_backup(ledger.path, dest)

    assert manifest["n_entries"] == 2
    assert manifest["chain_tip"] == chain_tip(ledger.entries)
    assert set(manifest["files"]) == {"ledger.json", "ledger.chain.json"}
    out_dirs = list(dest.iterdir())
    assert len(out_dirs) == 1
    copied = json.loads((out_dirs[0] / "ledger.json").read_text(encoding="utf-8"))
    assert len(copied["entries"]) == 2
    written = json.loads((out_dirs[0] / "MANIFEST.json").read_text(encoding="utf-8"))
    assert written["chain_tip"] == manifest["chain_tip"]


def test_export_backup_refuses_a_tampered_ledger(tmp_path):
    """备份一份已被篡改的账本 = 把坏状态固化成"历史上就是这样"，必须拒绝。"""
    ledger = _seeded_ledger(tmp_path, n=2)
    doc = json.loads(ledger.path.read_text(encoding="utf-8"))
    doc["entries"][0]["stats"] = {"i": -1}
    ledger.path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")

    with pytest.raises(LedgerIntegrityError, match="fails integrity"):
        export_backup(ledger.path, tmp_path / "offsite")


def test_export_backup_has_no_default_destination():
    """守卫：`dest_dir` 必须是必填参数。

    默认值会诱导把备份写在同一块盘的 `reports/` 旁边——那不叫备份，而这个错误
    一旦犯下，直到真的丢盘那天才会被发现。
    """
    import inspect

    sig = inspect.signature(export_backup)
    assert sig.parameters["dest_dir"].default is inspect.Parameter.empty


# --- 与既有账本行为的兼容 ---


def test_existing_ledger_without_witness_can_be_adopted(tmp_path):
    """真实账本已有 35 条、没有见证副本：首次登记应当把整段历史一次封进去。"""
    path = tmp_path / "ledger.json"
    legacy = {
        "kind": "v2_global_trial_ledger",
        "schema_version": 5,
        "seed_history": {"prior_independent_looks": 4},
        "amendments": [{"at": "2026-01-01", "amendment": "keep_me"}],
        "entries": [
            {"trial_id": f"old{i}", "spec_id": f"s{i}", "source": "manual",
             "recorded_at": "2026-08-01T00:00:00+00:00", "stats": {}, "blockers": []}
            for i in range(3)
        ],
    }
    path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")

    ledger = GlobalTrialLedger.load(path)
    ledger.record(_spec("adopt"), source="manual", stats={}, blockers=[])

    witness = load_witness(path)
    assert witness["n_records"] == 4, "历史条目也要一并封链，不能只封新的那条"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["amendments"][0]["amendment"] == "keep_me", "封链不得动既有内容"
    assert verify_ledger_integrity(path)["passed"] is True
