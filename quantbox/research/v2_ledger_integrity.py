# -*- coding: utf-8 -*-
"""全局试验账本的完整性链 + 见证副本 + 异地备份导出（零 N，纯审计设施）。

## 为什么需要它

`reports/v2_global_trial_ledger.json` 是整个反 p-hacking 保证的**唯一物证**：
N 从哪来、每一次 look 花在了什么规格上、哪些家族已判死不许复活，全在这一个
文件里。而 `/reports/` 在 `.gitignore` 里，也不在 `sync_quantbox_data.bat` 的
回流范围内（那条链是服务器 -> 本地拉数据，不含 reports）。也就是说：

- 文件一丢，N 归零，86 次 look 的审计链一起消失；
- 更坏的是**丢失与篡改都是静默的**。账本自己没有任何机制能证明「当前这 35 条
  就是历史上登记过的那 35 条」——删掉一条不利的记录、把某条的 blockers 改短，
  文件依然是合法 JSON、依然能被 `load()` 读出来、`n_trials()` 依然给出一个
  看着正常的数字。审计制品最坏的失效方式正是这种。

这不是假想风险：`record()` 曾经用代码常量整份重建文档，静默吞掉过 4 条
amendment（v2.13 事故，回归测试 `test_record_preserves_amendments_*` 钉着）。
那次是代码 bug；本模块防的是同一类后果的其余成因（误编辑、部分写入、磁盘损坏、
人为修饰、目录被清理）。

## 三层，各自防不同的东西

1. **哈希链**（`chain_hashes` / `chain_tip`）：逐条目 `sha256(prev_hash + 条目)`。
   它让「第 k 条之后的任何改动」都改变 tip。**单靠它防不了整体重算**——改了内容
   再重算一遍链，内部依然自洽。所以它只是下面两层的地基。
2. **见证副本**（`*.chain.json`，append-only）：每次登记把 `(index, trial_id,
   entry_hash, tip)` 追加进去。于是「改历史条目」会与已见证的前缀冲突，
   `append_witness` 当场 fail-closed 拒绝写盘。它防的是**事后修饰**。
3. **锚点**（`V2_LEDGER_ANCHOR.json`，仓库根、**不在 gitignore 里**）：只存
   `n_entries` 与 `tip`，几十字节，可以随代码提交进 git。它防的是**整个
   `reports/` 目录消失**——账本和见证副本一起没了，锚点仍在版本历史里，
   可以证明"当时的 N 是多少、tip 是什么"，从备份恢复时能验真。

## 诚实边界

- 本模块不能阻止有权限的人同时改掉账本、见证副本和锚点。它把"静默篡改"变成
  "必须同时改三个地方、其中一个在 git 历史里"，只提高门槛，不提供密码学不可
  否认性（那需要外部时间戳服务，本项目不联网）。
- 备份目的地**必须是异地**。代码只能保证导出是原子的、可校验的；"异地"这件事
  只能由调用方（外部磁盘 / 私有仓库 / 对象存储）满足。`export_backup` 因此
  不给默认目的地——默认值会诱导把备份写在同一块盘上，那等于没有备份。
- 链哈希对条目做**规范化 JSON**（`sort_keys`），所以条目内键顺序变化不算改动，
  值的任何变化都算。这是有意的：键顺序是序列化细节，不是审计内容。

本模块**不 import** `v2_trial_ledger`（后者 import 前者），只对 dict/Path 操作。
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.paths import ROOT

# 域分隔串：链的创世哈希。改它等于宣布旧链作废，所以它是冻结值。
CHAIN_DOMAIN = "v2_global_trial_ledger/chain/v1"
WITNESS_KIND = "v2_global_trial_ledger_witness"
ANCHOR_KIND = "v2_global_trial_ledger_anchor"
# 锚点刻意放在仓库根：`/reports/` 在 .gitignore 里，锚点必须在**可提交**的位置，
# 否则它和它要见证的东西一起消失，等于没写。
DEFAULT_ANCHOR_PATH = ROOT / "V2_LEDGER_ANCHOR.json"


class LedgerIntegrityError(RuntimeError):
    """完整性校验失败。fail-closed：调用方不得继续写盘或登记。"""


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def genesis_hash() -> str:
    """创世哈希 = 域分隔串的 sha256。空账本的 tip 就是它。"""
    return _sha256_text(CHAIN_DOMAIN)


def entry_hash(entry: dict[str, Any], prev_hash: str) -> str:
    """单条目哈希 = sha256(prev_hash + '\\n' + 规范化条目)。

    条目**整份**进哈希（含 recorded_at 与 stats）：这里要固定的是"登记过什么"
    这件历史事实，与 `trial_id_for_spec` 刻意剔除易变字段是两件不同的事——
    那个是"什么算同一次试验"，这个是"这条记录有没有被改过"。
    """
    return _sha256_text(f"{prev_hash}\n{_canonical(entry)}")


def chain_hashes(entries: list[dict[str, Any]]) -> list[str]:
    """逐条目累积哈希。第 i 项 = 前 i+1 条条目的不可分割摘要。"""
    out: list[str] = []
    prev = genesis_hash()
    for entry in entries:
        prev = entry_hash(entry, prev)
        out.append(prev)
    return out


def chain_tip(entries: list[dict[str, Any]]) -> str:
    """链尾哈希；空账本返回创世哈希。"""
    hashes = chain_hashes(entries)
    return hashes[-1] if hashes else genesis_hash()


def witness_path_for(ledger_path: Path | str) -> Path:
    """见证副本路径：与账本同目录、同名 + `.chain.json`。"""
    p = Path(ledger_path)
    return p.with_suffix(".chain.json")


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    """同目录暂存 + os.replace。

    暂存文件放**同目录**而不是某个固定临时目录：后者会让"写 reports/"依赖
    "另一个目录可写"，生产上正是这条让 market-brief 每天退出 1（Bug A）。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LedgerIntegrityError(f"unreadable json {path}: {exc}") from exc


def load_witness(ledger_path: Path | str) -> dict[str, Any] | None:
    """读见证副本；不存在返回 None（尚未封链的新账本是合法状态）。"""
    path = witness_path_for(ledger_path)
    if not path.exists():
        return None
    doc = _read_json(path)
    if doc.get("kind") != WITNESS_KIND:
        raise LedgerIntegrityError(f"{path} is not a {WITNESS_KIND}")
    return doc


def check_witness_prefix(
    entries: list[dict[str, Any]], witness: dict[str, Any] | None
) -> dict[str, Any]:
    """已见证的部分必须与当前条目**逐条一致**（append-only 的实质校验）。

    返回诊断 dict 而不是直接抛：调用方要能区分"没见证过"（新账本，正常）与
    "见证过但对不上"（篡改或截断，必须拒绝）。
    """
    if witness is None:
        return {
            "witness_status": "absent",
            "witnessed_entries": 0,
            "divergence_at_index": None,
            "reason": None,
        }
    records = list(witness.get("records") or [])
    if witness.get("genesis") != genesis_hash():
        return {
            "witness_status": "diverged",
            "witnessed_entries": len(records),
            "divergence_at_index": -1,
            "reason": "genesis hash mismatch (chain domain changed?)",
        }
    if len(records) > len(entries):
        return {
            "witness_status": "diverged",
            "witnessed_entries": len(records),
            "divergence_at_index": len(entries),
            "reason": (
                f"ledger has {len(entries)} entries but {len(records)} were "
                "witnessed - entries were removed (append-only violated)"
            ),
        }
    hashes = chain_hashes(entries)
    for rec in records:
        i = int(rec["index"])
        if hashes[i] != rec["tip"]:
            return {
                "witness_status": "diverged",
                "witnessed_entries": len(records),
                "divergence_at_index": i,
                "reason": (
                    f"entry {i} (trial_id {rec.get('trial_id')}) no longer hashes "
                    "to its witnessed tip - a historical entry was edited"
                ),
            }
    return {
        "witness_status": "consistent",
        "witnessed_entries": len(records),
        "divergence_at_index": None,
        "reason": None,
    }


def append_witness(
    ledger_path: Path | str, entries: list[dict[str, Any]]
) -> dict[str, Any]:
    """把尚未见证的条目追加进见证副本。前缀不一致时 fail-closed。

    调用时机（见 `GlobalTrialLedger.record`）：**写账本之前**先拿盘上的条目校验
    前缀，写完之后再用新的完整列表追加见证。顺序反了就会出现"账本已被覆盖、
    见证却拒绝追加"的半成品状态。
    """
    path = witness_path_for(ledger_path)
    witness = load_witness(ledger_path)
    status = check_witness_prefix(entries, witness)
    if status["witness_status"] == "diverged":
        raise LedgerIntegrityError(
            f"refusing to extend witness for {path}: {status['reason']}"
        )

    records = list(witness.get("records") or []) if witness else []
    hashes = chain_hashes(entries)
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for i in range(len(records), len(entries)):
        records.append({
            "index": i,
            "trial_id": entries[i].get("trial_id"),
            "entry_hash": hashes[i],
            "tip": hashes[i],
            "sealed_at": now,
        })
    doc = {
        "kind": WITNESS_KIND,
        "genesis": genesis_hash(),
        "n_records": len(records),
        "tip": hashes[-1] if hashes else genesis_hash(),
        "updated_at": now,
        "note": (
            "Append-only witness for the global trial ledger. Each record pins one "
            "ledger entry to its cumulative chain hash. Editing or deleting a past "
            "ledger entry makes append_witness() fail closed. Losing this file "
            "together with the ledger is survivable only via the committed anchor."
        ),
        "records": records,
    }
    _atomic_write_json(path, doc)
    return doc


def verify_ledger_integrity(
    ledger_path: Path | str,
    *,
    anchor_path: Path | str | None = None,
) -> dict[str, Any]:
    """只读完整性报告：链 tip、见证一致性、锚点一致性。

    `passed` 的口径：见证副本没有分歧，且（若给了锚点）锚点见证的条目数不多于
    当前条目数、且锚点 tip 恰好等于当时那一段前缀的 tip。锚点**落后**是正常的
    （它由人显式发布），锚点**对不上**才是事故。
    """
    path = Path(ledger_path)
    if not path.exists():
        return {
            "ledger_path": str(path),
            "exists": False,
            "passed": False,
            "reason": "ledger file does not exist",
        }
    doc = _read_json(path)
    if doc.get("kind") != "v2_global_trial_ledger":
        raise LedgerIntegrityError(f"{path} is not a v2 global trial ledger")
    entries = list(doc.get("entries") or [])
    hashes = chain_hashes(entries)
    witness = load_witness(path)
    status = check_witness_prefix(entries, witness)

    report: dict[str, Any] = {
        "ledger_path": str(path),
        "exists": True,
        "n_entries": len(entries),
        "chain_tip": hashes[-1] if hashes else genesis_hash(),
        "genesis": genesis_hash(),
        **status,
        "anchor_status": "not_checked",
        "anchor": None,
    }

    if anchor_path is not None:
        ap = Path(anchor_path)
        if not ap.exists():
            report["anchor_status"] = "absent"
        else:
            anchor = _read_json(ap)
            if anchor.get("kind") != ANCHOR_KIND:
                raise LedgerIntegrityError(f"{ap} is not a {ANCHOR_KIND}")
            report["anchor"] = {
                "n_entries": anchor.get("n_entries"),
                "tip": anchor.get("tip"),
                "sealed_at": anchor.get("sealed_at"),
            }
            n_anchor = int(anchor.get("n_entries") or 0)
            if n_anchor > len(entries):
                report["anchor_status"] = "diverged"
                report["reason"] = (
                    f"anchor pins {n_anchor} entries but ledger only has "
                    f"{len(entries)} - the ledger lost history"
                )
            else:
                expected = hashes[n_anchor - 1] if n_anchor else genesis_hash()
                if anchor.get("tip") != expected:
                    report["anchor_status"] = "diverged"
                    report["reason"] = (
                        f"anchor tip for the first {n_anchor} entries does not match "
                        "the current ledger - history was rewritten"
                    )
                elif n_anchor == len(entries):
                    report["anchor_status"] = "current"
                else:
                    report["anchor_status"] = "behind"

    report["passed"] = (
        report["witness_status"] in ("consistent", "absent")
        and report["anchor_status"] in ("not_checked", "absent", "current", "behind")
    )
    return report


def write_anchor(
    ledger_path: Path | str,
    *,
    anchor_path: Path | str | None = None,
) -> dict[str, Any]:
    """发布锚点：把当前 (n_entries, tip) 写进仓库根的可提交小文件。

    它**必须被提交**才有意义——锚点的全部价值在于"存在于 reports/ 之外、且有
    版本历史"。不提交的锚点只是账本旁边的第四份副本。
    """
    path = Path(ledger_path)
    doc = _read_json(path)
    entries = list(doc.get("entries") or [])
    ap = Path(anchor_path) if anchor_path is not None else DEFAULT_ANCHOR_PATH
    anchor = {
        "kind": ANCHOR_KIND,
        "n_entries": len(entries),
        "tip": chain_tip(entries),
        "genesis": genesis_hash(),
        "sealed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ledger_relpath": "reports/v2_global_trial_ledger.json",
        "note": (
            "Committed anchor for the global trial ledger (reports/ is gitignored). "
            "COMMIT THIS FILE - it is the only witness that survives losing "
            "reports/. Verify a restored ledger with "
            "quantbox.research.v2_ledger_integrity.verify_ledger_integrity(...). "
            "The anchor may lag the ledger; it must never contradict it."
        ),
    }
    _atomic_write_json(ap, anchor)
    return anchor


def export_backup(
    ledger_path: Path | str,
    dest_dir: Path | str,
) -> dict[str, Any]:
    """把账本 + 见证副本导出成带清单的一份快照，并**回读校验**。

    `dest_dir` 没有默认值，这是刻意的：默认值会诱导把备份写在同一块盘的
    `reports/` 旁边，而那不叫备份。目的地应当是外部磁盘、私有仓库或对象存储。

    导出前先跑一次完整性校验，分歧时拒绝导出——备份一份已被篡改的账本，
    只会把坏状态固化成"历史上就是这样"。
    """
    src = Path(ledger_path)
    report = verify_ledger_integrity(src)
    if not report.get("passed"):
        raise LedgerIntegrityError(
            f"refusing to back up a ledger that fails integrity: "
            f"{report.get('reason') or report}"
        )

    tip = report["chain_tip"]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = Path(dest_dir) / f"{stamp}_{tip[:12]}"
    out.mkdir(parents=True, exist_ok=True)

    files: dict[str, Any] = {}
    for path in (src, witness_path_for(src)):
        if not path.exists():
            continue
        blob = path.read_bytes()
        (out / path.name).write_bytes(blob)
        # 回读校验：写进去的字节必须与源逐字节相同，否则备份不可信
        if (out / path.name).read_bytes() != blob:
            raise LedgerIntegrityError(f"backup copy of {path.name} did not verify")
        files[path.name] = {
            "bytes": len(blob),
            "sha256": hashlib.sha256(blob).hexdigest(),
        }

    manifest = {
        "kind": "v2_global_trial_ledger_backup",
        "exported_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": str(src),
        "n_entries": report["n_entries"],
        "chain_tip": tip,
        "witness_status": report["witness_status"],
        "files": files,
        "note": (
            "Restore = copy files back, then verify_ledger_integrity() against the "
            "committed V2_LEDGER_ANCHOR.json. A backup whose chain_tip contradicts "
            "the anchor must not be trusted."
        ),
    }
    _atomic_write_json(out / "MANIFEST.json", manifest)
    return manifest
