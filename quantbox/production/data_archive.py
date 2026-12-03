"""不可重建数据的本地归档（打包 + 逐文件 SHA256 + 校验）。

为什么只备份一部分：行情可以重新下载，**决策输入不能**。PIT 股票池快照、事件的
`known_at` 血缘、前向不可变台账、执行轨、holdout 锁——这些一旦丢失就等于研究计时归零，
任何数据源都补不回来。日线/OHLCV/派生数据集则可以重下或重算，不进归档以免体积失控。

设计约束：
- 只读源数据，绝不删除或移动原文件；
- 不接任何第三方存储（归档落到你指定的本地目录，异地副本由你自己放置）；
- 归档名含时间戳 + manifest SHA，已存在同名文件即 fail-closed，不覆盖；
- 校验独立于打包：`verify_archive` 重算归档 SHA 与每个成员文件 SHA。
"""

from __future__ import annotations

import hashlib
import json
import tarfile
from datetime import datetime, timezone
from pathlib import Path

from quantbox.paths import ROOT

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    sha256_file as _sha256_file,
    sha256_stream as _sha256_stream,
)

ARCHIVE_KIND = "quantbox-irreplaceable-archive"
ARCHIVE_SCHEMA_VERSION = 1
DEFAULT_OUT_DIR = Path.home() / "quantbox-backups"

# 类别 -> 相对仓库根的 glob。全部为"丢了就没有了"的输入与台账。
IRREPLACEABLE: dict[str, tuple[str, ...]] = {
    "pit_and_events": (
        "data/pit/**/*",
        "data/events/hist_events.parquet",
        "data/events/hist_events.pre_lineage_*.parquet",
        "data/events/_backfill_manifest.json",
        "data/events/_backfill_log.txt",
        "data/events/daily/**/*",
        "data/sync/**/*",
        # append-only 权威语料台账：完整性是关于**缺失**的断言，而缺失没法被哈希。
        # 所有 parquet 一个字节不丢、但台账丢了，8/9 月的完整月断言就无法复现。
        "data/ledger/**/*",
        # 交易日历快照是 formal_gate_two_complete_months 的判定基准尺。它可以重抓，
        # 但"当时是按哪把尺子判的完整月"不可重建：丢了这份快照，即使每个 parquet
        # 一个字节不少，8/9 月的完整性断言也无法复现（少的那天到底是没采到还是
        # 那天不是交易日，parquet 里没有这个信息）。
        "data/calendar/**/*",
    ),
    # reports/automation 整棵树都是溯源制品：不可变观察 artifact
    # (observations/<date>/)、雷达与前向台账、outcome 结算、严格回放审计与证据包、
    # backlog 审计历史。整树纳入，避免下次新增子目录时静默漏备份。
    "forward_ledgers": (
        "reports/automation/**/*",
    ),
    "governance": (
        "reports/experiments/*.json",
        "reports/experiments/*.jsonl",
        "reports/track_record.json",
        "reports/champion.json",
    ),
    "daily_reports": (
        "reports/screen_*.json",
        "reports/ashare_*.json",
        "reports/observation_*.json",
        "reports/events_*.json",
    ),
    "execution_tracks": (
        "data/crypto_perp/**/*",
    ),
}

# 明确排除并写进 manifest：为什么不备份，避免下次接手的人以为漏了。
EXCLUDED_WITH_REASON: dict[str, str] = {
    "data/ashare/**": "daily bars are re-downloadable from public sources",
    "data/crypto/**": "OHLCV cache is re-downloadable from the exchange",
    "data/crypto_radar/**": "radar OHLCV cache is re-downloadable; the radar ledger "
                            "lives under reports/automation and is archived",
    "data/fundamentals.parquet": "rebuildable from public financial reports",
    "data/index_rebalance/**": "rebuildable from public index announcements",
    "data/_tmp/**": "scratch",
    "**/pytest-*/**": "pytest leftovers that landed inside the data root",
    "symlinks": "symlinks are skipped: an archive must contain real bytes, not "
                "pointers into a machine-specific filesystem",
    "reports/experiments/cross_asset/**": "derived datasets, rebuildable from inputs",
    "reports/*.png|csv": "derived backtest plots/curves, rebuildable",
    "logs/**": "operational logs; not a research input (contract evidence is separate)",
}


class DataArchiveError(RuntimeError):
    """归档或校验失败（fail-closed，不产出半成品）。"""
def collect_files(
    root: Path | str = ROOT,
    categories: tuple[str, ...] | None = None,
) -> dict[str, list[Path]]:
    """按类别收集要归档的现存文件（相对路径去重、排序）。"""
    root = Path(root)
    names = tuple(categories) if categories else tuple(IRREPLACEABLE)
    unknown = [name for name in names if name not in IRREPLACEABLE]
    if unknown:
        raise DataArchiveError(
            f"unknown categories {unknown}; known: {sorted(IRREPLACEABLE)}"
        )
    seen: set[Path] = set()
    out: dict[str, list[Path]] = {}
    for name in names:
        found: set[Path] = set()
        for pattern in IRREPLACEABLE[name]:
            for path in root.glob(pattern):
                rel = path.relative_to(root)
                if rel in seen or _is_skipped(path, rel):
                    continue
                found.add(rel)
        seen |= found
        out[name] = sorted(found)
    return out


def _is_skipped(path: Path, rel: Path) -> bool:
    """跳过非普通文件、符号链接和落进数据目录的 pytest 残留。"""
    if path.is_symlink() or not path.is_file():
        return True
    return any(part.startswith("pytest-") for part in rel.parts)


def build_manifest(
    root: Path | str = ROOT,
    categories: tuple[str, ...] | None = None,
) -> dict:
    """逐文件 SHA256 清单（不打包，可单独用于比对两台机器）。"""
    root = Path(root)
    by_category = collect_files(root, categories)
    files: dict[str, dict] = {}
    totals: dict[str, dict] = {}
    for name, rels in by_category.items():
        size = 0
        for rel in rels:
            path = root / rel
            stat = path.stat()
            files[rel.as_posix()] = {
                "sha256": _sha256_file(path),
                "bytes": stat.st_size,
                "category": name,
            }
            size += stat.st_size
        totals[name] = {"files": len(rels), "bytes": size}
    payload = {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "kind": ARCHIVE_KIND + "-manifest",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_root": str(root),
        "categories": list(by_category),
        "totals": totals,
        "file_count": len(files),
        "byte_count": sum(item["bytes"] for item in files.values()),
        "excluded_with_reason": EXCLUDED_WITH_REASON,
        "files": files,
    }
    payload["manifest_sha256"] = hashlib.sha256(
        json.dumps(
            payload["files"], ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return payload


def build_archive(
    root: Path | str = ROOT,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    *,
    categories: tuple[str, ...] | None = None,
    now: datetime | None = None,
) -> dict:
    """打包 tar.gz + 写 manifest 侧车。返回 {archive, manifest_path, manifest}。"""
    root = Path(root)
    out_dir = Path(out_dir)
    manifest = build_manifest(root, categories)
    if manifest["file_count"] == 0:
        raise DataArchiveError(
            "nothing to archive: no irreplaceable file matched; refusing to write "
            "an empty archive that would look like a successful backup"
        )
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    base = f"quantbox-irreplaceable-{stamp}-{manifest['manifest_sha256'][:12]}"
    archive_path = out_dir / f"{base}.tar.gz"
    manifest_path = out_dir / f"{base}.manifest.json"
    if archive_path.exists() or manifest_path.exists():
        raise DataArchiveError(f"archive already exists: {archive_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_archive = archive_path.with_suffix(archive_path.suffix + ".tmp")
    with tarfile.open(tmp_archive, "w:gz") as tar:
        for rel in manifest["files"]:
            tar.add(root / rel, arcname=rel)
    tmp_archive.replace(archive_path)

    manifest["archive_name"] = archive_path.name
    manifest["archive_bytes"] = archive_path.stat().st_size
    manifest["archive_sha256"] = _sha256_file(archive_path)
    tmp_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    tmp_manifest.replace(manifest_path)

    # 打完立刻自校验：一份读不回来的归档比没有归档更危险，因为它看起来像成功。
    check = verify_archive(archive_path)
    if not check["valid"]:
        # A failed self-check must not leave a pair that looks like a usable backup.
        # Both paths were created by this call and have not been returned to the caller.
        manifest_path.unlink(missing_ok=True)
        archive_path.unlink(missing_ok=True)
        raise DataArchiveError(
            "archive failed its own verification right after packing "
            f"({archive_path}): " + "; ".join(check["errors"][:5])
        )
    return {
        "archive": archive_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "self_check": check,
    }


def verify_archive(archive_path: Path | str) -> dict:
    """独立校验：归档自身 SHA + 每个成员文件 SHA 与 manifest 一致。"""
    archive_path = Path(archive_path)
    manifest_path = Path(
        str(archive_path).replace(".tar.gz", ".manifest.json")
    )
    errors: list[str] = []
    if not archive_path.is_file():
        return {"valid": False, "errors": ["archive missing"], "checked_files": 0}
    if not manifest_path.is_file():
        return {"valid": False, "errors": ["manifest sidecar missing"], "checked_files": 0}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"valid": False, "errors": [f"manifest unreadable: {exc}"],
                "checked_files": 0}

    if manifest.get("archive_sha256") != _sha256_file(archive_path):
        errors.append("archive sha256 mismatch: archive was modified after packing")

    expected = manifest.get("files") or {}
    seen: set[str] = set()
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar:
            # tarfile preserves duplicate Windows inodes as archive hardlinks.
            # They still represent real source files and extractfile() resolves
            # them to the target bytes, so verify those bytes like regular files.
            if not (member.isfile() or member.islnk()):
                continue
            name = member.name
            seen.add(name)
            want = expected.get(name)
            if want is None:
                errors.append(f"unexpected member: {name}")
                continue
            if member.islnk() and member.linkname not in expected:
                errors.append(
                    f"hardlink target is not an expected member: "
                    f"{name} -> {member.linkname}"
                )
                continue
            handle = tar.extractfile(member)
            if handle is None:
                errors.append(f"unreadable member: {name}")
                continue
            if _sha256_stream(handle) != want["sha256"]:
                errors.append(f"content mismatch: {name}")
    for name in sorted(set(expected) - seen):
        errors.append(f"missing member: {name}")

    return {
        "valid": not errors,
        "errors": errors,
        "checked_files": len(seen),
        "expected_files": len(expected),
        "archive": str(archive_path),
    }


def list_archives(out_dir: Path | str = DEFAULT_OUT_DIR) -> list[dict]:
    """已有归档列表（新→旧），带年龄天数，便于判断备份是否过期。"""
    out_dir = Path(out_dir)
    if not out_dir.is_dir():
        return []
    now = datetime.now(timezone.utc)
    rows: list[dict] = []
    for path in sorted(out_dir.glob("quantbox-irreplaceable-*.tar.gz"), reverse=True):
        stat = path.stat()
        created = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc)
        manifest_path = Path(str(path).replace(".tar.gz", ".manifest.json"))
        rows.append({
            "archive": path.name,
            "bytes": stat.st_size,
            "created_at": created.isoformat(timespec="seconds"),
            "age_days": (now - created).days,
            "manifest_present": manifest_path.is_file(),
        })
    return rows


# --------------------------------------------------------------------------- #
# 服务器侧拉取：不可重建数据的权威副本在服务器上，本机只有部分回传
# --------------------------------------------------------------------------- #

# 服务器上"丢了就没有了"的目录（相对 remote_root）。
# 排除 data/ashare、data/crypto、data/crypto_radar（都可重下）。
SERVER_IRREPLACEABLE: tuple[str, ...] = (
    "data/pit",
    "data/events",
    "data/sync",
    # 权威轨的交易日历快照与语料台账：理由同 IRREPLACEABLE["pit_and_events"]。
    "data/calendar",
    "data/ledger",
    "data/crypto_perp",
    "reports/automation",
)


def parse_sha256sum(text: str) -> dict[str, dict]:
    """把 `sha256sum` 输出解析成 manifest 的 files 结构。"""
    files: dict[str, dict] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise DataArchiveError(f"unparsable sha256sum line: {line[:120]}")
        digest, name = parts[0], parts[1].lstrip("*").strip()
        files[name] = {"sha256": digest, "bytes": None, "category": "server_pull"}
    return files


def pull_server_archive(
    *,
    ssh_target: str,
    identity: str | Path,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    remote_root: str = "/opt/quantbox",
    paths: tuple[str, ...] = SERVER_IRREPLACEABLE,
    runner=None,
    now: datetime | None = None,
) -> dict:
    """只读拉取服务器不可重建数据，落成本地归档 + 逐文件 SHA 清单。

    服务器上不写任何文件：tar 直接流到本地 stdout。清单来自服务器自己算的
    `sha256sum`，落地后立刻用它校验归档内容——两端 hash 不一致就 fail-closed。
    """
    import subprocess

    runner = runner or subprocess.run
    out_dir = Path(out_dir)
    quoted = " ".join(f"'{p}'" for p in paths)
    ssh_base = [
        "ssh", "-i", str(identity), "-o", "BatchMode=yes",
        "-o", "IdentitiesOnly=yes", "-o", "StrictHostKeyChecking=yes", ssh_target,
    ]

    def _listing(label: str) -> dict[str, dict]:
        proc = runner(
            ssh_base + [
                f"cd {remote_root} && find {quoted} -type f -print0 | xargs -0 sha256sum"
            ],
            capture_output=True, text=True, timeout=1800,
        )
        if getattr(proc, "returncode", 1) != 0:
            raise DataArchiveError(
                f"remote sha256sum failed ({label}): "
                f"{getattr(proc, 'stderr', '')[:400]}"
            )
        return parse_sha256sum(getattr(proc, "stdout", "") or "")

    # 常驻采集器每 60s 在写执行轨，源目录不是静止的：hash-then-copy 永远不可能原子。
    # 因此前后各取一次清单，用"前后一致"区分真正的传输损坏和拷贝期间正在追加的尾部。
    pre = _listing("pre-copy")
    if not pre:
        raise DataArchiveError(
            "remote listing is empty; refusing to write an archive that would look "
            "like a successful backup"
        )

    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_archive = out_dir / f"quantbox-irreplaceable-server-{stamp}.tar.gz.tmp"
    with tmp_archive.open("wb") as sink:
        transfer = runner(
            ssh_base + [
                f"cd {remote_root} && find {quoted} -type f -print0 | "
                "tar --null -czf - -T -"
            ],
            stdout=sink, timeout=7200,
        )
    if getattr(transfer, "returncode", 1) != 0:
        tmp_archive.unlink(missing_ok=True)
        raise DataArchiveError("remote tar stream failed; no archive written")

    post = _listing("post-copy")

    # 归档内实际字节的 hash 才是这份备份的事实来源。
    members: dict[str, dict] = {}
    with tarfile.open(tmp_archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            members[member.name] = {
                "sha256": _sha256_stream(handle),
                "bytes": member.size,
                "category": "server_pull",
            }

    verified = 0
    live_tails: list[str] = []
    corrupted: list[str] = []
    for name, item in members.items():
        server_pre = (pre.get(name) or {}).get("sha256")
        server_post = (post.get(name) or {}).get("sha256")
        if item["sha256"] in (server_pre, server_post):
            item["server_verified"] = True
            verified += 1
        elif server_pre != server_post:
            # 拷贝期间被追加：不是损坏，但这份副本对该文件是"拷贝中途的时点"。
            item["server_verified"] = False
            item["note"] = "appended_while_copying"
            live_tails.append(name)
        else:
            item["server_verified"] = False
            item["note"] = "hash_disagreement"
            corrupted.append(name)

    stable_missing = sorted(
        name for name, entry in pre.items()
        if name not in members
        and (post.get(name) or {}).get("sha256") == entry["sha256"]
    )
    if corrupted or stable_missing:
        tmp_archive.unlink(missing_ok=True)
        raise DataArchiveError(
            "pull failed integrity check (no archive written): "
            f"{len(corrupted)} file(s) disagreed with stable server hashes, "
            f"{len(stable_missing)} stable file(s) missing from the stream; "
            f"examples: {(corrupted + stable_missing)[:3]}"
        )

    manifest: dict = {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "kind": ARCHIVE_KIND + "-manifest",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_root": f"{ssh_target}:{remote_root}",
        "source_kind": "server_pull",
        "categories": ["server_pull"],
        "paths": list(paths),
        "totals": {"server_pull": {
            "files": len(members),
            "bytes": sum(item["bytes"] for item in members.values()),
        }},
        "file_count": len(members),
        "byte_count": sum(item["bytes"] for item in members.values()),
        "server_verified_files": verified,
        "appended_while_copying": live_tails,
        "consistency_note": (
            "the resident collector keeps writing while the copy runs; files listed in "
            "appended_while_copying are mid-write tails, everything else matched a "
            "server-computed hash. This is a per-file point-in-time copy, not a "
            "globally atomic snapshot."
        ),
        "excluded_with_reason": EXCLUDED_WITH_REASON,
        "files": members,
    }
    manifest["manifest_sha256"] = hashlib.sha256(
        json.dumps(members, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    base = f"quantbox-irreplaceable-server-{stamp}-{manifest['manifest_sha256'][:12]}"
    archive_path = out_dir / f"{base}.tar.gz"
    manifest_path = out_dir / f"{base}.manifest.json"
    if archive_path.exists() or manifest_path.exists():
        tmp_archive.unlink(missing_ok=True)
        raise DataArchiveError(f"archive already exists: {archive_path}")
    tmp_archive.replace(archive_path)

    manifest["archive_name"] = archive_path.name
    manifest["archive_bytes"] = archive_path.stat().st_size
    manifest["archive_sha256"] = _sha256_file(archive_path)
    tmp_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    tmp_manifest.replace(manifest_path)

    check = verify_archive(archive_path)
    if not check["valid"]:
        raise DataArchiveError(
            "pulled archive failed its own verification: "
            + "; ".join(check["errors"][:5])
        )
    return {
        "archive": archive_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "self_check": check,
    }
