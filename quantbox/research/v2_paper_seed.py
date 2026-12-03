"""M1 paper test: move the paper corpus and ledger from this machine to the server, once.

The paper ledger (protocols/paper_m1_v1.json, "ledger") is hash-chained and must have
exactly one writer.  Until 2026-10 that writer was the local Windows checkout; from then
on it is the server's `quantbox-paper-trading` timer.  This module does the hand-over:

- `export_seed` packs everything a server-side read needs into one tar.gz with a manifest
  of every file's size and sha256 (plus the ledger tip), then leaves a marker next to the
  local ledger.  While the marker exists the CLI refuses `update-data`, `read --confirm`
  and `cycle` on this machine, so the two copies of the chain cannot fork.
- `import_seed` runs on the server as the service user.  It checks the archive's sha256,
  refuses links, absolute paths, `..`, unexpected destinations and any existing file that
  differs, extracts into a staging directory, re-checks every file against the manifest
  and the ledger's hash chain, and only then moves files into place.  Re-running it with
  the same archive is a no-op for files already present and identical.

Nothing here reads a return, settles a trade or appends to the ledger: it copies bytes and
checks hashes.  The paper join under data/crypto_paper/pit/ is left out on purpose - every
read rebuilds it.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import tarfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from quantbox.core.hashing import sha256_bytes, sha256_file
from quantbox.paths import ROOT

SEED_KIND = "v2_paper_seed"
MANIFEST_NAME = "PAPER_SEED_MANIFEST.json"
MARKER_SUFFIX = ".migrated.json"
MARKER_KIND = "v2_paper_ledger_migrated"
# Destinations a seed may write, relative to the repository / release root.
ALLOWED_PREFIXES = (
    "data/crypto_paper/",
    "data/crypto_research/binance_metrics_hourly_v1.",
    "data/crypto_research/binance_metrics_okx_pit_v1.",
    "reports/v2_paper_ledger.jsonl",
    "reports/v2_paper/m1/",
)
SKIP_SUFFIXES = (".lock", ".tmp", ".partial")
MAX_MEMBERS = 20_000
MAX_TOTAL_BYTES = 2 * 1024 ** 3


class PaperSeedError(RuntimeError):
    """The seed cannot be exported or imported safely; nothing was moved into place."""


def _rel(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _allowed(rel: str) -> bool:
    return any(
        rel == prefix or rel.startswith(prefix) for prefix in ALLOWED_PREFIXES
    ) and not rel.endswith(SKIP_SUFFIXES)


def _canonical(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def files_digest(files: list[dict[str, Any]]) -> str:
    """Digest of the sorted (path, size, sha256) list - what the manifest vouches for."""
    rows = sorted(({"path": f["path"], "size": f["size"], "sha256": f["sha256"]} for f in files),
                  key=lambda r: r["path"])
    return sha256_bytes(_canonical(rows).encode("utf-8"))


def marker_path(ledger_path: Path | str) -> Path:
    path = Path(ledger_path)
    return path.with_name(path.name + MARKER_SUFFIX)


def read_marker(ledger_path: Path | str) -> dict[str, Any] | None:
    path = marker_path(ledger_path)
    if not path.exists():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"kind": MARKER_KIND, "unreadable": True}
    return doc if isinstance(doc, dict) else {"kind": MARKER_KIND, "unreadable": True}


def seed_sources(
    *,
    paper_root: Path,
    v1_panel_path: Path,
    v1_join_path: Path,
    ledger_path: Path,
    artifact_dir: Path,
) -> list[Path]:
    """Every file a server read needs, in a stable order."""
    sources: list[Path] = []
    for path in sorted(paper_root.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if path.name.endswith(SKIP_SUFFIXES):
            continue
        if path.relative_to(paper_root).parts[:1] == ("pit",):
            continue  # rebuilt by every read
        sources.append(path)
    for base in (v1_panel_path, v1_join_path):
        for candidate in (base, base.with_suffix(".provenance.json"),
                          base.with_suffix(".slice_binding.json")):
            if candidate.is_file():
                sources.append(candidate)
    if not v1_panel_path.is_file() or not v1_join_path.is_file():
        raise PaperSeedError("the frozen v1 panel or v1 join is missing; a server read needs both")
    if not ledger_path.is_file():
        raise PaperSeedError(f"paper ledger missing: {ledger_path}")
    sources.append(ledger_path)
    for path in sorted(artifact_dir.glob("*.json")):
        if path.is_file() and not path.is_symlink():
            sources.append(path)
    return sources


def export_seed(
    *,
    out_dir: Path | str,
    root: Path | str | None = None,
    paper_root: Path | str | None = None,
    v1_panel_path: Path | str | None = None,
    v1_join_path: Path | str | None = None,
    ledger_path: Path | str | None = None,
    artifact_dir: Path | str | None = None,
    write_marker: bool = True,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Pack the paper corpus, the frozen v1 inputs, the ledger and its artifacts."""
    from quantbox.data.binance_metrics_panel import DEFAULT_PANEL_PATH as V1_PANEL
    from quantbox.research import v2_paper_data as paper_data
    from quantbox.research import v2_paper_m1 as paper

    base = Path(root) if root is not None else ROOT
    ledger = Path(ledger_path) if ledger_path is not None else Path(paper.DEFAULT_LEDGER_PATH)
    if read_marker(ledger) is not None:
        raise PaperSeedError(
            f"{marker_path(ledger)} exists: this ledger was already handed over; "
            "delete the marker only if that migration was abandoned"
        )
    entries = paper.read_ledger(ledger)  # verifies the chain before anything is packed
    if not entries:
        raise PaperSeedError("paper ledger is empty; nothing to hand over")
    sources = seed_sources(
        paper_root=Path(paper_root) if paper_root is not None else Path(paper_data.DEFAULT_PAPER_ROOT),
        v1_panel_path=Path(v1_panel_path) if v1_panel_path is not None else Path(V1_PANEL),
        v1_join_path=Path(v1_join_path) if v1_join_path is not None else Path(paper.DEFAULT_V1_JOIN_PATH),
        ledger_path=ledger,
        artifact_dir=Path(artifact_dir) if artifact_dir is not None else Path(paper.DEFAULT_ARTIFACT_DIR),
    )
    files: list[dict[str, Any]] = []
    for path in sources:
        rel = _rel(path, base)
        if not _allowed(rel):
            raise PaperSeedError(f"refusing to pack an unexpected path: {rel}")
        files.append({"path": rel, "size": path.stat().st_size, "sha256": sha256_file(path)})
    stamp = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    digest = files_digest(files)
    from quantbox.core.provenance import resolve_code_commit

    manifest = {
        "kind": SEED_KIND,
        "schema_version": 1,
        "protocol_id": paper.PROTOCOL_ID,
        "protocol_sha256": paper.PROTOCOL_SHA256,
        "created_at": stamp.isoformat(timespec="seconds"),
        "source_commit": resolve_code_commit(base)["commit"],
        "ledger": {"path": _rel(ledger, base), "entries": len(entries),
                   "tip": entries[-1]["entry_hash"]},
        "files": files,
        "files_sha256": digest,
        "excluded": ["data/crypto_paper/pit/ (rebuilt by every read)", "*.lock", "*.tmp", "*.partial"],
    }
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    name = f"quantbox-paper-seed-{stamp:%Y%m%dT%H%M%SZ}-{digest[:12]}.tar.gz"
    archive = target_dir / name
    partial = archive.with_name(archive.name + ".partial")
    payload = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    with tarfile.open(partial, "w:gz", compresslevel=6) as tf:
        info = tarfile.TarInfo(MANIFEST_NAME)
        info.size = len(payload)
        info.mode = 0o644
        info.mtime = int(stamp.timestamp())
        tf.addfile(info, io.BytesIO(payload))
        for path, item in zip(sources, files):
            member = tarfile.TarInfo(item["path"])
            member.size = item["size"]
            member.mode = 0o644
            member.mtime = int(path.stat().st_mtime)
            with path.open("rb") as handle:
                tf.addfile(member, handle)
    os.replace(partial, archive)
    archive_sha = sha256_file(archive)
    marker = None
    if write_marker:
        marker = marker_path(ledger)
        doc = {
            "kind": MARKER_KIND,
            "migrated_at": stamp.isoformat(timespec="seconds"),
            "archive": archive.name,
            "archive_sha256": archive_sha,
            "ledger_entries": len(entries),
            "ledger_tip": entries[-1]["entry_hash"],
            "note": (
                "这份纸面账本已交给服务器（quantbox-paper-trading），服务器是唯一写者；"
                "本机拒绝 v2-paper update-data、read --confirm 与 cycle。迁移放弃时才可删除本文件。"
            ),
        }
        marker.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {
        "archive": str(archive),
        "archive_sha256": archive_sha,
        "archive_bytes": archive.stat().st_size,
        "files": len(files),
        "files_bytes": sum(f["size"] for f in files),
        "files_sha256": digest,
        "ledger_entries": len(entries),
        "ledger_tip": entries[-1]["entry_hash"],
        "marker": str(marker) if marker else None,
    }


def _safe_members(tf: tarfile.TarFile) -> list[tarfile.TarInfo]:
    members = tf.getmembers()
    if len(members) > MAX_MEMBERS:
        raise PaperSeedError("seed archive has too many members")
    total = 0
    for member in members:
        posix = PurePosixPath(member.name)
        if posix.is_absolute() or ".." in posix.parts or member.name.startswith("/"):
            raise PaperSeedError(f"unsafe path in seed archive: {member.name}")
        if not member.isfile():
            raise PaperSeedError(f"seed archive may hold regular files only: {member.name}")
        total += member.size
        if total > MAX_TOTAL_BYTES:
            raise PaperSeedError("seed archive expands beyond the size limit")
    return members


def import_seed(
    archive: Path | str,
    *,
    expected_sha256: str,
    root: Path | str | None = None,
) -> dict[str, Any]:
    """Verify, stage and move a seed into place under `root` (default: this release)."""
    from quantbox.research import v2_paper_m1 as paper

    source = Path(archive)
    base = Path(root) if root is not None else ROOT
    if not source.is_file() or source.is_symlink():
        raise PaperSeedError(f"seed archive is not a regular file: {source}")
    actual = sha256_file(source)
    if actual != expected_sha256.strip().lower():
        raise PaperSeedError(f"seed archive sha256 {actual} differs from the expected value")

    with tarfile.open(source, "r:gz") as tf:
        members = _safe_members(tf)
        names = [m.name for m in members]
        if names.count(MANIFEST_NAME) != 1:
            raise PaperSeedError("seed archive must hold exactly one manifest")
        manifest = json.loads(tf.extractfile(MANIFEST_NAME).read().decode("utf-8"))
        if manifest.get("kind") != SEED_KIND or manifest.get("protocol_sha256") != paper.PROTOCOL_SHA256:
            raise PaperSeedError("seed manifest kind or protocol does not match this code")
        files = manifest.get("files") or []
        if files_digest(files) != manifest.get("files_sha256"):
            raise PaperSeedError("seed manifest file list does not match its own digest")
        listed = {f["path"]: f for f in files}
        if set(names) - {MANIFEST_NAME} != set(listed):
            raise PaperSeedError("seed archive members differ from the manifest")
        for rel in listed:
            if not _allowed(rel):
                raise PaperSeedError(f"seed would write an unexpected path: {rel}")

        # Existing destinations: identical ones are skipped, anything else stops here.
        todo: list[str] = []
        skipped: list[str] = []
        for rel, item in sorted(listed.items()):
            dest = base / rel
            if dest.is_symlink():
                raise PaperSeedError(f"destination is a symlink: {rel}")
            if dest.exists():
                if dest.is_file() and sha256_file(dest) == item["sha256"]:
                    skipped.append(rel)
                    continue
                raise PaperSeedError(f"destination exists with other content, not overwritten: {rel}")
            todo.append(rel)

        staging = base / "data" / f".paper_seed_staging-{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        try:
            for member in members:
                if member.name == MANIFEST_NAME or member.name not in todo:
                    continue
                staged = staging / member.name
                staged.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src, staged.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                item = listed[member.name]
                if staged.stat().st_size != item["size"] or sha256_file(staged) != item["sha256"]:
                    raise PaperSeedError(f"staged file does not match the manifest: {member.name}")

            ledger_rel = manifest["ledger"]["path"]
            ledger_file = staging / ledger_rel if ledger_rel in todo else base / ledger_rel
            entries = paper.read_ledger(ledger_file)
            if (len(entries) != manifest["ledger"]["entries"]
                    or not entries or entries[-1]["entry_hash"] != manifest["ledger"]["tip"]):
                raise PaperSeedError("the staged ledger is not the chain the manifest names")

            moved: list[str] = []
            for rel in todo:
                dest = base / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.replace(staging / rel, dest)
                except OSError:
                    shutil.move(str(staging / rel), str(dest))
                moved.append(rel)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    return {
        "ok": True,
        "archive_sha256": actual,
        "files": len(listed),
        "moved": len(moved),
        "already_present": len(skipped),
        "ledger_entries": len(entries),
        "ledger_tip": entries[-1]["entry_hash"],
        "root": str(base),
    }


__all__ = [
    "MANIFEST_NAME",
    "PaperSeedError",
    "export_seed",
    "files_digest",
    "import_seed",
    "marker_path",
    "read_marker",
]
