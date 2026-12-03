"""Read-only public-data closure/sync status for the dashboard (S1).

Two orthogonal facts are reported and never conflated:

* ``server_canonical`` — what closed, audited public data the canonical source
  (the Rainyun server) currently publishes.  It is produced *once* after a UTC
  close / exec-audit by :func:`write_server_canonical_status` and persisted to a
  small status file.  The dashboard only *reads* that file; it must never rehash
  every Parquet on a 15-second page refresh.
* ``local_snapshot`` — whether *this* host has imported an immutable snapshot,
  derived from ``data/sync/current.json`` and the active snapshot manifest
  (structural validation only, no on-disk Parquet rehash).

A server cannot observe whether another Windows host has imported a snapshot, so
the two fields are kept separate and the missing side is reported honestly
(``not_applicable`` / ``absent``) rather than shown as success.  Every read path
is fail-closed: corruption, tampering or schema drift becomes a structured
error, never a 500 white screen.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from quantbox.data.sync_manifest import (
    SYNC_MANIFEST_NAME,
    SyncManifestError,
    _atomic_write_json,
    build_sync_manifest,
    discover_closed_public_files,
    load_sync_manifest,
    normalize_relative_path,
)
from quantbox.paths import DATA_DIR

SERVER_STATUS_SCHEMA_VERSION = 1
SERVER_STATUS_KIND = "quantbox-public-data-canonical-status"
SERVER_STATUS_NAME = "server_canonical_status.json"
DEFAULT_SYNC_ROOT = DATA_DIR / "sync"

# A canonical status file older than this is reported as ``stale`` (last-good is
# still shown, but the page must warn that the server has not refreshed it).
SERVER_STATUS_MAX_AGE_SECONDS = 26 * 3600


def _now_utc(value: datetime | None = None) -> datetime:
    current = value or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return current.astimezone(timezone.utc)


def _parse_dt(value: object) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(timezone.utc)


def resolve_role(role: str | None = None) -> str:
    """Return ``server`` or ``local``; defaults from ``QUANTBOX_NODE_ROLE``."""
    if role is None:
        role = os.environ.get("QUANTBOX_NODE_ROLE", "local")
    return "server" if str(role).strip().lower() == "server" else "local"


def _summarize_files(files: list[dict]) -> dict:
    datasets: dict[str, dict] = {}
    exchanges: set[str] = set()
    symbols: set[str] = set()
    tracks: set[str] = set()
    pit_dates: set[str] = set()
    event_dates: set[str] = set()
    latest_closed: str | None = None
    latest_crypto: str | None = None
    total = 0
    for entry in files:
        dataset = entry.get("dataset")
        size = int(entry.get("bytes") or 0)
        total += size
        bucket = datasets.setdefault(str(dataset), {"n_files": 0, "total_bytes": 0})
        bucket["n_files"] += 1
        bucket["total_bytes"] += size
        day = entry.get("date")
        if day:
            latest_closed = day if latest_closed is None else max(latest_closed, day)
        meta = entry.get("metadata") if isinstance(entry.get("metadata"), dict) else {}
        if dataset == "crypto_exec_partition":
            if meta.get("exchange"):
                exchanges.add(str(meta["exchange"]))
            if meta.get("symbol"):
                symbols.add(str(meta["symbol"]))
            if meta.get("track"):
                tracks.add(str(meta["track"]))
            if day:
                latest_crypto = day if latest_crypto is None else max(latest_crypto, day)
        elif dataset == "ashare_pit" and day:
            pit_dates.add(day)
        elif dataset == "ashare_events" and day:
            event_dates.add(day)
    return {
        "n_files": len(files),
        "total_bytes": total,
        "datasets": datasets,
        "coverage": {
            "crypto": {
                "exchanges": sorted(exchanges),
                "symbols": sorted(symbols),
                "tracks": sorted(tracks),
            },
            "ashare_pit_dates": sorted(pit_dates),
            "ashare_event_dates": sorted(event_dates),
        },
        "latest_closed_date": latest_closed,
        "latest_crypto_utc_day": latest_crypto,
    }


def build_server_canonical_status(
    data_root: Path | str = DATA_DIR,
    *,
    source: str = "rainyun-public-data",
    now: datetime | None = None,
) -> dict:
    """Compute a lightweight canonical status over closed, audited public data.

    Per-file SHA-256 hashing happens here (once, off the web path); an empty set
    of closed files is a legal result, not a failure.
    """
    current = _now_utc(now)
    specs = discover_closed_public_files(data_root, now=current)
    base = {
        "schema_version": SERVER_STATUS_SCHEMA_VERSION,
        "kind": SERVER_STATUS_KIND,
        "source": source,
        "generated_at": current.isoformat(),
        "audit_passed": True,
    }
    if not specs:
        base.update({
            "snapshot_sha256": None,
            "manifest_sha256": None,
            "n_files": 0,
            "total_bytes": 0,
            "datasets": {},
            "coverage": {
                "crypto": {"exchanges": [], "symbols": [], "tracks": []},
                "ashare_pit_dates": [],
                "ashare_event_dates": [],
            },
            "latest_closed_date": None,
            "latest_crypto_utc_day": None,
        })
        return base
    manifest = build_sync_manifest(
        data_root,
        specs,
        source=source,
        generated_at=current,
    )
    base.update(_summarize_files(manifest["files"]))
    base["snapshot_sha256"] = manifest["snapshot_sha256"]
    base["manifest_sha256"] = manifest["manifest_sha256"]
    return base


def write_server_canonical_status(
    data_root: Path | str = DATA_DIR,
    sync_root: Path | str = DEFAULT_SYNC_ROOT,
    *,
    source: str = "rainyun-public-data",
    now: datetime | None = None,
) -> dict:
    """Atomically publish the canonical status file (server timer entry point)."""
    status = build_server_canonical_status(data_root, source=source, now=now)
    root = Path(sync_root)
    if root.is_symlink():
        raise SyncManifestError("sync root cannot be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(root / SERVER_STATUS_NAME, status)
    return status


def _validate_status_payload(data: dict) -> None:
    if not isinstance(data, dict):
        raise SyncManifestError("canonical status must be an object")
    if data.get("schema_version") != SERVER_STATUS_SCHEMA_VERSION:
        raise SyncManifestError("canonical status schema mismatch")
    if data.get("kind") != SERVER_STATUS_KIND:
        raise SyncManifestError("canonical status kind mismatch")
    if _parse_dt(data.get("generated_at")) is None:
        raise SyncManifestError("canonical status generated_at is invalid")
    n_files = data.get("n_files")
    if not isinstance(n_files, int) or isinstance(n_files, bool) or n_files < 0:
        raise SyncManifestError("canonical status n_files is invalid")
    total = data.get("total_bytes")
    if not isinstance(total, int) or isinstance(total, bool) or total < 0:
        raise SyncManifestError("canonical status total_bytes is invalid")


def read_server_canonical_status(
    sync_root: Path | str = DEFAULT_SYNC_ROOT,
    *,
    now: datetime | None = None,
) -> dict:
    """Read the lightweight canonical status file; never rehash Parquet."""
    current = _now_utc(now)
    path = Path(sync_root) / SERVER_STATUS_NAME
    if not path.exists():
        return {
            "status": "absent",
            "error": None,
            "note": "本机没有服务器 canonical 状态文件；请在服务器 UTC 收盘后生成。",
        }
    if path.is_symlink():
        return {"status": "invalid", "error": "canonical status file is a symlink"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {"status": "invalid", "error": f"{type(exc).__name__}: cannot read {path.name}"}
    try:
        _validate_status_payload(data)
    except SyncManifestError as exc:
        return {"status": "invalid", "error": str(exc)}

    generated = _parse_dt(data.get("generated_at"))
    age = (current - generated).total_seconds()
    warnings: list[str] = []
    if age < -5:
        status = "invalid"
        return {
            "status": status,
            "error": "canonical status generated_at is in the future (clock skew)",
            "generated_at": data.get("generated_at"),
        }
    if data.get("n_files", 0) == 0:
        status = "empty"
    elif age > SERVER_STATUS_MAX_AGE_SECONDS:
        status = "stale"
        warnings.append(
            f"canonical 状态已 {int(age // 3600)} 小时未刷新，可能落后于服务器最新闭合日。"
        )
    else:
        status = "ok"
    return {
        "status": status,
        "error": None,
        "warnings": warnings,
        "source": data.get("source"),
        "generated_at": data.get("generated_at"),
        "age_seconds": round(age, 3),
        "snapshot_sha256": data.get("snapshot_sha256"),
        "manifest_sha256": data.get("manifest_sha256"),
        "n_files": data.get("n_files"),
        "total_bytes": data.get("total_bytes"),
        "latest_closed_date": data.get("latest_closed_date"),
        "latest_crypto_utc_day": data.get("latest_crypto_utc_day"),
        "datasets": data.get("datasets") or {},
        "coverage": data.get("coverage") or {},
        "audit_passed": bool(data.get("audit_passed")),
    }


def read_local_snapshot_status(
    sync_root: Path | str = DEFAULT_SYNC_ROOT,
    *,
    role: str = "local",
    now: datetime | None = None,
) -> dict:
    """Report this host's active immutable snapshot from ``current.json``.

    Structural validation only: the manifest JSON is validated and matched
    against the pointer, but the snapshot's Parquet files are *not* rehashed on
    the web path (import time performs the authoritative byte+hash verification).
    """
    root = Path(sync_root)
    pointer_path = root / "current.json"
    if not pointer_path.exists():
        if resolve_role(role) == "server":
            return {
                "status": "not_applicable",
                "error": None,
                "note": "本机同步状态不在本服务器上报告；服务器不导入自身快照。",
            }
        return {
            "status": "absent",
            "error": None,
            "note": "本机尚未导入不可变快照（无 data/sync/current.json）。",
        }
    if pointer_path.is_symlink():
        return {"status": "invalid", "error": "current sync pointer is a symlink"}
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return {"status": "invalid", "error": f"{type(exc).__name__}: current.json unreadable"}
    if not isinstance(pointer, dict):
        return {"status": "invalid", "error": "current.json is not an object"}

    raw_path = pointer.get("snapshot_path")
    try:
        relative = normalize_relative_path(str(raw_path))
        snapshot = root.joinpath(*Path(relative).parts)
        snapshot.resolve(strict=False).relative_to(root.resolve(strict=False))
    except (SyncManifestError, ValueError):
        return {"status": "invalid", "error": "snapshot_path escapes sync root"}
    if snapshot.is_symlink() or not snapshot.is_dir():
        return {"status": "invalid", "error": "active snapshot directory is missing"}
    try:
        manifest = load_sync_manifest(snapshot / SYNC_MANIFEST_NAME)
    except SyncManifestError as exc:
        return {"status": "invalid", "error": f"active manifest invalid: {exc}"}
    if pointer.get("snapshot_sha256") != manifest["snapshot_sha256"]:
        return {"status": "invalid", "error": "current pointer does not match active snapshot"}

    summary = _summarize_files(manifest["files"])
    return {
        "status": "active",
        "error": None,
        "activated_at": pointer.get("activated_at"),
        "snapshot_sha256": manifest["snapshot_sha256"],
        "manifest_sha256": manifest["manifest_sha256"],
        "source": manifest.get("source"),
        "generated_at": manifest.get("generated_at"),
        **summary,
    }


def public_data_status(
    sync_root: Path | str = DEFAULT_SYNC_ROOT,
    *,
    role: str | None = None,
    now: datetime | None = None,
) -> dict:
    """Combine server-canonical and local-snapshot facts, fail-closed.

    This never raises: any unexpected fault becomes a structured error so the
    dashboard renders an honest degraded state instead of a white screen.
    """
    current = _now_utc(now)
    resolved_role = resolve_role(role)
    root = Path(sync_root)
    errors: list[str] = []
    warnings: list[str] = []

    try:
        server = read_server_canonical_status(root, now=current)
    except Exception as exc:  # noqa: BLE001 fail-closed, must not 500
        server = {"status": "error", "error": f"{type(exc).__name__}"}
        errors.append(f"server_canonical: {type(exc).__name__}")
    try:
        local = read_local_snapshot_status(root, role=resolved_role, now=current)
    except Exception as exc:  # noqa: BLE001 fail-closed
        local = {"status": "error", "error": f"{type(exc).__name__}"}
        errors.append(f"local_snapshot: {type(exc).__name__}")

    for side, payload in (("server_canonical", server), ("local_snapshot", local)):
        if payload.get("status") in ("invalid", "error") and payload.get("error"):
            errors.append(f"{side}: {payload['error']}")
        for warn in payload.get("warnings") or []:
            warnings.append(f"{side}: {warn}")

    if resolved_role == "server":
        context_note = (
            "本页由服务器提供：服务器发布 canonical 闭合数据，"
            "但无法获知另一台 Windows 主机的本地导入状态。"
        )
    else:
        context_note = (
            "本页由本机提供：显示本机导入的不可变快照；"
            "服务器 canonical 状态仅在其状态文件同步到本机时才会显示。"
        )

    return {
        "as_of": current.isoformat(),
        "role": resolved_role,
        "context": resolved_role,
        "context_note": context_note,
        "public_market_data_only": True,
        "account_access": False,
        "order_entry": False,
        "server_canonical": server,
        "local_snapshot": local,
        "errors": errors,
        "warnings": warnings,
        "note": "已闭合可同步 ≠ 满足90日成熟度 ≠ 策略有效 ≠ 允许交易。",
    }
