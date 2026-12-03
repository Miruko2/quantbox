"""Rebuildable metadata index for immutable crypto forward artifacts.

The event/outcome JSON files remain the only evidence.  This SQLite database is
only a cache of already-validated in-memory projections.  A cached row may be
reused only while the source file keeps the same size, mtime, ctime and inode;
new or changed files are read and validated again.  A source file disappearing
after it was indexed is a hard error, because immutable evidence must not be
silently removed from the population.

Deleting the database is a safe operational rollback: the next indexed run
rebuilds it from the immutable JSON files.  Callers can also bypass the index
entirely and use their original full-scan path.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from quantbox.core.hashing import canonical_json, sha256_bytes


INDEX_SCHEMA_VERSION = 1
INDEX_RELATIVE_PATH = Path("_derived") / "artifact_index_v1.sqlite3"
_KINDS = frozenset({"event", "outcome"})


class CryptoForwardArtifactIndexError(RuntimeError):
    """The derived cache cannot safely represent its immutable source tree."""


def _canonical_projection_json(payload: Mapping[str, Any]) -> str:
    try:
        return canonical_json(payload).decode("utf-8")
    except (TypeError, ValueError) as exc:
        raise CryptoForwardArtifactIndexError(
            f"artifact projection is not canonical JSON: {exc}"
        ) from exc


def _projection_sha256(payload_json: str) -> str:
    return sha256_bytes(payload_json.encode("utf-8"))


def _signature(path: Path) -> tuple[int, int, int, int]:
    stat = path.stat()
    return (
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
        int(stat.st_ino),
    )


class CryptoForwardArtifactIndex:
    """One transactional indexing session rooted at a forward artifact tree."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        index_path = self.root / INDEX_RELATIVE_PATH
        index_path.parent.mkdir(parents=True, exist_ok=True)
        self.path = index_path
        db: sqlite3.Connection | None = None
        try:
            db = sqlite3.connect(index_path, timeout=30.0)
            db.row_factory = sqlite3.Row
            check = db.execute("PRAGMA quick_check").fetchone()
            if check is None or check[0] != "ok":
                raise CryptoForwardArtifactIndexError(
                    f"derived index quick_check failed: {check[0] if check else 'no result'}"
                )
            version = int(db.execute("PRAGMA user_version").fetchone()[0])
            if version not in (0, INDEX_SCHEMA_VERSION):
                raise CryptoForwardArtifactIndexError(
                    f"derived index schema {version} != {INDEX_SCHEMA_VERSION}"
                )
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS artifacts (
                    kind TEXT NOT NULL,
                    relative_path TEXT NOT NULL,
                    source_size INTEGER NOT NULL,
                    source_mtime_ns INTEGER NOT NULL,
                    source_ctime_ns INTEGER NOT NULL,
                    source_inode INTEGER NOT NULL,
                    artifact_sha256 TEXT NOT NULL,
                    projection_sha256 TEXT NOT NULL,
                    projection_json TEXT NOT NULL,
                    PRIMARY KEY (kind, relative_path)
                )
                """
            )
            if version == 0:
                db.execute(f"PRAGMA user_version = {INDEX_SCHEMA_VERSION}")
                db.commit()
        except CryptoForwardArtifactIndexError:
            if db is not None:
                db.close()
            raise
        except (OSError, sqlite3.DatabaseError) as exc:
            if db is not None:
                db.close()
            raise CryptoForwardArtifactIndexError(
                f"cannot open derived index {index_path}: {exc}"
            ) from exc
        self._db = db

    def __enter__(self) -> CryptoForwardArtifactIndex:
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if exc_type is None:
            self._db.commit()
        else:
            self._db.rollback()
        self._db.close()

    def _relative(self, path: Path) -> str:
        try:
            return path.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise CryptoForwardArtifactIndexError(
                f"artifact path escapes forward root: {path}"
            ) from exc

    def _cached_projection(
        self,
        row: sqlite3.Row,
        *,
        projector: Callable[[dict], dict],
        hash_field: str,
    ) -> dict:
        payload_json = str(row["projection_json"])
        if _projection_sha256(payload_json) != row["projection_sha256"]:
            raise CryptoForwardArtifactIndexError(
                f"derived projection hash mismatch: {row['relative_path']}"
            )
        try:
            payload = json.loads(payload_json)
        except json.JSONDecodeError as exc:
            raise CryptoForwardArtifactIndexError(
                f"invalid cached projection JSON: {row['relative_path']}"
            ) from exc
        if payload.get(hash_field) != row["artifact_sha256"]:
            raise CryptoForwardArtifactIndexError(
                f"cached artifact identity mismatch: {row['relative_path']}"
            )
        return projector(payload)

    def _record(
        self,
        *,
        kind: str,
        path: Path,
        artifact_sha256: str,
        projected: Mapping[str, Any],
        source_signature: tuple[int, int, int, int] | None = None,
    ) -> None:
        if kind not in _KINDS:
            raise CryptoForwardArtifactIndexError(f"unsupported artifact kind: {kind}")
        if source_signature is not None and _signature(path) != source_signature:
            raise CryptoForwardArtifactIndexError(
                f"immutable {kind} source changed before index record: {path}"
            )
        size, mtime_ns, ctime_ns, inode = source_signature or _signature(path)
        relative = self._relative(path)
        projection_json = _canonical_projection_json(projected)
        self._db.execute(
            """
            INSERT INTO artifacts (
                kind, relative_path, source_size, source_mtime_ns,
                source_ctime_ns, source_inode, artifact_sha256,
                projection_sha256, projection_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(kind, relative_path) DO UPDATE SET
                source_size=excluded.source_size,
                source_mtime_ns=excluded.source_mtime_ns,
                source_ctime_ns=excluded.source_ctime_ns,
                source_inode=excluded.source_inode,
                artifact_sha256=excluded.artifact_sha256,
                projection_sha256=excluded.projection_sha256,
                projection_json=excluded.projection_json
            """,
            (
                kind,
                relative,
                size,
                mtime_ns,
                ctime_ns,
                inode,
                artifact_sha256,
                _projection_sha256(projection_json),
                projection_json,
            ),
        )

    def record_new(
        self,
        *,
        kind: str,
        path: Path,
        payload: Mapping[str, Any],
        projected: Mapping[str, Any],
        hash_field: str,
    ) -> None:
        artifact_sha256 = payload.get(hash_field)
        if not isinstance(artifact_sha256, str) or len(artifact_sha256) != 64:
            raise CryptoForwardArtifactIndexError(
                f"new {kind} lacks a valid {hash_field}: {path}"
            )
        self._record(
            kind=kind,
            path=path,
            artifact_sha256=artifact_sha256,
            projected=projected,
        )

    def prime(
        self,
        *,
        kind: str,
        paths: Iterable[Path],
        reader: Callable[[Path], dict],
        projector: Callable[[dict], dict],
        hash_field: str,
    ) -> dict[Path, dict]:
        """Validate changed sources and return projections for every source path."""
        if kind not in _KINDS:
            raise CryptoForwardArtifactIndexError(f"unsupported artifact kind: {kind}")
        actual: dict[str, Path] = {}
        for raw_path in paths:
            path = Path(raw_path)
            relative = self._relative(path)
            if relative in actual:
                raise CryptoForwardArtifactIndexError(
                    f"duplicate {kind} path during index scan: {relative}"
                )
            actual[relative] = path

        projected_by_path: dict[Path, dict] = {}
        pending_records: list[tuple[Path, str, dict, tuple[int, int, int, int]]] = []
        cursor = self._db.execute(
            "SELECT * FROM artifacts WHERE kind = ? ORDER BY relative_path", (kind,)
        )
        row = cursor.fetchone()
        for relative in sorted(actual):
            path = actual[relative]
            if row is not None and str(row["relative_path"]) < relative:
                raise CryptoForwardArtifactIndexError(
                    "immutable "
                    f"{kind} source disappeared after indexing: {row['relative_path']}"
                )
            cached_row = (
                row if row is not None and str(row["relative_path"]) == relative else None
            )
            signature = _signature(path)
            cached_signature = (
                int(cached_row["source_size"]),
                int(cached_row["source_mtime_ns"]),
                int(cached_row["source_ctime_ns"]),
                int(cached_row["source_inode"]),
            ) if cached_row is not None else None
            if cached_row is not None and signature == cached_signature:
                projected_by_path[path] = self._cached_projection(
                    cached_row, projector=projector, hash_field=hash_field
                )
            else:
                payload = reader(path)
                if _signature(path) != signature:
                    raise CryptoForwardArtifactIndexError(
                        f"immutable {kind} source changed during index scan: {relative}"
                    )
                artifact_sha256 = payload.get(hash_field)
                if not isinstance(artifact_sha256, str) or len(artifact_sha256) != 64:
                    raise CryptoForwardArtifactIndexError(
                        f"{kind} lacks a valid {hash_field}: {relative}"
                    )
                projected = projector(payload)
                pending_records.append((path, artifact_sha256, projected, signature))
                projected_by_path[path] = projected
            if _signature(path) != signature:
                raise CryptoForwardArtifactIndexError(
                    f"immutable {kind} source changed during index scan: {relative}"
                )
            if cached_row is not None:
                row = cursor.fetchone()

        if row is not None:
            raise CryptoForwardArtifactIndexError(
                f"immutable {kind} source disappeared after indexing: {row['relative_path']}"
            )
        cursor.close()
        for path, artifact_sha256, projected, signature in pending_records:
            self._record(
                kind=kind,
                path=path,
                artifact_sha256=artifact_sha256,
                projected=projected,
                source_signature=signature,
            )
        return projected_by_path
