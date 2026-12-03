"""Auditable, fail-closed synchronization for immutable public data.

The server publishes a manifest over *closed* public-data artifacts.  A client
downloads those files into an isolated staging directory, verifies paths,
sizes and SHA-256 hashes, then atomically promotes the whole directory to an
immutable snapshot.  Existing ``data/`` files are never overwritten or merged.

This module deliberately contains no SSH/network code.  Transport is a later,
replaceable layer; integrity and activation rules remain the same.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _shared_canonical_json,
    sha256_bytes as _sha256_bytes,
    sha256_file as _shared_sha256_file,
)

SYNC_MANIFEST_SCHEMA_VERSION = 1
SYNC_SIDECAR_SCHEMA_VERSION = 1
SYNC_MANIFEST_KIND = "quantbox-public-data-sync"
SYNC_MANIFEST_NAME = "sync_manifest.json"
FROZEN_EXPORT_MARKER_NAME = "_freeze_receipt.json"
FROZEN_EXPORT_KIND = "quantbox-public-data-frozen-export"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BINANCE_JSONL_PATH_RE = re.compile(
    r"^crypto_perp/binance/liquidations_ws/([A-Z0-9_]{3,40})/liq_(\d{8})\.jsonl$"
)
_OKX_MICRO_JSONL_PATH_RE = re.compile(
    r"^crypto_perp/okx/microstructure_ws/([A-Z0-9][A-Z0-9-]{2,59}-SWAP)/micro_(\d{8})\.jsonl$"
)
_OKX_MICRO_UNIVERSE_JSONL_PATH_RE = re.compile(
    r"^crypto_perp/okx/microstructure_ws_universe/([A-Z0-9][A-Z0-9-]{2,59}-SWAP)/micro_(\d{8})\.jsonl$"
)
# Keep the two datasets bound to exact, disjoint paths at both protocol ends.
_OKX_MICRO_PATH_RE_BY_DATASET = {
    "okx_microstructure_cumulative": _OKX_MICRO_JSONL_PATH_RE,
    "okx_microstructure_universe_cumulative": _OKX_MICRO_UNIVERSE_JSONL_PATH_RE,
}
_SAFE_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
_FROZEN_EXPORT_DIR_RE = re.compile(r"^quantbox-public-sync-[0-9a-f]{32}$")
_ASHARE_PIT_PROJECTION_RE = re.compile(r"^pit/spot_(\d{8})\.parquet$")
_ASHARE_EVENTS_PROJECTION_RE = re.compile(r"^events/daily/(\d{8})\.parquet$")
_PROJECTABLE_DATASETS = frozenset({"ashare_pit", "ashare_events"})
# 两类数据集，closed 语义不同：
# - 逐日不可变类（exec 分区 / PIT / 事件）：文件一旦闭合永不再变；
# - 累积重写类（rubik 统计 / OKX 清算 / Binance 采样 JSONL / OKX 执行桶）：整文件随每次
#   采集重写或追加增长。它们的
#   closed 含义是「内容在本份 manifest 生成时刻被冻结」，跨 manifest 的完整性
#   不变式是**行数单调不减**（缩水 = 采集端数据损失，导入端 fail-closed）。
#   §30.4 当年把 rubik_oi 排除在外并写明「已闭合语义需单独定义」——这里就是
#   那次定义（2026-08-19，数据面扩建 T7c）。
_DATASETS = frozenset({
    "crypto_exec_partition", "ashare_pit", "ashare_events",
    "okx_rubik_cumulative", "okx_liquidation_cumulative",
    "binance_liquidation_cumulative", "okx_microstructure_cumulative",
    "okx_microstructure_universe_cumulative",
})
_CUMULATIVE_DATASETS = frozenset({
    "okx_rubik_cumulative", "okx_liquidation_cumulative",
    "binance_liquidation_cumulative", "okx_microstructure_cumulative",
    "okx_microstructure_universe_cumulative",
})
_ENTRY_REQUIRED = frozenset({
    "path", "bytes", "sha256", "dataset", "schema_version", "row_count",
    "date", "min_timestamp", "max_timestamp", "closed", "audit_passed", "metadata",
})


class SyncManifestError(RuntimeError):
    """A manifest, staging tree or immutable snapshot violates the protocol."""


def _canonical_json(value: object) -> bytes:
    """规范 JSON 编码，但把序列化失败翻译成本模块的领域异常。

    编码口径委托给 quantbox.core.hashing.canonical_json（唯一实现）；这里只多做
    一层异常包装，因为 manifest 路径的调用方按 SyncManifestError 捕获。
    """
    try:
        return _shared_canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise SyncManifestError(f"value is not canonical JSON: {exc}") from exc
def file_sha256(path: Path) -> str:
    """文件内容 SHA256（公开名，调用方在别处引用；实现委托给 core.hashing）。"""
    return _shared_sha256_file(path)


def normalize_relative_path(raw: str) -> str:
    """Return one canonical POSIX relative path or reject ambiguous input."""
    if not isinstance(raw, str) or not raw or "\x00" in raw or "\\" in raw:
        raise SyncManifestError("manifest path must be a non-empty POSIX relative path")
    path = PurePosixPath(raw)
    parts = path.parts
    if path.is_absolute() or raw != path.as_posix() or not parts:
        raise SyncManifestError(f"non-canonical manifest path: {raw!r}")
    if any(
        part in ("", ".", "..")
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", part)
        for part in parts
    ):
        raise SyncManifestError(f"unsafe manifest path: {raw!r}")
    return path.as_posix()


def _ensure_under(root: Path, relative: str, *, must_exist: bool) -> Path:
    relative = normalize_relative_path(relative)
    root.mkdir(parents=True, exist_ok=True)
    root_resolved = root.resolve(strict=True)
    candidate = root.joinpath(*PurePosixPath(relative).parts)
    current = root
    for part in PurePosixPath(relative).parts:
        current = current / part
        if current.is_symlink():
            raise SyncManifestError(f"symlink is forbidden in sync tree: {relative}")
    try:
        candidate.resolve(strict=False).relative_to(root_resolved)
    except ValueError as exc:
        raise SyncManifestError(f"path escapes sync root: {relative}") from exc
    if must_exist:
        if not candidate.exists() or not candidate.is_file() or candidate.is_symlink():
            raise SyncManifestError(f"required regular file is missing: {relative}")
    return candidate


def _atomic_write_json(path: Path, payload: dict) -> None:
    if path.is_symlink():
        raise SyncManifestError(f"refusing to replace symlink: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.is_symlink():
        raise SyncManifestError(f"refusing to write through symlink: {tmp.name}")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def sidecar_path(data_path: Path | str) -> Path:
    path = Path(data_path)
    return path.with_suffix(path.suffix + ".sync.json")


def write_dataset_sidecar(data_path: Path | str, metadata: dict) -> Path:
    """Persist snapshot audit metadata next to a parquet file, atomically."""
    data_path = Path(data_path)
    if not data_path.exists() or not data_path.is_file() or data_path.is_symlink():
        raise SyncManifestError(f"cannot describe missing/non-regular data file: {data_path}")
    required = {
        "dataset", "schema_version", "date", "row_count", "min_timestamp",
        "max_timestamp", "closed", "audit_passed", "metadata",
    }
    if not isinstance(metadata, dict) or not required.issubset(metadata):
        raise SyncManifestError(f"dataset sidecar missing fields: {sorted(required - set(metadata or {}))}")
    if metadata["dataset"] not in _DATASETS:
        raise SyncManifestError(f"unsupported dataset sidecar: {metadata['dataset']!r}")
    payload = {
        "sidecar_schema_version": SYNC_SIDECAR_SCHEMA_VERSION,
        **metadata,
    }
    _canonical_json(payload)
    target = sidecar_path(data_path)
    _atomic_write_json(target, payload)
    return target


def _iso_bounds(values) -> tuple[str, str]:
    timestamps = pd.to_datetime(values, errors="coerce")
    if isinstance(timestamps, pd.Series):
        timestamps = pd.DatetimeIndex(timestamps.dropna())
    else:
        timestamps = pd.DatetimeIndex(timestamps).dropna()
    if len(timestamps) == 0:
        raise SyncManifestError("dataset has no valid timestamp bounds")
    return pd.Timestamp(timestamps.min()).isoformat(), pd.Timestamp(timestamps.max()).isoformat()


def _spec_from_sidecar(data_root: Path, path: Path) -> dict | None:
    meta_path = sidecar_path(path)
    if not meta_path.exists():
        # Historical files without a persisted success proof are intentionally
        # not promoted into the canonical sync stream.
        return None
    if meta_path.is_symlink():
        raise SyncManifestError(f"sidecar symlink is forbidden: {meta_path}")
    try:
        sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SyncManifestError(f"invalid dataset sidecar: {meta_path.name}") from exc
    if sidecar.get("sidecar_schema_version") != SYNC_SIDECAR_SCHEMA_VERSION:
        raise SyncManifestError(f"dataset sidecar schema mismatch: {meta_path.name}")
    if sidecar.get("closed") is not True or sidecar.get("audit_passed") is not True:
        return None
    frame = pd.read_parquet(path)
    if frame.empty or int(sidecar.get("row_count", -1)) != len(frame):
        raise SyncManifestError(f"sidecar row count mismatch: {path.name}")
    raw_day = str(sidecar.get("date"))
    try:
        file_day = (
            datetime.strptime(raw_day, "%Y%m%d").date()
            if re.fullmatch(r"\d{8}", raw_day)
            else date.fromisoformat(raw_day)
        )
    except ValueError as exc:
        raise SyncManifestError(f"invalid sidecar date: {path.name}") from exc
    return {
        "path": path.relative_to(data_root).as_posix(),
        "dataset": sidecar["dataset"],
        "schema_version": sidecar["schema_version"],
        "row_count": int(sidecar["row_count"]),
        "date": file_day.isoformat(),
        "min_timestamp": str(sidecar["min_timestamp"]),
        "max_timestamp": str(sidecar["max_timestamp"]),
        "closed": True,
        "audit_passed": True,
        "metadata": dict(sidecar.get("metadata") or {}),
    }


def discover_closed_public_files(
    data_root: Path | str,
    *,
    now: datetime | pd.Timestamp | None = None,
) -> list[dict]:
    """Discover only closed, structurally audited public-data artifacts.

    Active JSONL WALs (including the current Binance UTC day), current UTC crypto
    partitions, current Shanghai A-share snapshots and historical files lacking a
    success sidecar are excluded. Historical Binance daily JSONL is included only
    after a strict per-row storage audit. A malformed candidate fails the whole
    publication instead of being skipped.
    """
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    current = pd.Timestamp(now or datetime.now(timezone.utc))
    if current.tzinfo is None:
        current = current.tz_localize("UTC")
    else:
        current = current.tz_convert("UTC")
    utc_day = current.date()
    shanghai_day = current.tz_convert(ZoneInfo("Asia/Shanghai")).date()
    specs: list[dict] = []
    from quantbox.data.execution_track import EXEC_SCHEMA_VERSION

    crypto_pattern = "crypto_perp/*/*/exec/forward/*/????-??-??.parquet"
    for path in sorted(root.glob(crypto_pattern)):
        rel = path.relative_to(root)
        _ensure_under(root, rel.as_posix(), must_exist=True)
        try:
            file_day = date.fromisoformat(path.stem)
        except ValueError as exc:
            raise SyncManifestError(f"invalid crypto partition date: {rel.as_posix()}") from exc
        if file_day >= utc_day:
            continue
        frame = pd.read_parquet(path)
        if frame.empty or not isinstance(frame.index, pd.DatetimeIndex):
            raise SyncManifestError(f"invalid crypto partition: {rel.as_posix()}")
        idx = frame.index
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        if any(pd.Timestamp(ts).date() != file_day for ts in idx):
            raise SyncManifestError(f"crypto partition crosses UTC day: {rel.as_posix()}")
        lo, hi = _iso_bounds(idx)
        parts = rel.parts
        specs.append({
            "path": rel.as_posix(),
            "dataset": "crypto_exec_partition",
            "schema_version": EXEC_SCHEMA_VERSION,
            "row_count": int(len(frame)),
            "date": file_day.isoformat(),
            "min_timestamp": lo,
            "max_timestamp": hi,
            "closed": True,
            "audit_passed": True,
            "metadata": {
                "exchange": parts[1],
                "symbol": parts[2],
                "track": parts[5],
                "utc_day": file_day.isoformat(),
                "quality_claim": "structural_only",
            },
        })

    # Binance force-order 是零回看、采样式 append-only JSONL。只发布已经
    # 完整过去 UTC 日的文件；当前日和 _stream 下的动态状态制品永不进入清单。
    # 文件仍可能因迟到事件增长，因此沿用 cumulative dataset 的跨快照防缩水闸门。
    from quantbox.data.binance_force_order import audit_jsonl_file

    binance_pattern = "crypto_perp/binance/liquidations_ws/*/*.jsonl"
    for path in sorted(root.glob(binance_pattern)):
        rel = path.relative_to(root)
        # `_stream` starts with an underscore and is intentionally outside the
        # canonical manifest path alphabet; skip it before safety normalization.
        if len(rel.parts) > 3 and rel.parts[3] == "_stream":
            continue
        _ensure_under(root, rel.as_posix(), must_exist=True)
        path_match = _BINANCE_JSONL_PATH_RE.fullmatch(rel.as_posix())
        if path_match is None:
            raise SyncManifestError(f"invalid Binance JSONL path: {rel.as_posix()}")
        symbol = path_match.group(1)
        try:
            file_day = datetime.strptime(path_match.group(2), "%Y%m%d").date()
        except ValueError as exc:
            raise SyncManifestError(f"invalid Binance JSONL date: {rel.as_posix()}") from exc
        if file_day >= utc_day:
            continue
        try:
            audit = audit_jsonl_file(
                path,
                expected_symbol=symbol,
                expected_day=file_day,
            )
        except (OSError, UnicodeError, ValueError) as exc:
            raise SyncManifestError(f"invalid Binance JSONL: {rel.as_posix()}: {exc}") from exc
        if audit["row_count"] <= 0:
            continue
        before = path.stat()
        if (before.st_size, before.st_mtime_ns) != (audit["bytes"], audit["mtime_ns"]):
            raise SyncManifestError(f"Binance JSONL changed after audit: {rel.as_posix()}")
        specs.append({
            "path": rel.as_posix(),
            "dataset": "binance_liquidation_cumulative",
            "schema_version": 1,
            "row_count": int(audit["row_count"]),
            "date": audit["date"],
            "min_timestamp": audit["min_timestamp"],
            "max_timestamp": audit["max_timestamp"],
            "closed": True,
            "audit_passed": True,
            "metadata": {
                "cumulative": True,
                "closed_semantics": (
                    "content frozen at manifest time; historical UTC-day JSONL may grow "
                    "with late events; importer enforces row_count monotonicity"
                ),
                "exchange": "binance",
                "symbol": symbol,
                "source_name": "binance_usdm_force_order_ws",
                "trust_mode": "binance_public_ws_sampled",
                "stream_semantics": (
                    "zero-lookback sampled stream; at most one latest snapshot per symbol "
                    "per 1000ms; not a complete liquidation tape"
                ),
                "utc_day": audit["date"],
                "active_utc_day_excluded": True,
            },
        })

    # OKX 公开 BBO/books5/taker trades 是零回看前向证据。与 Binance WAL
    # 相同，只发布严格早于 manifest UTC 日的文件；动态 _stream 状态永不发布。
    from quantbox.data.okx_microstructure import audit_microstructure_jsonl

    okx_micro_pattern = "crypto_perp/okx/microstructure_ws/*/*.jsonl"
    for path in sorted(root.glob(okx_micro_pattern)):
        rel = path.relative_to(root)
        if len(rel.parts) > 3 and rel.parts[3] == "_stream":
            continue
        _ensure_under(root, rel.as_posix(), must_exist=True)
        path_match = _OKX_MICRO_JSONL_PATH_RE.fullmatch(rel.as_posix())
        if path_match is None:
            raise SyncManifestError(f"invalid OKX micro JSONL path: {rel.as_posix()}")
        inst_id = path_match.group(1)
        try:
            file_day = datetime.strptime(path_match.group(2), "%Y%m%d").date()
        except ValueError as exc:
            raise SyncManifestError(f"invalid OKX micro JSONL date: {rel.as_posix()}") from exc
        if file_day >= utc_day:
            continue
        try:
            audit = audit_microstructure_jsonl(
                path,
                expected_inst_id=inst_id,
                expected_day=file_day,
            )
        except (OSError, UnicodeError, ValueError) as exc:
            raise SyncManifestError(f"invalid OKX micro JSONL: {rel.as_posix()}: {exc}") from exc
        before = path.stat()
        if (before.st_size, before.st_mtime_ns) != (audit["bytes"], audit["mtime_ns"]):
            raise SyncManifestError(f"OKX micro JSONL changed after audit: {rel.as_posix()}")
        specs.append({
            "path": rel.as_posix(),
            "dataset": "okx_microstructure_cumulative",
            "schema_version": 1,
            "row_count": int(audit["row_count"]),
            "date": audit["date"],
            "min_timestamp": audit["min_timestamp"],
            "max_timestamp": audit["max_timestamp"],
            "closed": True,
            "audit_passed": True,
            "metadata": {
                "cumulative": True,
                "closed_semantics": (
                    "content frozen at manifest time; historical UTC-day JSONL may grow "
                    "only from a delayed flush; importer enforces row_count monotonicity"
                ),
                "exchange": "okx",
                "inst_id": inst_id,
                "source_name": "okx_public_microstructure_ws",
                "trust_mode": "okx_public_ws_aggregated",
                "stream_semantics": (
                    "zero-lookback five-second BBO/books5/taker-side execution buckets; "
                    "not a complete tick tape"
                ),
                "sampling_interval_ms": int(audit["sampling_interval_ms"]),
                "utc_day": audit["date"],
                "active_utc_day_excluded": True,
            },
        })

    # The research universe is a separate stream, never BTC/ETH admission evidence.
    # Reuse the row audit, but do not broaden the default stream's path contract.
    universe_pattern = "crypto_perp/okx/microstructure_ws_universe/*/*.jsonl"
    for path in sorted(root.glob(universe_pattern)):
        rel = path.relative_to(root)
        if len(rel.parts) > 3 and rel.parts[3] == "_stream":
            continue
        _ensure_under(root, rel.as_posix(), must_exist=True)
        path_match = _OKX_MICRO_UNIVERSE_JSONL_PATH_RE.fullmatch(rel.as_posix())
        if path_match is None:
            raise SyncManifestError(f"invalid OKX micro JSONL path: {rel.as_posix()}")
        inst_id = path_match.group(1)
        try:
            file_day = datetime.strptime(path_match.group(2), "%Y%m%d").date()
        except ValueError as exc:
            raise SyncManifestError(f"invalid OKX micro JSONL date: {rel.as_posix()}") from exc
        if file_day >= utc_day:
            continue
        try:
            audit = audit_microstructure_jsonl(
                path,
                expected_inst_id=inst_id,
                expected_day=file_day,
            )
        except (OSError, UnicodeError, ValueError) as exc:
            raise SyncManifestError(f"invalid OKX micro JSONL: {rel.as_posix()}: {exc}") from exc
        before = path.stat()
        if (before.st_size, before.st_mtime_ns) != (audit["bytes"], audit["mtime_ns"]):
            raise SyncManifestError(f"OKX micro JSONL changed after audit: {rel.as_posix()}")
        specs.append({
            "path": rel.as_posix(),
            "dataset": "okx_microstructure_universe_cumulative",
            "schema_version": 1,
            "row_count": int(audit["row_count"]),
            "date": audit["date"],
            "min_timestamp": audit["min_timestamp"],
            "max_timestamp": audit["max_timestamp"],
            "closed": True,
            "audit_passed": True,
            "metadata": {
                "cumulative": True,
                "closed_semantics": (
                    "content frozen at manifest time; historical UTC-day JSONL may grow "
                    "only from a delayed flush; importer enforces row_count monotonicity"
                ),
                "exchange": "okx",
                "inst_id": inst_id,
                "source_name": "okx_public_microstructure_ws",
                "trust_mode": "okx_public_ws_aggregated",
                "stream": "microstructure_ws_universe",
                "stream_semantics": (
                    "zero-lookback research-universe BBO/books5/taker-side aggregated buckets; "
                    "separate from BTC/ETH admission evidence; not a complete tick tape"
                ),
                "sampling_interval_ms": int(audit["sampling_interval_ms"]),
                "utc_day": audit["date"],
                "active_utc_day_excluded": True,
            },
        })

    # 累积重写类：rubik 统计（OI / 多空比 / taker 量）与 OKX 清算。滑动保留期数据，
    # 服务器是唯一持续采集点，回流靠本清单。空文件（合法零成交窗）不进清单——
    # entry 要求 row_count>0，而空文件本来就无内容可同步。
    cumulative_specs = (
        ("crypto_perp/okx/rubik_oi/*/oi_*.parquet", "okx_rubik_cumulative"),
        ("crypto_perp/okx/rubik_long_short/*/long_short_*.parquet", "okx_rubik_cumulative"),
        ("crypto_perp/okx/rubik_taker_volume/*/taker_volume_*.parquet", "okx_rubik_cumulative"),
        ("crypto_perp/okx/liquidations/*/liq_orders.parquet", "okx_liquidation_cumulative"),
    )
    for pattern, dataset in cumulative_specs:
        for path in sorted(root.glob(pattern)):
            rel = path.relative_to(root)
            _ensure_under(root, rel.as_posix(), must_exist=True)
            frame = pd.read_parquet(path)
            if frame.empty:
                continue
            if isinstance(frame.index, pd.DatetimeIndex):
                lo, hi = _iso_bounds(frame.index)
            elif "ts" in frame.columns:
                lo, hi = _iso_bounds(frame["ts"])
            else:
                raise SyncManifestError(f"cumulative file lacks timestamps: {rel.as_posix()}")
            specs.append({
                "path": rel.as_posix(),
                "dataset": dataset,
                "schema_version": 1,
                "row_count": int(len(frame)),
                "date": pd.Timestamp(hi).date().isoformat(),
                "min_timestamp": lo,
                "max_timestamp": hi,
                "closed": True,
                "audit_passed": True,
                "metadata": {
                    "cumulative": True,
                    "closed_semantics": (
                        "content frozen at manifest time; whole-file rewrite grows "
                        "monotonically; importer enforces row_count monotonicity"
                    ),
                    "family": rel.parts[3] if len(rel.parts) > 3 else "",
                },
            })

    for path in sorted((root / "pit").glob("spot_????????.parquet")):
        try:
            file_day = datetime.strptime(path.stem.removeprefix("spot_"), "%Y%m%d").date()
        except ValueError as exc:
            raise SyncManifestError(f"invalid PIT snapshot date: {path.name}") from exc
        if file_day >= shanghai_day:
            continue
        spec = _spec_from_sidecar(root, path)
        if spec is not None:
            if spec["dataset"] != "ashare_pit" or spec["date"] != file_day.isoformat():
                raise SyncManifestError(f"PIT sidecar identity mismatch: {path.name}")
            specs.append(spec)

    for path in sorted((root / "events" / "daily").glob("????????.parquet")):
        try:
            file_day = datetime.strptime(path.stem, "%Y%m%d").date()
        except ValueError as exc:
            raise SyncManifestError(f"invalid event snapshot date: {path.name}") from exc
        if file_day >= shanghai_day:
            continue
        spec = _spec_from_sidecar(root, path)
        if spec is not None:
            if spec["dataset"] != "ashare_events" or spec["date"] != file_day.isoformat():
                raise SyncManifestError(f"event sidecar identity mismatch: {path.name}")
            specs.append(spec)

    return sorted(specs, key=lambda item: item["path"])


def _snapshot_projection(manifest: dict) -> dict:
    return {
        "schema_version": manifest["schema_version"],
        "kind": manifest["kind"],
        "source": manifest["source"],
        "files": manifest["files"],
    }


def _snapshot_sha256(manifest: dict) -> str:
    return _sha256_bytes(_canonical_json(_snapshot_projection(manifest)))


def _manifest_sha256(manifest: dict) -> str:
    body = dict(manifest)
    body.pop("manifest_sha256", None)
    return _sha256_bytes(_canonical_json(body))


def build_sync_manifest(
    data_root: Path | str,
    file_specs: Iterable[dict],
    *,
    source: str,
    generated_at: datetime | str | None = None,
) -> dict:
    root = Path(data_root)
    if not isinstance(source, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,79}", source):
        raise SyncManifestError("source must be a non-sensitive stable identifier")
    if generated_at is None:
        generated = datetime.now(timezone.utc).isoformat()
    elif isinstance(generated_at, datetime):
        if generated_at.tzinfo is None:
            raise SyncManifestError("generated_at must be timezone-aware")
        generated = generated_at.astimezone(timezone.utc).isoformat()
    else:
        generated = str(generated_at)
    try:
        generated_dt = datetime.fromisoformat(generated)
    except (TypeError, ValueError) as exc:
        raise SyncManifestError("generated_at is invalid") from exc
    if generated_dt.tzinfo is None:
        raise SyncManifestError("generated_at must be timezone-aware")
    generated_utc_day = generated_dt.astimezone(timezone.utc).date()

    entries = []
    for raw in file_specs:
        if not isinstance(raw, dict):
            raise SyncManifestError("file spec must be an object")
        relative = normalize_relative_path(raw.get("path"))
        path = _ensure_under(root, relative, must_exist=True)
        jsonl_audit = None
        jsonl_audit_fn = None
        jsonl_audit_kwargs = None
        jsonl_label = None
        jsonl_compare_fields = ("row_count", "date", "min_timestamp", "max_timestamp")
        if raw.get("dataset") == "binance_liquidation_cumulative":
            from quantbox.data.binance_force_order import audit_jsonl_file

            path_match = _BINANCE_JSONL_PATH_RE.fullmatch(relative)
            if path_match is None:
                raise SyncManifestError(f"invalid Binance JSONL path: {relative}")
            symbol = path_match.group(1)
            try:
                jsonl_audit = audit_jsonl_file(
                    path,
                    expected_symbol=symbol,
                    expected_day=raw.get("date"),
                )
            except (OSError, UnicodeError, ValueError) as exc:
                raise SyncManifestError(f"invalid Binance JSONL: {relative}: {exc}") from exc
            try:
                binance_day = date.fromisoformat(str(raw.get("date")))
            except ValueError as exc:
                raise SyncManifestError(f"invalid Binance JSONL date: {relative}") from exc
            if binance_day >= generated_utc_day:
                raise SyncManifestError(
                    f"active-day Binance JSONL cannot enter manifest: {relative}"
                )
            for field in ("row_count", "date", "min_timestamp", "max_timestamp"):
                if str(raw.get(field)) != str(jsonl_audit[field]):
                    raise SyncManifestError(
                        f"Binance JSONL audit mismatch for {relative}: {field}"
                    )
            jsonl_audit_fn = audit_jsonl_file
            jsonl_audit_kwargs = {
                "expected_symbol": symbol,
                "expected_day": raw.get("date"),
            }
            jsonl_label = "Binance JSONL"
        elif raw.get("dataset") in _OKX_MICRO_PATH_RE_BY_DATASET:
            from quantbox.data.okx_microstructure import audit_microstructure_jsonl

            path_match = _OKX_MICRO_PATH_RE_BY_DATASET[raw["dataset"]].fullmatch(relative)
            if path_match is None:
                raise SyncManifestError(f"invalid OKX micro JSONL path: {relative}")
            inst_id = path_match.group(1)
            try:
                jsonl_audit = audit_microstructure_jsonl(
                    path,
                    expected_inst_id=inst_id,
                    expected_day=raw.get("date"),
                )
            except (OSError, UnicodeError, ValueError) as exc:
                raise SyncManifestError(f"invalid OKX micro JSONL: {relative}: {exc}") from exc
            try:
                okx_day = date.fromisoformat(str(raw.get("date")))
            except ValueError as exc:
                raise SyncManifestError(f"invalid OKX micro JSONL date: {relative}") from exc
            if okx_day >= generated_utc_day:
                raise SyncManifestError(
                    f"active-day OKX micro JSONL cannot enter manifest: {relative}"
                )
            for field in (
                "row_count", "date", "min_timestamp", "max_timestamp",
                "sampling_interval_ms",
            ):
                expected = (
                    (raw.get("metadata") or {}).get(field)
                    if field == "sampling_interval_ms" else raw.get(field)
                )
                if str(expected) != str(jsonl_audit[field]):
                    raise SyncManifestError(
                        f"OKX micro JSONL audit mismatch for {relative}: {field}"
                    )
            jsonl_audit_fn = audit_microstructure_jsonl
            jsonl_audit_kwargs = {
                "expected_inst_id": inst_id,
                "expected_day": raw.get("date"),
            }
            jsonl_label = "OKX micro JSONL"
            jsonl_compare_fields += ("sampling_interval_ms",)
        before = path.stat()
        digest = file_sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise SyncManifestError(f"source changed while hashing: {relative}")
        if jsonl_audit is not None:
            try:
                final_audit = jsonl_audit_fn(path, **jsonl_audit_kwargs)
            except (OSError, UnicodeError, ValueError) as exc:
                raise SyncManifestError(f"invalid {jsonl_label}: {relative}: {exc}") from exc
            post_audit = path.stat()
            if (
                final_audit["bytes"] != after.st_size
                or final_audit["mtime_ns"] != after.st_mtime_ns
                or (post_audit.st_size, post_audit.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                or any(
                    str(final_audit[field]) != str(jsonl_audit[field])
                    for field in jsonl_compare_fields
                )
            ):
                raise SyncManifestError(f"{jsonl_label} changed while hashing: {relative}")
        entry = {
            "path": relative,
            "bytes": int(after.st_size),
            "sha256": digest,
            "dataset": raw.get("dataset"),
            "schema_version": raw.get("schema_version"),
            "row_count": raw.get("row_count"),
            "date": raw.get("date"),
            "min_timestamp": raw.get("min_timestamp"),
            "max_timestamp": raw.get("max_timestamp"),
            "closed": raw.get("closed"),
            "audit_passed": raw.get("audit_passed"),
            "metadata": dict(raw.get("metadata") or {}),
        }
        entries.append(entry)
    entries.sort(key=lambda item: item["path"])
    manifest = {
        "schema_version": SYNC_MANIFEST_SCHEMA_VERSION,
        "kind": SYNC_MANIFEST_KIND,
        "source": source,
        "generated_at": generated,
        "files": entries,
    }
    manifest["snapshot_sha256"] = _snapshot_sha256(manifest)
    manifest["manifest_sha256"] = _manifest_sha256(manifest)
    validate_sync_manifest(manifest)
    return manifest


def validate_sync_manifest(manifest: dict) -> dict:
    if not isinstance(manifest, dict):
        raise SyncManifestError("manifest must be an object")
    if manifest.get("schema_version") != SYNC_MANIFEST_SCHEMA_VERSION:
        raise SyncManifestError("sync manifest schema mismatch")
    if manifest.get("kind") != SYNC_MANIFEST_KIND:
        raise SyncManifestError("sync manifest kind mismatch")
    if not isinstance(manifest.get("source"), str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9._:-]{0,79}", manifest["source"]
    ):
        raise SyncManifestError("manifest source is missing")
    try:
        generated = datetime.fromisoformat(str(manifest.get("generated_at")))
    except ValueError as exc:
        raise SyncManifestError("manifest generated_at is invalid") from exc
    if generated.tzinfo is None:
        raise SyncManifestError("manifest generated_at must be timezone-aware")
    generated_utc_day = generated.astimezone(timezone.utc).date()
    files = manifest.get("files")
    if not isinstance(files, list) or not files:
        raise SyncManifestError("manifest must contain at least one closed file")
    paths = []
    for entry in files:
        if not isinstance(entry, dict) or not _ENTRY_REQUIRED.issubset(entry):
            missing = sorted(_ENTRY_REQUIRED - set(entry or {}))
            raise SyncManifestError(f"manifest file entry missing fields: {missing}")
        path = normalize_relative_path(entry["path"])
        paths.append(path)
        if entry["dataset"] not in _DATASETS:
            raise SyncManifestError(f"unsupported sync dataset: {entry['dataset']!r}")
        if not isinstance(entry["schema_version"], (int, str)):
            raise SyncManifestError(f"invalid dataset schema: {path}")
        if not isinstance(entry["bytes"], int) or entry["bytes"] < 0:
            raise SyncManifestError(f"invalid byte count: {path}")
        if not isinstance(entry["row_count"], int) or entry["row_count"] <= 0:
            raise SyncManifestError(f"invalid row count: {path}")
        try:
            entry_day = date.fromisoformat(str(entry["date"]))
        except ValueError as exc:
            raise SyncManifestError(f"invalid partition date: {path}") from exc
        if not _SHA256_RE.fullmatch(str(entry["sha256"])):
            raise SyncManifestError(f"invalid SHA-256: {path}")
        if not isinstance(entry["min_timestamp"], str) or not entry["min_timestamp"]:
            raise SyncManifestError(f"missing min timestamp: {path}")
        if not isinstance(entry["max_timestamp"], str) or not entry["max_timestamp"]:
            raise SyncManifestError(f"missing max timestamp: {path}")
        if entry["closed"] is not True or entry["audit_passed"] is not True:
            raise SyncManifestError(f"unclosed or unaudited file in manifest: {path}")
        if not isinstance(entry["metadata"], dict):
            raise SyncManifestError(f"metadata must be an object: {path}")
        _canonical_json(entry["metadata"])
        if entry["dataset"] == "binance_liquidation_cumulative":
            path_match = _BINANCE_JSONL_PATH_RE.fullmatch(path)
            if path_match is None:
                raise SyncManifestError(f"invalid Binance JSONL path: {path}")
            if entry_day >= generated_utc_day:
                raise SyncManifestError(f"active-day Binance JSONL in manifest: {path}")
            metadata = entry["metadata"]
            required_metadata = {
                "cumulative": True,
                "exchange": "binance",
                "source_name": "binance_usdm_force_order_ws",
                "trust_mode": "binance_public_ws_sampled",
            }
            if any(metadata.get(key) != value for key, value in required_metadata.items()):
                raise SyncManifestError(f"Binance metadata contract mismatch: {path}")
            if metadata.get("symbol") != path_match.group(1):
                raise SyncManifestError(f"Binance metadata symbol mismatch: {path}")
            if metadata.get("utc_day") != entry["date"]:
                raise SyncManifestError(f"Binance metadata date mismatch: {path}")
        elif entry["dataset"] in _OKX_MICRO_PATH_RE_BY_DATASET:
            path_match = _OKX_MICRO_PATH_RE_BY_DATASET[entry["dataset"]].fullmatch(path)
            if path_match is None:
                raise SyncManifestError(f"invalid OKX micro JSONL path: {path}")
            if path_match.group(2) != entry_day.strftime("%Y%m%d"):
                raise SyncManifestError(f"OKX micro path/date mismatch: {path}")
            if entry_day >= generated_utc_day:
                raise SyncManifestError(f"active-day OKX micro JSONL in manifest: {path}")
            metadata = entry["metadata"]
            required_metadata = {
                "cumulative": True,
                "exchange": "okx",
                "source_name": "okx_public_microstructure_ws",
                "trust_mode": "okx_public_ws_aggregated",
            }
            if entry["dataset"] == "okx_microstructure_universe_cumulative":
                required_metadata["stream"] = "microstructure_ws_universe"
            elif "stream" in metadata:
                # Older default-stream manifests omit this field and remain valid.
                required_metadata["stream"] = "microstructure_ws"
            if any(metadata.get(key) != value for key, value in required_metadata.items()):
                raise SyncManifestError(f"OKX micro metadata contract mismatch: {path}")
            if metadata.get("inst_id") != path_match.group(1):
                raise SyncManifestError(f"OKX micro metadata instId mismatch: {path}")
            if metadata.get("utc_day") != entry["date"]:
                raise SyncManifestError(f"OKX micro metadata date mismatch: {path}")
            interval_ms = metadata.get("sampling_interval_ms")
            if (
                not isinstance(interval_ms, int)
                or isinstance(interval_ms, bool)
                or interval_ms < 1_000
                or interval_ms % 1_000
            ):
                raise SyncManifestError(f"OKX micro sampling interval invalid: {path}")
    if paths != sorted(paths) or len(paths) != len(set(paths)):
        raise SyncManifestError("manifest file paths must be sorted and unique")
    snapshot = str(manifest.get("snapshot_sha256"))
    exact = str(manifest.get("manifest_sha256"))
    if not _SHA256_RE.fullmatch(snapshot) or snapshot != _snapshot_sha256(manifest):
        raise SyncManifestError("snapshot SHA-256 mismatch")
    if not _SHA256_RE.fullmatch(exact) or exact != _manifest_sha256(manifest):
        raise SyncManifestError("manifest SHA-256 mismatch")
    return manifest


def write_sync_manifest(
    data_root: Path | str,
    output_path: Path | str,
    *,
    source: str,
    now: datetime | pd.Timestamp | None = None,
) -> dict:
    specs = discover_closed_public_files(data_root, now=now)
    generated = pd.Timestamp(now or datetime.now(timezone.utc))
    if generated.tzinfo is None:
        generated = generated.tz_localize("UTC")
    manifest = build_sync_manifest(
        data_root,
        specs,
        source=source,
        generated_at=generated.to_pydatetime(),
    )
    _atomic_write_json(Path(output_path), manifest)
    return manifest


def _validated_frozen_export_path(
    output_root: Path | str,
    *,
    allowed_parent: Path | str | None = None,
) -> tuple[Path, Path]:
    """Resolve one narrowly named export directory under the approved temp root."""
    root = Path(output_root)
    if not root.is_absolute() or not _FROZEN_EXPORT_DIR_RE.fullmatch(root.name):
        raise SyncManifestError("frozen export path/name is unsafe")
    parent = Path(allowed_parent or tempfile.gettempdir())
    if parent.is_symlink() or not parent.is_dir():
        raise SyncManifestError("frozen export parent must be a real directory")
    parent_resolved = parent.resolve(strict=True)
    try:
        actual_parent = root.parent.resolve(strict=True)
    except OSError as exc:
        raise SyncManifestError("frozen export parent cannot be resolved") from exc
    if actual_parent != parent_resolved:
        raise SyncManifestError("frozen export must stay directly under the approved temp root")
    return root, parent_resolved


def _copy_stable_regular(source: Path, destination: Path, *, attempts: int = 3) -> None:
    """Copy one file only when its source inode/size/mtime stayed stable."""
    if attempts < 1:
        raise SyncManifestError("stable copy attempts must be positive")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    for _attempt in range(attempts):
        partial.unlink(missing_ok=True)
        try:
            before = source.stat(follow_symlinks=False)
        except OSError as exc:
            raise SyncManifestError(f"frozen export source is unavailable: {source.name}") from exc
        if source.is_symlink() or not stat.S_ISREG(before.st_mode):
            raise SyncManifestError(f"frozen export source is not a regular file: {source.name}")
        try:
            with source.open("rb") as reader, partial.open("xb") as writer:
                shutil.copyfileobj(reader, writer, length=1024 * 1024)
                writer.flush()
                os.fsync(writer.fileno())
            after = source.stat(follow_symlinks=False)
            copied = partial.stat(follow_symlinks=False)
        except OSError as exc:
            partial.unlink(missing_ok=True)
            raise SyncManifestError(f"frozen export copy failed: {source.name}") from exc
        identity_before = (
            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns,
        )
        identity_after = (
            after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns,
        )
        if identity_before == identity_after and copied.st_size == before.st_size:
            partial.replace(destination)
            return
    partial.unlink(missing_ok=True)
    raise SyncManifestError(f"source kept changing while freezing: {source.name}")


# The frozen export is a physical copy on the same filesystem as the resident
# collectors (/tmp and /opt/quantbox share /dev/sda2 on the server).  2026-09-28:
# the export was ~4 GiB with ~12.8 GiB free, and the margin shrinks ~0.3 GiB/day
# because both the live data and the copy grow.  A copy that fills the disk would
# kill the 90-day evidence collectors, so refuse to start one that would leave less
# than this reserve.  Refusing a sync is recoverable; a lost evidence day is not.
FROZEN_EXPORT_MIN_FREE_BYTES = 3 * 1024**3
_FROZEN_EXPORT_FIXED_OVERHEAD_BYTES = 64 * 1024**2


def _frozen_export_bytes(live_root: Path, specs: list[dict]) -> int:
    """Upper-bound estimate of what one frozen export will write."""
    total = _FROZEN_EXPORT_FIXED_OVERHEAD_BYTES
    for spec in specs:
        relative = normalize_relative_path(spec["path"])
        source_path = _ensure_under(live_root, relative, must_exist=True)
        total += int(source_path.stat().st_size) + 2048  # file + its manifest entry
        if spec["dataset"] in _PROJECTABLE_DATASETS:
            side = sidecar_path(source_path)
            if side.exists():
                total += int(side.stat().st_size)
    return total


def freeze_public_sync_snapshot(
    data_root: Path | str,
    output_root: Path | str,
    *,
    source: str,
    now: datetime | pd.Timestamp | None = None,
    allowed_parent: Path | str | None = None,
    min_free_bytes: int = FROZEN_EXPORT_MIN_FREE_BYTES,
) -> dict:
    """Physically freeze publishable bytes before any remote transport begins.

    Cumulative parquet/JSONL files can legitimately change immediately after a
    manifest is built. Hashing the live file and later downloading that path is
    therefore racy. This export copies each eligible regular file while its
    inode/size/mtime is stable, re-discovers and hashes the copied tree, and keeps
    it immutable for the client's transfer window.

    Before copying anything it checks that the export fits while leaving
    ``min_free_bytes`` free on the export filesystem (fail-closed).
    """
    live_root = Path(data_root)
    root, parent = _validated_frozen_export_path(
        output_root, allowed_parent=allowed_parent,
    )
    if root.exists() or root.is_symlink():
        raise SyncManifestError("frozen export path already exists")

    captured = pd.Timestamp(now or datetime.now(timezone.utc))
    if captured.tzinfo is None:
        captured = captured.tz_localize("UTC")
    else:
        captured = captured.tz_convert("UTC")
    specs = discover_closed_public_files(live_root, now=captured)
    if not specs:
        raise SyncManifestError("frozen export has no eligible public files")

    if int(min_free_bytes) < 0:
        raise SyncManifestError("min_free_bytes must be non-negative")
    estimate = _frozen_export_bytes(live_root, specs)
    free_before = int(shutil.disk_usage(parent).free)
    left_after = free_before - estimate
    disk_preflight = {
        "free_bytes_before": free_before,
        "export_bytes_estimate": estimate,
        "free_bytes_after_estimate": left_after,
        "reserve_bytes": int(min_free_bytes),
    }
    if left_after < int(min_free_bytes):
        raise SyncManifestError(
            "refusing to freeze: the export needs about "
            f"{estimate / 1024**3:.2f} GiB, {free_before / 1024**3:.2f} GiB is free, and "
            f"{left_after / 1024**3:.2f} GiB would remain < the "
            f"{int(min_free_bytes) / 1024**3:.2f} GiB reserve kept for the live collectors"
        )

    root.mkdir(mode=0o700)
    _atomic_write_json(root / FROZEN_EXPORT_MARKER_NAME, {
        "schema_version": 1,
        "kind": FROZEN_EXPORT_KIND,
        "run_id": root.name,
        "status": "building",
    })
    try:
        for spec in specs:
            relative = normalize_relative_path(spec["path"])
            source_path = _ensure_under(live_root, relative, must_exist=True)
            target = _ensure_under(root, relative, must_exist=False)
            _copy_stable_regular(source_path, target)
            if spec["dataset"] in _PROJECTABLE_DATASETS:
                side_source = sidecar_path(source_path)
                side_relative = side_source.relative_to(live_root).as_posix()
                side_target = _ensure_under(root, side_relative, must_exist=False)
                _copy_stable_regular(side_source, side_target)

        frozen_specs = discover_closed_public_files(root, now=captured)
        live_paths = [spec["path"] for spec in specs]
        frozen_paths = [spec["path"] for spec in frozen_specs]
        if frozen_paths != live_paths:
            raise SyncManifestError("frozen export discovery differs from its source set")
        manifest = build_sync_manifest(
            root,
            frozen_specs,
            source=source,
            generated_at=captured.to_pydatetime(),
        )
        manifest_path = root / SYNC_MANIFEST_NAME
        _atomic_write_json(manifest_path, manifest)
        _atomic_write_json(root / FROZEN_EXPORT_MARKER_NAME, {
            "schema_version": 1,
            "kind": FROZEN_EXPORT_KIND,
            "run_id": root.name,
            "status": "complete",
            "snapshot_sha256": manifest["snapshot_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "n_files": len(manifest["files"]),
        })
        return {
            "output_root": str(root),
            "manifest": str(manifest_path),
            "snapshot_sha256": manifest["snapshot_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "n_files": len(manifest["files"]),
            "total_bytes": sum(item["bytes"] for item in manifest["files"]),
            "disk_preflight": disk_preflight,
        }
    except Exception:
        # `root` was proven absent and then created by this call. Removing that
        # exact directory cannot affect any pre-existing user/runtime tree.
        shutil.rmtree(root, ignore_errors=True)
        raise


def discard_frozen_sync_snapshot(
    output_root: Path | str,
    *,
    allowed_parent: Path | str | None = None,
) -> dict:
    """Delete only a marked, narrowly named frozen export under the temp root."""
    root, _parent = _validated_frozen_export_path(
        output_root, allowed_parent=allowed_parent,
    )
    if root.is_symlink() or not root.is_dir():
        raise SyncManifestError("frozen export is missing or not a real directory")
    marker_path = root / FROZEN_EXPORT_MARKER_NAME
    if marker_path.is_symlink() or not marker_path.is_file():
        raise SyncManifestError("frozen export marker is missing")
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SyncManifestError("frozen export marker is invalid") from exc
    if (
        marker.get("schema_version") != 1
        or marker.get("kind") != FROZEN_EXPORT_KIND
        or marker.get("run_id") != root.name
        or marker.get("status") not in {"building", "complete"}
    ):
        raise SyncManifestError("frozen export marker contract mismatch")
    for folder, dirs, files in os.walk(root, followlinks=False):
        base = Path(folder)
        if any((base / name).is_symlink() for name in [*dirs, *files]):
            raise SyncManifestError("frozen export contains a symlink")
    shutil.rmtree(root)
    return {"status": "discarded", "output_root": str(root)}


def load_sync_manifest(path: Path | str) -> dict:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise SyncManifestError(f"manifest is missing or not regular: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SyncManifestError(f"invalid sync manifest JSON: {path.name}") from exc
    return validate_sync_manifest(manifest)


def _tree_files(root: Path) -> set[str]:
    files: set[str] = set()
    for folder, dirs, names in os.walk(root, followlinks=False):
        base = Path(folder)
        for name in list(dirs):
            if (base / name).is_symlink():
                raise SyncManifestError(f"directory symlink is forbidden: {(base / name).relative_to(root)}")
        for name in names:
            path = base / name
            if path.is_symlink() or not path.is_file():
                raise SyncManifestError(f"non-regular staging entry: {path.relative_to(root)}")
            files.add(path.relative_to(root).as_posix())
    return files


def verify_staging(manifest: dict, staging_root: Path | str) -> dict:
    manifest = validate_sync_manifest(manifest)
    root = Path(staging_root)
    if root.is_symlink() or not root.is_dir():
        raise SyncManifestError("staging root must be a real directory")
    expected = {entry["path"] for entry in manifest["files"]}
    actual = _tree_files(root)
    allowed = expected | {SYNC_MANIFEST_NAME}
    missing = sorted(expected - actual)
    extras = sorted(actual - allowed)
    if missing:
        raise SyncManifestError(f"staging is incomplete; missing: {missing}")
    if extras:
        raise SyncManifestError(f"staging contains unexpected files: {extras}")
    manifest_path = root / SYNC_MANIFEST_NAME
    if SYNC_MANIFEST_NAME not in actual:
        raise SyncManifestError("staging is incomplete; sync_manifest.json is missing")
    on_disk = load_sync_manifest(manifest_path)
    if on_disk["manifest_sha256"] != manifest["manifest_sha256"]:
        raise SyncManifestError("staging manifest differs from supplied manifest")
    total = 0
    for entry in manifest["files"]:
        path = _ensure_under(root, entry["path"], must_exist=True)
        before = path.stat()
        digest = file_sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise SyncManifestError(f"staging file changed during verification: {entry['path']}")
        if after.st_size != entry["bytes"]:
            raise SyncManifestError(f"staging size mismatch: {entry['path']}")
        if digest != entry["sha256"]:
            raise SyncManifestError(f"staging SHA-256 mismatch: {entry['path']}")
        total += after.st_size
    return {
        "snapshot_sha256": manifest["snapshot_sha256"],
        "manifest_sha256": manifest["manifest_sha256"],
        "n_files": len(expected),
        "total_bytes": total,
    }


def prepare_staging(sync_root: Path | str, run_id: str) -> Path:
    if not isinstance(run_id, str) or not _SAFE_RUN_ID_RE.fullmatch(run_id):
        raise SyncManifestError("unsafe staging run id")
    root = Path(sync_root)
    if root.is_symlink():
        raise SyncManifestError("sync root cannot be a symlink")
    staging_parent = root / "staging"
    staging_parent.mkdir(parents=True, exist_ok=True)
    target = staging_parent / run_id
    if target.is_symlink():
        raise SyncManifestError("staging directory cannot be a symlink")
    target.mkdir(parents=False, exist_ok=True)
    return target


def prepare_staging_for_manifest(
    sync_root: Path | str,
    manifest_path: Path | str,
) -> dict:
    """Create/resume staging and seed unchanged files from the active snapshot.

    Matching immutable files are hard-linked when possible, so a new manifest
    only needs transport for new/changed paths.  A corrupt partial file is
    removed from managed staging and returned in ``missing`` for re-download.
    """
    root = Path(sync_root)
    manifest = load_sync_manifest(manifest_path)
    staging = prepare_staging(root, manifest["snapshot_sha256"])
    _atomic_write_json(staging / SYNC_MANIFEST_NAME, manifest)
    seeded = 0
    copied = 0
    reused = 0
    active = active_snapshot(root)
    active_entries = {}
    if active is not None:
        active_entries = {entry["path"]: entry for entry in active["manifest"]["files"]}

    missing: list[str] = []
    for entry in manifest["files"]:
        target = _ensure_under(staging, entry["path"], must_exist=False)
        if target.exists():
            if (
                target.is_file()
                and not target.is_symlink()
                and target.stat().st_size == entry["bytes"]
                and file_sha256(target) == entry["sha256"]
            ):
                reused += 1
                continue
            if target.is_dir() or target.is_symlink():
                raise SyncManifestError(f"unsafe existing staging path: {entry['path']}")
            target.unlink()

        previous = active_entries.get(entry["path"])
        if previous and (
            previous["bytes"] == entry["bytes"]
            and previous["sha256"] == entry["sha256"]
        ):
            source = _ensure_under(active["path"], entry["path"], must_exist=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source, target)
                seeded += 1
            except OSError:
                shutil.copy2(source, target)
                copied += 1
            continue
        missing.append(entry["path"])

    return {
        "staging": str(staging),
        "snapshot_sha256": manifest["snapshot_sha256"],
        "manifest_sha256": manifest["manifest_sha256"],
        "seeded_hardlinks": seeded,
        "seeded_copies": copied,
        "resumed_verified": reused,
        "missing": missing,
    }


def _remove_verified_staging(sync_root: Path, staging: Path) -> None:
    expected_parent = (sync_root / "staging").resolve(strict=True)
    if staging.resolve(strict=True).parent != expected_parent:
        raise SyncManifestError("refusing to remove staging outside sync root")
    shutil.rmtree(staging)


def import_verified_snapshot(
    sync_root: Path | str,
    staging_root: Path | str,
    *,
    activated_at: datetime | None = None,
) -> dict:
    """Verify and atomically promote one staging tree; preserve last-good on error."""
    root = Path(sync_root)
    staging = Path(staging_root)
    staging_parent = (root / "staging")
    staging_parent.mkdir(parents=True, exist_ok=True)
    try:
        managed_parent = staging_parent.resolve(strict=True)
        resolved_staging = staging.resolve(strict=True)
    except FileNotFoundError as exc:
        raise SyncManifestError("staging directory is outside the managed sync root") from exc
    if resolved_staging.parent != managed_parent or staging.is_symlink():
        raise SyncManifestError("staging directory is outside the managed sync root")
    manifest = load_sync_manifest(staging / SYNC_MANIFEST_NAME)
    verification = verify_staging(manifest, staging)
    # 累积类的跨快照完整性：同路径行数只许增不许减。缩水不是"另一个版本"，
    # 是采集端丢了数据（滑动保留期下不可恢复），导入必须拒绝并保住 last-good。
    active = active_snapshot(root)
    if active is not None:
        previous_rows = {
            entry["path"]: int(entry["row_count"])
            for entry in active["manifest"]["files"]
            if entry.get("dataset") in _CUMULATIVE_DATASETS
        }
        for entry in manifest["files"]:
            if entry.get("dataset") not in _CUMULATIVE_DATASETS:
                continue
            prior = previous_rows.get(entry["path"])
            if prior is not None and int(entry["row_count"]) < prior:
                raise SyncManifestError(
                    f"cumulative dataset shrank ({prior} -> {entry['row_count']} rows): "
                    f"{entry['path']}"
                )
    snapshots = root / "snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    destination = snapshots / manifest["snapshot_sha256"]
    status = "imported"
    if destination.exists():
        if destination.is_symlink() or not destination.is_dir():
            raise SyncManifestError("snapshot destination is not a real directory")
        existing = load_sync_manifest(destination / SYNC_MANIFEST_NAME)
        if existing["snapshot_sha256"] != manifest["snapshot_sha256"]:
            raise SyncManifestError("snapshot identity collision")
        verification = verify_staging(existing, destination)
        _remove_verified_staging(root, staging)
        manifest = existing
        status = "already_present"
    else:
        if staging.stat().st_dev != snapshots.stat().st_dev:
            raise SyncManifestError("staging and snapshots must share a filesystem for atomic rename")
        staging.replace(destination)
        verify_staging(manifest, destination)

    current_path = root / "current.json"
    previous = None
    if current_path.exists() and not current_path.is_symlink():
        try:
            previous = json.loads(current_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SyncManifestError("current sync pointer is corrupt") from exc
    if not isinstance(previous, dict) or previous.get("snapshot_sha256") != manifest["snapshot_sha256"]:
        when = activated_at or datetime.now(timezone.utc)
        if when.tzinfo is None:
            raise SyncManifestError("activated_at must be timezone-aware")
        pointer = {
            "schema_version": 1,
            "snapshot_sha256": manifest["snapshot_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "snapshot_path": f"snapshots/{manifest['snapshot_sha256']}",
            "activated_at": when.astimezone(timezone.utc).isoformat(),
        }
        _atomic_write_json(current_path, pointer)
    return {
        "status": status,
        "snapshot_path": str(destination),
        **verification,
    }


def active_snapshot(sync_root: Path | str) -> dict | None:
    root = Path(sync_root)
    pointer_path = root / "current.json"
    if not pointer_path.exists():
        return None
    if pointer_path.is_symlink():
        raise SyncManifestError("current sync pointer cannot be a symlink")
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SyncManifestError("current sync pointer is corrupt") from exc
    snapshot = _ensure_under(root, str(pointer.get("snapshot_path")), must_exist=False)
    if snapshot.is_symlink() or not snapshot.is_dir():
        raise SyncManifestError("active snapshot directory is missing")
    manifest = load_sync_manifest(snapshot / SYNC_MANIFEST_NAME)
    if pointer.get("snapshot_sha256") != manifest["snapshot_sha256"]:
        raise SyncManifestError("current pointer does not match active snapshot")
    verify_staging(manifest, snapshot)
    return {"pointer": pointer, "manifest": manifest, "path": snapshot}


def _projection_entry_day(entry: dict) -> str:
    """Validate one A-share projection path and return its compact market date."""
    relative = normalize_relative_path(entry["path"])
    dataset = entry.get("dataset")
    pattern = (
        _ASHARE_PIT_PROJECTION_RE
        if dataset == "ashare_pit"
        else _ASHARE_EVENTS_PROJECTION_RE
        if dataset == "ashare_events"
        else None
    )
    match = pattern.fullmatch(relative) if pattern is not None else None
    if match is None:
        raise SyncManifestError(
            f"dataset/path is not eligible for canonical projection: {dataset!r} {relative!r}"
        )
    compact = match.group(1)
    try:
        path_day = datetime.strptime(compact, "%Y%m%d").date()
        entry_day = date.fromisoformat(str(entry.get("date")))
    except ValueError as exc:
        raise SyncManifestError(f"invalid A-share projection date: {relative}") from exc
    if path_day != entry_day:
        raise SyncManifestError(f"A-share projection path/date mismatch: {relative}")
    return compact


def _sidecar_payload_from_entry(entry: dict) -> dict:
    compact = date.fromisoformat(str(entry["date"])).strftime("%Y%m%d")
    return {
        "sidecar_schema_version": SYNC_SIDECAR_SCHEMA_VERSION,
        "dataset": entry["dataset"],
        "schema_version": entry["schema_version"],
        "date": compact,
        "row_count": int(entry["row_count"]),
        "min_timestamp": entry["min_timestamp"],
        "max_timestamp": entry["max_timestamp"],
        "closed": True,
        "audit_passed": True,
        "metadata": dict(entry.get("metadata") or {}),
    }


def _load_projection_sidecar(path: Path, entry: dict) -> dict:
    if path.is_symlink() or not path.is_file():
        raise SyncManifestError(f"canonical sidecar is not a regular file: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SyncManifestError(f"canonical sidecar is unreadable: {path}") from exc
    try:
        raw_day = str(payload.get("date"))
        sidecar_day = (
            datetime.strptime(raw_day, "%Y%m%d").date()
            if re.fullmatch(r"\d{8}", raw_day)
            else date.fromisoformat(raw_day)
        )
        entry_day = date.fromisoformat(str(entry["date"]))
    except ValueError as exc:
        raise SyncManifestError(f"canonical sidecar date is invalid: {path}") from exc
    required_equal = {
        "sidecar_schema_version": SYNC_SIDECAR_SCHEMA_VERSION,
        "dataset": entry["dataset"],
        "schema_version": entry["schema_version"],
        "row_count": int(entry["row_count"]),
        "closed": True,
        "audit_passed": True,
    }
    if sidecar_day != entry_day or any(payload.get(k) != v for k, v in required_equal.items()):
        raise SyncManifestError(f"canonical sidecar conflicts with active snapshot: {path}")
    return payload


def plan_active_snapshot_projection(
    sync_root: Path | str,
    data_root: Path | str,
) -> dict:
    """Preflight a safe A-share projection from the verified active snapshot.

    The plan is read-only apart from ensuring the explicitly supplied ``data_root`` exists.  Every
    eligible target is checked before activation writes anything, so one conflict rejects the whole
    batch.  Existing equal data is retained byte-for-byte; existing differing data is never replaced.
    """
    active = active_snapshot(sync_root)
    if active is None:
        raise SyncManifestError("there is no active immutable sync snapshot to project")
    root = Path(data_root)
    if root.is_symlink():
        raise SyncManifestError("canonical data root cannot be a symlink")
    root.mkdir(parents=True, exist_ok=True)
    entries = [
        entry for entry in active["manifest"]["files"]
        if entry.get("dataset") in _PROJECTABLE_DATASETS
    ]
    if not entries:
        raise SyncManifestError("active snapshot contains no projectable A-share datasets")

    files = []
    for entry in entries:
        compact_day = _projection_entry_day(entry)
        relative = normalize_relative_path(entry["path"])
        source = _ensure_under(active["path"], relative, must_exist=True)
        target = _ensure_under(root, relative, must_exist=False)
        target_sidecar = sidecar_path(target)
        if target_sidecar.is_symlink():
            raise SyncManifestError(f"canonical sidecar symlink is forbidden: {target_sidecar}")

        if target.exists():
            if target.is_symlink() or not target.is_file():
                raise SyncManifestError(f"canonical target is not a regular file: {target}")
            canonical_sha256 = file_sha256(target)
            if canonical_sha256 != entry["sha256"]:
                local_spec = _spec_from_sidecar(root, target)
                if (
                    local_spec is None
                    or local_spec["dataset"] != entry["dataset"]
                    or local_spec["date"] != entry["date"]
                ):
                    raise SyncManifestError(
                        "canonical target differs from active snapshot and lacks an audited local "
                        f"proof; refusing projection: {relative}"
                    )
                data_action = "preserve_local_conflict"
                sidecar_action = "keep_local_proof"
            else:
                data_action = "keep_exact"
                if target_sidecar.exists():
                    existing_sidecar = _load_projection_sidecar(target_sidecar, entry)
                    sidecar_action = (
                        "normalize_date"
                        if str(existing_sidecar.get("date")) != compact_day
                        else "keep_valid"
                    )
                else:
                    sidecar_action = "reconstruct"
        else:
            if target_sidecar.exists():
                raise SyncManifestError(
                    f"orphan canonical sidecar exists without data; refusing projection: {relative}"
                )
            data_action = "copy"
            sidecar_action = "reconstruct"
        files.append({
            "path": relative,
            "dataset": entry["dataset"],
            "sha256": entry["sha256"],
            "canonical_sha256": (
                canonical_sha256 if data_action == "preserve_local_conflict" else entry["sha256"]
            ),
            "source": str(source),
            "target": str(target),
            "data_action": data_action,
            "sidecar_action": sidecar_action,
            "sidecar_sha256": (
                file_sha256(target_sidecar) if sidecar_action == "normalize_date" else None
            ),
        })

    return {
        "snapshot_sha256": active["manifest"]["snapshot_sha256"],
        "manifest_sha256": active["manifest"]["manifest_sha256"],
        "source": active["manifest"]["source"],
        "n_files": len(files),
        "copy_files": sum(item["data_action"] == "copy" for item in files),
        "keep_exact_files": sum(item["data_action"] == "keep_exact" for item in files),
        "preserve_local_conflicts": sum(
            item["data_action"] == "preserve_local_conflict" for item in files
        ),
        "reconstruct_sidecars": sum(
            item["sidecar_action"] == "reconstruct" for item in files
        ),
        "normalize_sidecar_dates": sum(
            item["sidecar_action"] == "normalize_date" for item in files
        ),
        "keep_valid_sidecars": sum(
            item["sidecar_action"] == "keep_valid" for item in files
        ),
        "files": files,
    }


def _publish_new_bytes(target: Path, payload: bytes, *, temp_tag: str) -> bool:
    """Publish complete bytes without ever replacing an existing target."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f".{target.name}.activate-{temp_tag}.tmp")
    if temp.is_symlink():
        raise SyncManifestError(f"activation temp cannot be a symlink: {temp}")
    if temp.exists():
        if not temp.is_file() or temp.read_bytes() != payload:
            raise SyncManifestError(f"activation temp conflicts with intended content: {temp}")
    else:
        try:
            with temp.open("xb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
        except FileExistsError:
            if not temp.is_file() or temp.read_bytes() != payload:
                raise SyncManifestError(f"activation temp raced with different content: {temp}")
    try:
        os.link(temp, target)
        created = True
    except FileExistsError:
        if target.is_symlink() or not target.is_file() or target.read_bytes() != payload:
            raise SyncManifestError(f"activation target appeared with different content: {target}")
        created = False
    except OSError as exc:
        raise SyncManifestError(
            f"atomic create-only publication is unavailable for {target}: {exc}"
        ) from exc
    temp.unlink()
    return created


def _replace_verified_bytes(
    target: Path,
    payload: bytes,
    *,
    expected_sha256: str,
    temp_tag: str,
) -> None:
    """Atomically repair one known existing file only if its preflight bytes are unchanged."""
    if target.is_symlink() or not target.is_file() or file_sha256(target) != expected_sha256:
        raise SyncManifestError(f"verified repair target changed after preflight: {target}")
    temp = target.with_name(f".{target.name}.repair-{temp_tag}.tmp")
    if temp.is_symlink():
        raise SyncManifestError(f"repair temp cannot be a symlink: {temp}")
    if temp.exists():
        if not temp.is_file() or temp.read_bytes() != payload:
            raise SyncManifestError(f"repair temp conflicts with intended content: {temp}")
    else:
        with temp.open("xb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
    os.replace(temp, target)


def activate_active_snapshot_projection(
    sync_root: Path | str,
    data_root: Path | str,
    *,
    activated_at: datetime | None = None,
    preserve_local_conflicts: bool = False,
) -> dict:
    """Project verified A-share files into canonical paths without overwriting any local truth."""
    plan = plan_active_snapshot_projection(sync_root, data_root)
    if plan["preserve_local_conflicts"] and not preserve_local_conflicts:
        paths = [
            item["path"] for item in plan["files"]
            if item["data_action"] == "preserve_local_conflict"
        ]
        raise SyncManifestError(
            "audited canonical conflicts require explicit preserve_local_conflicts=True; "
            f"nothing was written: {paths}"
        )
    when = activated_at or datetime.now(timezone.utc)
    if when.tzinfo is None:
        raise SyncManifestError("activated_at must be timezone-aware")
    active = active_snapshot(sync_root)
    if active is None:  # defensive against current.json disappearing between two verified reads
        raise SyncManifestError("active sync snapshot disappeared during activation")
    if active["manifest"]["snapshot_sha256"] != plan["snapshot_sha256"]:
        raise SyncManifestError("active sync snapshot changed during activation preflight")
    entry_by_path = {entry["path"]: entry for entry in active["manifest"]["files"]}
    created_files = 0
    created_sidecars = 0
    repaired_sidecars = 0
    tag = plan["snapshot_sha256"][:16]

    receipt = {
        "activation_schema_version": 1,
        "kind": "quantbox-canonical-projection",
        "snapshot_sha256": plan["snapshot_sha256"],
        "manifest_sha256": plan["manifest_sha256"],
        "source": plan["source"],
        "activated_at": when.astimezone(timezone.utc).isoformat(),
        "datasets": sorted(_PROJECTABLE_DATASETS),
        "n_files": plan["n_files"],
        "paths": [item["path"] for item in plan["files"]],
        "policy": (
            "create_missing_keep_equal_preserve_audited_local_conflict_v1"
            if plan["preserve_local_conflicts"]
            else "create_missing_keep_equal_reject_conflict_v1"
        ),
        "preserved_local_conflicts": [
            {
                "path": item["path"],
                "dataset": item["dataset"],
                "snapshot_sha256": item["sha256"],
                "canonical_sha256": item["canonical_sha256"],
            }
            for item in plan["files"]
            if item["data_action"] == "preserve_local_conflict"
        ],
    }
    receipt_path = Path(sync_root) / "activations" / f"{plan['snapshot_sha256']}.json"
    receipt_existed = receipt_path.exists()
    if receipt_existed:
        if receipt_path.is_symlink() or not receipt_path.is_file():
            raise SyncManifestError(f"activation receipt is not a regular file: {receipt_path}")
        try:
            existing_receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SyncManifestError(f"activation receipt is unreadable: {receipt_path}") from exc
        for key in (
            "kind", "snapshot_sha256", "manifest_sha256", "source", "datasets", "paths",
            "policy", "preserved_local_conflicts",
        ):
            if existing_receipt.get(key) != receipt[key]:
                raise SyncManifestError(f"activation receipt conflicts on {key}: {receipt_path}")

    for item in plan["files"]:
        entry = entry_by_path[item["path"]]
        target = Path(item["target"])
        if item["data_action"] == "preserve_local_conflict":
            if file_sha256(target) != item["canonical_sha256"]:
                raise SyncManifestError(
                    f"preserved canonical conflict changed during activation: {item['path']}"
                )
            local_spec = _spec_from_sidecar(Path(data_root), target)
            if (
                local_spec is None
                or local_spec["dataset"] != entry["dataset"]
                or local_spec["date"] != entry["date"]
            ):
                raise SyncManifestError(
                    f"preserved canonical proof changed during activation: {item['path']}"
                )
            continue
        if item["data_action"] == "copy":
            payload = Path(item["source"]).read_bytes()
            if _sha256_bytes(payload) != entry["sha256"]:
                raise SyncManifestError(f"active snapshot changed during activation: {item['path']}")
            created_files += int(_publish_new_bytes(target, payload, temp_tag=tag))
        elif file_sha256(target) != entry["sha256"]:
            raise SyncManifestError(f"canonical target changed during activation: {item['path']}")

        target_sidecar = sidecar_path(target)
        if item["sidecar_action"] == "reconstruct":
            sidecar_payload = _sidecar_payload_from_entry(entry)
            encoded = json.dumps(
                sidecar_payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False,
            ).encode("utf-8")
            created_sidecars += int(
                _publish_new_bytes(target_sidecar, encoded, temp_tag=tag)
            )
        elif item["sidecar_action"] == "normalize_date":
            sidecar_payload = _sidecar_payload_from_entry(entry)
            encoded = json.dumps(
                sidecar_payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False,
            ).encode("utf-8")
            _replace_verified_bytes(
                target_sidecar,
                encoded,
                expected_sha256=item["sidecar_sha256"],
                temp_tag=tag,
            )
            repaired_sidecars += 1
        else:
            _load_projection_sidecar(target_sidecar, entry)

    if not receipt_existed:
        encoded = json.dumps(
            receipt, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False,
        ).encode("utf-8")
        _publish_new_bytes(receipt_path, encoded, temp_tag=tag)

    changed = created_files + created_sidecars + repaired_sidecars
    status = (
        "repaired" if receipt_existed and changed
        else "already_activated" if receipt_existed
        else "activated_with_preserved_conflicts" if plan["preserve_local_conflicts"]
        else "activated"
    )
    return {
        "status": status,
        "receipt": str(receipt_path),
        "created_files": created_files,
        "created_sidecars": created_sidecars,
        "repaired_sidecars": repaired_sidecars,
        **{k: v for k, v in plan.items() if k != "files"},
    }
