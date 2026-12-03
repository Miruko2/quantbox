"""Reliable, resumable refresh of the local A-share daily-bar corpus.

This module exists for strict PIT research windows.  ``DataStore.update`` is the
canonical writer, but a several-thousand-symbol refresh needs stronger orchestration:

* the AkShare Sina fallback embeds V8 and has aborted whole multi-threaded processes;
* a process abort cannot be caught by Python;
* known suspended/delisted symbols must not starve never-attempted symbols on restart;
* a manifest must never be replaced by a partially written JSON document.

The implementation is deliberately serial.  The Windows wrapper restarts a crashed
process, while this module atomically records every completed symbol.  A restart always
processes unseen symbols first, then failures, then legacy stale records.  Records
already classified as ``short`` for the same target are not hammered again.
"""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, ContextManager, Iterable

import pandas as pd

from quantbox.core.models import Market
from quantbox.data import ashare
from quantbox.data.store import DataStore

DEFAULT_MANIFEST_NAME = "_refresh_manifest_ashare_1d.json"
DEFAULT_CHUNK_SIZE = 100
HISTORY_DAYS = 365 * 8


class BulkRefreshError(RuntimeError):
    """The refresh cannot continue without risking false completion."""


def load_manifest(path: Path) -> dict[str, dict]:
    """Load a legacy-compatible symbol -> record manifest, failing closed."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BulkRefreshError(f"cannot read refresh manifest {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise BulkRefreshError(f"refresh manifest must be a JSON object: {path}")
    bad = [
        key for key, value in raw.items()
        if not isinstance(key, str) or not isinstance(value, dict)
    ]
    if bad:
        raise BulkRefreshError(
            f"refresh manifest has invalid records (first={bad[0]!r}): {path}"
        )
    return raw


def write_manifest_atomic(path: Path, manifest: dict[str, dict]) -> None:
    """Atomically replace the manifest after flushing it to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(manifest, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def discover_symbols(data_root: Path) -> list[str]:
    folder = data_root / Market.ASHARE.value
    symbols = sorted(
        path.stem.removesuffix("_1d")
        for path in folder.glob("*_1d.parquet")
        if path.is_file()
    )
    if not symbols:
        raise BulkRefreshError(f"no local A-share daily files under {folder}")
    return symbols


def _record_end(record: dict | None) -> pd.Timestamp | None:
    if not record or not record.get("end"):
        return None
    try:
        return pd.Timestamp(record["end"]).normalize()
    except (TypeError, ValueError):
        return None


def classify_records(
    symbols: Iterable[str],
    manifest: dict[str, dict],
    target: str | pd.Timestamp,
) -> dict[str, list[str]]:
    """Classify records without trusting a stale/failed entry as completion."""
    target = pd.Timestamp(target).normalize()
    groups = {
        "fresh": [],
        "unseen": [],
        "failed": [],
        "stale": [],
        "short": [],
    }
    target_text = str(target.date())
    for symbol in symbols:
        record = manifest.get(symbol)
        if record is None:
            groups["unseen"].append(symbol)
            continue
        end = _record_end(record)
        if end is not None and end >= target:
            groups["fresh"].append(symbol)
        elif record.get("status") == "failed":
            groups["failed"].append(symbol)
        elif (
            record.get("status") == "short"
            and record.get("target") == target_text
        ):
            groups["short"].append(symbol)
        else:
            # Includes legacy ``status=ok, end<target`` records.  They are retried
            # once and then converted to an explicit same-target ``short`` record.
            groups["stale"].append(symbol)
    return groups


def build_worklist(
    symbols: Iterable[str],
    manifest: dict[str, dict],
    target: str | pd.Timestamp,
) -> list[str]:
    groups = classify_records(symbols, manifest, target)
    # Never-attempted symbols first is the essential restart guarantee.  The old
    # scratch helper retried old failures first and could die on the same few names
    # twenty times without advancing the remaining corpus.
    return groups["unseen"] + groups["failed"] + groups["stale"]


def summarise(
    symbols: Iterable[str],
    manifest: dict[str, dict],
    target: str | pd.Timestamp,
) -> dict:
    target = pd.Timestamp(target).normalize()
    symbol_list = list(symbols)
    groups = classify_records(symbol_list, manifest, target)
    return {
        "target": str(target.date()),
        "pool_files": len(symbol_list),
        "manifest_entries": sum(symbol in manifest for symbol in symbol_list),
        "fresh": len(groups["fresh"]),
        "short": len(groups["short"]),
        "failed": len(groups["failed"]),
        "unseen": len(groups["unseen"]),
        "legacy_stale": len(groups["stale"]),
        "ready_for_strict_replay": (
            not groups["unseen"]
            and not groups["failed"]
            and not groups["stale"]
        ),
    }


def refresh_corpus(
    *,
    data_root: Path,
    target: str | pd.Timestamp,
    manifest_path: Path | None = None,
    max_symbols: int = 0,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    store: DataStore | None = None,
    batch_factory: Callable[[], ContextManager] | None = None,
    emit: Callable[[str], None] = print,
) -> dict:
    """Refresh the corpus and return an honest completion summary.

    ``KeyboardInterrupt`` and process-level aborts are intentionally not converted
    into a success result.  Every prior completed symbol is already on disk in the
    atomically replaced manifest, so the outer wrapper can safely restart.
    """
    if chunk_size < 1:
        raise BulkRefreshError("chunk_size must be >= 1")
    target_ts = pd.Timestamp(target).normalize()
    data_root = Path(data_root)
    manifest_path = manifest_path or data_root / DEFAULT_MANIFEST_NAME
    symbols = discover_symbols(data_root)
    manifest = load_manifest(manifest_path)
    work = build_worklist(symbols, manifest, target_ts)
    if max_symbols:
        work = work[:max_symbols]

    before = summarise(symbols, manifest, target_ts)
    emit(
        "refresh status before: "
        f"pool={before['pool_files']} fresh={before['fresh']} "
        f"unseen={before['unseen']} failed={before['failed']} "
        f"legacy_stale={before['legacy_stale']} short={before['short']}"
    )
    emit(
        f"worklist={len(work)} (serial; unseen first), "
        f"manifest={manifest_path}"
    )
    if not work:
        return before

    store = store or DataStore(data_root)
    batch_factory = batch_factory or ashare.daily_fetch_batch
    fetch_start = target_ts.to_pydatetime() - timedelta(days=HISTORY_DAYS)
    target_text = str(target_ts.date())
    completed = 0
    started_at = datetime.now()

    for offset in range(0, len(work), chunk_size):
        chunk = work[offset: offset + chunk_size]
        # Reset the source circuit breaker between bounded chunks.  A transient
        # outage near the start must not disable a source for all remaining symbols.
        context = batch_factory() if batch_factory else nullcontext()
        with context:
            for symbol in chunk:
                try:
                    frame = store.update(
                        Market.ASHARE, symbol, "1d", start=fetch_start,
                    )
                    if frame is None or frame.empty:
                        record = {
                            "status": "failed",
                            "error": "empty",
                            "target": target_text,
                        }
                    else:
                        end = pd.Timestamp(frame.index[-1]).normalize()
                        record = {
                            "status": "ok" if end >= target_ts else "short",
                            "end": str(end.date()),
                            "bars": int(len(frame)),
                            "target": target_text,
                        }
                except Exception as exc:  # noqa: BLE001 one symbol must not kill the batch
                    record = {
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                        "target": target_text,
                    }
                record["ts"] = datetime.now().isoformat(timespec="seconds")
                manifest[symbol] = record
                # Save every symbol: a native V8 abort bypasses Python finally blocks.
                write_manifest_atomic(manifest_path, manifest)
                completed += 1
                if completed % 25 == 0 or completed == len(work):
                    elapsed = max((datetime.now() - started_at).total_seconds(), 0.001)
                    rate = completed / elapsed
                    eta = (len(work) - completed) / rate if rate else 0.0
                    emit(
                        f"progress {completed}/{len(work)} "
                        f"({rate:.2f} symbols/s, ETA {eta / 60:.1f} min)"
                    )

    after = summarise(symbols, manifest, target_ts)
    emit("refresh status after: " + json.dumps(after, ensure_ascii=False))
    return after
