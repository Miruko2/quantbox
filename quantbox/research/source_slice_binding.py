"""T6: bind the formal looks to the sandbox slice they read, not to whole source files.

## Problem

`binance_metrics_m{1,2,3}_formal` bind each OKX source by the sha256 of the whole
`ohlcv_1h.parquet` / `funding.parquet` recorded in the Phase-1 PIT provenance
(`data/crypto_research/binance_metrics_okx_pit_v1.provenance.json`).  Research only
reads rows `<= HISTORY_END` (`history_sandbox.clamp_to_history_sandbox`,
`v2_execution_shell.load_symbol`), but the 2026-08-22 tail append changed every file,
so all three input verifications fail closed today although nothing they read changed.
The Phase-1 files themselves no longer exist anywhere on disk.

## Design (CRYPTO_BRIEF_HANDOFF §13.5 item 3; enabled by the user on 2026-09-28)

1. `slice_digest` hashes the *content* of a file's rows up to the boundary: index as
   int64 ns, columns sorted by name, floats as little-endian float64 with one canonical
   NaN, strings as JSON.  Never the parquet bytes (writer-dependent) and never
   `pd.util.hash_pandas_object` (not stable across pandas versions).
2. The rebinding is **proved**, not asserted: `prove_and_write_slice_binding` rebuilds
   the PIT panel from the current files with the frozen provenance parameters
   (`write_pit_join`, which refuses `end > HISTORY_END`) into a temporary directory and
   requires it to equal the frozen panel (bytes, or content if the parquet writer
   differs).  The panel carries every closed 1h OHLCV bar and the as-of funding rate
   for each decision hour of the provenance range, so equality means the current
   slices reproduce the frozen research input.  Only then are the slice digests
   recorded, in a sidecar next to the provenance.  The provenance file is never
   modified.
3. `verify_okx_sources` (shared by the three runners) first compares whole files as
   before.  Only when they differ **and** the caller passes `allow_slice_binding=True`
   does it accept a sidecar bound to this exact provenance file and panel, and then
   every drifted file must still match its bound slice digest.  Default is off.

Zero N: the panel is a label-free artifact (`contains_performance_labels=False`), and
nothing here reads returns or evaluates a candidate.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import pyarrow
import pyarrow.parquet as pq

from quantbox.research.candidate_spec_v2 import HISTORY_END

SIDECAR_KIND = "okx_sandbox_slice_binding"
SIDECAR_SCHEMA_VERSION = 1
DIGEST_DOMAIN = b"quantbox/source_slice_binding/v1\n"
DATASETS: dict[str, str] = {"ohlcv_1h": "ohlcv_1h.parquet", "funding": "funding.parquet"}


class SliceBindingError(RuntimeError):
    """A slice, sidecar or proof is invalid.  Fail closed."""


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def default_sidecar_path(panel_path: Path | str) -> Path:
    return Path(panel_path).with_suffix(".slice_binding.json")


# ----------------------------------------------------------------------------
# Slice digest
# ----------------------------------------------------------------------------


def _column_bytes(name: str, series: pd.Series) -> tuple[str, bytes]:
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_integer_dtype(dtype):
        if series.isna().any():
            raise SliceBindingError(f"column {name!r}: missing values in an integer column")
        values = np.ascontiguousarray(series.to_numpy(dtype="int64")).astype("<i8")
        return "int64", values.tobytes()
    if pd.api.types.is_float_dtype(dtype):
        values = series.to_numpy(dtype="float64", na_value=np.nan)
        # One NaN bit pattern: payloads differ between writers but carry no data.
        values = np.where(np.isnan(values), np.nan, values).astype("<f8")
        return "float64", np.ascontiguousarray(values).tobytes()
    if pd.api.types.is_datetime64_any_dtype(dtype):
        stamps = pd.DatetimeIndex(series)
        if stamps.tz is not None:
            stamps = stamps.tz_convert("UTC").tz_localize(None)
        ints = np.asarray(stamps.as_unit("ns"), dtype="datetime64[ns]").view("int64")
        return "datetime64[ns]", np.ascontiguousarray(ints.astype("<i8")).tobytes()
    if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
        values = [None if pd.isna(v) else str(v) for v in series.tolist()]
        text = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
        return "str_json", text.encode("utf-8")
    raise SliceBindingError(f"column {name!r}: unsupported dtype {dtype}")


def slice_digest(path: Path | str, *, end: str = HISTORY_END) -> dict[str, Any]:
    """Content digest of the rows `index <= end` (the history-sandbox semantics)."""
    frame = pq.read_table(Path(path)).to_pandas()   # same reader as load_symbol
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise SliceBindingError(f"{path}: no DatetimeIndex")
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    cutoff = pd.Timestamp(end)
    if cutoff.tz is not None:
        raise SliceBindingError("slice end must be naive UTC")
    ints = np.asarray(index.as_unit("ns"), dtype="datetime64[ns]").view("int64")
    keep = ints <= cutoff.as_unit("ns").value
    ints = ints[keep]
    frame = frame.loc[keep]
    order = np.argsort(ints, kind="stable")
    ints = ints[order]
    frame = frame.iloc[order]

    manifest: list[list[str]] = []
    blobs: list[bytes] = []
    for column in sorted(frame.columns, key=str):
        kind, blob = _column_bytes(str(column), frame[column])
        manifest.append([str(column), kind])
        blobs.append(blob)
    header = json.dumps(
        {"rows": int(len(ints)), "index": "int64 ns little-endian", "columns": manifest},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(DIGEST_DOMAIN)
    for part in (header, np.ascontiguousarray(ints.astype("<i8")).tobytes(), *blobs):
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)
    first = str(pd.Timestamp(int(ints[0]))) if len(ints) else None
    last = str(pd.Timestamp(int(ints[-1]))) if len(ints) else None
    return {
        "sha256": digest.hexdigest(),
        "rows": int(len(ints)),
        "first_ts": first,
        "last_ts": last,
        "end": str(cutoff),
        "columns": manifest,
    }


def bind_okx_slices(
    root: Path | str,
    ccys: Iterable[str],
    *,
    end: str = HISTORY_END,
) -> dict[str, dict[str, dict[str, Any]]]:
    folder = Path(root)
    return {
        ccy: {
            dataset: slice_digest(folder / f"{ccy}-USDT-SWAP" / name, end=end)
            for dataset, name in DATASETS.items()
        }
        for ccy in ccys
    }


def verify_okx_slices(
    root: Path | str,
    ccys: Iterable[str],
    expected: dict[str, dict[str, dict[str, Any]]],
    *,
    end: str = HISTORY_END,
) -> dict[str, Any]:
    """Per coin and dataset: unchanged / drifted / missing against bound digests."""
    status: dict[str, dict[str, str]] = {}
    for ccy in ccys:
        status[ccy] = {}
        for dataset, name in DATASETS.items():
            path = Path(root) / f"{ccy}-USDT-SWAP" / name
            bound = (expected.get(ccy) or {}).get(dataset) or {}
            if not path.is_file() or not bound.get("sha256"):
                status[ccy][dataset] = "missing"
                continue
            current = slice_digest(path, end=end)["sha256"]
            status[ccy][dataset] = "unchanged" if current == bound["sha256"] else "drifted"
    passed = all(v == "unchanged" for row in status.values() for v in row.values())
    return {"passed": passed, "end": str(pd.Timestamp(end)), "status": status}


# ----------------------------------------------------------------------------
# Proof + sidecar
# ----------------------------------------------------------------------------


def _load_provenance(panel_path: Path) -> tuple[dict[str, Any], Path]:
    provenance_path = panel_path.with_suffix(".provenance.json")
    try:
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SliceBindingError(f"PIT provenance unreadable: {exc}") from exc
    return provenance, provenance_path


def _default_rebuild(**kwargs: Any) -> dict[str, Any]:
    from quantbox.research.binance_metrics_v3_join import write_pit_join

    return write_pit_join(**kwargs)


def prove_and_write_slice_binding(
    *,
    panel_path: Path | str | None = None,
    okx_root: Path | str | None = None,
    metrics_panel_path: Path | str | None = None,
    sidecar_path: Path | str | None = None,
    rebuild: Callable[..., dict[str, Any]] = _default_rebuild,
) -> dict[str, Any]:
    """Rebuild the PIT panel from the current files, compare, then record slice digests."""
    from quantbox.research.binance_metrics_v3_join import (
        DEFAULT_JOIN_PATH,
        DEFAULT_METRICS_PANEL_PATH,
        DEFAULT_OKX_ROOT,
    )

    panel = Path(panel_path or DEFAULT_JOIN_PATH)
    root = Path(okx_root or DEFAULT_OKX_ROOT)
    metrics = Path(metrics_panel_path or DEFAULT_METRICS_PANEL_PATH)
    sidecar = Path(sidecar_path) if sidecar_path else default_sidecar_path(panel)
    provenance, provenance_path = _load_provenance(panel)
    frozen_sha = provenance.get("panel_sha256")
    if file_sha256(panel) != frozen_sha:
        raise SliceBindingError("frozen PIT panel no longer matches its provenance")
    if not provenance.get("ready") or provenance.get("contains_performance_labels"):
        raise SliceBindingError("PIT provenance is not ready or contains performance labels")
    if provenance.get("history_end_guard") != HISTORY_END:
        raise SliceBindingError("PIT provenance was built under a different HISTORY_END")
    sources = provenance["source_hashes"]
    # Only the OKX price/funding files may have moved; anything else would make the
    # proof conflate two changes.
    if file_sha256(metrics) != sources["metrics_panel"] or file_sha256(
        metrics.with_suffix(".provenance.json")
    ) != sources["metrics_provenance"]:
        raise SliceBindingError("metrics panel changed since Phase 1; cannot isolate the OKX slices")
    ccys = list(provenance["ccys"])
    whole_now: dict[str, dict[str, str]] = {}
    for ccy in ccys:
        folder = root / f"{ccy}-USDT-SWAP"
        whole_now[ccy] = {k: file_sha256(folder / n) for k, n in DATASETS.items()}
        expected_gaps = sources["okx"][ccy].get("funding_known_gaps")
        gaps = folder / "funding_known_gaps.json"
        if (expected_gaps is None) != (not gaps.exists()) or (
            expected_gaps is not None and file_sha256(gaps) != expected_gaps
        ):
            raise SliceBindingError(f"{ccy}: funding_known_gaps.json changed since Phase 1")

    with tempfile.TemporaryDirectory(prefix="qb_t6_rebuild_") as tmp:
        rebuilt_path = Path(tmp) / panel.name
        rebuild(
            start=provenance["start"],
            end=provenance["end"],
            metrics_panel_path=metrics,
            okx_root=root,
            ccys=ccys,
            funding_max_age=pd.Timedelta(seconds=float(provenance["funding_max_age_seconds"])),
            output_path=rebuilt_path,
        )
        rebuilt_sha = file_sha256(rebuilt_path)
        bytes_equal = rebuilt_sha == frozen_sha
        content_equal = bytes_equal or bool(
            pd.read_parquet(rebuilt_path).equals(pd.read_parquet(panel))
        )
    if not content_equal:
        raise SliceBindingError(
            "current OKX slices do not reproduce the frozen PIT panel; refusing to bind"
        )

    slices = bind_okx_slices(root, ccys, end=HISTORY_END)
    doc = {
        "kind": SIDECAR_KIND,
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "authority": (
            "T6 design (CRYPTO_BRIEF_HANDOFF 13.5 item 3); acceptance path enabled by the "
            "user on 2026-09-28 (decision 4 of the approved plan). The provenance file is "
            "unchanged."
        ),
        "bound_to_panel_sha256": frozen_sha,
        "bound_to_provenance_sha256": file_sha256(provenance_path),
        "history_end": HISTORY_END,
        "slice_end": str(pd.Timestamp(HISTORY_END)),
        "okx_slices": slices,
        "proof": {
            "method": "rebuild the PIT panel from current OKX files with the frozen provenance "
                      "parameters (write_pit_join) and compare with the frozen panel",
            "rebuilt_panel_sha256": rebuilt_sha,
            "bytes_equal": bytes_equal,
            "content_equal": content_equal,
            "rebuilt_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pandas": pd.__version__,
            "pyarrow": pyarrow.__version__,
            "scope": (
                "the panel carries closed 1h OHLCV (all five columns) for every decision "
                "hour of the provenance range and the as-of funding rate; not covered: the "
                "values of the bar opening exactly at the boundary and funding 'source' "
                "labels, which the slice digests bind from now on"
            ),
        },
        "whole_file_hashes_at_binding": whole_now,
        "phase1_whole_file_hashes_still_matching": sum(
            int(whole_now[c][k] == sources["okx"][c][k]) for c in ccys for k in DATASETS
        ),
    }
    if sidecar.exists():
        existing = json.loads(sidecar.read_text(encoding="utf-8"))
        if existing.get("okx_slices") != slices or existing.get(
            "bound_to_panel_sha256"
        ) != frozen_sha:
            raise SliceBindingError(
                "an existing slice binding disagrees with the current slices; data inside "
                "the sandbox changed - never rebind silently"
            )
        return existing
    staging = sidecar.with_name(f".{sidecar.name}.{os.getpid()}.tmp")
    try:
        staging.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(staging, sidecar)
    finally:
        staging.unlink(missing_ok=True)
    return doc


# ----------------------------------------------------------------------------
# Shared acceptance path for the three formal runners
# ----------------------------------------------------------------------------


def verify_okx_sources(
    *,
    provenance: dict[str, Any],
    provenance_path: Path,
    panel_sha256: str,
    symbols: Iterable[str],
    okx_root: Path,
    allow_slice_binding: bool = False,
    sidecar_path: Path | None = None,
) -> dict[str, Any]:
    """Whole-file binding first; sandbox-slice binding only when explicitly allowed."""
    expected_okx = provenance["source_hashes"]["okx"]
    current: dict[str, dict[str, str]] = {}
    drifted: list[tuple[str, str]] = []
    for symbol in symbols:
        folder = okx_root / f"{symbol}-USDT-SWAP"
        current[symbol] = {k: file_sha256(folder / n) for k, n in DATASETS.items()}
        drifted.extend(
            (symbol, k) for k in DATASETS if current[symbol][k] != expected_okx[symbol][k]
        )
    if not drifted:
        return {"binding_mode": "whole_file", "okx_source_hashes": current}
    if not allow_slice_binding:
        raise RuntimeError(f"{drifted[0][0]}: current OKX source differs from Phase-1 provenance")

    sidecar = sidecar_path or provenance_path.with_name(
        provenance_path.name.replace(".provenance.json", ".slice_binding.json")
    )
    try:
        binding = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"OKX sources drifted and no usable slice binding: {exc}") from exc
    proof = binding.get("proof") or {}
    checks = {
        "kind": binding.get("kind") == SIDECAR_KIND
        and binding.get("schema_version") == SIDECAR_SCHEMA_VERSION,
        "panel": binding.get("bound_to_panel_sha256") == provenance.get("panel_sha256")
        == panel_sha256,
        "provenance": binding.get("bound_to_provenance_sha256") == file_sha256(provenance_path),
        "history_end": binding.get("history_end") == HISTORY_END
        and binding.get("slice_end") == str(pd.Timestamp(HISTORY_END)),
        "proof": proof.get("bytes_equal") is True or proof.get("content_equal") is True,
    }
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise RuntimeError(f"slice binding rejected ({', '.join(failed)})")
    bound = binding.get("okx_slices") or {}
    digests: dict[str, dict[str, str]] = {}
    for symbol, dataset in drifted:
        expected = ((bound.get(symbol) or {}).get(dataset) or {}).get("sha256")
        if not expected:
            raise RuntimeError(f"{symbol}: {dataset} has no bound sandbox slice")
        path = okx_root / f"{symbol}-USDT-SWAP" / DATASETS[dataset]
        actual = slice_digest(path, end=binding["slice_end"])["sha256"]
        if actual != expected:
            raise RuntimeError(
                f"{symbol}: {dataset} sandbox slice differs from the bound slice "
                "(data inside HISTORY_END changed)"
            )
        digests.setdefault(symbol, {})[dataset] = actual
    return {
        "binding_mode": "sandbox_slice",
        "okx_source_hashes": current,
        "okx_slice_digests": digests,
        "files_bound_by_slice": len(drifted),
        "slice_binding_sha256": file_sha256(sidecar),
    }
