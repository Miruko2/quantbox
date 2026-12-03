"""P0-A public-data synchronization must be immutable and fail closed."""
from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from quantbox.data.sync_manifest import (
    SYNC_MANIFEST_NAME,
    SyncManifestError,
    activate_active_snapshot_projection,
    active_snapshot,
    build_sync_manifest,
    discover_closed_public_files,
    discard_frozen_sync_snapshot,
    freeze_public_sync_snapshot,
    import_verified_snapshot,
    load_sync_manifest,
    plan_active_snapshot_projection,
    prepare_staging,
    prepare_staging_for_manifest,
    validate_sync_manifest,
    verify_staging,
    write_dataset_sidecar,
)


def _write_frame(root: Path, relative: str, *, value: float = 100.0) -> dict:
    path = root / Path(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(
        {"bid": [value], "ask": [value + 0.1]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-07-12 00:00:00")]),
    )
    frame.to_parquet(path)
    return {
        "path": Path(relative).as_posix(),
        "dataset": "crypto_exec_partition",
        "schema_version": 2,
        "row_count": 1,
        "date": "2026-07-12",
        "min_timestamp": "2026-07-12T00:00:00",
        "max_timestamp": "2026-07-12T00:00:00",
        "closed": True,
        "audit_passed": True,
        "metadata": {"track": "bbo", "quality_claim": "structural_only"},
    }


def _manifest(source_root: Path, *, value: float = 100.0, generated_hour: int = 1) -> dict:
    spec = _write_frame(source_root, "crypto/closed.parquet", value=value)
    return build_sync_manifest(
        source_root,
        [spec],
        source="rainyun-public-data",
        generated_at=datetime(2026, 7, 13, generated_hour, tzinfo=timezone.utc),
    )


def _stage(sync_root: Path, run_id: str, source_root: Path, manifest: dict) -> Path:
    staging = prepare_staging(sync_root, run_id)
    for entry in manifest["files"]:
        source = source_root / Path(entry["path"])
        target = staging / Path(entry["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (staging / SYNC_MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return staging


def _ashare_manifest(source_root: Path, *, day: str = "2026-08-20") -> dict:
    compact = day.replace("-", "")
    pit = source_root / "pit" / f"spot_{compact}.parquet"
    pit.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": ["000001"], "close": [10.0]}).to_parquet(pit)
    events = source_root / "events" / "daily" / f"{compact}.parquet"
    events.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"key": ["holder_inc"], "date": [pd.Timestamp(day)]}).to_parquet(events)
    specs = [
        {
            "path": events.relative_to(source_root).as_posix(),
            "dataset": "ashare_events",
            "schema_version": 1,
            "row_count": 1,
            "date": day,
            "min_timestamp": f"{day}T00:00:00",
            "max_timestamp": f"{day}T00:00:00",
            "closed": True,
            "audit_passed": True,
            "metadata": {"quality_claim": "event_snapshot_guard_passed"},
        },
        {
            "path": pit.relative_to(source_root).as_posix(),
            "dataset": "ashare_pit",
            "schema_version": 1,
            "row_count": 1,
            "date": day,
            "min_timestamp": f"{day}T15:00:00+08:00",
            "max_timestamp": f"{day}T15:00:00+08:00",
            "closed": True,
            "audit_passed": True,
            "metadata": {"quality_claim": "pit_snapshot_guard_passed"},
        },
    ]
    return build_sync_manifest(
        source_root,
        specs,
        source="rainyun-public-data",
        generated_at=datetime(2026, 8, 21, tzinfo=timezone.utc),
    )


def _write_okx_micro_file(
    data_root: Path,
    *,
    day: str,
    rows: int = 1,
    inst_id: str = "BTC-USDT-SWAP",
    stream: str = "microstructure_ws",
    sampling_interval_ms: int = 5_000,
) -> Path:
    compact = day.replace("-", "")
    path = (
        data_root / "crypto_perp" / "okx" / stream
        / inst_id / f"micro_{compact}.jsonl"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    base_ms = int(pd.Timestamp(f"{day} 12:00:00", tz="UTC").timestamp() * 1000)
    payloads = []
    for offset in range(rows):
        bucket_ms = base_ms + offset * sampling_interval_ms
        payloads.append({
            "schema_version": 1,
            "kind": "okx_microstructure_bucket_v1",
            "trust_mode": "okx_public_ws_aggregated",
            "sampling_interval_ms": sampling_interval_ms,
            "inst_id": inst_id,
            "bucket_ms": bucket_ms,
            "bucket_time": pd.Timestamp(bucket_ms, unit="ms", tz="UTC").isoformat(),
            "source_first_ts_ms": bucket_ms + 100,
            "source_last_ts_ms": bucket_ms + 200,
            "raw_updates": 1,
            "bbo": None,
            "books5": None,
            "trades": {"updates": 1, "buy_contracts": 1.0},
        })
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in payloads),
        encoding="utf-8",
    )
    return path


def test_discovery_excludes_active_wal_and_current_utc_partition(tmp_path):
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "exec" / "forward" / "bbo"
    folder.mkdir(parents=True)
    old = pd.DataFrame(
        {"bid": [100.0], "ask": [100.1]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-07-12 00:00:00")]),
    )
    current = pd.DataFrame(
        {"bid": [101.0], "ask": [101.1]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-07-13 00:00:00")]),
    )
    old.to_parquet(folder / "2026-07-12.parquet")
    current.to_parquet(folder / "2026-07-13.parquet")
    (folder / "2026-07-12.jsonl").write_text("active-wal\n", encoding="utf-8")

    specs = discover_closed_public_files(
        tmp_path,
        now=pd.Timestamp("2026-07-13 12:00:00", tz="UTC"),
    )

    assert [item["path"] for item in specs] == [
        "crypto_perp/okx/BTC-USDT-SWAP/exec/forward/bbo/2026-07-12.parquet"
    ]
    assert specs[0]["metadata"]["quality_claim"] == "structural_only"


def test_discovery_includes_binance_historical_jsonl_but_excludes_active_and_stream(tmp_path):
    root = tmp_path / "crypto_perp" / "binance" / "liquidations_ws" / "BTCUSDT"
    root.mkdir(parents=True)
    event = {
        "ts_ms": int(pd.Timestamp("2026-08-18 12:00:00", tz="UTC").timestamp() * 1000),
        "event_ms": int(pd.Timestamp("2026-08-18 12:00:01", tz="UTC").timestamp() * 1000),
        "symbol": "BTCUSDT",
        "side": "SELL",
        "order_type": "LIMIT",
        "time_in_force": "IOC",
        "qty": 1.0,
        "price": 100.0,
        "avg_price": 100.0,
        "status": "FILLED",
        "last_filled_qty": 1.0,
        "cum_filled_qty": 1.0,
    }
    (root / "liq_20260818.jsonl").write_text(json.dumps(event) + "\n", encoding="utf-8")
    (root / "liq_20260819.jsonl").write_text(json.dumps({**event, "ts_ms": event["ts_ms"] + 86_400_000}) + "\n", encoding="utf-8")
    stream = root.parent / "_stream"
    stream.mkdir()
    (stream / "health.json").write_text("{}", encoding="utf-8")
    (stream / "blind_windows.jsonl").write_text("{}\n", encoding="utf-8")

    specs = discover_closed_public_files(
        tmp_path, now=pd.Timestamp("2026-08-19 12:00:00", tz="UTC")
    )
    assert [item["path"] for item in specs] == [
        "crypto_perp/binance/liquidations_ws/BTCUSDT/liq_20260818.jsonl"
    ]
    entry = specs[0]
    assert entry["dataset"] == "binance_liquidation_cumulative"
    assert entry["row_count"] == 1
    assert entry["metadata"]["trust_mode"] == "binance_public_ws_sampled"
    assert entry["metadata"]["exchange"] == "binance"
    assert entry["min_timestamp"].startswith("2026-08-18T12:00:00")


def test_build_manifest_rejects_active_day_binance_spec(tmp_path):
    path = tmp_path / "crypto_perp" / "binance" / "liquidations_ws" / "BTCUSDT" / "liq_20260819.jsonl"
    path.parent.mkdir(parents=True)
    ts = int(pd.Timestamp("2026-08-19 12:00:00", tz="UTC").timestamp() * 1000)
    event = {
        "ts_ms": ts,
        "event_ms": ts + 10,
        "symbol": "BTCUSDT",
        "side": "SELL",
        "order_type": "LIMIT",
        "time_in_force": "IOC",
        "qty": 1.0,
        "price": 100.0,
        "avg_price": 100.0,
        "status": "FILLED",
        "last_filled_qty": 1.0,
        "cum_filled_qty": 1.0,
    }
    path.write_text(json.dumps(event) + "\n", encoding="utf-8")
    spec = {
        "path": path.relative_to(tmp_path).as_posix(),
        "dataset": "binance_liquidation_cumulative",
        "schema_version": 1,
        "row_count": 1,
        "date": "2026-08-19",
        "min_timestamp": "2026-08-19T12:00:00+00:00",
        "max_timestamp": "2026-08-19T12:00:00+00:00",
        "closed": True,
        "audit_passed": True,
        "metadata": {
            "cumulative": True,
            "exchange": "binance",
            "symbol": "BTCUSDT",
            "source_name": "binance_usdm_force_order_ws",
            "trust_mode": "binance_public_ws_sampled",
            "utc_day": "2026-08-19",
        },
    }
    with pytest.raises(SyncManifestError, match="active-day"):
        build_sync_manifest(
            tmp_path, [spec], source="rainyun-public-data",
            generated_at=datetime(2026, 8, 19, 13, tzinfo=timezone.utc),
        )


def test_discovery_rejects_malformed_binance_jsonl_and_skips_empty(tmp_path):
    root = tmp_path / "crypto_perp" / "binance" / "liquidations_ws" / "BTCUSDT"
    root.mkdir(parents=True)
    (root / "liq_20260818.jsonl").write_text("not-json\n", encoding="utf-8")
    with pytest.raises(SyncManifestError, match="invalid Binance JSONL"):
        discover_closed_public_files(tmp_path, now=pd.Timestamp("2026-08-19", tz="UTC"))

    (root / "liq_20260818.jsonl").write_text("", encoding="utf-8")
    assert discover_closed_public_files(tmp_path, now=pd.Timestamp("2026-08-19", tz="UTC")) == []


@pytest.mark.parametrize("stream, dataset, interval_ms", [
    ("microstructure_ws", "okx_microstructure_cumulative", 5_000),
    ("microstructure_ws_universe", "okx_microstructure_universe_cumulative", 60_000),
])
def test_discovery_includes_closed_okx_micro_but_excludes_active_and_stream(
    tmp_path, stream, dataset, interval_ms,
):
    closed = _write_okx_micro_file(
        tmp_path, day="2026-08-18", rows=2,
        stream=stream, sampling_interval_ms=interval_ms,
    )
    active = _write_okx_micro_file(tmp_path, day="2026-08-19", stream=stream)
    active.write_text("unfinished active WAL", encoding="utf-8")
    _write_okx_micro_file(tmp_path, day="2026-08-20", stream=stream)
    state_dir = closed.parents[1] / "_stream"
    state_dir.mkdir()
    (state_dir / "health.json").write_text("{}", encoding="utf-8")
    (state_dir / "blind_windows.jsonl").write_text("{}\n", encoding="utf-8")

    specs = discover_closed_public_files(
        tmp_path,
        now=pd.Timestamp("2026-08-19 12:00:00", tz="UTC"),
    )
    assert [item["path"] for item in specs] == [
        f"crypto_perp/okx/{stream}/BTC-USDT-SWAP/micro_20260818.jsonl"
    ]
    entry = specs[0]
    assert entry["dataset"] == dataset
    assert entry["row_count"] == 2
    assert entry["metadata"]["trust_mode"] == "okx_public_ws_aggregated"
    assert entry["metadata"]["sampling_interval_ms"] == interval_ms
    if stream == "microstructure_ws_universe":
        assert entry["metadata"]["stream"] == stream
    manifest = build_sync_manifest(
        tmp_path,
        specs,
        source="rainyun-public-data",
        generated_at=datetime(2026, 8, 19, 12, tzinfo=timezone.utc),
    )
    assert manifest["files"][0]["sha256"]


@pytest.mark.parametrize("stream", ["microstructure_ws", "microstructure_ws_universe"])
def test_build_manifest_rejects_active_day_okx_micro_spec(tmp_path, stream):
    _write_okx_micro_file(tmp_path, day="2026-08-19", stream=stream)
    spec = discover_closed_public_files(
        tmp_path,
        now=pd.Timestamp("2026-08-20", tz="UTC"),
    )[0]
    with pytest.raises(SyncManifestError, match="active-day OKX micro"):
        build_sync_manifest(
            tmp_path,
            [spec],
            source="rainyun-public-data",
            generated_at=datetime(2026, 8, 19, 13, tzinfo=timezone.utc),
        )


@pytest.mark.parametrize("stream", ["microstructure_ws", "microstructure_ws_universe"])
def test_discovery_rejects_malformed_okx_micro_jsonl(tmp_path, stream):
    path = _write_okx_micro_file(tmp_path, day="2026-08-18", stream=stream)
    row = json.loads(path.read_text(encoding="utf-8"))
    row["trust_mode"] = "tampered"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(SyncManifestError, match="invalid OKX micro JSONL"):
        discover_closed_public_files(
            tmp_path,
            now=pd.Timestamp("2026-08-19", tz="UTC"),
        )


def test_okx_micro_streams_remain_separate_through_import(tmp_path):
    source = tmp_path / "source"
    default = _write_okx_micro_file(source, day="2026-08-18")
    universe = _write_okx_micro_file(
        source, day="2026-08-18", stream="microstructure_ws_universe",
        sampling_interval_ms=60_000,
    )
    _write_okx_micro_file(
        source, day="2026-08-18", stream="microstructure_ws_universe_backup",
    )
    specs = discover_closed_public_files(source, now=pd.Timestamp("2026-08-19", tz="UTC"))
    assert {entry["dataset"] for entry in specs} == {
        "okx_microstructure_cumulative", "okx_microstructure_universe_cumulative",
    }
    assert len(specs) == 2
    export = tmp_path / ("quantbox-public-sync-" + "c" * 32)
    frozen = freeze_public_sync_snapshot(
        source, export, source="rainyun-public-data",
        now=pd.Timestamp("2026-08-19", tz="UTC"), allowed_parent=tmp_path,
    )
    manifest = load_sync_manifest(frozen["manifest"])
    sync_root = tmp_path / "sync"
    imported = import_verified_snapshot(sync_root, _stage(sync_root, "both", export, manifest))
    assert imported["n_files"] == 2
    snapshot = active_snapshot(sync_root)["path"]
    for original in (default, universe):
        assert (snapshot / original.relative_to(source)).read_bytes() == original.read_bytes()
    assert discard_frozen_sync_snapshot(export, allowed_parent=tmp_path)["status"] == "discarded"


@pytest.mark.parametrize("mutation, error", [
    ("dataset", "invalid OKX micro JSONL path"),
    ("path", "invalid OKX micro JSONL path"),
    ("stream", "metadata contract mismatch"),
    ("missing_stream", "metadata contract mismatch"),
    ("inst_id", "metadata instId mismatch"),
    ("path_day", "path/date mismatch"),
    ("active_day", "active-day OKX micro"),
    ("sampling_interval", "sampling interval invalid"),
    ("content", "staging SHA-256 mismatch"),
])
def test_okx_micro_universe_import_fails_closed(tmp_path, mutation, error):
    from quantbox.data import sync_manifest as module

    source = tmp_path / "source"
    _write_okx_micro_file(
        source, day="2026-08-18", stream="microstructure_ws_universe",
        sampling_interval_ms=60_000,
    )
    manifest = build_sync_manifest(
        source, discover_closed_public_files(source, now=pd.Timestamp("2026-08-19", tz="UTC")),
        source="rainyun-public-data", generated_at=datetime(2026, 8, 19, tzinfo=timezone.utc),
    )
    sync_root = tmp_path / "sync"
    import_verified_snapshot(sync_root, _stage(sync_root, "good", source, manifest))
    pointer_before = (sync_root / "current.json").read_bytes()
    staging = _stage(sync_root, "bad", source, manifest)
    entry = manifest["files"][0]
    if mutation == "dataset":
        entry["dataset"] = "okx_microstructure_cumulative"
    elif mutation == "path":
        entry["path"] = entry["path"].replace("microstructure_ws_universe", "microstructure_ws")
    elif mutation == "stream":
        entry["metadata"]["stream"] = "microstructure_ws"
    elif mutation == "missing_stream":
        entry["metadata"].pop("stream")
    elif mutation == "inst_id":
        entry["metadata"]["inst_id"] = "ETH-USDT-SWAP"
    elif mutation == "path_day":
        entry["path"] = entry["path"].replace("micro_20260818", "micro_20260819")
    elif mutation == "active_day":
        manifest["generated_at"] = "2026-08-18T23:59:59+00:00"
    elif mutation == "sampling_interval":
        entry["metadata"]["sampling_interval_ms"] = True
    elif mutation == "content":
        payload = staging / entry["path"]
        payload.write_bytes(payload.read_bytes().replace(b'"raw_updates": 1', b'"raw_updates": 2'))
    manifest["snapshot_sha256"] = module._snapshot_sha256(manifest)
    manifest["manifest_sha256"] = module._manifest_sha256(manifest)
    (staging / SYNC_MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SyncManifestError, match=error):
        import_verified_snapshot(sync_root, staging)
    assert (sync_root / "current.json").read_bytes() == pointer_before


def test_discovery_includes_cumulative_rubik_and_liquidations(tmp_path):
    """累积重写类进清单：rubik 统计 + OKX 清算；空文件（零成交窗）不进。"""
    oi = pd.DataFrame(
        {"open_interest_usd": [1e9, 1.1e9], "volume_usd": [2e9, 2.1e9]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-08-01 16:00"), pd.Timestamp("2026-08-02 16:00")]),
    )
    oi_path = tmp_path / "crypto_perp" / "okx" / "rubik_oi" / "BTC" / "oi_1D.parquet"
    oi_path.parent.mkdir(parents=True)
    oi.to_parquet(oi_path)
    liq = pd.DataFrame({
        "ts": pd.DatetimeIndex([pd.Timestamp("2026-08-18 10:00")]),
        "ts_ms": [1787392800000], "inst_id": ["BTC-USDT-SWAP"], "inst_family": ["BTC-USDT"],
        "uly": ["BTC-USDT"], "side": ["sell"], "pos_side": ["long"],
        "sz": [1.0], "bk_px": [100.0], "bk_loss": [0.0], "ccy": [""],
    })
    liq_path = tmp_path / "crypto_perp" / "okx" / "liquidations" / "BTC-USDT" / "liq_orders.parquet"
    liq_path.parent.mkdir(parents=True)
    liq.to_parquet(liq_path)
    empty_path = tmp_path / "crypto_perp" / "okx" / "liquidations" / "XLM-USDT" / "liq_orders.parquet"
    empty_path.parent.mkdir(parents=True)
    pd.DataFrame(columns=liq.columns).to_parquet(empty_path)

    specs = discover_closed_public_files(tmp_path, now=pd.Timestamp("2026-08-19", tz="UTC"))
    by_path = {item["path"]: item for item in specs}
    oi_entry = by_path["crypto_perp/okx/rubik_oi/BTC/oi_1D.parquet"]
    assert oi_entry["dataset"] == "okx_rubik_cumulative"
    assert oi_entry["row_count"] == 2 and oi_entry["metadata"]["cumulative"] is True
    liq_entry = by_path["crypto_perp/okx/liquidations/BTC-USDT/liq_orders.parquet"]
    assert liq_entry["dataset"] == "okx_liquidation_cumulative"
    assert "crypto_perp/okx/liquidations/XLM-USDT/liq_orders.parquet" not in by_path


def test_cumulative_shrinkage_is_rejected_at_import(tmp_path):
    """滑动保留期数据缩水=采集端损失；导入端必须 fail-closed 保住 last-good。"""
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"

    def oi_manifest(rows: int, hour: int) -> dict:
        path = source / "crypto_perp" / "okx" / "rubik_oi" / "BTC" / "oi_1D.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        idx = pd.date_range("2026-08-01 16:00", periods=rows, freq="D")
        pd.DataFrame(
            {"open_interest_usd": [1e9] * rows, "volume_usd": [2e9] * rows}, index=idx,
        ).to_parquet(path)
        spec = {
            "path": "crypto_perp/okx/rubik_oi/BTC/oi_1D.parquet",
            "dataset": "okx_rubik_cumulative",
            "schema_version": 1,
            "row_count": rows,
            "date": str(idx[-1].date()),
            "min_timestamp": idx[0].isoformat(),
            "max_timestamp": idx[-1].isoformat(),
            "closed": True,
            "audit_passed": True,
            "metadata": {"cumulative": True},
        }
        return build_sync_manifest(
            source, [spec], source="rainyun-public-data",
            generated_at=datetime(2026, 8, 19, hour, tzinfo=timezone.utc),
        )

    grown = oi_manifest(5, 1)
    staging = _stage(sync_root, "grown", source, grown)
    import_verified_snapshot(sync_root, staging)

    shrunk = oi_manifest(3, 2)
    staging2 = _stage(sync_root, "shrunk", source, shrunk)
    with pytest.raises(SyncManifestError, match="shrank"):
        import_verified_snapshot(sync_root, staging2)
    # last-good 不变
    assert active_snapshot(sync_root)["manifest"]["manifest_sha256"] == grown["manifest_sha256"]

    regrown = oi_manifest(6, 3)
    staging3 = _stage(sync_root, "regrown", source, regrown)
    assert import_verified_snapshot(sync_root, staging3)["status"] == "imported"


def test_binance_cumulative_shrinkage_is_rejected_at_import(tmp_path):
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"
    path = source / "crypto_perp" / "binance" / "liquidations_ws" / "BTCUSDT" / "liq_20260818.jsonl"
    path.parent.mkdir(parents=True)

    def write_events(count: int) -> dict:
        base = int(pd.Timestamp("2026-08-18 12:00:00", tz="UTC").timestamp() * 1000)
        rows = []
        for offset in range(count):
            ts = base + offset * 1000
            rows.append({
                "ts_ms": ts,
                "event_ms": ts + 10,
                "symbol": "BTCUSDT",
                "side": "SELL",
                "order_type": "LIMIT",
                "time_in_force": "IOC",
                "qty": 1.0,
                "price": 100.0,
                "avg_price": 100.0,
                "status": "FILLED",
                "last_filled_qty": 1.0,
                "cum_filled_qty": 1.0,
            })
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return discover_closed_public_files(source, now=pd.Timestamp("2026-08-19", tz="UTC"))[0]

    grown = build_sync_manifest(
        source, [write_events(3)], source="rainyun-public-data",
        generated_at=datetime(2026, 8, 19, 1, tzinfo=timezone.utc),
    )
    import_verified_snapshot(sync_root, _stage(sync_root, "grown-binance", source, grown))

    shrunk = build_sync_manifest(
        source, [write_events(2)], source="rainyun-public-data",
        generated_at=datetime(2026, 8, 19, 2, tzinfo=timezone.utc),
    )
    with pytest.raises(SyncManifestError, match="shrank"):
        import_verified_snapshot(sync_root, _stage(sync_root, "shrunk-binance", source, shrunk))
    assert active_snapshot(sync_root)["manifest"]["manifest_sha256"] == grown["manifest_sha256"]


@pytest.mark.parametrize("stream", ["microstructure_ws", "microstructure_ws_universe"])
def test_okx_micro_cumulative_shrinkage_is_rejected_at_import(tmp_path, stream):
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"

    def manifest_with_rows(rows: int, hour: int) -> dict:
        _write_okx_micro_file(source, day="2026-08-18", rows=rows, stream=stream)
        specs = discover_closed_public_files(
            source,
            now=pd.Timestamp("2026-08-19", tz="UTC"),
        )
        return build_sync_manifest(
            source,
            specs,
            source="rainyun-public-data",
            generated_at=datetime(2026, 8, 19, hour, tzinfo=timezone.utc),
        )

    grown = manifest_with_rows(3, 1)
    import_verified_snapshot(sync_root, _stage(sync_root, "grown-okx-micro", source, grown))

    shrunk = manifest_with_rows(2, 2)
    with pytest.raises(SyncManifestError, match="shrank"):
        import_verified_snapshot(
            sync_root,
            _stage(sync_root, "shrunk-okx-micro", source, shrunk),
        )
    assert active_snapshot(sync_root)["manifest"]["manifest_sha256"] == grown["manifest_sha256"]


def test_snapshot_identity_is_deterministic_but_exact_manifest_tracks_generation_time(tmp_path):
    first = _manifest(tmp_path, generated_hour=1)
    second = build_sync_manifest(
        tmp_path,
        [{
            "path": "crypto/closed.parquet",
            "dataset": "crypto_exec_partition",
            "schema_version": 2,
            "row_count": 1,
            "date": "2026-07-12",
            "min_timestamp": "2026-07-12T00:00:00",
            "max_timestamp": "2026-07-12T00:00:00",
            "closed": True,
            "audit_passed": True,
            "metadata": {"track": "bbo", "quality_claim": "structural_only"},
        }],
        source="rainyun-public-data",
        generated_at=datetime(2026, 7, 13, 2, tzinfo=timezone.utc),
    )

    assert first["snapshot_sha256"] == second["snapshot_sha256"]
    assert first["manifest_sha256"] != second["manifest_sha256"]


def test_frozen_export_survives_live_cumulative_rewrite_and_discards_safely(tmp_path):
    source = tmp_path / "source"
    live = source / "crypto_perp" / "okx" / "liquidations" / "BTC-USDT" / "liq_orders.parquet"
    live.parent.mkdir(parents=True)
    original = pd.DataFrame(
        {"qty": [1.0, 2.0]},
        index=pd.DatetimeIndex([
            pd.Timestamp("2026-08-18T01:00:00Z"),
            pd.Timestamp("2026-08-18T02:00:00Z"),
        ]),
    )
    original.to_parquet(live)
    export = tmp_path / ("quantbox-public-sync-" + "a" * 32)

    result = freeze_public_sync_snapshot(
        source,
        export,
        source="rainyun-public-data",
        now=pd.Timestamp("2026-08-19T03:00:00Z"),
        allowed_parent=tmp_path,
    )
    frozen = export / live.relative_to(source)
    frozen_bytes = frozen.read_bytes()

    grown = pd.concat([
        original,
        pd.DataFrame(
            {"qty": [3.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2026-08-18T03:00:00Z")]),
        ),
    ])
    grown.to_parquet(live)

    manifest = load_sync_manifest(result["manifest"])
    assert frozen.read_bytes() == frozen_bytes
    assert manifest["files"][0]["row_count"] == 2
    assert manifest["files"][0]["sha256"] != build_sync_manifest(
        source,
        discover_closed_public_files(
            source, now=pd.Timestamp("2026-08-19T03:00:00Z")
        ),
        source="rainyun-public-data",
        generated_at=datetime(2026, 8, 19, 3, tzinfo=timezone.utc),
    )["files"][0]["sha256"]

    discarded = discard_frozen_sync_snapshot(export, allowed_parent=tmp_path)
    assert discarded["status"] == "discarded"
    assert not export.exists()


def test_frozen_export_refuses_to_eat_the_collectors_disk_reserve(tmp_path):
    """2026-09-28: the export copies ~4 GiB onto the collectors' disk.  A copy that
    would leave less than the reserve is refused before a single byte is written."""
    source = tmp_path / "source"
    live = source / "crypto_perp" / "okx" / "liquidations" / "BTC-USDT" / "liq_orders.parquet"
    live.parent.mkdir(parents=True)
    pd.DataFrame(
        {"qty": [1.0]},
        index=pd.DatetimeIndex([pd.Timestamp("2026-08-18T01:00:00Z")]),
    ).to_parquet(live)
    now = pd.Timestamp("2026-08-19T03:00:00Z")
    refused = tmp_path / ("quantbox-public-sync-" + "d" * 32)
    with pytest.raises(SyncManifestError, match="refusing to freeze"):
        freeze_public_sync_snapshot(
            source, refused, source="rainyun-public-data", now=now,
            allowed_parent=tmp_path,
            min_free_bytes=shutil.disk_usage(tmp_path).free + 1,
        )
    assert not refused.exists(), "nothing may be written before the preflight passes"

    accepted = tmp_path / ("quantbox-public-sync-" + "e" * 32)
    result = freeze_public_sync_snapshot(
        source, accepted, source="rainyun-public-data", now=now,
        allowed_parent=tmp_path, min_free_bytes=0,
    )
    preflight = result["disk_preflight"]
    assert preflight["reserve_bytes"] == 0
    assert preflight["export_bytes_estimate"] >= live.stat().st_size
    assert preflight["free_bytes_after_estimate"] == (
        preflight["free_bytes_before"] - preflight["export_bytes_estimate"]
    )
    with pytest.raises(SyncManifestError, match="non-negative"):
        freeze_public_sync_snapshot(
            source, tmp_path / ("quantbox-public-sync-" + "f" * 32),
            source="rainyun-public-data", now=now, allowed_parent=tmp_path,
            min_free_bytes=-1,
        )


def test_frozen_export_cleanup_requires_approved_parent_name_and_marker(tmp_path):
    unmarked = tmp_path / ("quantbox-public-sync-" + "b" * 32)
    unmarked.mkdir()
    with pytest.raises(SyncManifestError, match="marker is missing"):
        discard_frozen_sync_snapshot(unmarked, allowed_parent=tmp_path)
    with pytest.raises(SyncManifestError, match="path/name is unsafe"):
        discard_frozen_sync_snapshot(tmp_path / "wrong-name", allowed_parent=tmp_path)


def test_sidecar_controls_ashare_snapshot_publication(tmp_path):
    pit = tmp_path / "pit" / "spot_20260712.parquet"
    pit.parent.mkdir(parents=True)
    pd.DataFrame({"symbol": ["000001"], "close": [10.0]}).to_parquet(pit)
    write_dataset_sidecar(pit, {
        "dataset": "ashare_pit",
        "schema_version": 1,
        "date": "20260712",
        "row_count": 1,
        "min_timestamp": "2026-07-12T15:30:00+08:00",
        "max_timestamp": "2026-07-12T15:30:00+08:00",
        "closed": True,
        "audit_passed": True,
        "metadata": {"quality_claim": "pit_snapshot_guard_passed"},
    })
    events = tmp_path / "events" / "daily" / "20260712.parquet"
    events.parent.mkdir(parents=True)
    pd.DataFrame({"key": ["holder_inc"], "date": [pd.Timestamp("2026-07-01")]}).to_parquet(events)
    write_dataset_sidecar(events, {
        "dataset": "ashare_events",
        "schema_version": 1,
        "date": "20260712",
        "row_count": 1,
        "min_timestamp": "2026-07-01T00:00:00",
        "max_timestamp": "2026-07-01T00:00:00",
        "closed": False,
        "audit_passed": False,
        "metadata": {"quality_claim": "partial_sources"},
    })

    specs = discover_closed_public_files(
        tmp_path,
        now=pd.Timestamp("2026-07-13 12:00:00", tz="UTC"),
    )

    assert [item["dataset"] for item in specs] == ["ashare_pit"]


def test_manifest_rejects_path_traversal_and_document_tamper(tmp_path):
    with pytest.raises(SyncManifestError, match="unsafe manifest path"):
        build_sync_manifest(
            tmp_path,
            [{
                "path": "../escape.parquet",
                "dataset": "crypto_exec_partition",
                "schema_version": 2,
                "row_count": 1,
                "date": "2026-07-12",
                "min_timestamp": "2026-07-12T00:00:00",
                "max_timestamp": "2026-07-12T00:00:00",
                "closed": True,
                "audit_passed": True,
                "metadata": {},
            }],
            source="rainyun-public-data",
            generated_at=datetime(2026, 7, 13, tzinfo=timezone.utc),
        )
    manifest = _manifest(tmp_path)
    manifest["files"][0]["metadata"]["track"] = "tampered"
    with pytest.raises(SyncManifestError, match="snapshot SHA-256 mismatch"):
        validate_sync_manifest(manifest)


def test_source_symlink_is_rejected(tmp_path):
    target = tmp_path / "real.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(target)
    link = tmp_path / "linked.parquet"
    try:
        os.symlink(target, link)
    except OSError as exc:
        pytest.skip(f"symlink creation unavailable: {exc}")
    with pytest.raises(SyncManifestError, match="symlink"):
        build_sync_manifest(
            tmp_path,
            [{
                "path": "linked.parquet",
                "dataset": "crypto_exec_partition",
                "schema_version": 2,
                "row_count": 1,
                "date": "2026-07-12",
                "min_timestamp": "2026-07-12T00:00:00",
                "max_timestamp": "2026-07-12T00:00:00",
                "closed": True,
                "audit_passed": True,
                "metadata": {},
            }],
            source="rainyun-public-data",
            generated_at=datetime(2026, 7, 13, tzinfo=timezone.utc),
        )


@pytest.mark.parametrize("failure", ["missing", "missing_manifest", "tampered", "extra"])
def test_staging_rejects_partial_tampered_and_unexpected_files(tmp_path, failure):
    source = tmp_path / "source"
    manifest = _manifest(source)
    staging = _stage(tmp_path / "sync", failure, source, manifest)
    payload = staging / "crypto" / "closed.parquet"
    if failure == "missing":
        payload.unlink()
    elif failure == "missing_manifest":
        (staging / SYNC_MANIFEST_NAME).unlink()
    elif failure == "tampered":
        payload.write_bytes(payload.read_bytes() + b"tamper")
    else:
        (staging / "unexpected.txt").write_text("no", encoding="utf-8")

    with pytest.raises(SyncManifestError):
        verify_staging(manifest, staging)


def test_import_is_atomic_idempotent_and_preserves_last_good(tmp_path):
    sync_root = tmp_path / "sync"
    source_a = tmp_path / "source-a"
    manifest_a = _manifest(source_a, value=100.0)
    first_stage = _stage(sync_root, "run-a", source_a, manifest_a)

    first = import_verified_snapshot(
        sync_root,
        first_stage,
        activated_at=datetime(2026, 7, 13, 3, tzinfo=timezone.utc),
    )
    assert first["status"] == "imported"
    active_a = active_snapshot(sync_root)
    assert active_a["manifest"]["snapshot_sha256"] == manifest_a["snapshot_sha256"]
    pointer_before = (sync_root / "current.json").read_bytes()

    retry_stage = _stage(sync_root, "run-a-retry", source_a, manifest_a)
    retry = import_verified_snapshot(sync_root, retry_stage)
    assert retry["status"] == "already_present"
    assert not retry_stage.exists()
    assert (sync_root / "current.json").read_bytes() == pointer_before

    source_b = tmp_path / "source-b"
    manifest_b = _manifest(source_b, value=200.0)
    broken_stage = _stage(sync_root, "run-b-broken", source_b, manifest_b)
    (broken_stage / "crypto" / "closed.parquet").write_bytes(b"partial")
    with pytest.raises(SyncManifestError):
        import_verified_snapshot(sync_root, broken_stage)

    assert broken_stage.exists(), "failed staging must remain available for diagnosis/resume"
    assert (sync_root / "current.json").read_bytes() == pointer_before
    assert active_snapshot(sync_root)["manifest"]["snapshot_sha256"] == manifest_a["snapshot_sha256"]


def test_prepare_staging_reuses_last_good_and_only_requests_delta(tmp_path):
    sync_root = tmp_path / "sync"
    source_a = tmp_path / "source-a"
    manifest_a = _manifest(source_a, value=100.0)
    import_verified_snapshot(sync_root, _stage(sync_root, "initial", source_a, manifest_a))

    source_b = tmp_path / "source-b"
    old_spec = _write_frame(source_b, "crypto/closed.parquet", value=100.0)
    new_spec = _write_frame(source_b, "crypto/new.parquet", value=200.0)
    new_spec["date"] = "2026-07-13"
    new_spec["min_timestamp"] = "2026-07-13T00:00:00"
    new_spec["max_timestamp"] = "2026-07-13T00:00:00"
    manifest_b = build_sync_manifest(
        source_b,
        [old_spec, new_spec],
        source="rainyun-public-data",
        generated_at=datetime(2026, 7, 14, tzinfo=timezone.utc),
    )
    incoming = tmp_path / "incoming.json"
    incoming.write_text(json.dumps(manifest_b), encoding="utf-8")

    prepared = prepare_staging_for_manifest(sync_root, incoming)

    assert prepared["seeded_hardlinks"] + prepared["seeded_copies"] == 1
    assert prepared["missing"] == ["crypto/new.parquet"]
    staging = Path(prepared["staging"])
    assert (staging / "crypto" / "closed.parquet").exists()
    assert not (staging / "crypto" / "new.parquet").exists()

    target = staging / "crypto" / "new.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_b / "crypto" / "new.parquet", target)
    resumed = prepare_staging_for_manifest(sync_root, incoming)
    assert resumed["missing"] == []
    assert resumed["resumed_verified"] == 2


def test_activate_projects_ashare_files_rebuilds_sidecars_and_is_idempotent(tmp_path):
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"
    canonical = tmp_path / "canonical"
    manifest = _ashare_manifest(source)
    import_verified_snapshot(sync_root, _stage(sync_root, "ashare", source, manifest))

    plan = plan_active_snapshot_projection(sync_root, canonical)
    assert plan["n_files"] == 2
    assert plan["copy_files"] == 2
    assert plan["reconstruct_sidecars"] == 2
    assert not (canonical / "pit" / "spot_20260820.parquet").exists()

    first = activate_active_snapshot_projection(
        sync_root,
        canonical,
        activated_at=datetime(2026, 8, 22, tzinfo=timezone.utc),
    )
    assert first["status"] == "activated"
    assert first["created_files"] == 2
    assert first["created_sidecars"] == 2
    pit = canonical / "pit" / "spot_20260820.parquet"
    events = canonical / "events" / "daily" / "20260820.parquet"
    assert pit.read_bytes() == (source / "pit" / pit.name).read_bytes()
    assert events.read_bytes() == (source / "events" / "daily" / events.name).read_bytes()
    for path, dataset in ((pit, "ashare_pit"), (events, "ashare_events")):
        sidecar = json.loads((path.with_suffix(path.suffix + ".sync.json")).read_text("utf-8"))
        assert sidecar["dataset"] == dataset
        assert sidecar["date"] == "20260820"
        assert sidecar["closed"] is True
        assert sidecar["audit_passed"] is True

    pointer_before = (sync_root / "current.json").read_bytes()
    second = activate_active_snapshot_projection(sync_root, canonical)
    assert second["status"] == "already_activated"
    assert second["created_files"] == 0
    assert second["created_sidecars"] == 0
    assert (sync_root / "current.json").read_bytes() == pointer_before


def test_activate_preflights_whole_batch_before_any_write_on_conflict(tmp_path):
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"
    canonical = tmp_path / "canonical"
    manifest = _ashare_manifest(source)
    import_verified_snapshot(sync_root, _stage(sync_root, "ashare", source, manifest))
    conflict = canonical / "pit" / "spot_20260820.parquet"
    conflict.parent.mkdir(parents=True)
    pd.DataFrame({"symbol": ["000001"], "close": [999.0]}).to_parquet(conflict)
    conflict_before = conflict.read_bytes()

    with pytest.raises(SyncManifestError, match="lacks an audited local proof"):
        activate_active_snapshot_projection(sync_root, canonical)

    assert conflict.read_bytes() == conflict_before
    assert not (canonical / "events" / "daily" / "20260820.parquet").exists()
    assert not (sync_root / "activations").exists()


def test_activate_requires_explicit_flag_then_preserves_audited_local_conflict(tmp_path):
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"
    canonical = tmp_path / "canonical"
    manifest = _ashare_manifest(source)
    import_verified_snapshot(sync_root, _stage(sync_root, "ashare", source, manifest))
    conflict = canonical / "pit" / "spot_20260820.parquet"
    conflict.parent.mkdir(parents=True)
    pd.DataFrame({"symbol": ["000001"], "close": [999.0]}).to_parquet(conflict)
    local_sidecar = write_dataset_sidecar(conflict, {
        "dataset": "ashare_pit",
        "schema_version": 1,
        "date": "20260820",
        "row_count": 1,
        "min_timestamp": "2026-08-20T15:00:00+08:00",
        "max_timestamp": "2026-08-20T15:00:00+08:00",
        "closed": True,
        "audit_passed": True,
        "metadata": {"local_proof": "preserve_me"},
    })
    conflict_before = conflict.read_bytes()
    sidecar_before = local_sidecar.read_bytes()

    plan = plan_active_snapshot_projection(sync_root, canonical)
    assert plan["preserve_local_conflicts"] == 1
    with pytest.raises(SyncManifestError, match="explicit preserve_local_conflicts=True"):
        activate_active_snapshot_projection(sync_root, canonical)
    assert not (canonical / "events" / "daily" / "20260820.parquet").exists()

    result = activate_active_snapshot_projection(
        sync_root,
        canonical,
        preserve_local_conflicts=True,
        activated_at=datetime(2026, 8, 22, tzinfo=timezone.utc),
    )
    assert result["status"] == "activated_with_preserved_conflicts"
    assert result["preserve_local_conflicts"] == 1
    assert result["created_files"] == 1
    assert result["created_sidecars"] == 1
    assert conflict.read_bytes() == conflict_before
    assert local_sidecar.read_bytes() == sidecar_before
    receipt = json.loads(Path(result["receipt"]).read_text(encoding="utf-8"))
    assert receipt["policy"] == "create_missing_keep_equal_preserve_audited_local_conflict_v1"
    assert receipt["preserved_local_conflicts"][0]["path"] == "pit/spot_20260820.parquet"
    assert receipt["preserved_local_conflicts"][0]["snapshot_sha256"] != (
        receipt["preserved_local_conflicts"][0]["canonical_sha256"]
    )


def test_activate_keeps_equal_local_data_and_valid_local_sidecar(tmp_path):
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"
    canonical = tmp_path / "canonical"
    manifest = _ashare_manifest(source)
    import_verified_snapshot(sync_root, _stage(sync_root, "ashare", source, manifest))
    source_pit = source / "pit" / "spot_20260820.parquet"
    local_pit = canonical / "pit" / source_pit.name
    local_pit.parent.mkdir(parents=True)
    shutil.copy2(source_pit, local_pit)
    local_sidecar = write_dataset_sidecar(local_pit, {
        "dataset": "ashare_pit",
        "schema_version": 1,
        "date": "20260820",
        "row_count": 1,
        "min_timestamp": "2026-08-20T15:00:00+08:00",
        "max_timestamp": "2026-08-20T15:00:00+08:00",
        "closed": True,
        "audit_passed": True,
        "metadata": {"local_proof": "preserve_me"},
    })
    sidecar_before = local_sidecar.read_bytes()

    plan = plan_active_snapshot_projection(sync_root, canonical)
    pit_plan = next(item for item in plan["files"] if item["dataset"] == "ashare_pit")
    assert pit_plan["data_action"] == "keep_exact"
    assert pit_plan["sidecar_action"] == "keep_valid"
    result = activate_active_snapshot_projection(sync_root, canonical)
    assert result["created_files"] == 1
    assert result["created_sidecars"] == 1
    assert local_sidecar.read_bytes() == sidecar_before


def test_activate_repairs_iso_sidecar_date_that_strict_consumer_rejects(tmp_path):
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"
    canonical = tmp_path / "canonical"
    manifest = _ashare_manifest(source)
    import_verified_snapshot(sync_root, _stage(sync_root, "ashare", source, manifest))
    source_pit = source / "pit" / "spot_20260820.parquet"
    local_pit = canonical / "pit" / source_pit.name
    local_pit.parent.mkdir(parents=True)
    shutil.copy2(source_pit, local_pit)
    local_sidecar = write_dataset_sidecar(local_pit, {
        "dataset": "ashare_pit",
        "schema_version": 1,
        "date": "2026-08-20",
        "row_count": 1,
        "min_timestamp": "2026-08-20T15:00:00+08:00",
        "max_timestamp": "2026-08-20T15:00:00+08:00",
        "closed": True,
        "audit_passed": True,
        "metadata": {"quality_claim": "pit_snapshot_guard_passed"},
    })

    plan = plan_active_snapshot_projection(sync_root, canonical)
    assert plan["normalize_sidecar_dates"] == 1
    result = activate_active_snapshot_projection(sync_root, canonical)
    assert result["repaired_sidecars"] == 1
    repaired = json.loads(local_sidecar.read_text(encoding="utf-8"))
    assert repaired["date"] == "20260820"


def test_activate_repairs_missing_projection_even_when_receipt_exists(tmp_path):
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"
    canonical = tmp_path / "canonical"
    manifest = _ashare_manifest(source)
    import_verified_snapshot(sync_root, _stage(sync_root, "ashare", source, manifest))
    activate_active_snapshot_projection(sync_root, canonical)
    events = canonical / "events" / "daily" / "20260820.parquet"
    events_sidecar = events.with_suffix(events.suffix + ".sync.json")
    events.unlink()
    events_sidecar.unlink()

    repaired = activate_active_snapshot_projection(sync_root, canonical)
    assert repaired["status"] == "repaired"
    assert repaired["created_files"] == 1
    assert repaired["created_sidecars"] == 1
    assert events.is_file()
    assert events_sidecar.is_file()


def test_activate_rejects_dataset_path_mismatch(tmp_path):
    source = tmp_path / "source"
    sync_root = tmp_path / "sync"
    canonical = tmp_path / "canonical"
    spec = _write_frame(source, "pit/not-a-pit-name.parquet")
    spec.update({"dataset": "ashare_pit", "date": "2026-07-12"})
    manifest = build_sync_manifest(
        source,
        [spec],
        source="rainyun-public-data",
        generated_at=datetime(2026, 7, 13, tzinfo=timezone.utc),
    )
    import_verified_snapshot(sync_root, _stage(sync_root, "bad-ashare", source, manifest))

    with pytest.raises(SyncManifestError, match="not eligible"):
        plan_active_snapshot_projection(sync_root, canonical)
