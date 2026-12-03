"""S1 public-data status: server canonical + local snapshot, fail-closed.

The dashboard must distinguish "server has closed data" from "this host imported
a snapshot" without ever rehashing every Parquet on the web path or emitting a
500 on corruption.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from quantbox.data.public_data_status import (
    SERVER_STATUS_MAX_AGE_SECONDS,
    SERVER_STATUS_NAME,
    build_server_canonical_status,
    public_data_status,
    read_local_snapshot_status,
    read_server_canonical_status,
    resolve_role,
    write_server_canonical_status,
)
from quantbox.data.sync_manifest import (
    SYNC_MANIFEST_NAME,
    build_sync_manifest,
    discover_closed_public_files,
)

NOW = datetime(2026, 7, 14, 1, 0, tzinfo=timezone.utc)


def _write_crypto_partition(root: Path, symbol_dir: str, track: str, day: str = "2026-07-13") -> None:
    rel = f"crypto_perp/okx/{symbol_dir}/exec/forward/{track}/{day}.parquet"
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    idx = pd.DatetimeIndex([
        pd.Timestamp(f"{day} 00:00:00"),
        pd.Timestamp(f"{day} 00:01:00"),
    ])
    pd.DataFrame({"bid": [1.0, 1.1], "ask": [1.2, 1.3]}, index=idx).to_parquet(path)


def _seed_closed_data(root: Path) -> None:
    _write_crypto_partition(root, "BTC_USDT", "bbo")
    _write_crypto_partition(root, "BTC_USDT", "funding")
    _write_crypto_partition(root, "ETH_USDT", "bbo")


def _make_manifest(source_root: Path) -> dict:
    _seed_closed_data(source_root)
    specs = discover_closed_public_files(source_root, now=NOW)
    return build_sync_manifest(
        source_root,
        specs,
        source="rainyun-public-data",
        generated_at=NOW,
    )


def _install_active_snapshot(sync_root: Path, manifest: dict, *, activated_at: str | None = None) -> Path:
    snapshot = sync_root / "snapshots" / manifest["snapshot_sha256"]
    snapshot.mkdir(parents=True, exist_ok=True)
    (snapshot / SYNC_MANIFEST_NAME).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    pointer = {
        "schema_version": 1,
        "snapshot_sha256": manifest["snapshot_sha256"],
        "manifest_sha256": manifest["manifest_sha256"],
        "snapshot_path": f"snapshots/{manifest['snapshot_sha256']}",
        "activated_at": activated_at or NOW.isoformat(),
    }
    (sync_root / "current.json").write_text(json.dumps(pointer), encoding="utf-8")
    return snapshot


# --------------------------------------------------------------------------- #
# role resolution
# --------------------------------------------------------------------------- #

def test_resolve_role_defaults_local(monkeypatch):
    monkeypatch.delenv("QUANTBOX_NODE_ROLE", raising=False)
    assert resolve_role() == "local"
    assert resolve_role("SERVER") == "server"
    assert resolve_role("anything") == "local"


def test_resolve_role_from_env(monkeypatch):
    monkeypatch.setenv("QUANTBOX_NODE_ROLE", "server")
    assert resolve_role() == "server"


# --------------------------------------------------------------------------- #
# server canonical generation + read
# --------------------------------------------------------------------------- #

def test_build_and_read_server_canonical_ok(tmp_path):
    data_root = tmp_path / "data"
    sync_root = tmp_path / "sync"
    _seed_closed_data(data_root)

    status = write_server_canonical_status(data_root, sync_root, now=NOW)
    assert status["n_files"] == 3
    assert status["snapshot_sha256"]
    assert status["latest_crypto_utc_day"] == "2026-07-13"
    assert set(status["coverage"]["crypto"]["symbols"]) == {"BTC_USDT", "ETH_USDT"}
    assert set(status["coverage"]["crypto"]["tracks"]) == {"bbo", "funding"}

    read = read_server_canonical_status(sync_root, now=NOW)
    assert read["status"] == "ok"
    assert read["n_files"] == 3
    assert read["snapshot_sha256"] == status["snapshot_sha256"]
    assert read["error"] is None


def test_server_canonical_and_local_snapshot_summarize_binance_dataset(tmp_path):
    data_root = tmp_path / "data"
    sync_root = tmp_path / "sync"
    path = data_root / "crypto_perp" / "binance" / "liquidations_ws" / "BTCUSDT" / "liq_20260712.jsonl"
    path.parent.mkdir(parents=True)
    ts = int(pd.Timestamp("2026-07-12 12:00:00", tz="UTC").timestamp() * 1000)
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

    status = write_server_canonical_status(data_root, sync_root, now=NOW)
    assert status["datasets"]["binance_liquidation_cumulative"]["n_files"] == 1
    assert status["latest_closed_date"] == "2026-07-12"

    manifest = build_sync_manifest(
        data_root, discover_closed_public_files(data_root, now=NOW),
        source="rainyun-public-data", generated_at=NOW,
    )
    _install_active_snapshot(sync_root, manifest)
    local = read_local_snapshot_status(sync_root, role="local", now=NOW)
    assert local["datasets"]["binance_liquidation_cumulative"]["n_files"] == 1


def test_server_canonical_summarizes_okx_microstructure_dataset(tmp_path):
    from quantbox.data.okx_microstructure import ExecutionBucketAggregator, append_buckets

    data_root = tmp_path / "data"
    sync_root = tmp_path / "sync"
    ts_ms = int(pd.Timestamp("2026-07-12 12:00:00", tz="UTC").timestamp() * 1000)
    aggregator = ExecutionBucketAggregator()
    aggregator.add({
        "channel": "trades",
        "inst_id": "BTC-USDT-SWAP",
        "ts_ms": ts_ms,
        "seq_id": 1,
        "trade_id": "1",
        "price": 100.0,
        "size_contracts": 1.0,
        "taker_side": "buy",
        "match_count": 1,
        "source": "0",
    })
    append_buckets(data_root, aggregator.flush_all())

    status = write_server_canonical_status(data_root, sync_root, now=NOW)
    assert status["datasets"]["okx_microstructure_cumulative"]["n_files"] == 1
    assert status["latest_closed_date"] == "2026-07-12"


def test_server_canonical_empty_is_legal(tmp_path):
    data_root = tmp_path / "data"
    sync_root = tmp_path / "sync"
    data_root.mkdir()

    status = write_server_canonical_status(data_root, sync_root, now=NOW)
    assert status["n_files"] == 0
    assert status["snapshot_sha256"] is None

    read = read_server_canonical_status(sync_root, now=NOW)
    assert read["status"] == "empty"
    assert read["n_files"] == 0


def test_server_canonical_absent(tmp_path):
    read = read_server_canonical_status(tmp_path / "sync", now=NOW)
    assert read["status"] == "absent"
    assert read["error"] is None


def test_server_canonical_stale(tmp_path):
    data_root = tmp_path / "data"
    sync_root = tmp_path / "sync"
    _seed_closed_data(data_root)
    write_server_canonical_status(data_root, sync_root, now=NOW)

    later = NOW + timedelta(seconds=SERVER_STATUS_MAX_AGE_SECONDS + 3600)
    read = read_server_canonical_status(sync_root, now=later)
    assert read["status"] == "stale"
    assert read["warnings"]


def test_server_canonical_future_is_invalid(tmp_path):
    data_root = tmp_path / "data"
    sync_root = tmp_path / "sync"
    _seed_closed_data(data_root)
    write_server_canonical_status(data_root, sync_root, now=NOW)

    earlier = NOW - timedelta(hours=2)
    read = read_server_canonical_status(sync_root, now=earlier)
    assert read["status"] == "invalid"


def test_server_canonical_corrupt_json(tmp_path):
    sync_root = tmp_path / "sync"
    sync_root.mkdir()
    (sync_root / SERVER_STATUS_NAME).write_text("{not json", encoding="utf-8")
    read = read_server_canonical_status(sync_root, now=NOW)
    assert read["status"] == "invalid"
    assert "cannot read" in read["error"]


def test_server_canonical_schema_mismatch(tmp_path):
    sync_root = tmp_path / "sync"
    sync_root.mkdir()
    (sync_root / SERVER_STATUS_NAME).write_text(
        json.dumps({"schema_version": 999, "kind": "wrong"}), encoding="utf-8"
    )
    read = read_server_canonical_status(sync_root, now=NOW)
    assert read["status"] == "invalid"


# --------------------------------------------------------------------------- #
# local snapshot read
# --------------------------------------------------------------------------- #

def test_local_snapshot_active(tmp_path):
    source_root = tmp_path / "src"
    sync_root = tmp_path / "sync"
    manifest = _make_manifest(source_root)
    _install_active_snapshot(sync_root, manifest)

    status = read_local_snapshot_status(sync_root, role="local", now=NOW)
    assert status["status"] == "active"
    assert status["snapshot_sha256"] == manifest["snapshot_sha256"]
    assert status["activated_at"] == NOW.isoformat()
    assert status["n_files"] == 3


def test_local_snapshot_does_not_rehash_parquet(tmp_path):
    """A valid manifest alone yields ``active``; data files need not be present.

    This proves the web read path never rehashes the snapshot's Parquet files.
    """
    source_root = tmp_path / "src"
    sync_root = tmp_path / "sync"
    manifest = _make_manifest(source_root)
    snapshot = _install_active_snapshot(sync_root, manifest)
    # Only sync_manifest.json exists in the snapshot dir; no data files copied.
    assert list(p.name for p in snapshot.iterdir()) == [SYNC_MANIFEST_NAME]

    status = read_local_snapshot_status(sync_root, role="local", now=NOW)
    assert status["status"] == "active"


def test_local_snapshot_absent_local(tmp_path):
    status = read_local_snapshot_status(tmp_path / "sync", role="local", now=NOW)
    assert status["status"] == "absent"


def test_local_snapshot_not_applicable_on_server(tmp_path):
    status = read_local_snapshot_status(tmp_path / "sync", role="server", now=NOW)
    assert status["status"] == "not_applicable"
    assert "本服务器" in status["note"]


def test_local_snapshot_pointer_mismatch_is_invalid(tmp_path):
    source_root = tmp_path / "src"
    sync_root = tmp_path / "sync"
    manifest = _make_manifest(source_root)
    _install_active_snapshot(sync_root, manifest)
    pointer = json.loads((sync_root / "current.json").read_text(encoding="utf-8"))
    pointer["snapshot_sha256"] = "0" * 64
    (sync_root / "current.json").write_text(json.dumps(pointer), encoding="utf-8")

    status = read_local_snapshot_status(sync_root, role="local", now=NOW)
    assert status["status"] == "invalid"


def test_local_snapshot_path_traversal_rejected(tmp_path):
    sync_root = tmp_path / "sync"
    sync_root.mkdir()
    pointer = {
        "schema_version": 1,
        "snapshot_sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "snapshot_path": "../../etc",
        "activated_at": NOW.isoformat(),
    }
    (sync_root / "current.json").write_text(json.dumps(pointer), encoding="utf-8")
    status = read_local_snapshot_status(sync_root, role="local", now=NOW)
    assert status["status"] == "invalid"


def test_local_snapshot_corrupt_pointer(tmp_path):
    sync_root = tmp_path / "sync"
    sync_root.mkdir()
    (sync_root / "current.json").write_text("{bad", encoding="utf-8")
    status = read_local_snapshot_status(sync_root, role="local", now=NOW)
    assert status["status"] == "invalid"


# --------------------------------------------------------------------------- #
# top-level combiner
# --------------------------------------------------------------------------- #

def test_public_data_status_local_context(tmp_path):
    source_root = tmp_path / "src"
    sync_root = tmp_path / "sync"
    manifest = _make_manifest(source_root)
    _install_active_snapshot(sync_root, manifest)

    result = public_data_status(sync_root, role="local", now=NOW)
    assert result["context"] == "local"
    assert result["account_access"] is False
    assert result["order_entry"] is False
    assert result["local_snapshot"]["status"] == "active"
    # No server status file locally: honest absent, not a fake success.
    assert result["server_canonical"]["status"] == "absent"
    assert result["errors"] == []


def test_public_data_status_server_context(tmp_path):
    data_root = tmp_path / "data"
    sync_root = tmp_path / "sync"
    _seed_closed_data(data_root)
    write_server_canonical_status(data_root, sync_root, now=NOW)

    result = public_data_status(sync_root, role="server", now=NOW)
    assert result["context"] == "server"
    assert result["server_canonical"]["status"] == "ok"
    # Server cannot know another host's import state.
    assert result["local_snapshot"]["status"] == "not_applicable"


def test_public_data_status_never_raises_and_reports_errors(tmp_path):
    sync_root = tmp_path / "sync"
    sync_root.mkdir()
    (sync_root / SERVER_STATUS_NAME).write_text("{broken", encoding="utf-8")
    (sync_root / "current.json").write_text("{broken", encoding="utf-8")

    result = public_data_status(sync_root, role="local", now=NOW)
    assert result["server_canonical"]["status"] == "invalid"
    assert result["local_snapshot"]["status"] == "invalid"
    assert len(result["errors"]) == 2
