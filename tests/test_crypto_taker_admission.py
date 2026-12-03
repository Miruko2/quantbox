"""Observation-only v3 taker/IOC admission tests; maker and live orders stay off."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest

from quantbox.data import perpetual
from quantbox.data.okx_microstructure import CHANNELS, BUCKET_KIND, TRUST_MODE, stream_dir
from quantbox.market.crypto_taker_admission import (
    ADMISSION_KIND,
    CryptoTakerAdmissionError,
    evaluate_taker_admission,
    load_taker_admission_config,
    seal_taker_candidate,
    write_taker_admission_artifact,
)


NOW = datetime(2026, 8, 24, 12, 0, 0, tzinfo=timezone.utc)
INST = "BTC-USDT-SWAP"


def _candidate(*, edge_bps: float = 500.0, side: str = "long", size: float = 1.0) -> dict:
    return seal_taker_candidate({
        "schema_version": 3,
        "kind": "crypto_taker_candidate_v3",
        "protocol_version": "crypto_taker_admission_v3",
        "candidate_id": f"btc-{side}-fixed-edge-v1",
        "inst_id": INST,
        "side": side,
        "order_size_contracts": size,
        "holding_hours": 24.0,
        "expected_gross_edge_bps": edge_bps,
        "research_evidence_sha256": "a" * 64,
        "edge_window_end": "2026-08-20T00:00:00Z",
        "registered_at": "2026-08-21T00:00:00Z",
        "execution_mode": "taker_market_or_ioc",
        "maker_allowed": False,
        "live_order_allowed": False,
    })


class _FundingExchange:
    def __init__(self, source_ms: int) -> None:
        self.source_ms = source_ms

    def publicGetPublicFundingRate(self, params):
        assert params == {"instId": INST}
        funding_ms = self.source_ms + 8 * 3600 * 1000
        return {
            "code": "0",
            "data": [{
                "instType": "SWAP",
                "instId": INST,
                "fundingTime": str(funding_ms),
                "nextFundingTime": str(funding_ms + 8 * 3600 * 1000),
                "prevFundingTime": str(funding_ms - 8 * 3600 * 1000),
                "minFundingRate": "-0.00375",
                "maxFundingRate": "0.00375",
                "fundingRate": "0.0001",
                "nextFundingRate": "0.00008",
                "settFundingRate": "0.00009",
                "formulaType": "withRate",
                "method": "current_period",
                "settState": "settled",
                "ts": str(self.source_ms),
            }],
        }


def _write_spec(root, *, captured_at: datetime = NOW - timedelta(hours=1)):
    market = {
        "symbol": "BTC/USDT:USDT",
        "id": INST,
        "base": "BTC",
        "quote": "USDT",
        "settle": "USDT",
        "swap": True,
        "linear": True,
        "active": True,
        "contractSize": 0.01,
        "maker": 0.0002,
        "taker": 0.0005,
        "precision": {"amount": 0.01, "price": 0.1},
        "limits": {},
        "info": {
            "instType": "SWAP",
            "instId": INST,
            "instFamily": "BTC-USDT",
            "uly": "BTC-USDT",
            "baseCcy": "BTC",
            "quoteCcy": "USDT",
            "settleCcy": "USDT",
            "ctVal": "0.01",
            "ctMult": "1",
            "ctValCcy": "BTC",
            "listTime": str(int(datetime(2020, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)),
            "expTime": "",
            "lotSz": "0.01",
            "minSz": "0.01",
            "maxMktSz": "35000",
            "state": "live",
        },
    }
    folder = perpetual.dataset_dir(root, "okx", INST)
    folder.mkdir(parents=True, exist_ok=True)
    perpetual._append_spec_if_changed(folder / "specs.jsonl", market, captured_at.isoformat())


def _write_funding(root, *, captured_at: datetime = NOW - timedelta(hours=1)):
    source_ms = int(captured_at.timestamp() * 1000)
    snapshot = perpetual.fetch_okx_funding_regime(
        INST,
        exchange=_FundingExchange(source_ms),
        captured_at=captured_at.isoformat(),
    )
    perpetual.persist_funding_regime(
        perpetual.dataset_dir(root, "okx", INST),
        snapshot,
    )


def _micro_row(bucket_ms: int, *, depth_contracts: float = 10.0) -> dict:
    bid = 49_999.5
    ask = 50_000.5
    bids = [[bid - level * 0.5, depth_contracts, 2] for level in range(5)]
    asks = [[ask + level * 0.5, depth_contracts, 2] for level in range(5)]
    return {
        "schema_version": 1,
        "kind": BUCKET_KIND,
        "trust_mode": TRUST_MODE,
        "sampling_interval_ms": 5_000,
        "inst_id": INST,
        "bucket_ms": bucket_ms,
        "bucket_time": datetime.fromtimestamp(bucket_ms / 1000, timezone.utc).isoformat(),
        "source_first_ts_ms": bucket_ms + 100,
        "source_last_ts_ms": bucket_ms + 200,
        "raw_updates": 3,
        "bbo": {
            "updates": 1,
            "first": {"bid": bids[0], "ask": asks[0], "ts_ms": bucket_ms + 100},
            "last": {"bid": bids[0], "ask": asks[0], "ts_ms": bucket_ms + 100},
            "spread_bps_min": 0.2,
            "spread_bps_max": 0.2,
            "spread_bps_mean": 0.2,
            "seq_id_first": 1,
            "seq_id_last": 1,
        },
        "books5": {
            "updates": 1,
            "ts_ms": bucket_ms + 150,
            "seq_id": 1,
            "bids": bids,
            "asks": asks,
            "bid_depth_contracts": 5 * depth_contracts,
            "ask_depth_contracts": 5 * depth_contracts,
            "imbalance_top5": 0.0,
        },
        "trades": {"updates": 1, "buy_contracts": 1.0, "sell_contracts": 1.0},
    }


def _write_micro(root, *, depth_contracts: float = 10.0):
    end_ms = int((NOW - timedelta(seconds=1)).timestamp() * 1000) // 5_000 * 5_000
    rows = [_micro_row(end_ms - offset * 5_000, depth_contracts=depth_contracts) for offset in range(60, -1, -1)]
    folder = stream_dir(root) / INST
    folder.mkdir(parents=True, exist_ok=True)
    day = NOW.strftime("%Y%m%d")
    (folder / f"micro_{day}.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    expected = [f"{INST}:{channel}" for channel in CHANNELS]
    health = {
        "schema_version": 1,
        "trust_mode": TRUST_MODE,
        "source_url": "wss://ws.okx.com:8443/ws/v5/public",
        "note": "test fixture",
        "connected_at": (NOW - timedelta(minutes=5)).isoformat(),
        "open_blind_since": None,
        "open_blind_reason": "",
        "reconnects": 0,
        "bad_messages": 0,
        "last_error": None,
        "raw_events_total": 183,
        "raw_events_by_channel": {channel: 61 for channel in CHANNELS},
        "persisted_buckets": 61,
        "skipped_overlap": 0,
        "last_source_ts_ms": {key: end_ms + 200 for key in expected},
        "subscriptions": expected,
        "expected_subscriptions": expected,
        "subscriptions_ready": True,
        "sampling_interval_ms": 5_000,
        "updated_at": (NOW - timedelta(seconds=1)).isoformat(),
    }
    stream = stream_dir(root) / "_stream"
    stream.mkdir(parents=True, exist_ok=True)
    (stream / "health.json").write_text(json.dumps(health), encoding="utf-8")


def _setup(root, *, depth_contracts: float = 10.0):
    _write_spec(root)
    _write_funding(root)
    _write_micro(root, depth_contracts=depth_contracts)


def test_config_and_candidate_freeze_taker_only_semantics():
    config, config_hash = load_taker_admission_config()
    assert len(config_hash) == 64
    assert config["execution"]["entry_mode"] == "taker_market_or_ioc"
    assert config["execution"]["maker_allowed"] is False
    assert config["semantics"] == {
        "observation_only": True,
        "account_access": False,
        "order_entry": False,
        "live_order_allowed": False,
        "maker_allowed": False,
    }
    candidate = _candidate()
    tampered = {**candidate, "maker_allowed": True}
    with pytest.raises(CryptoTakerAdmissionError, match="maker|candidate_sha256"):
        evaluate_taker_admission(tampered, as_of=NOW)


@pytest.mark.parametrize("side", ["long", "short"])
def test_high_edge_can_only_shadow_admit_for_taker_ioc(tmp_path, side):
    _setup(tmp_path)
    result = evaluate_taker_admission(_candidate(side=side), root=tmp_path, as_of=NOW)
    assert result["kind"] == ADMISSION_KIND
    assert result["decision"] == "shadow_admit"
    assert result["reason_codes"] == []
    assert result["market"]["entry_mode"] == "taker_market_or_ioc"
    assert result["market"]["maker_allowed"] is False
    assert len(result["market"]["health_sha256"]) == 64
    assert result["semantics"]["live_order_allowed"] is False
    assert result["semantics"]["order_entry"] is False
    assert result["costs_bps"]["funding_directional_credit"] == 0.0
    assert result["gates"] == {
        **result["gates"],
        "net_edge_positive": True,
        "edge_over_cost": True,
        "funding_cap_stress": True,
    }
    body = dict(result)
    digest = body.pop("admission_sha256")
    from quantbox.core.hashing import sha256_payload

    assert digest == sha256_payload(body)


def test_low_edge_rejects_on_net_ratio_and_funding_stress(tmp_path):
    _setup(tmp_path)
    result = evaluate_taker_admission(
        _candidate(edge_bps=15.0), root=tmp_path, as_of=NOW
    )
    assert result["decision"] == "reject"
    assert set(result["reason_codes"]) == {
        "net_edge_not_positive",
        "edge_over_cost_below_minimum",
        "funding_cap_stress_not_survived",
    }
    assert result["costs_bps"]["base_net_edge"] < 0
    assert result["costs_bps"]["stress_net_edge"] < 0


def test_insufficient_top5_depth_rejects_instead_of_assuming_fill(tmp_path):
    _setup(tmp_path, depth_contracts=0.1)
    result = evaluate_taker_admission(
        _candidate(size=1.0), root=tmp_path, as_of=NOW
    )
    assert result["decision"] == "reject"
    assert result["reason_codes"] == ["current_depth_insufficient"]


def test_stale_health_and_overlapping_blind_window_reject(tmp_path):
    _setup(tmp_path)
    health_path = stream_dir(tmp_path) / "_stream" / "health.json"
    health = json.loads(health_path.read_text(encoding="utf-8"))
    health["updated_at"] = (NOW - timedelta(minutes=2)).isoformat()
    health_path.write_text(json.dumps(health), encoding="utf-8")
    stale = evaluate_taker_admission(_candidate(), root=tmp_path, as_of=NOW)
    assert stale["reason_codes"] == ["microstructure_unavailable"]
    assert "stale_health" in stale["detail"]

    health["updated_at"] = (NOW - timedelta(seconds=1)).isoformat()
    health_path.write_text(json.dumps(health), encoding="utf-8")
    blind = stream_dir(tmp_path) / "_stream" / "blind_windows.jsonl"
    blind.write_text(json.dumps({
        "started_at": (NOW - timedelta(minutes=10)).isoformat(),
        "ended_at": (NOW - timedelta(minutes=9)).isoformat(),
        "reason": "test_gap",
    }) + "\n", encoding="utf-8")
    blocked = evaluate_taker_admission(_candidate(), root=tmp_path, as_of=NOW)
    assert blocked["reason_codes"] == ["microstructure_unavailable"]
    assert "blind window overlaps" in blocked["detail"]


def test_spec_tampering_and_stale_funding_fail_closed(tmp_path):
    _setup(tmp_path)
    spec_path = perpetual.dataset_dir(tmp_path, "okx", INST) / "specs.jsonl"
    row = json.loads(spec_path.read_text(encoding="utf-8"))
    row["unified"]["taker"] = 0.0
    spec_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    tampered = evaluate_taker_admission(_candidate(), root=tmp_path, as_of=NOW)
    assert tampered["reason_codes"] == ["instrument_metadata_unavailable"]
    assert "hash mismatch" in tampered["detail"]

    other = tmp_path / "stale"
    _write_spec(other)
    _write_funding(other, captured_at=NOW - timedelta(hours=27))
    _write_micro(other)
    stale = evaluate_taker_admission(_candidate(), root=other, as_of=NOW)
    assert stale["reason_codes"] == ["funding_metadata_unavailable"]
    assert "stale" in stale["detail"]


def test_admission_artifact_is_immutable_and_idempotent(tmp_path):
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    _setup(data_root)
    result = evaluate_taker_admission(_candidate(), root=data_root, as_of=NOW)
    first = write_taker_admission_artifact(result, reports_root=reports_root)
    second = write_taker_admission_artifact(result, reports_root=reports_root)
    assert first == second
    stored = json.loads(first.read_text(encoding="utf-8"))
    assert stored["admission_sha256"] == result["admission_sha256"]

    changed = {**result, "decision": "reject"}
    from quantbox.core.hashing import sha256_payload

    unsigned = dict(changed)
    unsigned.pop("admission_sha256")
    changed["admission_sha256"] = sha256_payload(unsigned)
    with pytest.raises(CryptoTakerAdmissionError, match="collision"):
        write_taker_admission_artifact(changed, reports_root=reports_root)
