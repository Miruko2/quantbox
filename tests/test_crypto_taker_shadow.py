"""Read-only v3 taker shadow maturity and immutable-ledger tests."""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone

import pytest

from quantbox.core.hashing import sha256_payload
from quantbox.data.okx_microstructure import BUCKET_KIND, TRUST_MODE, stream_dir
from quantbox.market.crypto_taker_admission import (
    evaluate_taker_admission,
    seal_taker_candidate,
    write_taker_admission_artifact,
)
from quantbox.market.crypto_taker_shadow import (
    CryptoTakerShadowError,
    _execution_gate,
    build_taker_shadow_status,
    load_taker_shadow_config,
    write_taker_shadow_status,
)


NOW = datetime(2026, 8, 24, 12, tzinfo=timezone.utc)
DAY = date(2026, 8, 22)
INST_IDS = ("BTC-USDT-SWAP", "ETH-USDT-SWAP")


def _config(tmp_path, **quality_overrides):
    config, _, _ = load_taker_shadow_config()
    config["execution_evidence"] = {
        **config["execution_evidence"],
        "sampling_interval_ms": 60_000,
        **quality_overrides,
    }
    path = tmp_path / "shadow_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    return path


def _row(inst_id: str, bucket_ms: int, *, interval_ms: int = 60_000) -> dict:
    bid = [49_999.5, 10.0, 2]
    ask = [50_000.5, 10.0, 2]
    bids = [[bid[0] - level * 0.5, 10.0, 2] for level in range(5)]
    asks = [[ask[0] + level * 0.5, 10.0, 2] for level in range(5)]
    return {
        "schema_version": 1,
        "kind": BUCKET_KIND,
        "trust_mode": TRUST_MODE,
        "sampling_interval_ms": interval_ms,
        "inst_id": inst_id,
        "bucket_ms": bucket_ms,
        "bucket_time": datetime.fromtimestamp(
            bucket_ms / 1000, timezone.utc
        ).isoformat(),
        "source_first_ts_ms": bucket_ms + 100,
        "source_last_ts_ms": bucket_ms + 200,
        "raw_updates": 3,
        "bbo": {
            "updates": 1,
            "first": {"bid": bid, "ask": ask, "ts_ms": bucket_ms + 100},
            "last": {"bid": bid, "ask": ask, "ts_ms": bucket_ms + 100},
        },
        "books5": {
            "updates": 1,
            "ts_ms": bucket_ms + 150,
            "bids": bids,
            "asks": asks,
        },
        "trades": {
            "updates": 1,
            "buy_contracts": 1.0,
            "sell_contracts": 1.0,
        },
    }


def _write_day(root, inst_id: str, file_day: date, *, omit=()):
    start_ms = int(
        datetime.combine(file_day, datetime.min.time(), tzinfo=timezone.utc).timestamp()
        * 1000
    )
    omitted = set(omit)
    rows = [
        _row(inst_id, start_ms + minute * 60_000)
        for minute in range(1440)
        if minute not in omitted
    ]
    folder = stream_dir(root) / inst_id
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"micro_{file_day.strftime('%Y%m%d')}.jsonl"
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _candidate() -> dict:
    return seal_taker_candidate({
        "schema_version": 3,
        "kind": "crypto_taker_candidate_v3",
        "protocol_version": "crypto_taker_admission_v3",
        "candidate_id": "btc-shadow-ledger-v1",
        "inst_id": "BTC-USDT-SWAP",
        "side": "long",
        "order_size_contracts": 1.0,
        "holding_hours": 24.0,
        "expected_gross_edge_bps": 100.0,
        "research_evidence_sha256": "a" * 64,
        "edge_window_end": "2026-08-20T00:00:00Z",
        "registered_at": "2026-08-21T00:00:00Z",
        "execution_mode": "taker_market_or_ioc",
        "maker_allowed": False,
        "live_order_allowed": False,
    })


def test_production_config_freezes_public_taker_shadow_semantics():
    config, config_hash, admission_hash = load_taker_shadow_config()
    assert len(config_hash) == len(admission_hash) == 64
    assert config["execution_evidence"] == {
        "minimum_complete_utc_days": 90,
        "sampling_interval_ms": 5_000,
        "minimum_executable_bucket_coverage": 0.95,
        "edge_tolerance_intervals": 2,
        "maximum_gap_intervals": 5,
    }
    assert config["semantics"]["account_access"] is False
    assert config["semantics"]["demo_account_access"] is False
    assert config["semantics"]["order_entry"] is False
    assert config["semantics"]["maker_allowed"] is False
    assert config["semantics"]["promotion_allowed"] is False


def test_config_cannot_lower_the_ninety_day_gate(tmp_path):
    path = _config(tmp_path, minimum_complete_utc_days=89)
    with pytest.raises(CryptoTakerShadowError, match="below 90"):
        load_taker_shadow_config(path)


def test_empty_status_is_honest_and_self_hashed(tmp_path):
    status = build_taker_shadow_status(
        data_root=tmp_path / "data",
        reports_root=tmp_path / "reports",
        config_path=_config(tmp_path),
        now=NOW,
    )
    assert status["status"] == "not_started"
    assert status["execution_evidence"]["gate"]["complete_utc_days"] == 0
    assert status["execution_evidence"]["gate"]["remaining_complete_utc_days"] == 90
    assert status["shadow_admissions"]["artifacts"] == 0
    assert status["conclusion"] == {
        "execution_data_ready": False,
        "alpha_validated": False,
        "promotion_allowed": False,
        "demo_start_allowed": False,
        "order_entry_allowed": False,
    }
    body = dict(status)
    observed = body.pop("status_sha256")
    assert observed == sha256_payload(body)


def test_complete_day_requires_both_instruments_and_excludes_active_day(
    tmp_path, monkeypatch
):
    from quantbox.market import crypto_taker_shadow

    data_root = tmp_path / "data"
    config_path = _config(tmp_path)
    closed_paths = []
    for inst_id in INST_IDS:
        closed_paths.append(_write_day(data_root, inst_id, DAY))
        _write_day(data_root, inst_id, NOW.date(), omit=range(1, 1440))
    status = build_taker_shadow_status(
        data_root=data_root,
        reports_root=tmp_path / "reports",
        config_path=config_path,
        now=NOW,
    )

    evidence = status["execution_evidence"]
    assert evidence["source_file_count"] == 2
    assert evidence["calendar_days_since_first_file"] == 2
    assert evidence["gate"]["complete_utc_days"] == 1
    assert evidence["gate"]["first_complete_utc_day"] == DAY.isoformat()
    assert evidence["gate"]["remaining_complete_utc_days"] == 89
    assert all(item["complete_utc_days"] == 1 for item in evidence["per_instrument"].values())
    assert evidence["derived_index"]["authoritative"] is False
    audits = [row["audit"] for row in evidence["daily"] if row["utc_day"] == DAY.isoformat()]
    assert len(audits) == 2 and all(audit["complete"] for audit in audits)
    assert all(audit["executable_coverage"] == 1.0 for audit in audits)

    output = write_taker_shadow_status(status, reports_root=tmp_path / "reports")
    assert json.loads(output.read_text(encoding="utf-8")) == status

    full_audit = build_taker_shadow_status(
        data_root=data_root,
        reports_root=tmp_path / "reports",
        config_path=config_path,
        now=NOW,
        use_derived_index=False,
    )
    assert full_audit == status

    monkeypatch.setattr(
        crypto_taker_shadow,
        "_audit_execution_day",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("unchanged closed files must come from the derived index")
        ),
    )
    cached = build_taker_shadow_status(
        data_root=data_root,
        reports_root=tmp_path / "reports",
        config_path=config_path,
        now=NOW,
    )
    assert cached == status

    closed_paths[0].unlink()
    with pytest.raises(CryptoTakerShadowError, match="evidence disappeared"):
        build_taker_shadow_status(
            data_root=data_root,
            reports_root=tmp_path / "reports",
            config_path=config_path,
            now=NOW,
        )


def test_long_gap_or_blind_window_makes_the_day_incomplete(tmp_path):
    data_root = tmp_path / "data"
    _write_day(data_root, INST_IDS[0], DAY)
    _write_day(data_root, INST_IDS[1], DAY, omit=range(600, 611))
    blind = stream_dir(data_root) / "_stream" / "blind_windows.jsonl"
    blind.parent.mkdir(parents=True, exist_ok=True)
    blind.write_text(
        json.dumps({
            "started_at": "2026-08-22T03:00:00Z",
            "ended_at": "2026-08-22T03:10:00Z",
            "reason": "test_disconnect",
        }) + "\n",
        encoding="utf-8",
    )
    status = build_taker_shadow_status(
        data_root=data_root,
        reports_root=tmp_path / "reports",
        config_path=_config(tmp_path),
        now=NOW,
    )
    evidence = status["execution_evidence"]
    assert evidence["gate"]["complete_utc_days"] == 0
    audits = [row["audit"] for row in evidence["daily"] if row["utc_day"] == DAY.isoformat()]
    assert all(audit["checks"]["blind_windows"] is False for audit in audits)
    eth = next(audit for audit in audits if audit["inst_id"] == INST_IDS[1])
    assert eth["checks"]["maximum_gap"] is False
    assert eth["maximum_gap_seconds"] == 720.0


def test_new_blind_window_invalidates_quality_without_rescanning_daily_files(
    tmp_path, monkeypatch
):
    from quantbox.market import crypto_taker_shadow

    data_root = tmp_path / "data"
    config_path = _config(tmp_path)
    for inst_id in INST_IDS:
        _write_day(data_root, inst_id, DAY)
    first = build_taker_shadow_status(
        data_root=data_root,
        reports_root=tmp_path / "reports",
        config_path=config_path,
        now=NOW,
    )
    assert first["execution_evidence"]["gate"]["complete_utc_days"] == 1

    blind = stream_dir(data_root) / "_stream" / "blind_windows.jsonl"
    blind.parent.mkdir(parents=True, exist_ok=True)
    blind.write_text(
        json.dumps({
            "started_at": "2026-08-22T03:00:00Z",
            "ended_at": "2026-08-22T03:10:00Z",
            "reason": "late_recorded_disconnect",
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(
        crypto_taker_shadow,
        "_audit_execution_day",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("blind-window changes must not rescan unchanged daily files")
        ),
    )
    second = build_taker_shadow_status(
        data_root=data_root,
        reports_root=tmp_path / "reports",
        config_path=config_path,
        now=NOW,
    )
    evidence = second["execution_evidence"]
    assert evidence["gate"]["complete_utc_days"] == 0


def test_gate_reached_date_is_the_ninetieth_complete_day():
    days = [
        (date(2026, 1, 1) + timedelta(days=offset)).isoformat()
        for offset in range(91)
    ]
    gate = _execution_gate(days, 90)
    assert gate["passed"] is True
    assert gate["complete_utc_days"] == 91
    assert gate["gate_reached_on_utc_day"] == days[89]


def test_admission_ledger_is_verified_and_tampering_fails_closed(tmp_path):
    reports = tmp_path / "reports"
    result = evaluate_taker_admission(
        _candidate(),
        root=tmp_path / "missing_public_data",
        as_of=NOW,
    )
    assert result["decision"] == "reject"
    path = write_taker_admission_artifact(result, reports_root=reports)
    status = build_taker_shadow_status(
        data_root=tmp_path / "data",
        reports_root=reports,
        config_path=_config(tmp_path),
        now=NOW,
    )
    assert status["shadow_admissions"]["artifacts"] == 1
    assert status["shadow_admissions"]["unique_candidates"] == 1
    assert status["shadow_admissions"]["decisions"] == {
        "shadow_admit": 0,
        "reject": 1,
    }

    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["detail"] = "tampered"
    path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(CryptoTakerShadowError, match="hash mismatch"):
        build_taker_shadow_status(
            data_root=tmp_path / "data",
            reports_root=reports,
            config_path=_config(tmp_path),
            now=NOW,
        )
