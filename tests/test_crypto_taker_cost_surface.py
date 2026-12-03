"""Read-only taker cost surface tests; no account, maker, order or promotion path."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quantbox.data import perpetual
from quantbox.data.okx_microstructure import BUCKET_KIND, CHANNELS, TRUST_MODE, stream_dir
from quantbox.market.crypto_taker_cost_surface import (
    SURFACE_KIND,
    CryptoTakerCostSurfaceError,
    build_taker_cost_surface,
    parse_notional_grid,
    write_taker_cost_surface,
)


NOW = datetime(2026, 8, 24, 12, 0, 0, tzinfo=timezone.utc)
INST = "BTC-USDT-SWAP"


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


def _micro_row(
    bucket_ms: int,
    *,
    first_level_contracts: float = 10.0,
    step: float = 0.5,
) -> dict:
    bid = 49_999.5
    ask = 50_000.5
    bids = [[bid - level * step, first_level_contracts, 2] for level in range(5)]
    asks = [[ask + level * step, first_level_contracts, 2] for level in range(5)]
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
            "bid_depth_contracts": 5 * first_level_contracts,
            "ask_depth_contracts": 5 * first_level_contracts,
            "imbalance_top5": 0.0,
        },
        "trades": {
            "updates": 2,
            "buy_contracts": 2.0,
            "sell_contracts": 1.0,
            "price_min": bid,
            "price_max": ask,
        },
    }


def _write_micro(
    root,
    *,
    first_level_contracts: float = 10.0,
    step: float = 0.5,
    extra_closed_day: datetime | None = None,
):
    end_ms = int((NOW - timedelta(seconds=1)).timestamp() * 1000) // 5_000 * 5_000
    rows = [
        _micro_row(
            end_ms - offset * 5_000,
            first_level_contracts=first_level_contracts,
            step=step,
        )
        for offset in range(20, -1, -1)
    ]
    folder = stream_dir(root) / INST
    folder.mkdir(parents=True, exist_ok=True)
    day = NOW.strftime("%Y%m%d")
    (folder / f"micro_{day}.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    if extra_closed_day is not None:
        closed_ms = int(extra_closed_day.replace(hour=12).timestamp() * 1000) // 5_000 * 5_000
        closed_rows = [
            _micro_row(
                closed_ms - offset * 5_000,
                first_level_contracts=first_level_contracts,
                step=step,
            )
            for offset in range(5, -1, -1)
        ]
        stamp = extra_closed_day.strftime("%Y%m%d")
        (folder / f"micro_{stamp}.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in closed_rows),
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
        "last_error": None,
        "subscriptions": expected,
        "expected_subscriptions": expected,
        "updated_at": (NOW - timedelta(seconds=1)).isoformat(),
    }
    stream = stream_dir(root) / "_stream"
    stream.mkdir(parents=True, exist_ok=True)
    (stream / "health.json").write_text(json.dumps(health), encoding="utf-8")


def _setup(root, **kwargs):
    _write_spec(root)
    _write_funding(root)
    _write_micro(root, **kwargs)


def test_notional_grid_must_be_unique_and_ascending():
    assert parse_notional_grid(None)[0] == 50.0
    with pytest.raises(CryptoTakerCostSurfaceError, match="unique and ascending"):
        parse_notional_grid("100,50")
    with pytest.raises(CryptoTakerCostSurfaceError, match="positive"):
        parse_notional_grid("0")


def test_surface_is_observation_only_and_never_promotion_ready(tmp_path):
    _setup(tmp_path, extra_closed_day=NOW - timedelta(days=1))
    result = build_taker_cost_surface(
        root=tmp_path,
        as_of=NOW,
        inst_ids=[INST],
        notionals=(50.0, 100.0),
    )
    assert result["kind"] == SURFACE_KIND
    assert result["semantics"]["observation_only"] is True
    assert result["semantics"]["account_access"] is False
    assert result["semantics"]["order_entry"] is False
    assert result["semantics"]["maker_allowed"] is False
    assert result["semantics"]["eligible_for_promotion"] is False
    assert result["maturity"]["execution_data_ready"] is False
    assert result["maturity"]["eligible_for_promotion"] is False
    assert result["sample"]["complete_utc_day_count"] == 1
    assert result["sample"]["required_complete_utc_days"] == 90
    assert result["sample"]["includes_incomplete_utc_day"] is True
    from quantbox.core.hashing import sha256_payload

    body = dict(result)
    digest = body.pop("surface_sha256")
    assert digest == sha256_payload(body)


def test_thin_book_counts_unfillable_instead_of_assuming_a_fill(tmp_path):
    _setup(tmp_path, first_level_contracts=0.05, step=2.0)
    result = build_taker_cost_surface(
        root=tmp_path,
        as_of=NOW,
        inst_ids=[INST],
        notionals=(50.0, 500.0),
    )
    rows = {item["notional_usdt"]: item for item in result["instruments"][0]["notionals"]}
    small = rows[50.0]
    large = rows[500.0]
    assert small["status"] == "ok"
    assert small["unfillable_buy"] == 0
    assert small["buy_impact_bps"]["n"] > 0
    assert large["unfillable_buy"] == large["buckets_considered"]
    assert large["buy_impact_bps"]["n"] == 0
    assert large["all_in_conservative_round_trip_bps"] is None


def test_deeper_walk_costs_more_than_touching_the_bbo(tmp_path):
    _setup(tmp_path, first_level_contracts=0.05, step=5.0)
    result = build_taker_cost_surface(
        root=tmp_path,
        as_of=NOW,
        inst_ids=[INST],
        notionals=(50.0, 100.0),
    )
    rows = {item["notional_usdt"]: item for item in result["instruments"][0]["notionals"]}
    cheap = rows[50.0]["buy_impact_bps"]["p50"]
    dear = rows[100.0]["buy_impact_bps"]["p50"]
    assert cheap is not None and dear is not None
    assert dear > cheap


def test_all_in_uses_fee_funding_and_p99_not_a_fixed_cost(tmp_path):
    _setup(tmp_path)
    result = build_taker_cost_surface(
        root=tmp_path,
        as_of=NOW,
        inst_ids=[INST],
        notionals=(100.0,),
    )
    row = result["instruments"][0]["notionals"][0]
    funding = result["instruments"][0]["funding"]
    assert funding["status"] == "ok"
    assert funding["directional_credit_bps"] == 0.0
    expected = (
        10.0
        + row["buy_impact_bps"]["p99"]
        + row["sell_impact_bps"]["p99"]
        + funding["base_reserve_bps"]
        + 5.0
    )
    assert row["all_in_conservative_round_trip_bps"] == pytest.approx(expected)
    assert row["spread_bps"]["p50"] == pytest.approx(0.2)
    assert row["taker_imbalance"]["p50"] == pytest.approx((2.0 - 1.0) / 3.0)


def test_blind_window_buckets_are_excluded_not_interpolated(tmp_path):
    _setup(tmp_path)
    folder = stream_dir(tmp_path) / INST
    day = NOW.strftime("%Y%m%d")
    rows = [
        json.loads(line)
        for line in (folder / f"micro_{day}.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    victim = rows[len(rows) // 2]
    source = datetime.fromtimestamp(int(victim["source_last_ts_ms"]) / 1000, timezone.utc)
    blind = stream_dir(tmp_path) / "_stream" / "blind_windows.jsonl"
    blind.write_text(json.dumps({
        "started_at": (source - timedelta(seconds=1)).isoformat(),
        "ended_at": (source + timedelta(seconds=1)).isoformat(),
        "reason": "test_gap",
    }) + "\n", encoding="utf-8")
    result = build_taker_cost_surface(
        root=tmp_path,
        as_of=NOW,
        inst_ids=[INST],
        notionals=(100.0,),
    )
    inventory = result["instruments"][0]["inventory"]
    assert inventory["buckets_excluded_blind"] == 1
    assert inventory["buckets_used"] == len(rows) - 1


def test_above_shadow_cap_is_disclosed_not_clipped(tmp_path):
    _setup(tmp_path)
    result = build_taker_cost_surface(
        root=tmp_path,
        as_of=NOW,
        inst_ids=[INST],
        notionals=(100.0, 5000.0),
    )
    rows = {item["notional_usdt"]: item for item in result["instruments"][0]["notionals"]}
    assert rows[5000.0]["status"] == "above_shadow_notional_cap"
    assert rows[100.0]["status"] == "ok"


def test_surface_artifact_is_immutable_and_idempotent(tmp_path):
    data_root = tmp_path / "data"
    reports_root = tmp_path / "reports"
    _setup(data_root)
    result = build_taker_cost_surface(root=data_root, as_of=NOW, inst_ids=[INST], notionals=(100.0,))
    first = write_taker_cost_surface(result, reports_root=reports_root)
    second = write_taker_cost_surface(result, reports_root=reports_root)
    assert first == second
    stored = json.loads(first.read_text(encoding="utf-8"))
    assert stored["surface_sha256"] == result["surface_sha256"]

    changed = {**result, "lookback_days": 1}
    from quantbox.core.hashing import sha256_payload

    unsigned = dict(changed)
    unsigned.pop("surface_sha256")
    changed["surface_sha256"] = sha256_payload(unsigned)
    with pytest.raises(CryptoTakerCostSurfaceError, match="collision"):
        write_taker_cost_surface(changed, reports_root=reports_root)


def test_stale_spec_still_builds_a_disclosed_diagnostic_surface(tmp_path):
    _write_spec(tmp_path, captured_at=NOW - timedelta(days=43))
    _write_funding(tmp_path)
    _write_micro(tmp_path)
    result = build_taker_cost_surface(
        root=tmp_path,
        as_of=NOW,
        inst_ids=[INST],
        notionals=(100.0,),
    )
    item = result["instruments"][0]
    assert item["status"] == "ok"
    assert item["spec_freshness"] == "stale_last_content_change"
    assert item["spec_age_hours"] == pytest.approx(43 * 24, abs=0.1)
    assert item["notionals"][0]["buy_impact_bps"]["n"] > 0
    assert item["funding"]["status"] == "ok"


def test_missing_local_folder_names_the_expected_path(tmp_path):
    result = build_taker_cost_surface(
        root=tmp_path,
        as_of=NOW,
        inst_ids=[INST],
        notionals=(100.0,),
    )
    item = result["instruments"][0]
    assert item["status"] == "microstructure_unavailable"
    assert "missing microstructure folder" in item["detail"]
    assert Path(item["expected_path"]).parts[-2:] == ("microstructure_ws", INST)
    assert result["data_root"] == str(tmp_path)
    assert result["sample"]["instruments_ok"] == 0


def test_unknown_instrument_is_rejected_before_any_walk(tmp_path):
    _setup(tmp_path)
    with pytest.raises(CryptoTakerCostSurfaceError, match="not in admission universe"):
        build_taker_cost_surface(
            root=tmp_path,
            as_of=NOW,
            inst_ids=["SOL-USDT-SWAP"],
        )


# --- 2026-09-28 (schema v2): universe stream, streaming reads, active-day appends ----------

UNIVERSE = "microstructure_ws_universe"
ALT = "SOL-USDT-SWAP"


def _write_universe(root, inst_id: str = ALT) -> int:
    """A research-universe coin with its own spec/funding and 60 s buckets."""
    spec_market = {
        "symbol": f"{inst_id.split('-')[0]}/USDT:USDT",
        "id": inst_id,
        "base": inst_id.split("-")[0],
        "quote": "USDT",
        "settle": "USDT",
        "swap": True,
        "linear": True,
        "active": True,
        "contractSize": 1.0,
        "maker": 0.0002,
        "taker": 0.0005,
        "precision": {"amount": 0.01, "price": 0.01},
        "limits": {},
        "info": {
            "instType": "SWAP",
            "instId": inst_id,
            "instFamily": inst_id.removesuffix("-SWAP"),
            "uly": inst_id.removesuffix("-SWAP"),
            "baseCcy": inst_id.split("-")[0],
            "quoteCcy": "USDT",
            "settleCcy": "USDT",
            "ctVal": "1",
            "ctMult": "1",
            "ctValCcy": inst_id.split("-")[0],
            "listTime": str(int(datetime(2021, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)),
            "expTime": "",
            "lotSz": "0.01",
            "minSz": "0.01",
            "maxMktSz": "35000",
            "state": "live",
        },
    }
    folder = perpetual.dataset_dir(root, "okx", inst_id)
    folder.mkdir(parents=True, exist_ok=True)
    perpetual._append_spec_if_changed(
        folder / "specs.jsonl", spec_market, (NOW - timedelta(hours=1)).isoformat()
    )

    class _AltFunding(_FundingExchange):
        def publicGetPublicFundingRate(self, params):
            assert params == {"instId": inst_id}
            payload = _FundingExchange.publicGetPublicFundingRate(
                _FundingExchange(self.source_ms), {"instId": INST}
            )
            payload["data"][0]["instId"] = inst_id
            return payload

    snapshot = perpetual.fetch_okx_funding_regime(
        inst_id,
        exchange=_AltFunding(int((NOW - timedelta(hours=1)).timestamp() * 1000)),
        captured_at=(NOW - timedelta(hours=1)).isoformat(),
    )
    perpetual.persist_funding_regime(folder, snapshot)
    end_ms = int((NOW - timedelta(seconds=1)).timestamp() * 1000) // 60_000 * 60_000
    rows = []
    for offset in range(10, -1, -1):
        row = _micro_row(end_ms - offset * 60_000)
        row["inst_id"] = inst_id
        row["sampling_interval_ms"] = 60_000
        rows.append(row)
    micro = stream_dir(root, UNIVERSE) / inst_id
    micro.mkdir(parents=True, exist_ok=True)
    (micro / f"micro_{NOW.strftime('%Y%m%d')}.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8"
    )
    return len(rows)


def test_universe_stream_is_a_disclosed_diagnostic_never_admission_evidence(tmp_path):
    expected_rows = _write_universe(tmp_path)
    result = build_taker_cost_surface(
        root=tmp_path, as_of=NOW, inst_ids=[ALT], notionals=(100.0,), stream=UNIVERSE
    )
    assert result["schema_version"] == 2
    assert result["stream"] == UNIVERSE
    assert result["semantics"]["diagnostic_universe_not_admission_universe"] is True
    assert result["semantics"]["eligible_for_promotion"] is False
    assert result["sample"]["required_complete_utc_days"] is None
    item = result["instruments"][0]
    assert item["status"] == "ok"
    assert item["inventory"]["buckets_used"] == expected_rows
    assert item["notionals"][0]["buy_impact_bps"]["n"] == expected_rows
    assert not stream_dir(tmp_path).exists(), "the BTC/ETH evidence stream is never touched"


def test_universe_stream_accepts_only_research_admitted_coins(tmp_path):
    _write_universe(tmp_path)
    with pytest.raises(CryptoTakerCostSurfaceError, match="research-admitted"):
        build_taker_cost_surface(
            root=tmp_path, as_of=NOW, inst_ids=["ATOM-USDT-SWAP"], stream=UNIVERSE
        )
    with pytest.raises(CryptoTakerCostSurfaceError, match="stream"):
        build_taker_cost_surface(root=tmp_path, as_of=NOW, inst_ids=[INST], stream="../x")
    default = build_taker_cost_surface(root=tmp_path, as_of=NOW, inst_ids=[INST])
    assert default["semantics"]["diagnostic_universe_not_admission_universe"] is False
    assert default["sample"]["required_complete_utc_days"] == 90


def test_active_day_reads_a_consistent_prefix_while_the_collector_appends(tmp_path):
    from quantbox.market.crypto_taker_cost_surface import _iter_snapshot_lines

    path = tmp_path / "micro_20260824.jsonl"
    path.write_bytes(b'{"a": 1}\n{"b": 2}\n{"c": 3')  # last row is an append in flight
    lines = []
    for line in _iter_snapshot_lines(path, active=True, label="t"):
        lines.append(line)
        if len(lines) == 1:
            with path.open("ab") as handle:  # the collector appends mid-read
                handle.write(b'}\n{"d": 4}\n')
    assert lines == [b'{"a": 1}\n', b'{"b": 2}\n']

    closed = tmp_path / "micro_20260823.jsonl"
    closed.write_bytes(b'{"a": 1}\n{"b": 2}\n')
    with pytest.raises(CryptoTakerCostSurfaceError, match="changed while reading"):
        for _line in _iter_snapshot_lines(closed, active=False, label="t"):
            with closed.open("ab") as handle:
                handle.write(b'{"x": 9}\n')

    shrinking = tmp_path / "micro_20260825.jsonl"
    shrinking.write_bytes(b'{"a": 1}\n{"b": 2}\n')
    with pytest.raises(CryptoTakerCostSurfaceError, match="truncated or replaced"):
        for _line in _iter_snapshot_lines(shrinking, active=True, label="t"):
            shrinking.write_bytes(b"")


def test_active_day_rows_written_after_as_of_are_outside_the_surface_not_an_error(tmp_path):
    """A full-history run reads today's file ~45 s after ``as_of``; the collector has
    appended since.  v1 raised 'row time mismatch' and lost the instrument (seen on
    the server 2026-09-28).  Those rows are simply later than the surface."""
    _setup(tmp_path)
    folder = stream_dir(tmp_path) / INST
    path = folder / f"micro_{NOW.strftime('%Y%m%d')}.jsonl"
    before = len(path.read_text(encoding="utf-8").splitlines())
    start = int(NOW.timestamp() * 1000) // 5_000 * 5_000 + 5_000
    with path.open("a", encoding="utf-8") as handle:
        for index in range(3):
            handle.write(json.dumps(_micro_row(start + index * 5_000), sort_keys=True) + "\n")
    result = build_taker_cost_surface(root=tmp_path, as_of=NOW, inst_ids=[INST], notionals=(100.0,))
    item = result["instruments"][0]
    assert item["status"] == "ok"
    assert item["inventory"]["buckets_used"] == before
    assert item["inventory"]["active_day_rows_after_as_of"] == 3

    # A closed day may never contain a row later than as_of: that stays a hard error.
    closed_day = NOW - timedelta(days=1)
    closed = folder / f"micro_{closed_day.strftime('%Y%m%d')}.jsonl"
    future = _micro_row(int(closed_day.replace(hour=23, minute=0, second=0).timestamp() * 1000))
    future["source_last_ts_ms"] = int((NOW + timedelta(hours=1)).timestamp() * 1000)
    closed.write_text(json.dumps(future, sort_keys=True) + "\n", encoding="utf-8")
    broken = build_taker_cost_surface(root=tmp_path, as_of=NOW, inst_ids=[INST], notionals=(100.0,))
    assert broken["instruments"][0]["status"] == "microstructure_unavailable"
    assert "time mismatch" in broken["instruments"][0]["detail"]
