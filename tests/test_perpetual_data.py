"""C1-A 永续公共数据地基：全离线契约测试。"""

from __future__ import annotations

import json
import os

import pandas as pd
import pytest

from quantbox.data import perpetual
from quantbox.research.harness import data_fingerprint


HOUR = 3_600_000
T0 = int(pd.Timestamp("2026-01-01", tz="UTC").timestamp() * 1000)


class FakePerpExchange:
    rateLimit = 0

    def __init__(self, *, omit_first=False):
        self.omit_first = omit_first
        self.funding_regime = {
            "formulaType": "withRate",
            "fundingRate": "0.0001",
            "fundingTime": str(T0),
            "instId": "BTC-USDT-SWAP",
            "instType": "SWAP",
            "maxFundingRate": "0.00375",
            "method": "current_period",
            "minFundingRate": "-0.00375",
            "nextFundingRate": "",
            "nextFundingTime": str(T0 + 8 * HOUR),
            "prevFundingTime": str(T0 - 8 * HOUR),
            "settFundingRate": "0.0001",
            "settState": "settled",
            "ts": str(T0 + 4 * HOUR),
        }
        self.markets = {
            "BTC/USDT:USDT": {
                "symbol": "BTC/USDT:USDT",
                "id": "BTC-USDT-SWAP",
                "base": "BTC", "quote": "USDT", "settle": "USDT",
                "swap": True, "linear": True, "active": True,
                "contractSize": 0.01, "maker": 0.0002, "taker": 0.0005,
                "precision": {"amount": 0.01, "price": 0.1},
                "limits": {"amount": {"min": 0.01}},
                "info": {
                    "instType": "SWAP", "instId": "BTC-USDT-SWAP",
                    "instFamily": "BTC-USDT", "listTime": str(T0), "expTime": "",
                    "ctVal": "0.01", "ctValCcy": "BTC", "tickSz": "0.1",
                    "lotSz": "0.01", "minSz": "0.01", "state": "live",
                },
            }
        }

    def load_markets(self):
        return self.markets

    def _candles(self, since, offset=0.0):
        start = 1 if self.omit_first else 0
        rows = []
        for i in range(start, 4):
            close = 100.0 + i + offset
            rows.append([T0 + i * HOUR, close - 0.5, close + 1, close - 1, close, 10 + i])
        return [row for row in rows if row[0] >= since]

    def fetch_ohlcv(self, symbol, timeframe, since, limit):
        return self._candles(since, 0.2)[:limit]

    def fetch_mark_ohlcv(self, symbol, timeframe, since, limit):
        return self._candles(since, 0.1)[:limit]

    def fetch_index_ohlcv(self, symbol, timeframe, since, limit):
        return self._candles(since, 0.0)[:limit]

    def fetch_funding_rate_history(self, symbol, since, limit):
        start = 1 if self.omit_first else 0
        rows = [
            {"timestamp": T0 + i * HOUR + HOUR // 2, "fundingRate": 0.0001 * (i + 1)}
            for i in range(start, 4)
        ]
        return [row for row in rows if row["timestamp"] >= since][:limit]

    def publicGetPublicFundingRate(self, params):
        assert params == {"instId": "BTC-USDT-SWAP"}
        return {"code": "0", "data": [dict(self.funding_regime)], "msg": ""}


def _update(tmp_path, exchange=None, now_ms=None):
    return perpetual.update_perpetual_dataset(
        "BTC/USDT", "1h", "2026-01-01", exchange=exchange or FakePerpExchange(),
        root=tmp_path, max_pages=5, now_ms=now_ms or (T0 + 4 * HOUR + HOUR // 2),
    )


def test_update_builds_complete_resumable_dataset(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    first = _update(tmp_path)
    assert first["ready"] is True
    assert first["market_symbol"] == "BTC/USDT:USDT"
    assert first["rows"] == {"ohlcv": 4, "mark": 4, "index": 4, "funding": 4, "basis": 4}
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    for name in ("ohlcv_1h.parquet", "mark_1h.parquet", "index_1h.parquet",
                 "funding.parquet", "basis_1h.parquet", "specs.jsonl", "costs.json",
                 "funding_regime_current.json", "funding_regimes.jsonl",
                 "manifest_1h.json", "quality_1h.json"):
        assert (folder / name).exists(), name
    assert first["execution_metadata_ready"] is True
    assert first["funding_regime"]["settlement_interval_hours"] == 8.0
    specs = [json.loads(line) for line in (folder / "specs.jsonl").read_text().splitlines()]
    assert specs[-1]["lifecycle"] == {
        "allows_taker_entry": True,
        "delisting_announced": False,
        "expires_at": None,
        "listed_at": pd.Timestamp(T0, unit="ms", tz="UTC").isoformat(),
        "order_entry_mode": "taker_and_limit",
        "source": "okx_public_instruments",
        "state": "live",
    }

    fingerprint_before = data_fingerprint(
        "crypto_strategy", {"timeframe": "1h"}, root=tmp_path
    )["data_hash"]
    second = _update(tmp_path, now_ms=T0 + 4 * HOUR + HOUR // 2 + 1000)
    assert second["rows"] == first["rows"]
    assert second["spec_history_count"] == 1
    fingerprint_after = data_fingerprint(
        "crypto_strategy", {"timeframe": "1h"}, root=tmp_path
    )["data_hash"]
    assert fingerprint_after == fingerprint_before, "只刷新manifest时间不得改变研究数据指纹"


def test_funding_regime_history_appends_only_on_semantic_change(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    exchange = FakePerpExchange()
    first = _update(tmp_path, exchange=exchange)
    second = _update(tmp_path, exchange=exchange, now_ms=T0 + 5 * HOUR)
    assert first["funding_regime_history_count"] == 1
    assert second["funding_regime_history_count"] == 1

    exchange.funding_regime.update({
        "fundingTime": str(T0 + 4 * HOUR),
        "nextFundingTime": str(T0 + 8 * HOUR),
        "minFundingRate": "-0.002",
        "maxFundingRate": "0.002",
        "ts": str(T0 + 5 * HOUR),
    })
    changed = _update(tmp_path, exchange=exchange, now_ms=T0 + 5 * HOUR)
    assert changed["funding_regime_history_count"] == 2
    assert changed["funding_regime"]["settlement_interval_hours"] == 4.0
    current = perpetual.load_current_funding_regime(
        "BTC/USDT", root=tmp_path,
        now=pd.Timestamp(T0 + 5 * HOUR, unit="ms", tz="UTC"),
        max_age=pd.Timedelta(minutes=1).to_pytimedelta(),
    )
    assert current["regime_sha256"] == changed["funding_regime"]["regime_sha256"]


def test_funding_regime_failure_isolated_from_historical_corpus(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    exchange = FakePerpExchange()
    exchange.funding_regime["nextFundingTime"] = exchange.funding_regime["fundingTime"]
    result = _update(tmp_path, exchange=exchange)
    assert result["ready"] is True
    assert result["execution_metadata_ready"] is False
    assert "nextFundingTime" in result["metadata_errors"]["funding_regime"]
    assert result["funding_regime"] is None


def test_current_funding_regime_rejects_tampering(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    path = (
        tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
        / "funding_regime_current.json"
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["settlement_interval_hours"] = 1.0
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(perpetual.FundingRegimeError, match="hash mismatch"):
        perpetual.load_current_funding_regime("BTC/USDT", root=tmp_path)


def test_post_only_lifecycle_disallows_taker_entry():
    exchange = FakePerpExchange()
    info = exchange.markets["BTC/USDT:USDT"]["info"]
    info["state"] = "post_only"
    lifecycle = perpetual._spec_payload(
        exchange.markets["BTC/USDT:USDT"]
    )["lifecycle"]
    assert lifecycle["order_entry_mode"] == "post_only_only"
    assert lifecycle["allows_taker_entry"] is False


def test_current_funding_regime_rejects_stale_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path, now_ms=T0 + 4 * HOUR)
    with pytest.raises(perpetual.FundingRegimeError, match="snapshot stale"):
        perpetual.load_current_funding_regime(
            "BTC/USDT",
            root=tmp_path,
            now=pd.Timestamp(T0 + 5 * HOUR, unit="ms", tz="UTC"),
            max_age=pd.Timedelta(minutes=15).to_pytimedelta(),
        )


def test_fingerprint_changes_when_perpetual_content_changes(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    before = data_fingerprint("crypto_strategy", {"timeframe": "1h"}, root=tmp_path)
    path = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "mark_1h.parquet"
    frame = pd.read_parquet(path)
    frame.loc[frame.index[0], "close"] += 0.01
    frame.to_parquet(path)
    after = data_fingerprint("crypto_strategy", {"timeframe": "1h"}, root=tmp_path)
    assert before["data_hash"] != after["data_hash"]
    assert before["components"]["perpetual"]["data_hash"] != after["components"]["perpetual"]["data_hash"]


def test_existing_only_refuses_to_create_missing_symbol(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    try:
        perpetual.update_perpetual_dataset(
            "BTC/USDT", "1h", "2026-01-01",
            exchange=FakePerpExchange(), root=tmp_path, max_pages=5,
            now_ms=T0 + 4 * HOUR + HOUR // 2, existing_only=True,
        )
    except FileNotFoundError as exc:
        assert "existing-only" in str(exc)
    else:
        raise AssertionError("existing-only must refuse an unseeded folder")
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    assert not folder.exists()


def test_existing_only_refreshes_seeded_symbol(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    first = _update(tmp_path)
    again = perpetual.update_perpetual_dataset(
        "BTC/USDT", "1h", "2026-01-01",
        exchange=FakePerpExchange(), root=tmp_path, max_pages=5,
        now_ms=T0 + 4 * HOUR + HOUR // 2, existing_only=True,
    )
    assert again["ready"] is True
    assert again["rows"] == first["rows"]


def test_earlier_requested_start_backfills_existing_short_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    short = perpetual.update_perpetual_dataset(
        "BTC/USDT", "1h", pd.Timestamp(T0 + HOUR, unit="ms", tz="UTC"),
        exchange=FakePerpExchange(), root=tmp_path, max_pages=5,
        now_ms=T0 + 4 * HOUR + HOUR // 2,
    )
    assert short["rows"]["ohlcv"] == 3
    full = _update(tmp_path)
    assert full["ready"] is True
    assert full["rows"]["ohlcv"] == 4
    assert full["rows"]["funding"] == 4
    assert full["quality"]["coverage"]["ohlcv"]["start_ok"] is True


def test_missing_requested_history_is_not_ready(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    result = _update(tmp_path, exchange=FakePerpExchange(omit_first=True))
    assert result["ready"] is False
    assert result["quality"]["coverage"]["ohlcv"]["start_ok"] is False
    cached = perpetual.audit_cached_dataset(result["folder"], "1h")
    assert cached["passed"] is False
    assert cached["manifest_ready"] is False


def test_gap_and_duplicate_audit_fail_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    mark_path = folder / "mark_1h.parquet"
    mark = pd.read_parquet(mark_path)
    mark = mark.drop(mark.index[1])
    mark.to_parquet(mark_path)
    report = perpetual.audit_dataset(folder, "1h")
    assert report["passed"] is False
    assert report["checks"]["mark"]["gaps"] == 1


def test_funding_gap_over_24h_fails_audit(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    funding_path = folder / "funding.parquet"
    funding = pd.read_parquet(funding_path)
    funding.index = pd.DatetimeIndex([funding.index[0], funding.index[1], funding.index[2], funding.index[2] + pd.Timedelta(hours=30)])
    funding.to_parquet(funding_path)
    report = perpetual.audit_dataset(folder, "1h")
    assert report["passed"] is False
    assert report["checks"]["funding"]["gaps_over_24h"] == 1
    assert report["checks"]["funding"]["known_gaps_allowlisted"] == 0


def test_register_known_funding_gap_allowlists_exact_hole(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    funding_path = folder / "funding.parquet"
    funding = pd.read_parquet(funding_path)
    # 制造一个精确空洞：保留首尾，删掉中间使跨度>24h
    keep = funding.iloc[[0, -1]].copy()
    keep.index = pd.DatetimeIndex([funding.index[0], funding.index[0] + pd.Timedelta(hours=48)])
    keep.to_parquet(funding_path)
    after = str(keep.index[0])
    before = str(keep.index[1])
    bad = perpetual.audit_dataset(folder, "1h")
    assert bad["checks"]["funding"]["passed"] is False
    result = perpetual.register_funding_known_gap(
        "BTC/USDT", after=after, before=before,
        reason="unit_test_synthetic_gap",
        source_url="https://www.okx.com/cdn/okex/traderecords/swaprate/daily/",
        root=tmp_path,
    )
    assert result["ready"] is True
    assert result["gap"]["hours"] == 48.0
    report = perpetual.audit_dataset(folder, "1h")
    assert report["checks"]["funding"]["passed"] is True
    assert report["checks"]["funding"]["gaps_over_24h"] == 0
    assert report["checks"]["funding"]["known_gaps_allowlisted"] == 1
    fp = data_fingerprint("crypto_strategy", {"timeframe": "1h"}, root=tmp_path)
    assert (folder / "funding_known_gaps.json").exists()
    # _update 产出7个研究文件；登记空洞后再加 funding_known_gaps.json -> 8
    assert fp["components"]["perpetual"]["n_files"] == 8
    # 未登记的另一处空洞仍失败
    idx = pd.DatetimeIndex([keep.index[0], keep.index[1], keep.index[1] + pd.Timedelta(hours=50)])
    frame = pd.DataFrame({"rate": [0.0001, 0.0002, 0.0003], "source": "x"}, index=idx)
    frame.to_parquet(funding_path)
    report2 = perpetual.audit_dataset(folder, "1h")
    assert report2["checks"]["funding"]["passed"] is False
    assert report2["checks"]["funding"]["gaps_over_24h"] == 1
    assert report2["checks"]["funding"]["known_gaps_allowlisted"] == 1


def test_salvage_gap_right_edge_appends_row_and_retargets(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    folder = tmp_path / "crypto_perp" / "okx" / "ATOM-USDT-SWAP"
    idx = pd.DatetimeIndex(["2025-09-07 16:00:00", "2026-05-18 16:00:00"])
    perpetual._atomic_write_parquet(
        folder / "funding.parquet",
        pd.DataFrame({"rate": [0.0001, 0.0002], "source": "x"}, index=idx),
    )
    perpetual.register_funding_known_gap(
        "ATOM/USDT",
        after="2025-09-07 16:00:00",
        before="2026-05-18 16:00:00",
        reason="old_api_boundary",
        source_url="https://www.okx.com/api/v5/public/funding-rate-history",
        root=tmp_path,
    )
    new_ms = int(pd.Timestamp("2026-05-18 08:00:00", tz="UTC").value // 1_000_000)

    def fake_fetch(url, params):
        return {"code": "0", "data": [{"fundingTime": str(new_ms), "fundingRate": "0.00015"}]}

    out = perpetual.salvage_gap_right_edge(
        "ATOM/USDT",
        new_before="2026-05-18 08:00:00",
        reason="api_lookback_boundary_drift_20260819",
        source_url="https://www.okx.com/api/v5/public/funding-rate-history",
        fetch_json=fake_fetch,
        root=tmp_path,
        sleep_s=0,
    )
    assert str(out["gap"]["before"]).startswith("2026-05-18 08:00")
    frame = pd.read_parquet(folder / "funding.parquet")
    assert pd.Timestamp("2026-05-18 08:00:00") in frame.index
    gaps = json.loads((folder / "funding_known_gaps.json").read_text(encoding="utf-8"))["gaps"]
    assert len(gaps) == 1
    assert str(gaps[0]["before"]).startswith("2026-05-18 08:00")


def test_salvage_paginates_when_right_edge_page_is_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    folder = tmp_path / "crypto_perp" / "okx" / "ATOM-USDT-SWAP"
    idx = pd.DatetimeIndex(["2025-09-07 16:00:00", "2026-05-18 16:00:00"])
    perpetual._atomic_write_parquet(
        folder / "funding.parquet",
        pd.DataFrame({"rate": [0.0001, 0.0002], "source": "x"}, index=idx),
    )
    perpetual.register_funding_known_gap(
        "ATOM/USDT",
        after="2025-09-07 16:00:00",
        before="2026-05-18 16:00:00",
        reason="old_api_boundary",
        source_url="https://www.okx.com/api/v5/public/funding-rate-history",
        root=tmp_path,
    )
    new_ms = int(pd.Timestamp("2026-05-18 08:00:00", tz="UTC").value // 1_000_000)
    later_ms = int(pd.Timestamp("2026-06-01 00:00:00", tz="UTC").value // 1_000_000)
    calls: list[dict] = []

    def fake_fetch(url, params):
        calls.append(params)
        if params.get("after"):
            return {"code": "0", "data": []}
        return {"code": "0", "data": [
            {"fundingTime": str(later_ms), "fundingRate": "0.00011"},
            {"fundingTime": str(new_ms), "fundingRate": "0.00015"},
        ]}

    out = perpetual.salvage_gap_right_edge(
        "ATOM/USDT",
        new_before="2026-05-18 08:00:00",
        reason="api_lookback_boundary_drift_20260819",
        source_url="https://www.okx.com/api/v5/public/funding-rate-history",
        fetch_json=fake_fetch,
        root=tmp_path,
        sleep_s=0,
    )
    assert str(out["gap"]["before"]).startswith("2026-05-18 08:00")
    assert any("after" not in c for c in calls)


def test_cost_snapshot_is_explicit_and_conservative_across_symbols(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    cost = perpetual.load_cost_snapshot(["BTC/USDT"], root=tmp_path, role="taker", stress=2.0)
    assert cost["commission_rate"] == 0.001
    assert cost["slippage_bps"] == 10.0
    assert cost["funding_multiplier"] == 2.0
    raw = json.loads((tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "costs.json").read_text())
    assert raw["source"].endswith("not_account_fee_tier")


def test_import_funding_archive_requires_provenance_and_official_overlap(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    archive_path = tmp_path / "okx_funding.csv"
    pd.DataFrame({
        "timestamp": [T0 + i * HOUR + HOUR // 2 for i in range(4)],
        "fundingRate": [0.0001 * (i + 1) for i in range(4)],
    }).to_csv(archive_path, index=False)
    result = perpetual.import_funding_archive(
        archive_path, "BTC/USDT", source_name="vendor-test",
        source_url="https://example.test/okx-funding", root=tmp_path, min_overlap=3,
    )
    assert result["ready"] is True
    assert result["provenance"]["overlap_rows"] == 4
    provenance = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "funding_provenance.json"
    assert provenance.exists()
    fp = data_fingerprint("crypto_strategy", {"timeframe": "1h"}, root=tmp_path)
    assert fp["components"]["perpetual"]["n_files"] == 8


def test_import_funding_archive_rejects_wrong_rate_or_unit(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    funding_path = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "funding.parquet"
    before = funding_path.read_bytes()
    archive_path = tmp_path / "wrong.csv"
    pd.DataFrame({
        "timestamp": [T0 + i * HOUR + HOUR // 2 for i in range(4)],
        "fundingRate": [1.0, 2.0, 3.0, 4.0],
    }).to_csv(archive_path, index=False)
    try:
        perpetual.import_funding_archive(
            archive_path, "BTC/USDT", source_name="wrong-vendor",
            source_url="https://example.test/wrong", root=tmp_path, min_overlap=3,
        )
    except ValueError as exc:
        assert "单位错误" in str(exc) or "重叠资金费不一致" in str(exc)
    else:
        raise AssertionError("错误单位/费率必须被近期官方重叠区拒绝")
    assert funding_path.read_bytes() == before


def test_import_funding_archive_rejects_secret_bearing_source_url(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    archive_path = tmp_path / "ok.csv"
    pd.DataFrame({
        "timestamp": [T0 + i * HOUR + HOUR // 2 for i in range(4)],
        "fundingRate": [0.0001 * (i + 1) for i in range(4)],
    }).to_csv(archive_path, index=False)
    try:
        perpetual.import_funding_archive(
            archive_path, "BTC/USDT", source_name="vendor",
            source_url="https://example.test/archive?api_key=secret", root=tmp_path,
        )
    except ValueError as exc:
        assert "查询参数" in str(exc)
    else:
        raise AssertionError("带token风险的来源URL必须拒绝")


def _fake_cdn_zip(rows: list[tuple[float, float, int]], *, with_header: bool = True) -> bytes:
    import io
    import zipfile

    lines = []
    if with_header:
        lines.append("contract_type,funding_rate,real_funding_rate,funding_time")
    for predicted, real, ts in rows:
        lines.append(f"SWAP,{predicted},{real},{ts}")
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as handle:
        handle.writestr("BTC-USDT-SWAP-swaprate-2024-01-15.csv", payload)
    return buf.getvalue()


def test_parse_okx_cdn_swaprate_uses_real_not_predicted():
    data = _fake_cdn_zip([
        (0.0002, 0.0001, T0 + HOUR // 2),
        (0.0003, 0.00011, T0 + HOUR + HOUR // 2),
    ])
    frame = perpetual.parse_okx_cdn_swaprate_zip(data)
    assert list(frame["real_funding_rate"]) == [0.0001, 0.00011]
    assert list(frame["funding_rate"]) == [0.0002, 0.0003]


def test_parse_okx_cdn_allows_null_predicted_rate():
    data = _fake_cdn_zip([
        ("null", 0.0001, T0 + HOUR // 2),
        ("null", 0.00011, T0 + HOUR + HOUR // 2),
    ])
    frame = perpetual.parse_okx_cdn_swaprate_zip(data)
    assert list(frame["real_funding_rate"]) == [0.0001, 0.00011]
    assert frame["funding_rate"].isna().all()


def test_parse_okx_cdn_dedupes_same_real_duplicate_timestamps():
    data = _fake_cdn_zip([
        (-0.0004, 0.000045, T0 + HOUR // 2),
        (0.0001, 0.000045, T0 + HOUR // 2),  # 同真实费率重复戳
        (0.0002, 0.00003, T0 + HOUR + HOUR // 2),
    ])
    frame = perpetual.parse_okx_cdn_swaprate_zip(data)
    assert len(frame) == 2
    assert float(frame.loc[frame["funding_time"] == T0 + HOUR // 2, "real_funding_rate"].iloc[0]) == 0.000045


def test_parse_okx_cdn_rejects_duplicate_timestamp_with_conflicting_real():
    data = _fake_cdn_zip([
        (0.0002, 0.000045, T0 + HOUR // 2),
        (0.0001, 0.000099, T0 + HOUR // 2),
    ])
    try:
        perpetual.parse_okx_cdn_swaprate_zip(data)
    except ValueError as exc:
        assert "真实费率不一致" in str(exc)
    else:
        raise AssertionError("冲突真实费率必须拒绝")


def test_fetch_and_import_okx_cdn_funding_without_overlap_gate(monkeypatch, tmp_path):
    from urllib.error import HTTPError

    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    # CDN历史在官方假数据之前，确保无时间重叠也能导入
    day = pd.Timestamp("2024-01-15", tz="UTC").date()
    ts0 = int(pd.Timestamp("2024-01-15 00:00:00", tz="UTC").timestamp() * 1000)
    zips = {
        perpetual.okx_cdn_swaprate_url("BTC-USDT-SWAP", day): _fake_cdn_zip([
            (0.0002, 0.00015, ts0),
            (0.00021, 0.00016, ts0 + 8 * HOUR),
            (0.00022, 0.00017, ts0 + 16 * HOUR),
        ]),
    }

    def fake_get(url: str) -> bytes:
        if url not in zips:
            raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)
        return zips[url]

    report = perpetual.fetch_okx_cdn_funding(
        "BTC/USDT", start="2024-01-15", end="2024-01-15",
        root=tmp_path, http_get=fake_get, max_workers=2,
    )
    assert report["days_present"] == 1
    assert report["rows"] == 3
    assert report["trust_mode"] == "okx_official_cdn"
    archive = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "funding_cdn_archive.parquet"
    assert archive.exists()

    result = perpetual.import_okx_cdn_funding("BTC/USDT", root=tmp_path)
    assert result["provenance"]["trust_mode"] == "okx_official_cdn"
    assert result["provenance"]["min_overlap_required"] == 0
    assert result["provenance"]["overlap_rows"] == 0
    funding = pd.read_parquet(tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "funding.parquet")
    assert len(funding) == 7  # 4 official fake + 3 CDN
    assert 0.00015 in set(funding["rate"].round(8))


def test_import_okx_cdn_rejects_non_allowlisted_url(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    archive = folder / "funding_cdn_archive.csv"
    pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-15"], utc=True).tz_localize(None),
        "fundingRate": [0.0001],
    }).to_csv(archive, index=False)
    try:
        perpetual.import_okx_cdn_funding(
            "BTC/USDT", archive_path=archive, root=tmp_path,
            source_url="https://evil.example/okx-funding",
        )
    except ValueError as exc:
        assert "白名单" in str(exc) or "swaprate" in str(exc)
    else:
        raise AssertionError("非官方CDN URL必须拒绝")


def test_import_okx_cdn_rejects_predicted_column_mismatch_on_overlap(monkeypatch, tmp_path):
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    _update(tmp_path)
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    official = pd.read_parquet(folder / "funding.parquet")
    # 与官方重叠但数值不同（仍在5%单位闸内），必须被1e-12挡住
    bad = pd.DataFrame({
        "timestamp": official.index[:3],
        "fundingRate": [float(official["rate"].iloc[i]) + 1e-6 for i in range(3)],
    })
    archive = folder / "funding_cdn_archive.csv"
    bad.to_csv(archive, index=False)
    before = (folder / "funding.parquet").read_bytes()
    try:
        perpetual.import_okx_cdn_funding(
            "BTC/USDT", archive_path=archive, root=tmp_path,
            source_url=perpetual.OKX_CDN_SWAPRATE_PREFIXES[0],
        )
    except ValueError as exc:
        assert "重叠不一致" in str(exc)
    else:
        raise AssertionError("重叠不一致必须拒绝")
    assert (folder / "funding.parquet").read_bytes() == before


def test_resolve_swap_market_rejects_non_unique_mapping():
    ex = FakePerpExchange()
    duplicate = dict(ex.markets["BTC/USDT:USDT"])
    duplicate["id"] = "BTC-USDT-SWAP-2"
    duplicate["symbol"] = "BTC/USDT:USDT-2"
    ex.markets[duplicate["symbol"]] = duplicate
    try:
        perpetual.resolve_swap_market(ex, "BTC/USDT")
    except ValueError as exc:
        assert "无法唯一映射" in str(exc)
    else:
        raise AssertionError("映射歧义必须fail-closed")


def test_fetch_candle_pages_probes_past_prelisting_empty_first_page():
    """since 早于标的首根 K 线时，首页返回空，必须向前探测找到首根可用 K 线，
    而不是直接放弃返回 0 行。模拟 SOL/USDT 场景：instrument listTime 早于
    实际首根 OHLCV。"""
    # 首根 K 线在 LISTING_T0 + 10 天；since 早于它 10 天。
    listing_t0 = int(pd.Timestamp("2021-01-01", tz="UTC").timestamp() * 1000)
    first_candle_t = listing_t0 + 10 * 24 * HOUR  # 10 天后才有第一根
    now_ms = first_candle_t + 5 * 24 * HOUR  # now 在首根之后 5 天

    def fake_method(symbol, timeframe, since, limit):
        # 只返回 >= first_candle_t 的 K 线；since 早于它时返回空（模拟 OKX 行为）
        rows = []
        for i in range(4):
            ts = first_candle_t + i * HOUR
            if ts >= since:
                rows.append([ts, 100.0, 101.0, 99.0, 100.5, 10.0])
        return rows[:limit]

    frame = perpetual._fetch_candle_pages(
        fake_method, "SOL/USDT:USDT", "1h", listing_t0,
        max_pages=50, limit=300, rate_limit_ms=0, include_volume=True, now_ms=now_ms,
    )
    assert not frame.empty, "since 早于首根K线时必须向前探测找到数据，不能返回空"
    assert len(frame) == 4
    # 首根必须是真实的第一根 K 线，不是探测过程中的假数据
    assert frame.index[0] == pd.Timestamp(first_candle_t, unit="ms")


def test_fetch_candle_pages_returns_empty_when_truly_no_data():
    """标的真的没有任何 K 线时（探测也找不到），返回空 DataFrame 而非死循环。"""
    now_ms = int(pd.Timestamp("2026-06-01", tz="UTC").timestamp() * 1000)
    since_ms = int(pd.Timestamp("2021-01-01", tz="UTC").timestamp() * 1000)

    def always_empty(symbol, timeframe, since, limit):
        return []

    frame = perpetual._fetch_candle_pages(
        always_empty, "FAKE/USDT:USDT", "1h", since_ms,
        max_pages=50, limit=300, rate_limit_ms=0, include_volume=True, now_ms=now_ms,
    )
    assert frame.empty, "真的无数据时必须返回空，不能死循环或伪造数据"


def test_fetch_candle_pages_no_probe_when_since_close_to_now():
    """since 距 now 不足探测阈值（7天）时，首页空就直接放弃，不做上市前探测。"""
    now_ms = int(pd.Timestamp("2026-06-10", tz="UTC").timestamp() * 1000)
    since_ms = now_ms - 3 * 24 * HOUR  # 只差 3 天，小于 7 天阈值

    call_count = {"n": 0}

    def empty_near_now(symbol, timeframe, since, limit):
        call_count["n"] += 1
        return []

    frame = perpetual._fetch_candle_pages(
        empty_near_now, "BTC/USDT:USDT", "1h", since_ms,
        max_pages=50, limit=300, rate_limit_ms=0, include_volume=True, now_ms=now_ms,
    )
    assert frame.empty
    # since 距 now 不足 7 天，不触发探测：只调用一次（首页），不指数步进
    assert call_count["n"] == 1, f"近 now 不应探测，只调用1次，实际 {call_count['n']}"


def test_atomic_write_stages_next_to_target_not_under_data_dir(tmp_path, monkeypatch):
    """原子写的临时文件必须落在**目标目录**，不能钉在 DATA_DIR/_tmp。

    2026-08-20 生产事故的回归测试：原实现让"写 reports/ 下的制品"依赖"data/ 可写"，
    而 `quantbox-market-brief.service` 刻意不给 data/ 写权限（只读诊断不得改语料），
    结果简报自上线起每天 `OSError: [Errno 30] Read-only file system` 退出 1，
    一份制品都没产出，而 timer 一直显示 enabled+active。

    这里把 DATA_DIR 指到一个**文件**上：任何"在 DATA_DIR 下建临时目录"的写法都会
    立刻 NotADirectoryError/FileExistsError，而同目录暂存不受影响。
    """
    sentinel = tmp_path / "data_dir_is_actually_a_file"
    sentinel.write_text("not a directory", encoding="utf-8")
    monkeypatch.setattr(perpetual, "DATA_DIR", sentinel)

    reports = tmp_path / "reports" / "crypto_market_structure"
    json_target = reports / "brief_20260819.json"
    perpetual._atomic_write_json(json_target, {"as_of": "2026-08-19", "n": 1})
    assert json.loads(json_target.read_text(encoding="utf-8"))["n"] == 1

    frame = pd.DataFrame({"rate": [0.0001, 0.0002]},
                         index=pd.date_range("2026-08-18", periods=2, freq="8h"))
    parquet_target = reports / "sample.parquet"
    perpetual._atomic_write_parquet(parquet_target, frame)
    assert len(pd.read_parquet(parquet_target)) == 2

    # 不留临时文件，也不在别处建暂存目录
    assert not list(tmp_path.rglob("*.tmp"))
    assert sentinel.is_file(), "DATA_DIR 那个文件不该被当成目录去创建内容"


def test_atomic_write_temp_name_is_hidden_and_process_scoped(tmp_path):
    """临时名带 pid（简报与续采可能同时跑）且前导点（避开 brief_*/*.parquet 的 glob）。"""
    target = tmp_path / "reports" / "brief_20260819.json"
    staging = perpetual._staging_path(target)
    assert staging.parent == target.parent
    assert staging.name.startswith(".")
    assert str(os.getpid()) in staging.name
    assert not staging.match("brief_*.json")
    assert not staging.match("*.parquet")


class LateListedExchange(FakePerpExchange):
    """上市时间晚于请求 since 的币：请求 since 之前的窗口一律返回空。

    复现 2026-08-20 的生产停滞：unit 用 `--since 2021-01-01`，而 ARB(2023-03-23)
    / HYPE(2025-02-21) 这类币的语料起点必然晚于它。修复前每晚都判定"首端有缺口"，
    把游标退回 since、在早已存在的历史上烧完页预算，尾端永不刷新。
    """

    LIST_MS = T0 + 2 * HOUR  # 语料与真实上市都从这里开始

    def __init__(self):
        super().__init__()
        market = self.markets["BTC/USDT:USDT"]
        market["info"] = {**market["info"], "listTime": str(self.LIST_MS)}
        self.pre_listing_calls = 0

    def _candles(self, since, offset=0.0):
        if since < self.LIST_MS:
            self.pre_listing_calls += 1
            return []  # 上市前一律空，探针也只能找回 LIST_MS
        rows = [
            [self.LIST_MS + i * HOUR, 100.0 + i + offset - 0.5, 100.0 + i + offset + 1,
             100.0 + i + offset - 1, 100.0 + i + offset, 10 + i]
            for i in range(0, 6)
        ]
        return [row for row in rows if row[0] >= since]

    def fetch_funding_rate_history(self, symbol, since, limit):
        rows = [
            {"timestamp": self.LIST_MS + i * HOUR + HOUR // 2, "fundingRate": 0.0001}
            for i in range(0, 6)
        ]
        return [row for row in rows if row["timestamp"] >= since][:limit]


def test_late_listed_symbol_still_refreshes_its_tail(monkeypatch, tmp_path):
    """语料起点晚于 since 不该被当成"首端缺口"，尾端必须照常推进。"""
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    ex = LateListedExchange()
    now = ex.LIST_MS + 3 * HOUR + HOUR // 2

    first = perpetual.update_perpetual_dataset(
        "BTC/USDT", "1h", "2026-01-01", exchange=ex, root=tmp_path,
        max_pages=5, now_ms=now,
    )
    assert first["rows"]["ohlcv"] == 3  # LIST_MS, +1h, +2h（当前未收盘那根不进）
    folder = tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP"
    end_before = pd.read_parquet(folder / "ohlcv_1h.parquet").index[-1]

    # 时间往前走两小时：修复前这一步会返回 0 根新行（游标退回 since，页预算全烧在旧历史）
    later = perpetual.update_perpetual_dataset(
        "BTC/USDT", "1h", "2026-01-01", exchange=ex, root=tmp_path,
        max_pages=5, now_ms=now + 2 * HOUR,
    )
    end_after = pd.read_parquet(folder / "ohlcv_1h.parquet").index[-1]
    assert later["rows"]["ohlcv"] == 5, "晚上市的币尾端必须继续推进"
    assert end_after > end_before
    assert later["ready"] is True, "coverage 的有效起点与游标口径必须一致"


def test_late_listed_symbol_does_not_rescan_pre_listing_every_run(monkeypatch, tmp_path):
    """而且不该每晚重新探一遍上市前的空窗（那正是被白烧的页预算）。"""
    monkeypatch.setattr(perpetual, "DATA_DIR", tmp_path)
    ex = LateListedExchange()
    now = ex.LIST_MS + 3 * HOUR + HOUR // 2
    perpetual.update_perpetual_dataset(
        "BTC/USDT", "1h", "2026-01-01", exchange=ex, root=tmp_path, max_pages=5, now_ms=now,
    )
    calls_after_seed = ex.pre_listing_calls
    perpetual.update_perpetual_dataset(
        "BTC/USDT", "1h", "2026-01-01", exchange=ex, root=tmp_path,
        max_pages=5, now_ms=now + 2 * HOUR,
    )
    assert ex.pre_listing_calls == calls_after_seed, "增量刷新不该再去探上市前窗口"
