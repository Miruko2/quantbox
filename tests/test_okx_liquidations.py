"""okx_liquidations 采集器：展平/$ref、fail-closed、复合键合并、all-live 解析。"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from quantbox.data.okx_liquidations import (
    ALL_LIVE,
    LIQ_COLUMNS,
    fetch_liquidations,
    liquidations_dir,
    parse_liquidation_payload,
    resolve_families,
    update_liquidations,
    update_liquidations_many,
)


def _ts(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").value // 1_000_000)


def _detail(ts_ms: int, *, side: str = "sell", sz: str = "1.5", px: str = "100.2",
            pos: str = "long") -> dict:
    return {
        "bkLoss": "0",
        "bkPx": px,
        "ccy": "",
        "posSide": pos,
        "side": side,
        "sz": sz,
        "time": ts_ms,
        "ts": str(ts_ms),
    }


def _group(*details: dict, inst_id: str = "BTC-USDT-SWAP") -> dict:
    return {
        "details": list(details),
        "instFamily": "BTC-USDT",
        "instId": inst_id,
        "instType": "SWAP",
        "totalLoss": "0",
        "uly": "BTC-USDT",
    }


class FakeOkx:
    def __init__(self, *, by_family: dict | None = None, instruments: list | None = None):
        self.by_family = by_family or {}
        self.instruments = instruments or []
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, path: str, params: dict) -> dict:
        self.calls.append((path, dict(params)))
        if path.endswith("/instruments"):
            return {"code": "0", "msg": "", "data": list(self.instruments)}
        family = params.get("instFamily")
        pages = self.by_family.get(family, [])
        after = params.get("after")
        if not pages:
            return {"code": "0", "msg": "", "data": []}
        if after is None:
            return pages[0]
        # 后续页：调用方传入 after=本页最旧 ts 之后才要更旧的页
        idx = 1 if len(pages) > 1 else 1
        return pages[idx] if idx < len(pages) else {"code": "0", "msg": "", "data": []}


def test_parse_flattens_details_and_skips_json_ref():
    ts1 = _ts("2026-08-18T10:00:00Z")
    ts2 = _ts("2026-08-18T11:00:00Z")
    payload = {
        "code": "0",
        "data": [
            _group(_detail(ts2, sz="2"), _detail(ts1, sz="1", side="buy", pos="short")),
            {"$ref": "$.data[0]"},
            {"$ref": "$.data[0]"},
        ],
    }
    frame = parse_liquidation_payload(payload)
    assert list(frame.columns) == LIQ_COLUMNS
    assert len(frame) == 2
    assert list(frame["sz"]) == [1.0, 2.0]  # 升序
    assert frame.iloc[0]["side"] == "buy"
    assert frame.iloc[1]["inst_id"] == "BTC-USDT-SWAP"


def test_parse_allows_negative_bk_loss():
    ts = _ts("2026-08-18T10:00:00Z")
    detail = _detail(ts)
    detail["bkLoss"] = "-0.0023"
    frame = parse_liquidation_payload({"code": "0", "data": [_group(detail)]})
    assert frame.iloc[0]["bk_loss"] == pytest.approx(-0.0023)


def test_parse_keeps_same_millisecond_distinct_keys():
    ts = _ts("2026-08-18T10:00:00Z")
    payload = {"code": "0", "data": [_group(
        _detail(ts, side="sell", sz="1", px="100"),
        _detail(ts, side="buy", sz="1", px="100"),
    )]}
    frame = parse_liquidation_payload(payload)
    assert len(frame) == 2


def test_parse_fail_closed_on_dirty_rows():
    ts = _ts("2026-08-18T10:00:00Z")
    bads = [
        {"code": "51000", "msg": "no", "data": []},
        {"code": "0", "data": [_group({"ts": "x", "side": "sell", "sz": "1", "bkPx": "1"})]},
        {"code": "0", "data": [_group(_detail(ts, sz="-1"))]},
        {"code": "0", "data": [_group(_detail(ts, px="NaN"))]},
        {"code": "0", "data": [_group({**_detail(ts), "side": "hold"})]},
        {"code": "0", "data": [{"details": "nope"}]},
    ]
    for payload in bads:
        with pytest.raises(ValueError):
            parse_liquidation_payload(payload)


def test_fetch_paginates_with_after_and_dedupes(tmp_path):
    ts_new = _ts("2026-08-18T12:00:00Z")
    ts_old = _ts("2026-08-18T09:00:00Z")
    page0 = {"code": "0", "data": [_group(_detail(ts_new, sz="3"), _detail(ts_old, sz="2"))]}
    page1 = {"code": "0", "data": [_group(_detail(ts_old, sz="2"), _detail(_ts("2026-08-18T08:00:00Z"), sz="1"))]}
    fake = FakeOkx(by_family={"BTC-USDT": [page0, page1]})
    frame = fetch_liquidations("BTC-USDT", fetch_json=fake, sleep_s=0)
    assert len(frame) == 3
    assert list(frame["sz"]) == [1.0, 2.0, 3.0]
    assert any(call[1].get("after") == str(ts_old) for call in fake.calls)


def test_fetch_rejects_bad_family():
    with pytest.raises(ValueError):
        fetch_liquidations("BTC/USDT", fetch_json=FakeOkx(), sleep_s=0)


def test_update_writes_parquet_and_merges_by_composite_key(tmp_path):
    ts1 = _ts("2026-08-18T10:00:00Z")
    fake = FakeOkx(by_family={"BTC-USDT": [{"code": "0", "data": [_group(_detail(ts1, sz="1", px="99"))]}]})
    result = update_liquidations("BTC-USDT", root=tmp_path, fetch_json=fake, sleep_s=0)
    assert result["ready"] and result["rows"] == 1
    folder = liquidations_dir(tmp_path, "BTC-USDT")
    frame = pd.read_parquet(folder / "liq_orders.parquet")
    assert len(frame) == 1 and list(frame.columns) == LIQ_COLUMNS
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["trust_mode"] == "okx_public_liquidation"
    assert provenance["measured_retention_hours"] == 23
    assert provenance["source_url"].endswith("/liquidation-orders")

    # 同键修订 + 新事件
    fake2 = FakeOkx(by_family={"BTC-USDT": [{"code": "0", "data": [_group(
        _detail(ts1, sz="1", px="99"),  # 同键
        _detail(_ts("2026-08-18T11:00:00Z"), sz="4", px="101"),
    )]}]})
    result2 = update_liquidations("BTC-USDT", root=tmp_path, fetch_json=fake2, sleep_s=0)
    assert result2["rows"] == 2
    frame2 = pd.read_parquet(folder / "liq_orders.parquet")
    assert len(frame2) == 2
    assert set(frame2["sz"]) == {1.0, 4.0}


def test_update_empty_window_is_legal_observation(tmp_path):
    fake = FakeOkx(by_family={"XLM-USDT": [{"code": "0", "data": []}]})
    result = update_liquidations("XLM-USDT", root=tmp_path, fetch_json=fake, sleep_s=0)
    assert result["ready"] and result["rows"] == 0
    provenance = json.loads((liquidations_dir(tmp_path, "XLM-USDT") / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["rows"] == 0


def test_update_many_isolates_failures(tmp_path):
    ts = _ts("2026-08-18T10:00:00Z")
    fake = FakeOkx(by_family={"BTC-USDT": [{"code": "0", "data": [_group(_detail(ts))]}]})
    results = update_liquidations_many(
        ["BTC-USDT", "BAD/FAM"], root=tmp_path, fetch_json=fake, sleep_s=0,
    )
    assert [item["ready"] for item in results] == [True, False]
    assert "error" in results[1]


def test_resolve_all_live_reads_instruments():
    fake = FakeOkx(instruments=[
        {"state": "live", "instFamily": "ETH-USDT"},
        {"state": "live", "instFamily": "btc-usdt"},
        {"state": "suspend", "instFamily": "DEAD-USDT"},
        {"state": "live", "instFamily": ""},
    ])
    assert resolve_families(ALL_LIVE, fetch_json=fake) == ["BTC-USDT", "ETH-USDT"]
