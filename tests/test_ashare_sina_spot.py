"""新浪全市场完整适配器的确定性测试（不联网）。"""

from __future__ import annotations

import pandas as pd
import pytest

from quantbox.data import ashare


def _raw_row(i: int = 1) -> dict:
    close = 10.0 + i / 10_000
    float_cap_wan = 100_000.0 + i
    turnover_pct = 1.25
    float_shares = float_cap_wan * 10_000 / close
    volume_shares = float_shares * turnover_pct / 100
    return {
        "symbol": f"sz{i:06d}",
        "name": f"公司{i}",
        "trade": str(close),
        "changepercent": 1.2,
        "volume": volume_shares,
        "amount": 250_000_000.0,
        "turnoverratio": turnover_pct,
        "per": 18.5,
        "pb": 2.1,
        "mktcap": float_cap_wan * 1.5,
        "nmc": float_cap_wan,
    }


def test_normalise_sina_spot_keeps_rich_fields_and_units():
    df = ashare._normalise_sina_spot(pd.DataFrame([_raw_row()]))
    row = df.iloc[0]

    assert row["symbol"] == "000001"
    assert row["spot_source"] == "sina"
    assert row["snapshot_quality"] == "rich_without_pct_60d"
    assert row["market_cap"] == pytest.approx(1_500_015_000.0)
    assert row["float_cap"] == pytest.approx(1_000_010_000.0)
    assert row["pe_ttm"] == pytest.approx(18.5)
    assert row["pb"] == pytest.approx(2.1)
    assert row["turnover"] == pytest.approx(1.25)
    assert "pct_60d" not in df.columns

    # volume 已由股转为手；反算换手率应与新浪 turnoverratio 一致。
    implied_turnover = row["volume"] * 100 / (row["float_cap"] / row["close"]) * 100
    assert implied_turnover == pytest.approx(row["turnover"])


def test_normalise_sina_spot_fails_closed_when_rich_field_missing():
    raw = pd.DataFrame([_raw_row()]).drop(columns=["nmc"])
    with pytest.raises(ValueError, match="nmc"):
        ashare._normalise_sina_spot(raw)


def test_fetch_spot_sina_full_paginates_and_validates(monkeypatch):
    rows = [_raw_row(i) for i in range(1, 3_001)]

    class FakeResponse:
        def __init__(self, payload):
            self._payload = payload
            self.text = f'"{payload}"' if isinstance(payload, str) else "[...]"

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    class FakeSession:
        trust_env = True

        def get(self, url, *, params, timeout):
            assert timeout == ashare._SINA_SPOT_REQUEST_TIMEOUT_S
            if url == ashare._SINA_SPOT_COUNT_URL:
                assert params == {"node": "hs_a"}
                return FakeResponse("3000")
            assert params["page"] == "1"
            assert params["num"] == "3000"
            return FakeResponse(rows)

    fake_session = FakeSession()
    monkeypatch.setattr(ashare.requests, "Session", lambda: fake_session)
    monkeypatch.setattr(ashare, "_SINA_SPOT_PAGE_SIZE", 3_000)

    df = ashare._fetch_spot_sina_full()

    assert fake_session.trust_env is False
    assert len(df) == 3_000
    assert df["symbol"].nunique() == 3_000
    assert {"float_cap", "market_cap", "turnover", "pe_ttm", "pb"}.issubset(df.columns)


def test_fetch_spot_uses_full_sina_fallback(monkeypatch):
    expected = ashare._normalise_sina_spot(pd.DataFrame([_raw_row()]))

    def em_unavailable():
        raise TimeoutError("blocked")

    monkeypatch.setattr(ashare.ak, "stock_zh_a_spot_em", em_unavailable)
    monkeypatch.setattr(ashare, "_fetch_spot_sina_full", lambda: expected)
    from quantbox.data import health

    records = []
    monkeypatch.setattr(health, "record", lambda *args, **kwargs: records.append((args, kwargs)))

    got = ashare.fetch_spot()

    assert got.equals(expected)
    assert any(args[:2] == ("spot_em", False) for args, _ in records)
    assert any(args[:2] == ("spot_sina", True) for args, _ in records)
