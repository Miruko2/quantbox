"""okx_rubik_stats：两个 kind 的解析/fail-closed/增量合并/溯源/批量隔离。"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from quantbox.data.okx_rubik_stats import (
    STAT_KINDS,
    fetch_rubik_stat,
    rubik_stats_dir,
    update_rubik_stat,
    update_rubik_stats_many,
)


def _ts(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").value // 1_000_000)


class FakeRubik:
    """按窗口返回预置行，模拟"新行在前"的端点行为。"""

    def __init__(self, rows: list[list]):
        self.rows = rows
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url: str, params: dict) -> dict:
        self.calls.append((url, dict(params)))
        begin, end = int(params["begin"]), int(params["end"])
        picked = [r for r in self.rows if begin <= int(r[0]) <= end]
        picked.sort(key=lambda r: -int(r[0]))
        return {"code": "0", "msg": "", "data": picked}


def test_long_short_parses_two_column_rows():
    rows = [
        [str(_ts("2026-08-18T00:00:00Z")), "1.38"],
        [str(_ts("2026-08-17T00:00:00Z")), "1.20"],
    ]
    frame = fetch_rubik_stat(
        "long_short", "BTC",
        begin_ms=_ts("2026-08-17T00:00:00Z"), end_ms=_ts("2026-08-18T00:00:00Z"),
        period="1D", fetch_json=FakeRubik(rows), sleep_s=0,
    )
    assert list(frame.columns) == ["long_short_ratio"]
    assert len(frame) == 2 and frame.index.is_monotonic_increasing
    assert frame.iloc[0]["long_short_ratio"] == 1.20


def test_taker_volume_parses_sell_buy_order():
    rows = [[str(_ts("2026-08-18T00:00:00Z")), "2245.7", "2375.1"]]
    frame = fetch_rubik_stat(
        "taker_volume", "BTC",
        begin_ms=_ts("2026-08-18T00:00:00Z"), end_ms=_ts("2026-08-18T01:00:00Z"),
        period="1D", fetch_json=FakeRubik(rows), sleep_s=0,
    )
    assert list(frame.columns) == ["taker_sell_vol", "taker_buy_vol"]
    assert frame.iloc[0]["taker_sell_vol"] == 2245.7
    assert frame.iloc[0]["taker_buy_vol"] == 2375.1


def test_fetch_fail_closed_on_dirty_rows():
    ts = str(_ts("2026-08-18T00:00:00Z"))
    for kind, bad in (
        ("long_short", [ts]),                      # 少列
        ("long_short", [ts, "NaN"]),               # 非有限
        ("long_short", [ts, "-1"]),                # 负值
        ("taker_volume", [ts, "1.0"]),             # 少列
        ("taker_volume", [ts, "1.0", "inf"]),      # 非有限
    ):
        with pytest.raises(ValueError):
            fetch_rubik_stat(
                kind, "BTC",
                begin_ms=int(ts) - 1, end_ms=int(ts) + 1,
                period="1D", fetch_json=FakeRubik([bad]), sleep_s=0,
            )


def test_fetch_rejects_bad_kind_period_ccy():
    fake = FakeRubik([])
    with pytest.raises(ValueError):
        fetch_rubik_stat("open_interest", "BTC", begin_ms=0, end_ms=1, period="1D", fetch_json=fake)
    with pytest.raises(ValueError):
        fetch_rubik_stat("long_short", "BTC", begin_ms=0, end_ms=1, period="2H", fetch_json=fake)
    with pytest.raises(ValueError):
        fetch_rubik_stat("long_short", "BTC/USDT", begin_ms=0, end_ms=1, period="1D", fetch_json=fake)


def test_fetch_chunks_wide_windows():
    base = _ts("2026-07-01T00:00:00Z")
    rows = [[str(base + i * 3_600_000), "1.1"] for i in range(24 * 40)]
    fake = FakeRubik(rows)
    frame = fetch_rubik_stat(
        "long_short", "ETH",
        begin_ms=base, end_ms=base + 40 * 86_400_000 - 1,
        period="1H", fetch_json=fake, sleep_s=0,
    )
    assert len(fake.calls) > 1  # 720 行封顶必须分块
    assert len(frame) == len(rows)


def test_update_writes_parquet_provenance_then_merges(tmp_path):
    day1 = [str(_ts("2026-08-17T00:00:00Z")), "1.10"]
    result = update_rubik_stat(
        "long_short", "BTC", period="1D", root=tmp_path,
        fetch_json=FakeRubik([day1]), now_ms=_ts("2026-08-18T00:00:00Z"), sleep_s=0,
    )
    assert result["ready"] and result["rows"] == 1
    folder = rubik_stats_dir(tmp_path, "long_short", "BTC")
    frame = pd.read_parquet(folder / "long_short_1D.parquet")
    assert len(frame) == 1
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["trust_mode"] == "okx_public_rubik"
    assert provenance["kind"] == "long_short"
    assert provenance["measured_retention_days"]["1H"] == 30

    day1_revised = [str(_ts("2026-08-17T00:00:00Z")), "1.15"]
    day2 = [str(_ts("2026-08-18T00:00:00Z")), "1.30"]
    result2 = update_rubik_stat(
        "long_short", "BTC", period="1D", root=tmp_path,
        fetch_json=FakeRubik([day1_revised, day2]),
        now_ms=_ts("2026-08-19T00:00:00Z"), sleep_s=0,
    )
    assert result2["rows"] == 2
    frame2 = pd.read_parquet(folder / "long_short_1D.parquet")
    assert frame2.loc[pd.Timestamp("2026-08-17 00:00:00"), "long_short_ratio"] == 1.15


def test_update_empty_window_raises_fail_closed(tmp_path):
    with pytest.raises(ValueError):
        update_rubik_stat(
            "taker_volume", "BTC", period="1D", root=tmp_path,
            fetch_json=FakeRubik([]), now_ms=_ts("2026-08-18T00:00:00Z"), sleep_s=0,
        )


def test_update_many_isolates_failures(tmp_path):
    good = [str(_ts("2026-08-17T00:00:00Z")), "1.10", "2.20"]
    results = update_rubik_stats_many(
        ["BTC", "BAD/CCY"], kinds="taker_volume", periods="1D", root=tmp_path,
        fetch_json=lambda url, params: {"code": "0", "data": [good]},
        now_ms=_ts("2026-08-18T00:00:00Z"), sleep_s=0,
    )
    assert [item["ready"] for item in results] == [True, False]
    assert "error" in results[1]


def test_kind_registry_is_closed():
    assert set(STAT_KINDS) == {"long_short", "taker_volume"}
