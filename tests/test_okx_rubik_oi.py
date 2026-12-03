"""okx_rubik_oi 采集器的口径测试：分块解析、fail-closed、增量合并与溯源。"""

from __future__ import annotations

import json

import pandas as pd
import pytest

from quantbox.data.okx_rubik_oi import (
    OI_COLUMNS,
    fetch_rubik_oi,
    rubik_oi_dir,
    update_rubik_oi,
    update_rubik_oi_many,
)


def _ts(s: str) -> int:
    return int(pd.Timestamp(s, tz="UTC").value // 1_000_000)


def _row(ts_ms: int, oi: float, vol: float) -> list:
    return [str(ts_ms), f"{oi:.4f}", f"{vol:.4f}"]


class FakeRubik:
    """按 (begin,end) 子窗返回预置行，模拟端点"新行在前"+720行封顶的行为。"""

    def __init__(self, rows: list[list]):
        self.rows = rows  # 任意顺序；含窗口外行也由模块负责剔除
        self.calls: list[dict] = []

    def __call__(self, params: dict) -> dict:
        self.calls.append(params)
        begin, end = int(params["begin"]), int(params["end"])
        picked = [r for r in self.rows if begin <= int(r[0]) <= end]
        picked.sort(key=lambda r: -int(r[0]))  # 新行在前
        return {"code": "0", "msg": "", "data": picked}


def test_fetch_parses_chunks_dedupes_and_sorts(tmp_path):
    rows = [
        _row(_ts("2026-08-16T00:00:00Z"), 100.0, 10.0),
        _row(_ts("2026-08-15T00:00:00Z"), 90.0, 9.0),
        _row(_ts("2026-08-14T00:00:00Z"), 80.0, 8.0),
        _row(_ts("2026-08-13T00:00:00Z"), 70.0, 7.0),  # 窗口外，应剔除
        _row(_ts("2026-08-14T00:00:00Z"), 80.5, 8.5),  # 重复时间戳，后者胜
    ]
    fake = FakeRubik(rows)
    frame = fetch_rubik_oi(
        "BTC", begin_ms=_ts("2026-08-14T00:00:00Z"), end_ms=_ts("2026-08-16T00:00:00Z"),
        period="1D", fetch_json=fake, sleep_s=0,
    )
    assert list(frame.columns) == OI_COLUMNS
    assert len(frame) == 3
    assert frame.index.is_monotonic_increasing
    assert frame.index[0] == pd.Timestamp("2026-08-14 00:00:00")
    assert frame.iloc[0]["open_interest_usd"] == 80.5  # 重复时间戳保留后见者
    assert len(fake.calls) >= 1


def test_fetch_chunks_small_windows_to_dodge_response_cap(tmp_path):
    # 1H 分块预算 650 行 -> 650 小时窗；给足 3 天数据只应触发 1 次请求，
    # 给足 40 天则必须切多窗，否则端点 720 行封顶会静默截断。
    base = _ts("2026-07-10T00:00:00Z")
    rows = [_row(base + i * 3_600_000, 100.0 + i, 1.0) for i in range(24 * 40)]
    fake = FakeRubik(rows)
    frame = fetch_rubik_oi(
        "ETH", begin_ms=base, end_ms=base + 40 * 86_400_000 - 1,
        period="1H", fetch_json=fake, sleep_s=0,
    )
    assert len(fake.calls) > 1
    assert len(frame) == len(rows)
    assert frame.index.is_monotonic_increasing


def test_fetch_fail_closed_on_dirty_rows(tmp_path):
    for bad in (["x", "1", "1"], [_ts("2026-08-15T00:00:00Z"), "NaN", "1"],
                [_ts("2026-08-15T00:00:00Z"), "-5", "1"]):
        fake = FakeRubik([bad])
        with pytest.raises(ValueError):
            fetch_rubik_oi(
                "BTC", begin_ms=_ts("2026-08-15T00:00:00Z"),
                end_ms=_ts("2026-08-16T00:00:00Z"), period="1D", fetch_json=fake, sleep_s=0,
            )


def test_fetch_rejects_bad_period_and_ccy(tmp_path):
    with pytest.raises(ValueError):
        fetch_rubik_oi(
            "BTC", begin_ms=0, end_ms=1, period="2H",
            fetch_json=FakeRubik([]), sleep_s=0,
        )
    with pytest.raises(ValueError):
        fetch_rubik_oi(
            "BTC/USDT", begin_ms=0, end_ms=1, period="1D",
            fetch_json=FakeRubik([]), sleep_s=0,
        )


def test_update_writes_parquet_and_provenance_then_merges_incrementally(tmp_path):
    day1 = _row(_ts("2026-08-15T00:00:00Z"), 100.0, 10.0)
    result = update_rubik_oi(
        "BTC", period="1D", root=tmp_path,
        fetch_json=FakeRubik([day1]), now_ms=_ts("2026-08-16T00:00:00Z"), sleep_s=0,
    )
    assert result["ready"] and result["rows"] == 1
    folder = rubik_oi_dir(tmp_path, "BTC")
    frame = pd.read_parquet(folder / "oi_1D.parquet")
    assert len(frame) == 1 and list(frame.columns) == OI_COLUMNS
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["trust_mode"] == "okx_public_rubik"
    assert provenance["source_url"].endswith("/open-interest-volume")
    assert provenance["periods"]["1D"]["rows"] == 1
    assert provenance["measured_retention_days"]["1D"] == 180

    # 第二轮：尾部重叠区被重拉，在途行修订 + 新增一行，合并不产生重复时间戳
    day1_revised = _row(_ts("2026-08-15T00:00:00Z"), 101.5, 10.5)
    day2 = _row(_ts("2026-08-16T00:00:00Z"), 110.0, 11.0)
    result2 = update_rubik_oi(
        "BTC", period="1D", root=tmp_path,
        fetch_json=FakeRubik([day1_revised, day2]), now_ms=_ts("2026-08-17T00:00:00Z"),
        sleep_s=0,
    )
    assert result2["rows"] == 2
    frame2 = pd.read_parquet(folder / "oi_1D.parquet")
    assert len(frame2) == 2
    assert frame2.loc[pd.Timestamp("2026-08-15 00:00:00"), "open_interest_usd"] == 101.5
    provenance2 = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert provenance2["periods"]["1D"]["rows"] == 2


def test_update_empty_window_raises_fail_closed(tmp_path):
    with pytest.raises(ValueError):
        update_rubik_oi(
            "BTC", period="1D", root=tmp_path,
            fetch_json=FakeRubik([]), now_ms=_ts("2026-08-16T00:00:00Z"), sleep_s=0,
        )


def test_update_many_isolates_failures(tmp_path):
    good = _row(_ts("2026-08-15T00:00:00Z"), 100.0, 10.0)
    results = update_rubik_oi_many(
        ["BTC", "BAD/CCY"], periods="1D", root=tmp_path,
        fetch_json=lambda params: {"code": "0", "data": [good]},
        now_ms=_ts("2026-08-16T00:00:00Z"), sleep_s=0,
    )
    assert [item["ready"] for item in results] == [True, False]
    assert "error" in results[1]
