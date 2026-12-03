"""v3 Phase 1 PIT join：闭合 bar、隔离窗、下一 bar 与 funding 原始时点。"""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from quantbox.data.binance_metrics_panel import PANEL_COLUMNS
from quantbox.data.binance_vision import METRICS_COLUMNS
from quantbox.research.binance_metrics_v3_join import (
    JOIN_COLUMNS,
    audit_pit_join,
    build_pit_join,
)


def _write_metrics_panel(tmp_path, ccy: str, decisions: pd.DatetimeIndex):
    index = pd.MultiIndex.from_product([decisions, [ccy]], names=["decision_ts", "ccy"])
    frame = pd.DataFrame(index=index, columns=PANEL_COLUMNS)
    frame["source_ts"] = decisions - pd.Timedelta(minutes=5)
    frame["source_age_seconds"] = 300.0
    for column in METRICS_COLUMNS:
        frame[column] = 2.0
    path = tmp_path / "metrics.parquet"
    frame.to_parquet(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    path.with_suffix(".provenance.json").write_text(json.dumps({
        "ready": True,
        "panel_sha256": digest,
        "data_inputs_registered": False,
    }), encoding="utf-8")
    return path


def _write_okx(
    tmp_path,
    ccy: str,
    *,
    ohlcv_index: pd.DatetimeIndex,
    funding_index: pd.DatetimeIndex,
    gaps: list[dict] | None = None,
):
    folder = tmp_path / "okx" / f"{ccy}-USDT-SWAP"
    folder.mkdir(parents=True)
    values = list(range(1, len(ohlcv_index) + 1))
    pd.DataFrame({
        "open": [100.0 + value for value in values],
        "high": [101.0 + value for value in values],
        "low": [99.0 + value for value in values],
        "close": [100.5 + value for value in values],
        "volume": [10.0 + value for value in values],
    }, index=ohlcv_index).to_parquet(folder / "ohlcv_1h.parquet")
    pd.DataFrame({
        "rate": [0.001 * value for value in range(1, len(funding_index) + 1)],
        "source": ["synthetic"] * len(funding_index),
    }, index=funding_index).to_parquet(folder / "funding.parquet")
    if gaps is not None:
        (folder / "funding_known_gaps.json").write_text(
            json.dumps({"schema_version": 1, "gaps": gaps}), encoding="utf-8",
        )
    return folder


def test_join_uses_previous_closed_bar_hides_embargo_values_and_enters_next_bar(tmp_path):
    decisions = pd.date_range("2024-05-01 01:00:00", periods=2, freq="1h")
    metrics_path = _write_metrics_panel(tmp_path, "BTC", decisions)
    ohlcv_index = pd.date_range("2024-05-01 00:00:00", periods=4, freq="1h")
    funding_index = pd.DatetimeIndex([
        "2024-05-01 00:00:01",
        "2024-05-01 01:00:01",
    ])
    folder = _write_okx(
        tmp_path,
        "BTC",
        ohlcv_index=ohlcv_index,
        funding_index=funding_index,
    )
    panel = build_pit_join(
        decisions[0],
        decisions[-1],
        metrics_panel_path=metrics_path,
        okx_root=tmp_path / "okx",
        ccys=("BTC",),
    )
    first = panel.loc[(decisions[0], "BTC")]
    assert list(panel.columns) == JOIN_COLUMNS
    assert first["closed_bar_open_ts"] == pd.Timestamp("2024-05-01 00:00:00")
    assert first["closed_close"] == 101.5
    assert first["entry_bar_open_ts"] == pd.Timestamp("2024-05-01 02:00:00")
    assert first["funding_source_ts"] == pd.Timestamp("2024-05-01 00:00:01")
    assert "entry_price" not in panel.columns

    # 决策 t 所在的 01:00 bar 是隔离窗；改它的全部价格也不能改变 t 的闭合输入。
    ohlcv = pd.read_parquet(folder / "ohlcv_1h.parquet")
    ohlcv.loc[decisions[0], ["open", "high", "low", "close"]] = 999999.0
    ohlcv.to_parquet(folder / "ohlcv_1h.parquet")
    rebuilt = build_pit_join(
        decisions[0],
        decisions[-1],
        metrics_panel_path=metrics_path,
        okx_root=tmp_path / "okx",
        ccys=("BTC",),
    )
    assert rebuilt.loc[(decisions[0], "BTC"), "closed_close"] == 101.5


def test_missing_exact_next_bar_fails_price_timeline(tmp_path):
    decisions = pd.DatetimeIndex(["2024-05-01 01:00:00"])
    metrics_path = _write_metrics_panel(tmp_path, "BTC", decisions)
    _write_okx(
        tmp_path,
        "BTC",
        ohlcv_index=pd.DatetimeIndex([
            "2024-05-01 00:00:00",
            "2024-05-01 01:00:00",
            "2024-05-01 03:00:00",
        ]),
        funding_index=pd.DatetimeIndex(["2024-05-01 00:00:00"]),
    )
    panel = build_pit_join(
        decisions[0],
        decisions[0],
        metrics_panel_path=metrics_path,
        okx_root=tmp_path / "okx",
        ccys=("BTC",),
    )
    row = panel.iloc[0]
    assert pd.isna(row["entry_bar_open_ts"])
    assert not bool(row["price_timeline_ready"])
    assert not bool(row["research_ready"])


def test_funding_after_decision_is_not_visible_and_known_gap_is_fail_closed(tmp_path):
    decisions = pd.DatetimeIndex(["2024-05-01 01:00:00"])
    metrics_path = _write_metrics_panel(tmp_path, "BTC", decisions)
    _write_okx(
        tmp_path,
        "BTC",
        ohlcv_index=pd.date_range("2024-05-01 00:00:00", periods=3, freq="1h"),
        funding_index=pd.DatetimeIndex([
            "2024-05-01 00:00:01",
            "2024-05-01 01:00:01",
        ]),
        gaps=[{
            "after": "2024-05-01 00:30:00",
            "before": "2024-05-01 01:30:00",
        }],
    )
    panel = build_pit_join(
        decisions[0],
        decisions[0],
        metrics_panel_path=metrics_path,
        okx_root=tmp_path / "okx",
        ccys=("BTC",),
    )
    row = panel.iloc[0]
    assert row["funding_source_ts"] == pd.Timestamp("2024-05-01 00:00:01")
    assert bool(row["funding_in_known_gap"])
    assert not bool(row["funding_ready"])


def test_audit_rejects_future_metrics_source(tmp_path):
    decisions = pd.DatetimeIndex(["2024-05-01 01:00:00"])
    metrics_path = _write_metrics_panel(tmp_path, "BTC", decisions)
    _write_okx(
        tmp_path,
        "BTC",
        ohlcv_index=pd.date_range("2024-05-01 00:00:00", periods=3, freq="1h"),
        funding_index=pd.DatetimeIndex(["2024-05-01 00:00:00"]),
    )
    panel = build_pit_join(
        decisions[0],
        decisions[0],
        metrics_panel_path=metrics_path,
        okx_root=tmp_path / "okx",
        ccys=("BTC",),
    )
    panel.loc[(decisions[0], "BTC"), "metrics_source_ts"] = decisions[0] + pd.Timedelta(seconds=1)
    report = audit_pit_join(
        panel,
        start=decisions[0],
        end=decisions[0],
        ccys=("BTC",),
    )
    assert not report["passed"]
    assert not report["checks"]["metrics_not_future"]


def test_join_rejects_forward_only_zone(tmp_path):
    with pytest.raises(ValueError, match="前瞻专用区"):
        build_pit_join(
            "2026-07-12 00:00:00",
            "2026-07-12 01:00:00",
            metrics_panel_path=tmp_path / "missing.parquet",
            okx_root=tmp_path,
            ccys=("BTC",),
        )


def test_join_normalises_mixed_datetime_resolutions_without_rounding(tmp_path):
    decisions = pd.DatetimeIndex(["2024-05-01 01:00:00"]).as_unit("us")
    metrics_path = _write_metrics_panel(tmp_path, "BTC", decisions)
    _write_okx(
        tmp_path,
        "BTC",
        ohlcv_index=pd.date_range("2024-05-01 00:00:00", periods=3, freq="1h").as_unit("ms"),
        funding_index=pd.DatetimeIndex(["2024-05-01 00:00:01.123"]).as_unit("ms"),
    )
    panel = build_pit_join(
        decisions[0],
        decisions[0],
        metrics_panel_path=metrics_path,
        okx_root=tmp_path / "okx",
        ccys=("BTC",),
    )
    assert panel.iloc[0]["funding_source_ts"] == pd.Timestamp("2024-05-01 00:00:01.123")
    assert panel.iloc[0]["funding_source_age_seconds"] == 3598.877


def test_mechanism_readiness_does_not_make_oi_depend_on_missing_taker_ratio(tmp_path):
    decisions = pd.date_range("2024-01-01 01:00:00", periods=721, freq="1h")
    metrics_path = _write_metrics_panel(tmp_path, "BTC", decisions)
    metrics = pd.read_parquet(metrics_path)
    metrics["sum_taker_long_short_vol_ratio"] = float("nan")
    metrics.to_parquet(metrics_path)
    provenance_path = metrics_path.with_suffix(".provenance.json")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    provenance["panel_sha256"] = hashlib.sha256(metrics_path.read_bytes()).hexdigest()
    provenance_path.write_text(json.dumps(provenance), encoding="utf-8")

    _write_okx(
        tmp_path,
        "BTC",
        ohlcv_index=pd.date_range(decisions[0] - pd.Timedelta(hours=1), periods=723, freq="1h"),
        funding_index=pd.date_range(decisions[0] - pd.Timedelta(hours=8), decisions[-1], freq="8h"),
    )
    panel = build_pit_join(
        decisions[0],
        decisions[-1],
        metrics_panel_path=metrics_path,
        okx_root=tmp_path / "okx",
        ccys=("BTC",),
    )
    last = panel.iloc[-1]
    assert bool(last["m1_join_ready"])
    assert not bool(last["m2_join_ready"])
    assert bool(last["m3_join_ready"])
    assert not bool(last["research_ready"])
