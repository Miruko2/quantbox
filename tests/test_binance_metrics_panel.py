"""Binance metrics 点时面板：秒级延迟、防未来、陈旧闸和 1000 系映射。"""

from __future__ import annotations

import hashlib
import json

import pandas as pd
import pytest

from quantbox.data.binance_metrics_panel import (
    PANEL_COLUMNS,
    align_metrics_asof,
    audit_hourly_metrics_panel,
    build_hourly_metrics_panel,
    write_hourly_metrics_panel,
)
from quantbox.data.binance_vision import (
    BINANCE_SYMBOL_MAP,
    METRICS_COLUMNS,
    binance_dir,
    metrics_time_quality,
)


def _metrics_frame(index: list[str], values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        [[value] * len(METRICS_COLUMNS) for value in values],
        index=pd.DatetimeIndex(index),
        columns=METRICS_COLUMNS,
    )


def _write_audited_source(tmp_path, ccy: str, frame: pd.DataFrame) -> None:
    mapping = BINANCE_SYMBOL_MAP[ccy]
    folder = binance_dir(tmp_path, mapping["symbol"])
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / "metrics_1d.parquet")
    summary = {
        "rows": len(frame),
        "first": str(frame.index[0]),
        "last": str(frame.index[-1]),
        "time_quality": metrics_time_quality(frame),
    }
    (folder / "provenance.json").write_text(json.dumps({
        "trust_mode": "binance_vision_archive",
        "symbol": mapping["symbol"],
        "price_scale": mapping["scale"],
        "imported_files": {"metrics_1d": {"day.zip": "a" * 64}},
        "datasets": {"metrics_1d": summary},
    }), encoding="utf-8")


def test_align_metrics_asof_keeps_delayed_row_out_of_earlier_decision():
    frame = _metrics_frame(
        ["2024-04-30 23:55:00", "2024-05-01 00:00:01"],
        [1.0, 2.0],
    )
    decisions = pd.DatetimeIndex([
        "2024-05-01 00:00:00",
        "2024-05-01 00:05:00",
        "2024-05-01 01:00:00",
    ])
    aligned = align_metrics_asof(frame, decisions, max_source_age="15min")

    # 00:00:01 在 00:00 决策时尚未发布，只能看到前一条 23:55。
    assert aligned.loc[decisions[0], "source_ts"] == pd.Timestamp("2024-04-30 23:55:00")
    assert aligned.loc[decisions[0], "sum_open_interest_value"] == 1.0
    # 到 00:05 已经可以使用 00:00:01，且保留真实的 299 秒年龄。
    assert aligned.loc[decisions[1], "source_ts"] == pd.Timestamp("2024-05-01 00:00:01")
    assert aligned.loc[decisions[1], "source_age_seconds"] == 299.0
    # 01:00 时来源已超过 15 分钟：显式留空，不做无限前填。
    assert pd.isna(aligned.loc[decisions[2], "source_ts"])
    assert aligned.loc[[decisions[2]], METRICS_COLUMNS].isna().all().all()


def test_align_metrics_asof_rejects_ambiguous_decision_order():
    frame = _metrics_frame(["2024-05-01 00:00:00"], [1.0])
    decisions = pd.DatetimeIndex(["2024-05-01 01:00:00", "2024-05-01 00:00:00"])
    with pytest.raises(ValueError, match="单调递增"):
        align_metrics_asof(frame, decisions)


def test_build_and_audit_hourly_panel_preserve_1000_symbol_mapping(tmp_path):
    frame = _metrics_frame(
        [
            "2024-04-30 23:55:00",
            "2024-05-01 00:55:00",
            "2024-05-01 01:55:00",
        ],
        [1.0, 2.0, 3.0],
    )
    _write_audited_source(tmp_path, "PEPE", frame)
    panel = build_hourly_metrics_panel(
        "2024-05-01 00:00:00",
        "2024-05-01 02:00:00",
        root=tmp_path,
        ccys=("PEPE",),
    )

    assert list(panel.columns) == PANEL_COLUMNS
    assert panel.index.names == ["decision_ts", "ccy"]
    assert set(panel.index.get_level_values("ccy")) == {"PEPE"}
    assert panel.loc[(pd.Timestamp("2024-05-01 00:00:00"), "PEPE"), "source_ts"] == pd.Timestamp(
        "2024-04-30 23:55:00"
    )
    report = audit_hourly_metrics_panel(
        panel,
        start="2024-05-01 00:00:00",
        end="2024-05-01 02:00:00",
        ccys=("PEPE",),
    )
    assert report["passed"] and report["rows"] == 3
    assert report["internal_missing_rows"] == 0
    assert report["coverage"]["PEPE"]["missing_before_first_source"] == 0

    output = tmp_path / "panel.parquet"
    result = write_hourly_metrics_panel(
        "2024-05-01 00:00:00",
        "2024-05-01 02:00:00",
        root=tmp_path,
        ccys=("PEPE",),
        output_path=output,
    )
    provenance = json.loads(output.with_suffix(".provenance.json").read_text(encoding="utf-8"))
    assert result["ready"] and result["rows"] == 3
    assert provenance["data_inputs_registered"] is False
    assert provenance["hypothesis_count_increment"] == 0
    assert provenance["symbol_map"]["PEPE"] == {
        "symbol": "1000PEPEUSDT",
        "price_scale": 1000,
    }
    assert provenance["panel_sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()


def test_build_panel_before_listing_returns_explicit_missing_grid(tmp_path):
    frame = _metrics_frame(["2024-05-01 00:00:00"], [1.0])
    _write_audited_source(tmp_path, "PEPE", frame)
    panel = build_hourly_metrics_panel(
        "2023-05-01 00:00:00",
        "2023-05-01 02:00:00",
        root=tmp_path,
        ccys=("PEPE",),
    )
    assert len(panel) == 3
    assert panel["source_ts"].isna().all()
    assert panel[METRICS_COLUMNS].isna().all().all()
    report = audit_hourly_metrics_panel(
        panel,
        start="2023-05-01 00:00:00",
        end="2023-05-01 02:00:00",
        ccys=("PEPE",),
    )
    assert report["passed"]
    assert report["coverage"]["PEPE"]["missing_before_first_source"] == 3


def test_build_panel_fails_closed_when_source_provenance_is_missing(tmp_path):
    folder = binance_dir(tmp_path, BINANCE_SYMBOL_MAP["BTC"]["symbol"])
    folder.mkdir(parents=True)
    _metrics_frame(["2024-05-01 00:00:00"], [1.0]).to_parquet(
        folder / "metrics_1d.parquet"
    )
    with pytest.raises(ValueError, match="源数据审计未通过"):
        build_hourly_metrics_panel(
            "2024-05-01 00:00:00",
            "2024-05-01 00:00:00",
            root=tmp_path,
            ccys=("BTC",),
        )
