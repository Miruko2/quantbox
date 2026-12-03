"""Binance Vision metrics 的点时安全小时研究面板。

本模块只把已校验的 5 分钟原始观测按 backward as-of 对齐到整点决策时刻：

- 原始 ``create_time`` 一律保留，绝不向下取整；
- 只允许 ``source_ts <= decision_ts``；
- 来源超过 ``max_source_age`` 时显式留空，不做无限前填；
- 产物只含原始 metrics 与来源时点，不计算收益、不筛参数、不接 v2 ``data_inputs``。

因此它是一个假设中立的数据底座，不构成新候选，也不增加研究账本 N。
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

import pandas as pd
from numpy import isinf as np_isinf

from quantbox.data.binance_vision import (
    BINANCE_SYMBOL_MAP,
    METRICS_COLUMNS,
    VISION_DATASETS,
    audit_vision_metrics,
    binance_dir,
)
from quantbox.data.perpetual import _atomic_write_json, _atomic_write_parquet, _utc_iso
from quantbox.paths import DATA_DIR

PANEL_SCHEMA_VERSION = 1
PANEL_INDEX_NAMES = ["decision_ts", "ccy"]
PANEL_COLUMNS = ["source_ts", "source_age_seconds", *METRICS_COLUMNS]
DEFAULT_MAX_SOURCE_AGE = pd.Timedelta(minutes=15)
DEFAULT_PANEL_PATH = (
    DATA_DIR / "crypto_research" / "binance_metrics_hourly_v1.parquet"
)


def _utc_naive(value: str | pd.Timestamp, *, name: str) -> pd.Timestamp:
    """把输入解释为 UTC 并统一成仓库约定的 naive UTC。"""
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError(f"{name} 不是有效时间: {value!r}")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def _source_age(value: str | pd.Timedelta) -> pd.Timedelta:
    age = pd.Timedelta(value)
    if pd.isna(age) or age <= pd.Timedelta(0):
        raise ValueError(f"max_source_age 必须为正，收到: {value!r}")
    return age


def _validate_metrics_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if list(frame.columns) != METRICS_COLUMNS:
        raise ValueError(
            f"metrics 列不匹配: expected={METRICS_COLUMNS}, actual={list(frame.columns)}"
        )
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("metrics 索引必须是 DatetimeIndex")
    if frame.index.tz is not None:
        frame = frame.copy()
        frame.index = frame.index.tz_convert("UTC").tz_localize(None)
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("metrics 索引必须唯一且单调递增")
    if bool(np_isinf(frame).any().any()):
        raise ValueError("metrics 含无穷值")
    return frame


def align_metrics_asof(
    frame: pd.DataFrame,
    decision_times: pd.DatetimeIndex,
    *,
    max_source_age: str | pd.Timedelta = DEFAULT_MAX_SOURCE_AGE,
) -> pd.DataFrame:
    """把一个币的原始 metrics 向后对齐到决策时点，保留来源时间用于反查。

    ``direction='backward'`` 是这里的承重语义。官方少量行会在标准五分钟刻度后
    1~6 秒才出现；例如 ``00:00:01`` 在 ``00:00:00`` 决策时不可见，只能被后续
    决策使用。
    """
    source = _validate_metrics_frame(frame)
    decisions = pd.DatetimeIndex(decision_times)
    if decisions.tz is not None:
        decisions = decisions.tz_convert("UTC").tz_localize(None)
    if decisions.empty:
        raise ValueError("decision_times 为空")
    if not decisions.is_unique or not decisions.is_monotonic_increasing:
        raise ValueError("decision_times 必须唯一且单调递增")
    tolerance = _source_age(max_source_age)

    left = pd.DataFrame({"decision_ts": decisions})
    right = source.reset_index(names="source_ts")
    aligned = pd.merge_asof(
        left,
        right,
        left_on="decision_ts",
        right_on="source_ts",
        direction="backward",
        tolerance=tolerance,
        allow_exact_matches=True,
    )
    aligned["source_age_seconds"] = (
        aligned["decision_ts"] - aligned["source_ts"]
    ).dt.total_seconds()
    if bool((aligned["source_ts"] > aligned["decision_ts"]).fillna(False).any()):
        raise AssertionError("backward as-of 产生未来来源时间")
    aligned = aligned.set_index("decision_ts")
    aligned.index.name = "decision_ts"
    return aligned[PANEL_COLUMNS]


def _normalise_ccys(ccys: Iterable[str] | None) -> tuple[str, ...]:
    selected = tuple(BINANCE_SYMBOL_MAP) if ccys is None else tuple(
        str(ccy).strip().upper() for ccy in ccys if str(ccy).strip()
    )
    if not selected:
        raise ValueError("ccys 不能为空")
    if len(set(selected)) != len(selected):
        raise ValueError(f"ccys 含重复项: {selected}")
    unknown = [ccy for ccy in selected if ccy not in BINANCE_SYMBOL_MAP]
    if unknown:
        raise ValueError(f"ccys 不在 Binance 映射闭集: {unknown}")
    return selected


def _hourly_grid(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
) -> pd.DatetimeIndex:
    start_ts = _utc_naive(start, name="start")
    end_ts = _utc_naive(end, name="end")
    if end_ts < start_ts:
        raise ValueError(f"end 早于 start: {end_ts} < {start_ts}")
    if start_ts != start_ts.floor("h") or end_ts != end_ts.floor("h"):
        raise ValueError("start/end 必须是 UTC 整点，避免隐式改写决策锚点")
    return pd.date_range(start_ts, end_ts, freq="1h", name="decision_ts")


def build_hourly_metrics_panel(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    root: str | Path = DATA_DIR,
    ccys: Iterable[str] | None = None,
    max_source_age: str | pd.Timedelta = DEFAULT_MAX_SOURCE_AGE,
) -> pd.DataFrame:
    """构建完整 ``decision_ts × ccy`` 面板；源审计不全绿则 fail-closed。"""
    selected = _normalise_ccys(ccys)
    decisions = _hourly_grid(start, end)
    tolerance = _source_age(max_source_age)
    source_audit = audit_vision_metrics(root=root, ccys=selected)
    if not source_audit["passed"]:
        failed = [item.get("ccy") for item in source_audit["items"] if not item.get("ready")]
        raise ValueError(f"Binance metrics 源数据审计未通过: {failed}")

    parts: list[pd.DataFrame] = []
    for ccy in selected:
        symbol = BINANCE_SYMBOL_MAP[ccy]["symbol"]
        target = binance_dir(root, symbol) / VISION_DATASETS["metrics_1d"]["target"]
        raw = pd.read_parquet(target)
        # 只保留首个决策前一个容忍窗到末个决策，既不丢首行所需历史，也不读未来行。
        raw = raw.loc[decisions[0] - tolerance:decisions[-1]]
        aligned = align_metrics_asof(raw, decisions, max_source_age=tolerance)
        aligned["ccy"] = ccy
        parts.append(aligned.set_index("ccy", append=True))

    panel = pd.concat(parts).sort_index()
    panel.index = panel.index.set_names(PANEL_INDEX_NAMES)
    report = audit_hourly_metrics_panel(
        panel,
        start=decisions[0],
        end=decisions[-1],
        ccys=selected,
        max_source_age=tolerance,
    )
    if not report["passed"]:
        failed = [name for name, passed in report["checks"].items() if not passed]
        raise AssertionError(f"构建后的 Binance metrics 面板审计失败: {failed}")
    return panel


def audit_hourly_metrics_panel(
    panel: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    ccys: Iterable[str],
    max_source_age: str | pd.Timedelta = DEFAULT_MAX_SOURCE_AGE,
) -> dict:
    """只读审计点时面板的完整网格、来源方向、陈旧度与显式缺失。"""
    selected = _normalise_ccys(ccys)
    decisions = _hourly_grid(start, end)
    tolerance = _source_age(max_source_age)
    index_ok = isinstance(panel.index, pd.MultiIndex) and list(panel.index.names) == PANEL_INDEX_NAMES
    columns_ok = list(panel.columns) == PANEL_COLUMNS

    if not index_ok or not columns_ok:
        return {
            "passed": False,
            "rows": int(len(panel)),
            "expected_rows": int(len(decisions) * len(selected)),
            "checks": {"index_names": index_ok, "columns_exact": columns_ok},
            "coverage": {},
        }

    decision_values = pd.DatetimeIndex(panel.index.get_level_values("decision_ts"))
    ccy_values = panel.index.get_level_values("ccy")
    source_ts = pd.to_datetime(panel["source_ts"])
    source_age = panel["source_age_seconds"]
    matched = source_ts.notna()
    unmatched = ~matched
    counts = pd.Series(ccy_values).value_counts()
    observed_decisions = pd.DatetimeIndex(decision_values.unique()).sort_values()
    expected_seconds = (decision_values.to_series(index=panel.index) - source_ts).dt.total_seconds()
    age_matches = bool(
        source_age[matched].reset_index(drop=True).equals(
            expected_seconds[matched].reset_index(drop=True)
        )
    )
    raw_missing_when_unmatched = bool(panel.loc[unmatched, METRICS_COLUMNS].isna().all().all())
    checks = {
        "index_names": True,
        "columns_exact": True,
        "index_unique": bool(panel.index.is_unique),
        "index_monotonic": bool(panel.index.is_monotonic_increasing),
        "ccys_exact": set(ccy_values) == set(selected),
        "rows_exact": len(panel) == len(decisions) * len(selected),
        "rows_per_ccy_exact": all(int(counts.get(ccy, 0)) == len(decisions) for ccy in selected),
        "decision_grid_exact": observed_decisions.equals(decisions),
        "no_future_source": bool((source_ts[matched].array <= decision_values[matched]).all()),
        "source_age_nonnegative": bool((source_age[matched] >= 0).all()),
        "source_age_within_limit": bool(
            (source_age[matched] <= tolerance.total_seconds()).all()
        ),
        "source_age_matches_timestamps": age_matches,
        "unmatched_age_is_missing": bool(source_age[unmatched].isna().all()),
        "unmatched_metrics_are_missing": raw_missing_when_unmatched,
        "no_inf": not bool(np_isinf(panel[METRICS_COLUMNS]).any().any()),
    }
    coverage = {}
    for ccy in selected:
        rows = panel.xs(ccy, level="ccy")
        available = rows["source_ts"].notna()
        n_matched = int(available.sum())
        if n_matched:
            first_decision = available[available].index[0]
            last_decision = available[available].index[-1]
            active = rows.loc[first_decision:last_decision]
            internal_missing = active["source_ts"].isna()
            missing_runs = internal_missing.groupby(
                internal_missing.ne(internal_missing.shift()).cumsum()
            ).sum()
            max_internal_gap = int(missing_runs.max()) if bool(internal_missing.any()) else 0
            missing_before = int(rows.loc[:first_decision, "source_ts"].isna().sum())
            missing_after = int(rows.loc[last_decision:, "source_ts"].isna().sum())
        else:
            first_decision = last_decision = None
            internal_missing = pd.Series(dtype=bool)
            max_internal_gap = 0
            missing_before = len(rows)
            missing_after = 0
        coverage[ccy] = {
            "matched": n_matched,
            "missing": int(len(rows) - n_matched),
            "match_rate": n_matched / len(rows) if len(rows) else 0.0,
            "first_decision_with_source": str(first_decision) if first_decision is not None else None,
            "last_decision_with_source": str(last_decision) if last_decision is not None else None,
            "first_source": str(rows["source_ts"].dropna().min()) if n_matched else None,
            "last_source": str(rows["source_ts"].dropna().max()) if n_matched else None,
            "missing_before_first_source": missing_before,
            "missing_between_first_last": int(internal_missing.sum()),
            "missing_after_last_source": missing_after,
            "max_internal_gap_hours": max_internal_gap,
        }
    internal_missing_total = sum(
        item["missing_between_first_last"] for item in coverage.values()
    )
    return {
        "passed": all(checks.values()),
        "rows": int(len(panel)),
        "expected_rows": int(len(decisions) * len(selected)),
        "matched_rows": int(matched.sum()),
        "missing_rows": int(unmatched.sum()),
        "internal_missing_rows": internal_missing_total,
        "ccys_with_internal_missing": sum(
            item["missing_between_first_last"] > 0 for item in coverage.values()
        ),
        "max_observed_source_age_seconds": (
            float(source_age[matched].max()) if bool(matched.any()) else None
        ),
        "checks": checks,
        "coverage": coverage,
    }


def write_hourly_metrics_panel(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    root: str | Path = DATA_DIR,
    ccys: Iterable[str] | None = None,
    max_source_age: str | pd.Timedelta = DEFAULT_MAX_SOURCE_AGE,
    output_path: str | Path = DEFAULT_PANEL_PATH,
) -> dict:
    """原子写入研究面板和并列 provenance，返回可审计摘要。"""
    selected = _normalise_ccys(ccys)
    decisions = _hourly_grid(start, end)
    tolerance = _source_age(max_source_age)
    panel = build_hourly_metrics_panel(
        decisions[0],
        decisions[-1],
        root=root,
        ccys=selected,
        max_source_age=tolerance,
    )
    report = audit_hourly_metrics_panel(
        panel,
        start=decisions[0],
        end=decisions[-1],
        ccys=selected,
        max_source_age=tolerance,
    )
    output = Path(output_path)
    _atomic_write_parquet(output, panel)
    output_sha256 = hashlib.sha256(output.read_bytes()).hexdigest()
    source_audit = audit_vision_metrics(root=root, ccys=selected)
    source_provenance_sha256 = {}
    symbol_map = {}
    for ccy in selected:
        mapping = BINANCE_SYMBOL_MAP[ccy]
        provenance_path = binance_dir(root, mapping["symbol"]) / "provenance.json"
        source_provenance_sha256[ccy] = hashlib.sha256(provenance_path.read_bytes()).hexdigest()
        symbol_map[ccy] = {
            "symbol": mapping["symbol"],
            "price_scale": mapping["scale"],
        }

    provenance = {
        "schema_version": PANEL_SCHEMA_VERSION,
        "ready": bool(report["passed"] and source_audit["passed"]),
        "research_only": True,
        "data_inputs_registered": False,
        "hypothesis_count_increment": 0,
        "trust_mode": "binance_vision_archive_asof_panel",
        "timestamp_policy": (
            "UTC naive；按原始 create_time backward as-of；不向下取整；"
            "source_ts 必须 <= decision_ts；超最大陈旧度显式留空"
        ),
        "start": str(decisions[0]),
        "end": str(decisions[-1]),
        "frequency": "1h",
        "max_source_age_seconds": float(tolerance.total_seconds()),
        "ccys": list(selected),
        "symbol_map": symbol_map,
        "source_latest": source_audit["latest"],
        "source_archives": source_audit["archives_total"],
        "source_rows": source_audit["rows_total"],
        "source_provenance_sha256": source_provenance_sha256,
        "panel_sha256": output_sha256,
        "panel_audit": report,
        "output_path": str(output),
        "updated_at": _utc_iso(),
        "note": "假设中立原始面板；未计算收益、未筛参数、未接 v2 miner。",
    }
    provenance_path = output.with_suffix(".provenance.json")
    _atomic_write_json(provenance_path, provenance)
    return {
        "ready": provenance["ready"],
        "path": str(output),
        "provenance_path": str(provenance_path),
        "sha256": output_sha256,
        "start": provenance["start"],
        "end": provenance["end"],
        "ccys": len(selected),
        "rows": report["rows"],
        "matched_rows": report["matched_rows"],
        "missing_rows": report["missing_rows"],
        "max_observed_source_age_seconds": report["max_observed_source_age_seconds"],
    }
