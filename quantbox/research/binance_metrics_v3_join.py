"""Binance metrics × OKX OHLCV/funding 的零 N 点时连接层。

承重时间语义：决策时刻 ``t`` 只读取 ``open_time=t-1h``、恰在 ``t`` 闭合的
OKX K 线；``open_time=t`` 的整根 K 线是计算/发布隔离窗，其数值不进入产物；若以后
产生信号，只能在 ``open_time=t+1h`` 成交。本模块只登记这个未来成交**时点**，不写
入场价、退出价、收益、标签或 PnL，因此仍是 Phase 1 数据工程，不消费研究账本 N。
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from quantbox.data.binance_metrics_panel import (
    DEFAULT_PANEL_PATH as DEFAULT_METRICS_PANEL_PATH,
    METRICS_COLUMNS,
    PANEL_COLUMNS as METRICS_PANEL_COLUMNS,
)
from quantbox.data.crypto_universe import RESEARCH_ADMITTED, universe_fingerprint
from quantbox.data.perpetual import _atomic_write_json, _atomic_write_parquet, _utc_iso
from quantbox.paths import DATA_DIR
from quantbox.research.candidate_spec_v2 import HISTORY_END

JOIN_SCHEMA_VERSION = 1
OKX_OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]
DEFAULT_FUNDING_MAX_AGE = pd.Timedelta(hours=12)
DEFAULT_OKX_ROOT = DATA_DIR / "crypto_perp" / "okx"
DEFAULT_JOIN_PATH = DATA_DIR / "crypto_research" / "binance_metrics_okx_pit_v1.parquet"
JOIN_COLUMNS = [
    "metrics_source_ts",
    "metrics_source_age_seconds",
    *METRICS_COLUMNS,
    "closed_bar_open_ts",
    *[f"closed_{column}" for column in OKX_OHLCV_COLUMNS],
    "embargo_bar_present",
    "entry_bar_open_ts",
    "funding_source_ts",
    "funding_source_age_seconds",
    "funding_rate",
    "funding_in_known_gap",
    "metrics_all_positive",
    "oi_metrics_positive",
    "flow_metrics_positive",
    "top_metrics_positive",
    "oi_prior_valid_hours",
    "flow_prior_valid_hours",
    "top_prior_valid_hours",
    "oi_warmup_ready",
    "flow_warmup_ready",
    "top_warmup_ready",
    "oi_1h_structure_ok",
    "price_timeline_ready",
    "funding_ready",
    "m1_join_ready",
    "m2_join_ready",
    "m3_join_ready",
    "research_ready",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# —— 纸面前向测试的越界许可（2026-09-28，protocols/paper_m1_v1.json）——
#
# HISTORY_END 之后是前瞻专用区，`_hourly_grid` 对越界 end 一律拒绝。M1 纸面测试需要
# 把**同一个**连接层跑过边界，读到那次读取的 as_of 为止。这个对象就是那一次的许可：
#
# - **只由** `v2_paper_m1` 铸造，而且是在纸面账本里已经写下 read_open 条目之后
#   （`read_entry_hash` 指向那一条）--先记账、后建连接，崩溃也留痕；
# - 本模块自己校验协议名、两个哈希与 as_of，畸形许可证不能放宽网格；
# - 没有许可证的调用照旧得到历史拒绝，一个字都没变；`write_pit_join` 不接许可证，
#   研究路径上的 PIT 制品永远止于 HISTORY_END。
#
# 防的是"顺手一调就读进前瞻区"的事故，不是恶意；守卫测试扫源码，钉住除
# `v2_paper_m1` 与测试外没有第二处构造它。
PAPER_GRANT_PROTOCOLS = frozenset({"paper_m1_v1"})
_GRANT_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class PaperForwardGrant:
    """Permission for one logged paper-test read to build the join past HISTORY_END."""

    protocol_id: str
    protocol_sha256: str
    as_of: str            # UTC hour; the last decision hour the grid may contain
    read_entry_hash: str  # the paper-ledger read_open entry this build belongs to


def paper_grant_ceiling(grant: Any) -> pd.Timestamp:
    """The last decision hour a grant allows.  Fail closed on anything malformed."""
    if not isinstance(grant, PaperForwardGrant):
        raise ValueError("越过 HISTORY_END 的连接只接受 PaperForwardGrant")
    if grant.protocol_id not in PAPER_GRANT_PROTOCOLS:
        raise ValueError(f"未知纸面协议: {grant.protocol_id!r}")
    for name in ("protocol_sha256", "read_entry_hash"):
        digest = getattr(grant, name)
        if not (isinstance(digest, str) and _GRANT_HASH_RE.fullmatch(digest)):
            raise ValueError(f"纸面许可 {name} 不是 64 位十六进制哈希")
    if not isinstance(grant.as_of, str):
        raise ValueError("纸面许可 as_of 必须是字符串")
    ceiling = _utc_naive(grant.as_of, name="grant.as_of")
    if ceiling != ceiling.floor("h") or ceiling <= pd.Timestamp(HISTORY_END):
        raise ValueError(
            f"纸面许可 as_of {grant.as_of!r} 必须是晚于 {HISTORY_END} 的 UTC 整点"
        )
    return ceiling


def _utc_naive(value: str | pd.Timestamp, *, name: str) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise ValueError(f"{name} 不是有效时间: {value!r}")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def _hourly_grid(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    forward_grant: PaperForwardGrant | None = None,
) -> pd.DatetimeIndex:
    start_ts = _utc_naive(start, name="start")
    end_ts = _utc_naive(end, name="end")
    if end_ts < start_ts:
        raise ValueError(f"end 早于 start: {end_ts} < {start_ts}")
    if start_ts != start_ts.floor("h") or end_ts != end_ts.floor("h"):
        raise ValueError("start/end 必须是 UTC 整点")
    if end_ts > pd.Timestamp(HISTORY_END) and (
        forward_grant is None or end_ts > paper_grant_ceiling(forward_grant)
    ):
        raise ValueError(
            f"end {end_ts} 侵入 v2 前瞻专用区（历史沙盒上界 {HISTORY_END} 00:00:00）"
        )
    # parquet 源可能分别保存为 datetime64[ms]/[us]/[ns]；merge_asof 要求两侧
    # dtype 精度完全一致。统一到 ns 只提升表示精度，不改变任何时点或做取整。
    return pd.date_range(start_ts, end_ts, freq="1h", name="decision_ts").as_unit("ns")


def _normalise_ccys(ccys: Iterable[str] | None) -> tuple[str, ...]:
    selected = tuple(sorted(RESEARCH_ADMITTED)) if ccys is None else tuple(
        str(ccy).strip().upper() for ccy in ccys if str(ccy).strip()
    )
    if not selected:
        raise ValueError("ccys 不能为空")
    if len(set(selected)) != len(selected):
        raise ValueError(f"ccys 含重复项: {selected}")
    outside = sorted(set(selected) - set(RESEARCH_ADMITTED))
    if outside:
        raise ValueError(f"ccys 不在研究准入闭集: {outside}")
    return selected


def _validate_time_frame(
    frame: pd.DataFrame,
    *,
    required_columns: list[str],
    name: str,
) -> pd.DataFrame:
    missing = sorted(set(required_columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{name} 缺列: {missing}")
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{name} 索引必须是 DatetimeIndex")
    out = frame.copy()
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    out.index = out.index.as_unit("ns")
    if out.empty or not out.index.is_unique or not out.index.is_monotonic_increasing:
        raise ValueError(f"{name} 必须非空、索引唯一且单调递增")
    if not bool((out.index == out.index.floor("h")).all()) and name == "ohlcv_1h":
        raise ValueError("ohlcv_1h 含非整点 open_time")
    numeric = out[required_columns].select_dtypes(include="number")
    if bool(np.isinf(numeric).any().any()):
        raise ValueError(f"{name} 含无穷值")
    return out


def _load_known_gaps(path: Path) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if not path.exists():
        return []
    doc = json.loads(path.read_text(encoding="utf-8"))
    gaps = []
    for item in doc.get("gaps", []):
        after = _utc_naive(item["after"], name="gap.after")
        before = _utc_naive(item["before"], name="gap.before")
        if before <= after:
            raise ValueError(f"funding gap 边界非法: {after} -> {before}")
        gaps.append((after, before))
    return gaps


def _load_metrics_panel(
    path: Path,
    decisions: pd.DatetimeIndex,
    selected: tuple[str, ...],
) -> tuple[pd.DataFrame, dict]:
    provenance_path = path.with_suffix(".provenance.json")
    if not path.is_file() or not provenance_path.is_file():
        raise ValueError(f"metrics 面板或 provenance 不存在: {path}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    actual_hash = _sha256(path)
    if not provenance.get("ready") or provenance.get("panel_sha256") != actual_hash:
        raise ValueError("metrics 面板未 ready 或 SHA-256 与 provenance 不一致")
    if provenance.get("data_inputs_registered") is not False:
        raise ValueError("metrics 面板 research-only 标记异常")

    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.MultiIndex):
        raise ValueError("metrics 面板索引不是 MultiIndex")
    if list(frame.index.names) != ["decision_ts", "ccy"]:
        raise ValueError(f"metrics 面板索引名异常: {frame.index.names}")
    if list(frame.columns) != METRICS_PANEL_COLUMNS:
        raise ValueError("metrics 面板列闭集异常")
    decision_values = pd.DatetimeIndex(frame.index.get_level_values("decision_ts"))
    ccy_values = frame.index.get_level_values("ccy")
    keep = (
        (decision_values >= decisions[0])
        & (decision_values <= decisions[-1])
        & ccy_values.isin(selected)
    )
    sliced = frame.loc[keep].sort_index()
    expected_rows = len(decisions) * len(selected)
    if len(sliced) != expected_rows or not sliced.index.is_unique:
        raise ValueError(
            f"metrics 面板窗口不是完整网格: rows={len(sliced)}, expected={expected_rows}"
        )
    for ccy in selected:
        if not pd.DatetimeIndex(sliced.xs(ccy, level="ccy").index).equals(decisions):
            raise ValueError(f"{ccy}: metrics 决策网格不完整")
    return sliced, provenance


def _align_funding(
    decisions: pd.DatetimeIndex,
    funding: pd.DataFrame,
    *,
    max_age: pd.Timedelta,
) -> pd.DataFrame:
    left = pd.DataFrame({"decision_ts": decisions})
    right = funding[["rate"]].reset_index(names="funding_source_ts").rename(
        columns={"rate": "funding_rate"}
    )
    aligned = pd.merge_asof(
        left,
        right,
        left_on="decision_ts",
        right_on="funding_source_ts",
        direction="backward",
        tolerance=max_age,
        allow_exact_matches=True,
    )
    aligned["funding_source_age_seconds"] = (
        aligned["decision_ts"] - aligned["funding_source_ts"]
    ).dt.total_seconds()
    return aligned.set_index("decision_ts")


def _align_symbol(
    ccy: str,
    decisions: pd.DatetimeIndex,
    metrics: pd.DataFrame,
    ohlcv: pd.DataFrame,
    funding: pd.DataFrame,
    gaps: list[tuple[pd.Timestamp, pd.Timestamp]],
    *,
    funding_max_age: pd.Timedelta,
) -> pd.DataFrame:
    out = metrics.reindex(decisions).rename(columns={
        "source_ts": "metrics_source_ts",
        "source_age_seconds": "metrics_source_age_seconds",
    })

    closed_targets = decisions - pd.Timedelta(hours=1)
    closed = ohlcv.reindex(closed_targets)[OKX_OHLCV_COLUMNS].copy()
    closed.index = decisions
    closed.columns = [f"closed_{column}" for column in closed.columns]
    closed_present = closed_targets.isin(ohlcv.index)
    closed_finite = closed.notna().all(axis=1) & ~np.isinf(closed).any(axis=1)
    closed_prices_positive = (closed[[
        "closed_open", "closed_high", "closed_low", "closed_close",
    ]] > 0).all(axis=1)
    closed_volume_valid = closed["closed_volume"] >= 0
    closed_ready = closed_present & closed_finite & closed_prices_positive & closed_volume_valid
    closed_ts = pd.Series(pd.NaT, index=decisions, dtype="datetime64[ns]")
    closed_ts.loc[closed_ready] = closed_targets[closed_ready]
    out["closed_bar_open_ts"] = closed_ts
    out = out.join(closed)

    embargo_present = pd.Series(decisions.isin(ohlcv.index), index=decisions)
    out["embargo_bar_present"] = embargo_present

    positions = ohlcv.index.searchsorted(decisions, side="right")
    entry_candidate = pd.Series(pd.NaT, index=decisions, dtype="datetime64[ns]")
    has_candidate = positions < len(ohlcv.index)
    entry_candidate.loc[has_candidate] = ohlcv.index.take(positions[has_candidate])
    entry_exact = entry_candidate == decisions + pd.Timedelta(hours=1)
    out["entry_bar_open_ts"] = entry_candidate.where(entry_exact)

    funding_aligned = _align_funding(decisions, funding, max_age=funding_max_age)
    out = out.join(funding_aligned)
    in_gap = pd.Series(False, index=decisions)
    for after, before in gaps:
        in_gap |= (decisions > after) & (decisions < before)
    out["funding_in_known_gap"] = in_gap

    metrics_numeric = out[METRICS_COLUMNS]
    metrics_all_positive = metrics_numeric.notna().all(axis=1) & (metrics_numeric > 0).all(axis=1)
    out["metrics_all_positive"] = metrics_all_positive
    oi_valid = out["sum_open_interest_value"].notna() & (
        out["sum_open_interest_value"] > 0
    )
    flow_valid = oi_valid & out["sum_taker_long_short_vol_ratio"].notna() & (
        out["sum_taker_long_short_vol_ratio"] > 0
    )
    top_valid = (
        oi_valid
        & out["count_toptrader_long_short_ratio"].notna()
        & (out["count_toptrader_long_short_ratio"] > 0)
        & out["sum_toptrader_long_short_ratio"].notna()
        & (out["sum_toptrader_long_short_ratio"] > 0)
    )
    out["oi_metrics_positive"] = oi_valid
    out["flow_metrics_positive"] = flow_valid
    out["top_metrics_positive"] = top_valid

    def _history_ready(valid: pd.Series) -> tuple[pd.Series, pd.Series]:
        prior = valid.shift(1, fill_value=False).cumsum().astype("int32")
        if bool(valid.any()):
            first_valid = valid[valid].index[0]
            calendar = decisions >= first_valid + pd.Timedelta(days=30)
        else:
            calendar = np.zeros(len(decisions), dtype=bool)
        return prior, pd.Series(calendar & (prior >= 720), index=decisions)

    oi_prior, oi_warmup = _history_ready(oi_valid)
    flow_prior, flow_warmup = _history_ready(flow_valid)
    top_prior, top_warmup = _history_ready(top_valid)
    out["oi_prior_valid_hours"] = oi_prior
    out["flow_prior_valid_hours"] = flow_prior
    out["top_prior_valid_hours"] = top_prior
    out["oi_warmup_ready"] = oi_warmup
    out["flow_warmup_ready"] = flow_warmup
    out["top_warmup_ready"] = top_warmup

    oi_value = out["sum_open_interest_value"].where(
        out["sum_open_interest_value"] > 0
    )
    oi_delta_1h = np.log(oi_value).diff()
    out["oi_1h_structure_ok"] = oi_delta_1h.notna() & (oi_delta_1h.abs() <= np.log(2.0))
    out["price_timeline_ready"] = closed_ready & embargo_present & entry_exact
    out["funding_ready"] = (
        out["funding_source_ts"].notna()
        & out["funding_rate"].notna()
        & ~out["funding_in_known_gap"]
    )
    common_ready = (
        out["oi_1h_structure_ok"]
        & out["price_timeline_ready"]
        & out["funding_ready"]
    )
    out["m1_join_ready"] = out["oi_metrics_positive"] & out["oi_warmup_ready"] & common_ready
    out["m2_join_ready"] = (
        out["flow_metrics_positive"] & out["flow_warmup_ready"] & common_ready
    )
    out["m3_join_ready"] = out["top_metrics_positive"] & out["top_warmup_ready"] & common_ready
    out["research_ready"] = (
        out["m1_join_ready"] & out["m2_join_ready"] & out["m3_join_ready"]
    )
    out["ccy"] = ccy
    return out.set_index("ccy", append=True)[JOIN_COLUMNS]


def build_pit_join(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    metrics_panel_path: str | Path = DEFAULT_METRICS_PANEL_PATH,
    okx_root: str | Path = DEFAULT_OKX_ROOT,
    ccys: Iterable[str] | None = None,
    funding_max_age: str | pd.Timedelta = DEFAULT_FUNDING_MAX_AGE,
    forward_grant: PaperForwardGrant | None = None,
) -> pd.DataFrame:
    """构建 ``decision_ts × research ccy`` 的点时连接面板。

    `forward_grant`（2026-09-28，paper_m1_v1）：只有纸面测试在账本先记 read_open 后
    铸造的许可证能让网格越过 HISTORY_END，而且不超过许可证的 as_of；其余调用逐字照旧。
    """
    decisions = _hourly_grid(start, end, forward_grant=forward_grant)
    selected = _normalise_ccys(ccys)
    max_age = pd.Timedelta(funding_max_age)
    if pd.isna(max_age) or max_age <= pd.Timedelta(0):
        raise ValueError("funding_max_age 必须为正")
    metrics, _provenance = _load_metrics_panel(
        Path(metrics_panel_path), decisions, selected,
    )
    root = Path(okx_root)
    parts = []
    for ccy in selected:
        folder = root / f"{ccy}-USDT-SWAP"
        ohlcv_path = folder / "ohlcv_1h.parquet"
        funding_path = folder / "funding.parquet"
        if not ohlcv_path.is_file() or not funding_path.is_file():
            raise ValueError(f"{ccy}: OKX ohlcv/funding 文件缺失")
        ohlcv = _validate_time_frame(
            pd.read_parquet(ohlcv_path),
            required_columns=OKX_OHLCV_COLUMNS,
            name="ohlcv_1h",
        )
        funding = _validate_time_frame(
            pd.read_parquet(funding_path),
            required_columns=["rate"],
            name="funding",
        )
        # 只截取连接所需边界；entry 需要 end+1h，closed 需要 start-1h。
        ohlcv = ohlcv.loc[decisions[0] - pd.Timedelta(hours=1):decisions[-1] + pd.Timedelta(hours=1)]
        funding = funding.loc[decisions[0] - max_age:decisions[-1]]
        gaps = _load_known_gaps(folder / "funding_known_gaps.json")
        ccy_metrics = metrics.xs(ccy, level="ccy")
        parts.append(_align_symbol(
            ccy,
            decisions,
            ccy_metrics,
            ohlcv,
            funding,
            gaps,
            funding_max_age=max_age,
        ))
    joined = pd.concat(parts).sort_index()
    joined.index = joined.index.set_names(["decision_ts", "ccy"])
    report = audit_pit_join(
        joined,
        start=decisions[0],
        end=decisions[-1],
        ccys=selected,
        funding_max_age=max_age,
        forward_grant=forward_grant,
    )
    if not report["passed"]:
        failed = [name for name, passed in report["checks"].items() if not passed]
        raise AssertionError(f"PIT join 构建后审计失败: {failed}")
    return joined


def audit_pit_join(
    panel: pd.DataFrame,
    *,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    ccys: Iterable[str],
    funding_max_age: str | pd.Timedelta = DEFAULT_FUNDING_MAX_AGE,
    forward_grant: PaperForwardGrant | None = None,
) -> dict:
    """审计完整网格与三时点纪律；不读取任何收益。越界网格同样只认纸面许可证。"""
    decisions = _hourly_grid(start, end, forward_grant=forward_grant)
    selected = _normalise_ccys(ccys)
    max_age = pd.Timedelta(funding_max_age)
    index_ok = isinstance(panel.index, pd.MultiIndex) and list(panel.index.names) == [
        "decision_ts", "ccy",
    ]
    columns_ok = list(panel.columns) == JOIN_COLUMNS
    if not index_ok or not columns_ok:
        return {
            "passed": False,
            "checks": {"index_names": index_ok, "columns_exact": columns_ok},
            "rows": int(len(panel)),
            "expected_rows": int(len(decisions) * len(selected)),
        }

    decision_values = pd.DatetimeIndex(panel.index.get_level_values("decision_ts"))
    ccy_values = panel.index.get_level_values("ccy")
    metrics_source = pd.to_datetime(panel["metrics_source_ts"])
    closed_source = pd.to_datetime(panel["closed_bar_open_ts"])
    entry_source = pd.to_datetime(panel["entry_bar_open_ts"])
    funding_source = pd.to_datetime(panel["funding_source_ts"])
    matched_metrics = metrics_source.notna()
    matched_closed = closed_source.notna()
    matched_entry = entry_source.notna()
    matched_funding = funding_source.notna()
    counts = pd.Series(ccy_values).value_counts()
    observed_decisions = pd.DatetimeIndex(decision_values.unique()).sort_values()
    forbidden = (
        "forward_return", "future_return", "entry_price", "exit_price", "pnl", "label", "target",
    )
    checks = {
        "index_names": True,
        "columns_exact": True,
        "index_unique": bool(panel.index.is_unique),
        "index_monotonic": bool(panel.index.is_monotonic_increasing),
        "rows_exact": len(panel) == len(decisions) * len(selected),
        "rows_per_ccy_exact": all(int(counts.get(ccy, 0)) == len(decisions) for ccy in selected),
        "ccys_exact": set(ccy_values) == set(selected),
        "decision_grid_exact": observed_decisions.equals(decisions),
        "metrics_not_future": bool((metrics_source[matched_metrics].array <= decision_values[matched_metrics]).all()),
        "closed_bar_exactly_previous_hour": bool(
            (closed_source[matched_closed].array + pd.Timedelta(hours=1)
             == decision_values[matched_closed]).all()
        ),
        "entry_bar_exactly_next_hour": bool(
            (entry_source[matched_entry].array
             == decision_values[matched_entry] + pd.Timedelta(hours=1)).all()
        ),
        "funding_not_future": bool(
            (funding_source[matched_funding].array <= decision_values[matched_funding]).all()
        ),
        "funding_age_within_limit": bool(
            (panel.loc[matched_funding, "funding_source_age_seconds"] >= 0).all()
            and (panel.loc[matched_funding, "funding_source_age_seconds"]
                 <= max_age.total_seconds()).all()
        ),
        "no_performance_labels": not any(
            token in column.lower() for column in panel.columns for token in forbidden
        ),
        "no_inf": not bool(np.isinf(panel.select_dtypes(include="number")).any().any()),
    }

    recomputed_positive = panel[METRICS_COLUMNS].notna().all(axis=1) & (
        panel[METRICS_COLUMNS] > 0
    ).all(axis=1)
    recomputed_oi = panel["sum_open_interest_value"].notna() & (
        panel["sum_open_interest_value"] > 0
    )
    recomputed_flow = (
        recomputed_oi
        & panel["sum_taker_long_short_vol_ratio"].notna()
        & (panel["sum_taker_long_short_vol_ratio"] > 0)
    )
    recomputed_top = (
        recomputed_oi
        & panel["count_toptrader_long_short_ratio"].notna()
        & (panel["count_toptrader_long_short_ratio"] > 0)
        & panel["sum_toptrader_long_short_ratio"].notna()
        & (panel["sum_toptrader_long_short_ratio"] > 0)
    )
    recomputed_price = (
        panel["closed_bar_open_ts"].notna()
        & panel["embargo_bar_present"]
        & panel["entry_bar_open_ts"].notna()
    )
    recomputed_funding = (
        panel["funding_source_ts"].notna()
        & panel["funding_rate"].notna()
        & ~panel["funding_in_known_gap"]
    )
    history_matches = True
    structure_matches = True
    mechanism_matches = True
    for ccy in selected:
        rows = panel.xs(ccy, level="ccy")

        def _expected_history(valid: pd.Series) -> tuple[pd.Series, pd.Series]:
            prior = valid.shift(1, fill_value=False).cumsum().astype("int32")
            if bool(valid.any()):
                first_valid = valid[valid].index[0]
                warm = (valid.index >= first_valid + pd.Timedelta(days=30)) & (prior >= 720)
            else:
                warm = np.zeros(len(valid), dtype=bool)
            return prior, pd.Series(warm, index=valid.index)

        expected = {
            "oi": _expected_history(rows["oi_metrics_positive"]),
            "flow": _expected_history(rows["flow_metrics_positive"]),
            "top": _expected_history(rows["top_metrics_positive"]),
        }
        for prefix, (prior, warm) in expected.items():
            history_matches &= bool(rows[f"{prefix}_prior_valid_hours"].equals(prior))
            history_matches &= bool(rows[f"{prefix}_warmup_ready"].equals(warm))
        oi = rows["sum_open_interest_value"].where(rows["sum_open_interest_value"] > 0)
        expected_structure = np.log(oi).diff().abs().le(np.log(2.0)) & np.log(oi).diff().notna()
        structure_matches &= bool(rows["oi_1h_structure_ok"].equals(expected_structure))
        expected_m1 = (
            rows["oi_metrics_positive"] & rows["oi_warmup_ready"]
            & rows["oi_1h_structure_ok"] & rows["price_timeline_ready"]
            & rows["funding_ready"]
        )
        expected_m2 = (
            rows["flow_metrics_positive"] & rows["flow_warmup_ready"]
            & rows["oi_1h_structure_ok"] & rows["price_timeline_ready"]
            & rows["funding_ready"]
        )
        expected_m3 = (
            rows["top_metrics_positive"] & rows["top_warmup_ready"]
            & rows["oi_1h_structure_ok"] & rows["price_timeline_ready"]
            & rows["funding_ready"]
        )
        mechanism_matches &= bool(rows["m1_join_ready"].equals(expected_m1))
        mechanism_matches &= bool(rows["m2_join_ready"].equals(expected_m2))
        mechanism_matches &= bool(rows["m3_join_ready"].equals(expected_m3))
    recomputed_research = panel["m1_join_ready"] & panel["m2_join_ready"] & panel["m3_join_ready"]
    checks.update({
        "metrics_flag_matches": bool(panel["metrics_all_positive"].equals(recomputed_positive)),
        "oi_flag_matches": bool(panel["oi_metrics_positive"].equals(recomputed_oi)),
        "flow_flag_matches": bool(panel["flow_metrics_positive"].equals(recomputed_flow)),
        "top_flag_matches": bool(panel["top_metrics_positive"].equals(recomputed_top)),
        "price_flag_matches": bool(panel["price_timeline_ready"].equals(recomputed_price)),
        "funding_flag_matches": bool(panel["funding_ready"].equals(recomputed_funding)),
        "history_flags_match": history_matches,
        "oi_structure_flag_matches": structure_matches,
        "mechanism_flags_match": mechanism_matches,
        "research_flag_matches": bool(panel["research_ready"].equals(recomputed_research)),
    })

    def _width_report(column: str) -> dict:
        width = panel[column].groupby(level="decision_ts").sum().astype(int)
        width_ge_8 = width >= 8
        return {
            "ready_rows": int(panel[column].sum()),
            "first_width_ge_8": (
                str(width_ge_8[width_ge_8].index[0]) if bool(width_ge_8.any()) else None
            ),
            "hours_width_ge_8": int(width_ge_8.sum()),
            "width": {
                "min": int(width.min()),
                "p01": float(width.quantile(0.01)),
                "p10": float(width.quantile(0.10)),
                "median": float(width.median()),
                "p90": float(width.quantile(0.90)),
                "max": int(width.max()),
                "last": int(width.iloc[-1]),
            },
        }

    mechanisms = {
        "M1": _width_report("m1_join_ready"),
        "M2": _width_report("m2_join_ready"),
        "M3": _width_report("m3_join_ready"),
        "all_inputs": _width_report("research_ready"),
    }
    coverage = {}
    for ccy in selected:
        rows = panel.xs(ccy, level="ccy")
        ready = rows["research_ready"]
        coverage[ccy] = {
            "metrics_rows": int(rows["metrics_source_ts"].notna().sum()),
            "price_timeline_rows": int(rows["price_timeline_ready"].sum()),
            "funding_rows": int(rows["funding_ready"].sum()),
            "research_ready_rows": int(ready.sum()),
            "m1_join_ready_rows": int(rows["m1_join_ready"].sum()),
            "m2_join_ready_rows": int(rows["m2_join_ready"].sum()),
            "m3_join_ready_rows": int(rows["m3_join_ready"].sum()),
            "first_research_ready": str(ready[ready].index[0]) if bool(ready.any()) else None,
            "last_research_ready": str(ready[ready].index[-1]) if bool(ready.any()) else None,
        }
    return {
        "passed": all(checks.values()),
        "rows": int(len(panel)),
        "expected_rows": int(len(decisions) * len(selected)),
        "checks": checks,
        "research_ready_rows": int(panel["research_ready"].sum()),
        "mechanisms": mechanisms,
        "coverage": coverage,
    }


def write_pit_join(
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    *,
    metrics_panel_path: str | Path = DEFAULT_METRICS_PANEL_PATH,
    okx_root: str | Path = DEFAULT_OKX_ROOT,
    ccys: Iterable[str] | None = None,
    funding_max_age: str | pd.Timedelta = DEFAULT_FUNDING_MAX_AGE,
    output_path: str | Path = DEFAULT_JOIN_PATH,
) -> dict:
    """原子写入 PIT join 与 provenance；产物不含收益标签。"""
    decisions = _hourly_grid(start, end)
    selected = _normalise_ccys(ccys)
    max_age = pd.Timedelta(funding_max_age)
    metrics_path = Path(metrics_panel_path)
    root = Path(okx_root)
    panel = build_pit_join(
        decisions[0],
        decisions[-1],
        metrics_panel_path=metrics_path,
        okx_root=root,
        ccys=selected,
        funding_max_age=max_age,
    )
    report = audit_pit_join(
        panel,
        start=decisions[0],
        end=decisions[-1],
        ccys=selected,
        funding_max_age=max_age,
    )
    output = Path(output_path)
    _atomic_write_parquet(output, panel)
    output_hash = _sha256(output)
    source_hashes = {
        "metrics_panel": _sha256(metrics_path),
        "metrics_provenance": _sha256(metrics_path.with_suffix(".provenance.json")),
        "okx": {},
    }
    for ccy in selected:
        folder = root / f"{ccy}-USDT-SWAP"
        item = {
            "ohlcv_1h": _sha256(folder / "ohlcv_1h.parquet"),
            "funding": _sha256(folder / "funding.parquet"),
        }
        gaps_path = folder / "funding_known_gaps.json"
        if gaps_path.exists():
            item["funding_known_gaps"] = _sha256(gaps_path)
        source_hashes["okx"][ccy] = item
    provenance = {
        "schema_version": JOIN_SCHEMA_VERSION,
        "ready": bool(report["passed"]),
        "research_only": True,
        "contains_performance_labels": False,
        "data_inputs_registered": False,
        "hypothesis_count_increment": 0,
        "trust_mode": "binance_vision_metrics_plus_okx_public_pit_join",
        "start": str(decisions[0]),
        "end": str(decisions[-1]),
        "history_end_guard": HISTORY_END,
        "ccys": list(selected),
        "universe_fingerprint": universe_fingerprint(),
        "funding_max_age_seconds": float(max_age.total_seconds()),
        "timeline_policy": (
            "decision t 只读 open_time=t-1h 的已闭合 bar；open_time=t 为隔离窗且不暴露值；"
            "只登记 entry_bar_open_ts=t+1h，不写 entry price/return/label"
        ),
        "source_hashes": source_hashes,
        "panel_sha256": output_hash,
        "panel_audit": report,
        "output_path": str(output),
        "updated_at": _utc_iso(),
    }
    provenance_path = output.with_suffix(".provenance.json")
    _atomic_write_json(provenance_path, provenance)
    return {
        "ready": provenance["ready"],
        "path": str(output),
        "provenance_path": str(provenance_path),
        "sha256": output_hash,
        "start": provenance["start"],
        "end": provenance["end"],
        "ccys": len(selected),
        "rows": report["rows"],
        "research_ready_rows": report["research_ready_rows"],
        "mechanisms": report["mechanisms"],
    }
