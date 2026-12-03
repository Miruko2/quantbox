"""A股可回溯事件深史: 断点续连回填 + 每日归档(全部落 DATA_DIR=仓库 data/, 不碰 C:)。

背景: 价量已深挖约8年, 但回测事件默认只采 months+3≈15个月
(`_events_hist_15m_*.parquet`), 导致 screener 深史多窗 nIC=0。
本模块把已在用的7类可回溯事件(增减持/回购/预告/调研/大宗/解禁/龙虎榜机构)
往更早拉深, 并支持每日落盘归档。

人气/资金流/涨停/新闻无可靠历史接口, 不在此回填。
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd

from quantbox.config import get_config
from quantbox.data._util import call_with_timeout as _call
from quantbox.data.events import _datacenter_report, _norm_code
from quantbox.data.signal_defs import (
    BLOCK_DISCOUNT_TH,
    BLOCK_PREMIUM_TH,
    FORECAST_BIG_PCT,
    HOLDER_DEC_BIG_RATIO,
    HOLDER_INC_BIG_RATIO,
    RELEASE_BIG_RATIO,
    RELEASE_MID_RATIO,
    RELEASE_SMALL_RATIO,
    RESEARCH_HOT_ORGS,
    RESEARCH_MID_ORGS,
)
from quantbox.paths import DATA_DIR

# 可回溯的7类(与 screen_backtest 文档一致)
BACKFILL_SOURCES = (
    "holder",
    "buyback",
    "forecast",
    "research",
    "lhb",
    "block",
    "release",
)

EVENTS_DIRNAME = "events"
HIST_FILENAME = "hist_events.parquet"
MANIFEST_FILENAME = "_backfill_manifest.json"
DAILY_DIRNAME = "daily"
TMP_DIRNAME = "_tmp"

EVENT_COLUMNS = (
    "key",
    "symbol",
    "date",
    "effective_at",
    "known_at",
    "retrieved_at",
    "source",
    "lineage",
    "record_hash",
)

KEY_SOURCE_PREFIXES = {
    "holder_": "holder",
    "buyback_": "buyback",
    "forecast_": "forecast",
    "research_": "research",
    "lhb_": "lhb",
    "block_": "block",
    "release_": "release",
}


class EventCollectionError(RuntimeError):
    """事件源调用失败；必须向上抛出，不能伪装成“成功但零记录”。"""


def events_root(data_root: Path | None = None) -> Path:
    """事件数据根目录(强制在 DATA_DIR / data_root 下)。"""
    root = Path(data_root) if data_root is not None else DATA_DIR
    return Path(root) / EVENTS_DIRNAME


def hist_events_path(data_root: Path | None = None) -> Path:
    return events_root(data_root) / HIST_FILENAME


def manifest_path(data_root: Path | None = None) -> Path:
    return events_root(data_root) / MANIFEST_FILENAME


def daily_events_dir(data_root: Path | None = None) -> Path:
    return events_root(data_root) / DAILY_DIRNAME


def assert_under_data_root(path: Path, data_root: Path | None = None) -> Path:
    """拒绝写到 DATA_DIR 以外(防误落 C:)。"""
    root = Path(data_root) if data_root is not None else DATA_DIR
    resolved = Path(path).resolve()
    root_res = root.resolve()
    try:
        resolved.relative_to(root_res)
    except ValueError as exc:
        raise RuntimeError(
            f"拒绝写入 DATA_DIR 以外的路径(防落 C 盘): {resolved} 不在 {root_res} 下"
        ) from exc
    return resolved


def pin_temp_to_data(data_root: Path | None = None) -> Path:
    """把进程临时目录钉到 data/_tmp, 避免 akshare/requests 临时文件落到 C:\\Users\\...\\AppData。"""
    root = Path(data_root) if data_root is not None else DATA_DIR
    tmp = assert_under_data_root(root / TMP_DIRNAME, root)
    tmp.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(tmp)
    os.environ["TMP"] = str(tmp)
    os.environ["TMPDIR"] = str(tmp)
    return tmp


def _empty_events() -> pd.DataFrame:
    return pd.DataFrame(columns=list(EVENT_COLUMNS))


def source_for_key(key: str) -> str:
    text = str(key)
    for prefix, source in KEY_SOURCE_PREFIXES.items():
        if text.startswith(prefix):
            return source
    return "unknown"


def _record_hash(row: pd.Series) -> str:
    parts = []
    for col in ("key", "symbol", "effective_at", "known_at", "source"):
        value = row.get(col)
        if pd.isna(value):
            parts.append("")
        elif isinstance(value, pd.Timestamp):
            parts.append(value.isoformat())
        else:
            parts.append(str(value))
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _normalize_events(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return _empty_events()
    out = df.copy()
    out["key"] = out["key"].astype(str)
    out["symbol"] = out["symbol"].map(_norm_code)
    if "effective_at" not in out:
        out["effective_at"] = out.get("date")
    elif "date" in out:
        out["effective_at"] = out["effective_at"].where(out["effective_at"].notna(), out["date"])
    out["effective_at"] = pd.to_datetime(out["effective_at"], errors="coerce").dt.normalize()
    out["date"] = out["effective_at"]  # 兼容现有 screener / ML 调用方
    if "source" not in out:
        out["source"] = out["key"].map(source_for_key)
    else:
        missing_source = out["source"].isna() | (out["source"].astype(str).str.strip() == "")
        out.loc[missing_source, "source"] = out.loc[missing_source, "key"].map(source_for_key)
    out["source"] = out["source"].astype(str)

    if "known_at" not in out:
        out["known_at"] = pd.NaT
    out["known_at"] = pd.to_datetime(out["known_at"], errors="coerce").dt.normalize()
    is_release = out["source"].eq("release") | out["key"].str.startswith("release")
    # 旧三列缓存迁移：公告/交易类事件的 date 本身就是可见日；解禁日不是公告日，禁止猜测。
    legacy_known = out["known_at"].isna() & ~is_release
    out.loc[legacy_known, "known_at"] = out.loc[legacy_known, "effective_at"]

    if "retrieved_at" not in out:
        out["retrieved_at"] = pd.NaT
    out["retrieved_at"] = pd.to_datetime(out["retrieved_at"], errors="coerce")
    if "lineage" not in out:
        out["lineage"] = ""
    missing_lineage = out["lineage"].isna() | (out["lineage"].astype(str).str.strip() == "")
    out.loc[missing_lineage & is_release & out["known_at"].isna(), "lineage"] = "unverified_release_backfill"
    out.loc[missing_lineage & ~is_release, "lineage"] = "legacy_date_proxy"
    out["lineage"] = out["lineage"].astype(str)

    out = out.dropna(subset=["key", "symbol", "date"])
    out = out[out["symbol"].str.len() == 6]
    # 北交所与选股/event_study 口径一致排除
    out = out[~out["symbol"].str.startswith(("8", "4", "92"))]
    # 同一事件多次快照时保留“最早可知”且血缘最强的版本，避免每日抓取造成指纹漂移。
    rank = {
        "daily_snapshot": 4,
        "source_event_date": 3,
        "legacy_date_proxy": 2,
        "unverified_release_backfill": 0,
    }
    out["_verified"] = out["known_at"].notna().astype(int)
    out["_lineage_rank"] = out["lineage"].map(rank).fillna(1)
    out = out.sort_values(
        ["key", "symbol", "date", "source", "_verified", "known_at", "_lineage_rank", "retrieved_at"],
        ascending=[True, True, True, True, False, True, False, True],
        na_position="last",
    )
    out = out.drop_duplicates(["key", "symbol", "date", "source"], keep="first")
    out = out.drop(columns=["_verified", "_lineage_rank"], errors="ignore")
    out["record_hash"] = out.apply(_record_hash, axis=1)
    return out.loc[:, list(EVENT_COLUMNS)].reset_index(drop=True)


def load_hist_events(data_root: Path | None = None) -> pd.DataFrame:
    path = hist_events_path(data_root)
    if not path.exists():
        return _empty_events()
    return _normalize_events(pd.read_parquet(path))


def save_hist_events(df: pd.DataFrame, data_root: Path | None = None) -> Path:
    root = Path(data_root) if data_root is not None else DATA_DIR
    eroot = events_root(root)
    eroot.mkdir(parents=True, exist_ok=True)
    path = assert_under_data_root(hist_events_path(root), root)
    clean = _normalize_events(df)
    tmp_path = assert_under_data_root(path.with_suffix(".parquet.tmp"), root)
    clean.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)
    return path


def merge_into_hist(new_df: pd.DataFrame, data_root: Path | None = None) -> tuple[Path, int]:
    """把新事件并入深史表, 返回 (path, 新增行数)。"""
    old = load_hist_events(data_root)
    merged = _normalize_events(pd.concat([old, new_df], ignore_index=True))
    added = len(merged) - len(old)
    path = save_hist_events(merged, data_root)
    return path, max(added, 0)


def hist_coverage(data_root: Path | None = None) -> dict:
    df = load_hist_events(data_root)
    if df.empty:
        return {
            "rows": 0,
            "min_date": None,
            "max_date": None,
            "n_keys": 0,
            "n_symbols": 0,
            "verified_rows": 0,
            "by_source": {},
        }
    by_source = {}
    for source, group in df.groupby("source"):
        verified = group[group["known_at"].notna()]
        by_source[str(source)] = {
            "rows": int(len(group)),
            "verified_rows": int(len(verified)),
            "min_date": str(pd.Timestamp(group["date"].min()).date()),
            "max_date": str(pd.Timestamp(group["date"].max()).date()),
            "min_known_at": (
                str(pd.Timestamp(verified["known_at"].min()).date()) if not verified.empty else None
            ),
            "max_known_at": (
                str(pd.Timestamp(verified["known_at"].max()).date()) if not verified.empty else None
            ),
        }
    return {
        "rows": int(len(df)),
        "min_date": str(pd.Timestamp(df["date"].min()).date()),
        "max_date": str(pd.Timestamp(df["date"].max()).date()),
        "n_keys": int(df["key"].nunique()),
        "n_symbols": int(df["symbol"].nunique()),
        "verified_rows": int(df["known_at"].notna().sum()),
        "by_source": by_source,
    }


def covers_months(months: int, data_root: Path | None = None, *, as_of=None) -> bool:
    """深史是否覆盖回测所需的 months 窗口(留 14 天容差)。"""
    cov = hist_coverage(data_root)
    if not cov["min_date"]:
        return False
    anchor = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now().normalize()
    need_start = anchor - pd.Timedelta(days=int(months * 30.5) + 14)
    return pd.Timestamp(cov["min_date"]) <= need_start


def event_lineage_report(
    df: pd.DataFrame,
    *,
    start,
    anchor,
    requested_sources: tuple[str, ...] | list[str] | None = None,
    tolerance_days: int = 45,
) -> dict:
    """报告回测窗内各事件源的可知性和覆盖；不把“有几行”冒充完整覆盖。"""
    clean = _normalize_events(df)
    start_ts = pd.Timestamp(start).normalize()
    anchor_ts = pd.Timestamp(anchor).normalize()
    requested = tuple(requested_sources or ())
    scoped = clean[
        (clean["date"] >= start_ts)
        & (clean["date"] <= anchor_ts + pd.Timedelta(days=60))
    ].copy()
    safe = scoped[scoped["known_at"].notna() & (scoped["known_at"] <= anchor_ts)].copy()
    sources = requested or tuple(sorted(safe["source"].unique()))
    by_source = {}
    incomplete = []
    for source in sources:
        raw_src = scoped[scoped["source"] == source]
        safe_src = safe[safe["source"] == source]
        if safe_src.empty:
            complete = False
            min_date = max_date = min_known = None
        else:
            min_date_ts = pd.Timestamp(safe_src["date"].min())
            max_date_ts = pd.Timestamp(safe_src["date"].max())
            min_known_ts = pd.Timestamp(safe_src["known_at"].min())
            # 解禁必须由日快照证明首次可知；普通高频源允许窗口左侧45天事件稀疏容差。
            coverage_start = min_known_ts if source == "release" else min_date_ts
            complete = coverage_start <= start_ts + pd.Timedelta(days=tolerance_days)
            min_date = str(min_date_ts.date())
            max_date = str(max_date_ts.date())
            min_known = str(min_known_ts.date())
        if not complete:
            incomplete.append(source)
        by_source[source] = {
            "rows": int(len(raw_src)),
            "verified_rows": int(len(safe_src)),
            "unverified_rows": int(raw_src["known_at"].isna().sum()),
            "min_date": min_date,
            "max_date": max_date,
            "min_known_at": min_known,
            "complete": bool(complete),
        }
    return {
        "window": [str(start_ts.date()), str(anchor_ts.date())],
        "requested_sources": list(sources),
        "safe_rows": int(len(safe)),
        "unverified_rows_dropped": int(scoped["known_at"].isna().sum()),
        "incomplete_sources": incomplete,
        "by_source": by_source,
    }


# ---------------- 分源采集(按时间窗) ----------------


def _push_rows(
    rows: list[dict],
    key: str,
    sym,
    dt,
    *,
    source: str,
    known_at=None,
    retrieved_at=None,
    lineage: str | None = None,
) -> None:
    sym = _norm_code(sym)
    ts = pd.to_datetime(dt, errors="coerce")
    if not sym or pd.isna(ts):
        return
    known = pd.to_datetime(known_at, errors="coerce") if known_at is not None else pd.NaT
    if pd.isna(known) and source != "release":
        known = ts
    if lineage is None:
        lineage = "source_event_date" if source != "release" else "unverified_release_backfill"
    rows.append({
        "key": key,
        "symbol": sym,
        "date": ts.normalize(),
        "effective_at": ts.normalize(),
        "known_at": known.normalize() if pd.notna(known) else pd.NaT,
        "retrieved_at": pd.Timestamp(retrieved_at or datetime.now()),
        "source": source,
        "lineage": lineage,
    })


def collect_holder_chunk(start: datetime, end: datetime) -> pd.DataFrame:
    """增减持: 按公告日过滤 + 分段, 避免 pages 截断漏事件。"""
    rows: list[dict] = []
    start_str = start.strftime("%Y-%m-%d")
    end_str = end.strftime("%Y-%m-%d")
    timeout = get_config().data_source.es_history_holder_timeout_s
    failures = []
    for direction, big_key, small_key, big_th in (
        ("增持", "holder_inc_big", "holder_inc", HOLDER_INC_BIG_RATIO),
        ("减持", "holder_dec_big", "holder_dec", HOLDER_DEC_BIG_RATIO),
    ):
        try:
            raw = _call(
                _datacenter_report,
                "RPT_SHARE_HOLDER_INCREASE",
                filter_str=(
                    f'(DIRECTION="{direction}")'
                    f"(NOTICE_DATE>='{start_str}')(NOTICE_DATE<='{end_str}')"
                ),
                sort_columns="NOTICE_DATE",
                sort_types="-1",
                pages=30,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{direction}:{type(exc).__name__}")
            continue
        if raw is None or raw.empty:
            continue
        raw["ratio"] = pd.to_numeric(raw["CHANGE_FREE_RATIO"], errors="coerce").fillna(0)
        g = raw.groupby(["SECURITY_CODE", raw["NOTICE_DATE"].str[:10]])["ratio"].sum().reset_index()
        for _, r in g.iterrows():
            key = big_key if float(r["ratio"]) >= big_th else small_key
            _push_rows(rows, key, r["SECURITY_CODE"], r["NOTICE_DATE"], source="holder")
    if failures:
        raise EventCollectionError(f"holder source incomplete: {', '.join(failures)}")
    return _normalize_events(pd.DataFrame(rows))


def collect_buyback_chunk(start: datetime, end: datetime) -> pd.DataFrame:
    """回购: 接口无完美日期过滤, 多翻页后客户端裁剪窗口。"""
    rows: list[dict] = []
    timeout = get_config().data_source.es_history_buyback_timeout_s
    try:
        raw = _call(
            _datacenter_report,
            "RPTA_WEB_GETHGLIST_NEW",
            sort_columns="UPD,DIM_DATE,DIM_SCODE",
            sort_types="-1,-1,-1",
            pages=40,
            page_size=300,
            timeout=timeout,
            until=("UPDATEDATE", start.strftime("%Y-%m-%d")),
        )
    except Exception as exc:  # noqa: BLE001
        raise EventCollectionError(f"buyback source failed: {type(exc).__name__}: {exc}") from exc
    if raw is None or raw.empty:
        return _empty_events()
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    plan = raw.dropna(subset=["REPURADVANCEDATE"]).drop_duplicates(["DIM_SCODE", "REPURADVANCEDATE"])
    for _, r in plan.iterrows():
        ts = pd.to_datetime(r["REPURADVANCEDATE"], errors="coerce")
        if pd.isna(ts) or ts < lo or ts > hi:
            continue
        _push_rows(rows, "buyback_plan", r["DIM_SCODE"], ts, source="buyback")
    done = raw[pd.to_numeric(raw["REPURAMOUNT"], errors="coerce").fillna(0) > 0]
    done = done.drop_duplicates(["DIM_SCODE", "UPDATEDATE"])
    for _, r in done.iterrows():
        ts = pd.to_datetime(r["UPDATEDATE"], errors="coerce")
        if pd.isna(ts) or ts < lo or ts > hi:
            continue
        _push_rows(rows, "buyback_done", r["DIM_SCODE"], ts, source="buyback")
    return _normalize_events(pd.DataFrame(rows))


def _quarter_ends_between(start: datetime, end: datetime) -> list[str]:
    """返回 [start, end] 内触及的季度末 YYYYMMDD(含当前披露期)。"""
    out: list[str] = []
    # 从 end 往前滚到 start 之前一个季度
    q = pd.Timestamp(end).replace(day=1)
    guard = 0
    while guard < 80:
        guard += 1
        if q.month in (3, 6, 9, 12):
            nxt = (q + pd.Timedelta(days=32)).replace(day=1)
            qe = (nxt - pd.Timedelta(days=1))
            if qe >= pd.Timestamp(start) - pd.Timedelta(days=100):
                out.append(qe.strftime("%Y%m%d"))
            if qe < pd.Timestamp(start) - pd.Timedelta(days=100):
                break
        q = (q - pd.Timedelta(days=1)).replace(day=1)
    # 去重保序
    seen: set[str] = set()
    uniq = []
    for p in out:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def collect_forecast_chunk(start: datetime, end: datetime) -> pd.DataFrame:
    rows: list[dict] = []
    timeout = get_config().data_source.es_history_forecast_timeout_s
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    failures = []
    for period in _quarter_ends_between(start, end):
        try:
            raw = _call(ak.stock_yjyg_em, date=period, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{period}:{type(exc).__name__}")
            continue
        if raw is None or raw.empty:
            continue
        df = raw.drop_duplicates("股票代码")
        for _, r in df.iterrows():
            ftype = str(r.get("预告类型") or "")
            pct = pd.to_numeric(r.get("业绩变动幅度"), errors="coerce")
            if ftype in ("预增", "扭亏"):
                key = "forecast_up_big" if pd.notna(pct) and pct >= FORECAST_BIG_PCT else "forecast_up"
            elif ftype in ("略增", "续盈"):
                key = "forecast_mild_up"
            elif ftype in ("预减", "略减"):
                key = "forecast_down"
            elif ftype in ("首亏", "续亏"):
                key = "forecast_loss"
            else:
                continue
            ts = pd.to_datetime(r.get("公告日期"), errors="coerce")
            if pd.isna(ts) or ts < lo or ts > hi:
                continue
            _push_rows(rows, key, r["股票代码"], ts, source="forecast")
    if failures:
        raise EventCollectionError(f"forecast source incomplete: {', '.join(failures)}")
    return _normalize_events(pd.DataFrame(rows))


def collect_research_chunk(start: datetime, end: datetime) -> pd.DataFrame:
    rows: list[dict] = []
    timeout = get_config().data_source.es_history_research_timeout_s
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    try:
        raw = _call(
            ak.stock_jgdy_tj_em,
            date=start.strftime("%Y%m%d"),
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        raise EventCollectionError(f"research source failed: {type(exc).__name__}: {exc}") from exc
    if raw is None or raw.empty:
        return _empty_events()
    raw["orgs"] = pd.to_numeric(raw["接待机构数量"], errors="coerce").fillna(0)
    raw = raw.drop_duplicates(["代码", "公告日期"])
    for _, r in raw.iterrows():
        ts = pd.to_datetime(r["公告日期"], errors="coerce")
        if pd.isna(ts) or ts < lo or ts > hi:
            continue
        if r["orgs"] >= RESEARCH_HOT_ORGS:
            _push_rows(rows, "research_hot", r["代码"], ts, source="research")
        elif r["orgs"] >= RESEARCH_MID_ORGS:
            _push_rows(rows, "research_mid", r["代码"], ts, source="research")
    return _normalize_events(pd.DataFrame(rows))


def collect_lhb_chunk(start: datetime, end: datetime) -> pd.DataFrame:
    rows: list[dict] = []
    timeout = get_config().data_source.es_history_lhb_timeout_s
    try:
        raw = _call(
            ak.stock_lhb_jgmmtj_em,
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        raise EventCollectionError(f"lhb source failed: {type(exc).__name__}: {exc}") from exc
    if raw is None or raw.empty:
        return _empty_events()
    raw["net"] = pd.to_numeric(raw["机构买入净额"], errors="coerce").fillna(0)
    for _, r in raw.iterrows():
        key = "lhb_inst_buy" if r["net"] > 0 else "lhb_inst_sell"
        _push_rows(rows, key, r["代码"], r["上榜日期"], source="lhb")
    return _normalize_events(pd.DataFrame(rows))


def collect_block_chunk(start: datetime, end: datetime) -> pd.DataFrame:
    rows: list[dict] = []
    timeout = get_config().data_source.es_history_block_timeout_s
    try:
        raw = _call(
            ak.stock_dzjy_mrtj,
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        raise EventCollectionError(f"block source failed: {type(exc).__name__}: {exc}") from exc
    if raw is None or raw.empty:
        return _empty_events()
    raw["prem"] = pd.to_numeric(raw["折溢率"], errors="coerce")
    for _, r in raw.iterrows():
        p = r["prem"]
        if pd.isna(p):
            continue
        if p >= BLOCK_PREMIUM_TH:
            _push_rows(rows, "block_premium", r["证券代码"], r["交易日期"], source="block")
        elif p <= BLOCK_DISCOUNT_TH:
            _push_rows(rows, "block_discount", r["证券代码"], r["交易日期"], source="block")
    return _normalize_events(pd.DataFrame(rows))


def collect_release_chunk(start: datetime, end: datetime) -> pd.DataFrame:
    rows: list[dict] = []
    timeout = get_config().data_source.es_history_release_timeout_s
    try:
        raw = _call(
            ak.stock_restricted_release_detail_em,
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            timeout=timeout,
        )
    except Exception as exc:  # noqa: BLE001
        raise EventCollectionError(f"release source failed: {type(exc).__name__}: {exc}") from exc
    if raw is None or raw.empty:
        return _empty_events()
    raw["ratio"] = pd.to_numeric(raw["占解禁前流通市值比例"], errors="coerce").fillna(0) * 100
    g = raw.groupby(["股票代码", "解禁时间"])["ratio"].sum().reset_index()
    for _, r in g.iterrows():
        ratio = float(r["ratio"])
        if ratio >= RELEASE_BIG_RATIO:
            key = "release_big"
        elif ratio >= RELEASE_MID_RATIO:
            key = "release_mid"
        elif ratio >= RELEASE_SMALL_RATIO:
            key = "release_small"
        else:
            continue
        # 历史接口只有生效日，没有公告/首次可知日。回填记录保留作审计，但不得用于历史信号。
        _push_rows(rows, key, r["股票代码"], r["解禁时间"], source="release")
    return _normalize_events(pd.DataFrame(rows))


_COLLECTORS = {
    "holder": collect_holder_chunk,
    "buyback": collect_buyback_chunk,
    "forecast": collect_forecast_chunk,
    "research": collect_research_chunk,
    "lhb": collect_lhb_chunk,
    "block": collect_block_chunk,
    "release": collect_release_chunk,
}

# 各源默认分块长度(天)。回购/调研/预告用较大块减少重复全量拉取。
_CHUNK_DAYS = {
    "holder": 90,
    "buyback": 365,   # 全表翻页后按年裁剪
    "forecast": 185,  # ~两个季度
    "research": 180,
    "lhb": 92,
    "block": 30,
    "release": 180,
}


def _iter_chunks(start: datetime, end: datetime, days: int) -> list[tuple[datetime, datetime]]:
    chunks: list[tuple[datetime, datetime]] = []
    cur_end = end
    while cur_end > start:
        cur_start = max(cur_end - timedelta(days=days), start)
        chunks.append((cur_start, cur_end))
        cur_end = cur_start
    return chunks


@dataclass
class BackfillResult:
    years: float
    path: str
    rows: int
    min_date: str | None
    max_date: str | None
    done_chunks: int
    failed_chunks: int
    incomplete_chunks: int
    skipped_chunks: int
    bytes: int
    data_root: str


def backfill_events(
    years: float = 3.0,
    *,
    data_root: Path | None = None,
    sources: tuple[str, ...] | list[str] = BACKFILL_SOURCES,
    force: bool = False,
    verbose: bool = True,
    log=None,
) -> BackfillResult:
    """断点续连回填可回溯事件到 data/events/hist_events.parquet。

    进度清单 data/events/_backfill_manifest.json: 每个 (source, chunk) 完成后落盘。
    全部路径强制在 data_root(默认 DATA_DIR=F 盘仓库 data/) 下。
    """
    root = Path(data_root) if data_root is not None else DATA_DIR
    assert_under_data_root(root / "x", root)  # 确认 root 自身可写策略
    pin_temp_to_data(root)
    eroot = events_root(root)
    eroot.mkdir(parents=True, exist_ok=True)

    def _log(msg: str) -> None:
        if log is not None:
            log(msg)
        elif verbose:
            print(msg)

    end = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    start = end - timedelta(days=int(years * 365))
    man_file = assert_under_data_root(manifest_path(root), root)
    manifest: dict = {}
    if man_file.exists() and not force:
        try:
            manifest = json.loads(man_file.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            manifest = {}

    def _save_man() -> None:
        man_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    done = failed = incomplete = skipped = 0
    srcs = [s for s in sources if s in _COLLECTORS]
    _log(f"事件深史回填: {start.date()} -> {end.date()} ({years:g}年), 源={srcs}")
    _log(f"落盘目录: {eroot.resolve()} (临时目录已钉到 {root / TMP_DIRNAME})")

    for src in srcs:
        chunks = _iter_chunks(start, end, _CHUNK_DAYS[src])
        collector = _COLLECTORS[src]
        for i, (c_start, c_end) in enumerate(chunks):
            chunk_id = f"{src}:{c_start.strftime('%Y%m%d')}_{c_end.strftime('%Y%m%d')}"
            rec = manifest.get(chunk_id)
            status = rec.get("status") if rec else None
            legacy_nonempty_done = status == "done" and int(rec.get("rows", 0) or 0) > 0
            if rec and (status in {"success", "verified_empty"} or legacy_nonempty_done) and not force:
                skipped += 1
                continue
            try:
                df = collector(c_start, c_end)
                path, added = merge_into_hist(df, root)
                # 调研接口存在明确的历史深度上限；零结果不能证明该历史窗真的没有事件。
                status = "incomplete" if src == "research" and df.empty else (
                    "verified_empty" if df.empty else "success"
                )
                manifest[chunk_id] = {
                    "status": status,
                    "rows": int(len(df)),
                    "added": int(added),
                    "ts": datetime.now().isoformat(timespec="seconds"),
                }
                if status == "incomplete":
                    incomplete += 1
                    _log(
                        f"  [{src}] {c_start.date()}~{c_end.date()}: INCOMPLETE "
                        "(零结果无法证明历史覆盖)"
                    )
                else:
                    done += 1
                    _log(
                        f"  [{src}] {c_start.date()}~{c_end.date()}: {status} "
                        f"+{len(df)} 条 (合并新增≈{added})"
                    )
            except Exception as exc:  # noqa: BLE001
                manifest[chunk_id] = {
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {str(exc)[:180]}",
                    "ts": datetime.now().isoformat(timespec="seconds"),
                }
                failed += 1
                _log(f"  [{src}] {c_start.date()}~{c_end.date()}: FAIL {type(exc).__name__}")
            _save_man()
            if (i + 1) % 5 == 0 or i + 1 == len(chunks):
                cov = hist_coverage(root)
                _log(
                    f"  …{src} 进度 {i + 1}/{len(chunks)} | hist_rows={cov['rows']} "
                    f"span={cov['min_date']}->{cov['max_date']}"
                )

    path = hist_events_path(root)
    cov = hist_coverage(root)
    nbytes = path.stat().st_size if path.exists() else 0
    return BackfillResult(
        years=years,
        path=str(path),
        rows=int(cov["rows"]),
        min_date=cov["min_date"],
        max_date=cov["max_date"],
        done_chunks=done,
        failed_chunks=failed,
        incomplete_chunks=incomplete,
        skipped_chunks=skipped,
        bytes=nbytes,
        data_root=str(root.resolve()),
    )


def load_events_for_backtest(
    months: int,
    *,
    data_root: Path | None = None,
    as_of=None,
    allow_collect: bool = True,
    verbose: bool = False,
    sources: tuple[str, ...] | list[str] | None = None,
    strict_coverage: bool = False,
) -> tuple[pd.DataFrame, Path]:
    """回测用事件表: 优先深史 parquet, 否则当日浅缓存/现场采集。

    as_of: 多窗口审计的历史锚点。按该日(而非今天)裁剪事件窗, 否则深史窗会被
    『今天-months』裁掉更早事件, 出现假 0 笔。

    sources: 显式钉住允许使用的事件源；qeval 应始终传入，避免不同窗口悄悄换特征集。
    strict_coverage: 任一显式源覆盖不足时直接拒绝，而不是带着残缺数据继续出漂亮数字。

    返回 (规范化事件表, 实际使用的路径)，覆盖报告同时放在 df.attrs["lineage_report"]。
    """
    root = Path(data_root) if data_root is not None else DATA_DIR
    anchor = pd.Timestamp(as_of) if as_of is not None else pd.Timestamp.now().normalize()
    if getattr(anchor, "tzinfo", None) is not None:
        anchor = anchor.tz_localize(None)
    anchor = anchor.normalize()
    if strict_coverage and not sources:
        raise RuntimeError(
            "严格事件回测必须显式配置 event_sources；拒绝按窗口自动选择来源"
        )

    deep = hist_events_path(root)
    if deep.exists():
        df = load_hist_events(root)
        if not df.empty:
            start = anchor - pd.Timedelta(days=int(months * 30.5))
            end = anchor + pd.Timedelta(days=60)
            report = event_lineage_report(
                df,
                start=start,
                anchor=anchor,
                requested_sources=sources,
            )
            if strict_coverage and report["incomplete_sources"]:
                raise RuntimeError(
                    "事件深史覆盖不足，拒绝继续回测: "
                    f"{report['incomplete_sources']} window={report['window']}"
                )
            cropped = df[
                (df["date"] >= start)
                & (df["date"] <= end)
                & df["known_at"].notna()
                & (df["known_at"] <= anchor)
            ].copy()
            if sources:
                cropped = cropped[cropped["source"].isin(sources)]
            if verbose:
                print(
                    f"历史事件: 命中深史 {deep.name} {len(cropped)} 条 "
                    f"(as_of={anchor.date()} need {start.date()}->{end.date()}; "
                    f"hist {df['date'].min().date()}->{df['date'].max().date()}; "
                    f"dropped_unverified={report['unverified_rows_dropped']} "
                    f"incomplete={report['incomplete_sources']})"
                )
            cropped = cropped.reset_index(drop=True)
            cropped.attrs["lineage_report"] = report
            return cropped, deep

    # 兼容旧当日缓存
    cache = root / f"_events_hist_{months}m_{datetime.now():%Y%m%d}.parquet"
    if cache.exists():
        df = _normalize_events(pd.read_parquet(cache))
        df = df[df["known_at"].notna() & (df["known_at"] <= anchor)].copy()
        if sources:
            df = df[df["source"].isin(sources)]
        if verbose:
            print(f"历史事件: 命中当日浅缓存 {cache.name} {len(df)} 条")
        return df, cache

    if not allow_collect:
        return _empty_events(), deep if deep.exists() else cache

    # 现场采集(旧路径): 写入当日浅缓存, 同时尝试并入深史
    from quantbox.research.event_study import EventStudy

    if verbose:
        print(f"历史事件: 深史不足, 现场采集 {months}m …")
    study = EventStudy(
        months=months, verbose=verbose,
        decluster=False, max_per_signal=10 ** 9,
        as_of=anchor,
    )
    events = study.collect_events()
    df = _normalize_events(pd.DataFrame(
        [{"key": e.key, "symbol": e.symbol, "date": e.date} for e in events]
    ))
    df = df[df["known_at"].notna() & (df["known_at"] <= anchor)].copy()
    if sources:
        df = df[df["source"].isin(sources)]
    cache.parent.mkdir(parents=True, exist_ok=True)
    assert_under_data_root(cache, root)
    df.to_parquet(cache, index=False)
    try:
        merge_into_hist(df, root)
    except Exception:  # noqa: BLE001 并入失败不阻断回测
        pass
    return df, cache


def snapshot_events_daily(
    *,
    data_root: Path | None = None,
    as_of: datetime | None = None,
    verbose: bool = False,
) -> dict:
    """落一张当日可回溯事件快照到 data/events/daily/YYYYMMDD.parquet, 并并入深史。

    普通事件回看45天；解禁抓未来 lookfwd_release_days，并把快照日写入 known_at。
    任一源失败会显式返回 complete=False，绝不把部分快照伪装成完整成功。
    """
    root = Path(data_root) if data_root is not None else DATA_DIR
    pin_temp_to_data(root)
    anchor = as_of or datetime.now()
    if anchor.tzinfo is not None:
        # Production passes an Asia/Shanghai-aware target so the date remains
        # unambiguous.  AkShare/event collectors and their cached frames use
        # tz-naive timestamps; normalize at this boundary to avoid aware/naive
        # comparison TypeError while preserving the intended Shanghai date.
        anchor = anchor.astimezone(ZoneInfo("Asia/Shanghai")).replace(tzinfo=None)
    day = anchor.replace(hour=0, minute=0, second=0, microsecond=0)
    start = day - timedelta(days=45)
    frames = []
    failures = []
    source_status = {}
    for src in BACKFILL_SOURCES:
        try:
            if src == "release":
                lookfwd = int(get_config().event_window.lookfwd_release_days)
                frame = _COLLECTORS[src](day, day + timedelta(days=lookfwd))
                if not frame.empty:
                    frame = frame.copy()
                    frame["known_at"] = pd.Timestamp(day).normalize()
                    frame["retrieved_at"] = pd.Timestamp.now()
                    frame["lineage"] = "daily_snapshot"
                    frame = _normalize_events(frame)
            else:
                frame = _COLLECTORS[src](start, day)
            frames.append(frame)
            source_status[src] = "success" if not frame.empty else "verified_empty"
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{src}:{type(exc).__name__}")
            source_status[src] = "failed"
    df = _normalize_events(pd.concat(frames, ignore_index=True) if frames else _empty_events())
    if df.empty:
        return {
            "ok": False,
            "written": False,
            "complete": False,
            "reason": "empty_or_all_sources_failed",
            "failures": failures,
            "source_status": source_status,
            "date": day.strftime("%Y%m%d"),
        }

    ddir = daily_events_dir(root)
    ddir.mkdir(parents=True, exist_ok=True)
    path = assert_under_data_root(ddir / f"{day.strftime('%Y%m%d')}.parquet", root)
    tmp_path = assert_under_data_root(path.with_suffix(".parquet.tmp"), root)
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)
    complete = not failures
    from quantbox.data.sync_manifest import write_dataset_sidecar

    write_dataset_sidecar(path, {
        "dataset": "ashare_events",
        "schema_version": 1,
        "date": day.strftime("%Y%m%d"),
        "row_count": int(len(df)),
        "min_timestamp": pd.Timestamp(df["date"].min()).isoformat(),
        "max_timestamp": pd.Timestamp(df["date"].max()).isoformat(),
        "closed": complete,
        "audit_passed": complete,
        "metadata": {
            "source_status": source_status,
            "failures": failures,
            "n_keys": int(df["key"].nunique()),
            "quality_claim": "all_sources_complete" if complete else "partial_sources",
        },
    })
    merge_into_hist(df, root)
    if verbose:
        print(
            f"事件日归档: {path.name} {len(df)} 条, complete={complete}, "
            f"failures={failures}"
        )
    return {
        "ok": complete,
        "written": True,
        "complete": complete,
        "reason": None if complete else "partial_sources_failed",
        "date": day.strftime("%Y%m%d"),
        "rows": int(len(df)),
        "path": str(path),
        "failures": failures,
        "source_status": source_status,
        "n_keys": int(df["key"].nunique()),
    }
