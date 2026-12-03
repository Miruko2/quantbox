"""M1 paper test (protocols/paper_m1_v1.json): the paper corpus under data/crypto_paper.

Zero performance.  Nothing here computes a signal, a return or a label: it copies,
downloads, verifies and aligns public data, and reports timestamps.  The research corpus
is read (to seed the copy and to anchor the history) and never written.

Layout (everything under the paper root, which is gitignored):

    PAPER_CORPUS.json                             seed record: symbols, source sha256s
    okx/<CCY>-USDT-SWAP/ohlcv_1h.parquet          seeded copy + appended closed 1h bars
    okx/<CCY>-USDT-SWAP/funding.parquet           seeded copy + appended realized funding
    okx/<CCY>-USDT-SWAP/funding_known_gaps.json   copied, never edited
    okx_state.json                                per symbol: last rows, fetch times, disclosures
    binance/<SYMBOL>/<SYMBOL>-metrics-<day>.zip   Vision daily archives, checksum-verified
    binance_state.json                            per symbol: archive sha256 by day, missing days
    binance_metrics_hourly_paper.parquet          v1 rows + forward rows (+ .provenance.json)

Rules from the protocol's "data" section, each enforced here:

- stored OKX rows are never rewritten; the last stored rows are re-fetched and any
  difference is disclosed, not applied;
- a funding tail that does not reach back to the last stored settlement, or starts more
  than 24h after it, is not appended and blocks reads (OKX serves about three months of
  funding history, so run the update at least every 60 days);
- every Vision archive is checked against its official .CHECKSUM before it is kept;
- the forward hourly panel re-aligns 2026-08-20 from the forward archives and must
  reproduce the v1 rows exactly before any forward row is used.

Why not the research updaters: `update_perpetual_dataset` refills internal gaps first and
merges with keep="last", which can rewrite stored history; OKX's funding-history endpoint
returns the newest page when paged forward from `since` (ccxt sends only `before`), so a
gap longer than 100 settlements would be silently holed.  Here funding is paged backward
with `after` until it overlaps what is stored.
"""
from __future__ import annotations

import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.error import HTTPError

import pandas as pd
import pyarrow.parquet as pq

from quantbox.core.hashing import sha256_bytes, sha256_file
from quantbox.data.binance_metrics_panel import (
    DEFAULT_MAX_SOURCE_AGE,
    DEFAULT_PANEL_PATH as V1_METRICS_PANEL_PATH,
    PANEL_COLUMNS,
    PANEL_INDEX_NAMES,
    align_metrics_asof,
    audit_hourly_metrics_panel,
)
from quantbox.data.binance_vision import (
    BINANCE_SYMBOL_MAP,
    VISION_BASE,
    _http_get,
    _read_zip_single_csv,
    parse_metrics_csv,
    verify_checksum,
)
from quantbox.data.perpetual import (
    _atomic_write_bytes,
    _atomic_write_json,
    _atomic_write_parquet,
    _fetch_candle_pages,
    resolve_swap_market,
)
from quantbox.paths import DATA_DIR
from quantbox.research.binance_metrics_v3_join import DEFAULT_OKX_ROOT as RESEARCH_OKX_ROOT
from quantbox.research.candidate_spec_v2 import AUDIT_PASSED_SYMBOLS
from quantbox.research.v2_execution_shell import SymbolData

PAPER_PROTOCOL_ID = "paper_m1_v1"
DEFAULT_PAPER_ROOT = DATA_DIR / "crypto_paper"
PAPER_SYMBOLS = tuple(sorted(AUDIT_PASSED_SYMBOLS))
SEED_FILES = ("ohlcv_1h.parquet", "funding.parquet", "manifest_1h.json")
OPTIONAL_SEED_FILES = ("funding_known_gaps.json",)
CORPUS_FILE = "PAPER_CORPUS.json"
CORPUS_KIND = "v2_paper_corpus"
OKX_STATE_FILE = "okx_state.json"
BINANCE_STATE_FILE = "binance_state.json"
PANEL_FILE = "binance_metrics_hourly_paper.parquet"
PANEL_KIND = "v2_paper_metrics_panel"

# The forward archives start one day before the first forward decision, so that the last
# v1 day (2026-08-20) can be re-aligned from them and compared row for row.
FORWARD_ARCHIVE_START = date(2026, 8, 19)
OVERLAP_FIRST_DECISION = pd.Timestamp("2026-08-20 00:00")
V1_LAST_DECISION = pd.Timestamp("2026-08-20 23:00")

HOUR = pd.Timedelta(hours=1)
CANDLE_OVERLAP = pd.Timedelta(hours=2)
FUNDING_OVERLAP = pd.Timedelta(hours=24)
FUNDING_GAP_LIMIT = pd.Timedelta(hours=24)
# A Vision day that is still missing while an archive at least this many days later
# exists is treated as a permanent gap (its hours stay empty, never guessed).
PERMANENT_GAP_DAYS = 3
MAX_CANDLE_PAGES = 60
MAX_FUNDING_PAGES = 30


class PaperDataError(RuntimeError):
    """The paper corpus cannot be built or trusted as the protocol requires."""


# ----------------------------------------------------------------------------
# Paths and small helpers
# ----------------------------------------------------------------------------


def okx_root(root: Path | str) -> Path:
    return Path(root) / "okx"


def okx_dir(root: Path | str, ccy: str) -> Path:
    return okx_root(root) / f"{ccy}-USDT-SWAP"


def archive_dir(root: Path | str, symbol: str) -> Path:
    return Path(root) / "binance" / symbol


def panel_path(root: Path | str) -> Path:
    return Path(root) / PANEL_FILE


def _root(root: Path | str | None) -> Path:
    # Read the module attribute at call time so tests can redirect the default.
    return Path(root) if root is not None else Path(DEFAULT_PAPER_ROOT)


def _symbols(symbols: Iterable[str] | None) -> tuple[str, ...]:
    selected = PAPER_SYMBOLS if symbols is None else tuple(str(s) for s in symbols)
    if not selected or len(set(selected)) != len(selected):
        raise PaperDataError(f"symbols must be non-empty and distinct: {selected}")
    outside = sorted(set(selected) - set(AUDIT_PASSED_SYMBOLS))
    if outside:
        raise PaperDataError(f"symbols outside the audit-passed pool: {outside}")
    unmapped = sorted(s for s in selected if s not in BINANCE_SYMBOL_MAP)
    if unmapped:
        raise PaperDataError(f"symbols without a Binance mapping: {unmapped}")
    return selected


def _naive_utc(value: Any) -> pd.Timestamp:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        raise PaperDataError(f"not a timestamp: {value!r}")
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert("UTC").tz_localize(None)
    return stamp


def _now_naive(now_ms: int) -> pd.Timestamp:
    return pd.Timestamp(now_ms, unit="ms")


def _to_ms(stamp: pd.Timestamp) -> int:
    return int(_naive_utc(stamp).tz_localize("UTC").timestamp() * 1000)


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PaperDataError(f"{path} unreadable: {exc}") from exc


def _index_only(path: Path) -> pd.DatetimeIndex:
    index = pd.read_parquet(path, columns=[]).index
    if not isinstance(index, pd.DatetimeIndex):
        raise PaperDataError(f"{path} has no DatetimeIndex")
    return index


def _check_series_frame(frame: pd.DataFrame, what: str) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is not None:
        raise PaperDataError(f"{what}: index must be a naive-UTC DatetimeIndex")
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise PaperDataError(f"{what}: index must be non-empty, unique and increasing")


def _require_seeded(root: Path, symbols: tuple[str, ...]) -> dict[str, Any]:
    corpus = _read_json(root / CORPUS_FILE)
    if not isinstance(corpus, dict) or corpus.get("kind") != CORPUS_KIND:
        raise PaperDataError(f"paper corpus not seeded: {root / CORPUS_FILE}")
    if corpus.get("symbols") != list(symbols):
        raise PaperDataError("paper corpus was seeded for a different symbol set")
    state = _read_json(root / OKX_STATE_FILE)
    if not isinstance(state, dict) or set(state) != set(symbols):
        raise PaperDataError(f"okx state missing or incomplete: {root / OKX_STATE_FILE}")
    return state


# ----------------------------------------------------------------------------
# Seed
# ----------------------------------------------------------------------------


def seed_paper_corpus(
    *,
    root: Path | str | None = None,
    research_okx_root: Path | str | None = None,
    symbols: Iterable[str] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Copy the research OKX files once.  An existing seed is kept as it is."""
    target = _root(root)
    source_root = Path(research_okx_root) if research_okx_root is not None else RESEARCH_OKX_ROOT
    selected = _symbols(symbols)
    existing = _read_json(target / CORPUS_FILE)
    if existing is not None:
        _require_seeded(target, selected)
        return {"seeded": False, "seeded_at": existing.get("seeded_at")}

    state: dict[str, Any] = {}
    sources: dict[str, dict[str, str]] = {}
    for ccy in selected:
        src = source_root / f"{ccy}-USDT-SWAP"
        dst = okx_dir(target, ccy)
        dst.mkdir(parents=True, exist_ok=True)
        files: dict[str, str] = {}
        for name in SEED_FILES + OPTIONAL_SEED_FILES:
            path = src / name
            if not path.is_file():
                if name in OPTIONAL_SEED_FILES:
                    continue
                raise PaperDataError(f"{ccy}: research file missing: {path}")
            digest = sha256_file(path)
            shutil.copyfile(path, dst / name)
            if sha256_file(dst / name) != digest:
                raise PaperDataError(f"{ccy}: copy of {name} does not match its source")
            files[name] = digest
        ohlcv_last = _index_only(dst / "ohlcv_1h.parquet").max()
        funding_last = _index_only(dst / "funding.parquet").max()
        manifest = _read_json(dst / "manifest_1h.json", {}) or {}
        captured = manifest.get("captured_at")
        errors = manifest.get("errors") or {}
        # When the research refresh ran, unless that dataset failed in it: then only the
        # stored rows are known (a closed bar, a settlement already recorded).
        ohlcv_checked = (
            _naive_utc(captured) if captured and "ohlcv" not in errors else ohlcv_last + HOUR
        )
        funding_checked = (
            _naive_utc(captured) if captured and "funding" not in errors else funding_last
        )
        state[ccy] = {
            "inst_id": f"{ccy}-USDT-SWAP",
            "ohlcv_last": str(ohlcv_last),
            "ohlcv_checked_at": str(ohlcv_checked),
            "funding_last": str(funding_last),
            "funding_checked_at": str(funding_checked),
            "ohlcv_appended_rows": 0,
            "funding_appended_rows": 0,
            "ohlcv_gaps": [],
            "ohlcv_overlap_mismatches": [],
            "funding_overlap_mismatches": [],
            "funding_blocked": None,
            "last_error": None,
            "updates": 0,
        }
        sources[ccy] = files
    _atomic_write_json(target / OKX_STATE_FILE, state)
    corpus = {
        "kind": CORPUS_KIND,
        "protocol_id": PAPER_PROTOCOL_ID,
        "seeded_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "research_okx_root": str(source_root),
        "symbols": list(selected),
        "seed_sha256": sources,
        "note": "copies of the research files; the research corpus is never written",
    }
    # Written last: its presence means the seed completed.
    _atomic_write_json(target / CORPUS_FILE, corpus)
    return {"seeded": True, "seeded_at": corpus["seeded_at"], "symbols": len(selected)}


# ----------------------------------------------------------------------------
# OKX tail (append only)
# ----------------------------------------------------------------------------


def _conform(fresh: pd.DataFrame, existing: pd.DataFrame) -> pd.DataFrame:
    """Give fetched rows the stored index unit/name, columns and dtypes."""
    out = fresh.copy()
    if not isinstance(out.index, pd.DatetimeIndex):
        raise PaperDataError("fetched rows have no DatetimeIndex")
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    out.index = pd.DatetimeIndex(out.index).as_unit(existing.index.unit)
    out.index.name = existing.index.name
    missing = [c for c in existing.columns if c not in out.columns]
    if missing:
        raise PaperDataError(f"fetched rows lack columns {missing}")
    out = out[list(existing.columns)]
    for column, dtype in existing.dtypes.items():
        out[column] = out[column].astype(dtype)
    return out[~out.index.duplicated(keep="last")].sort_index()


def _overlap_mismatches(
    existing: pd.DataFrame, fresh: pd.DataFrame, columns: list[str], *, since: pd.Timestamp
) -> list[dict[str, Any]]:
    """Stored rows after `since` that the exchange now reports differently or not at all."""
    stored = existing.loc[existing.index > since, columns]
    out: list[dict[str, Any]] = []
    for ts, row in stored.iterrows():
        if ts not in fresh.index:
            out.append({"ts": str(ts), "issue": "not_returned_on_refetch"})
            continue
        other = fresh.loc[ts, columns]
        for column in columns:
            a, b = float(row[column]), float(other[column])
            if not (a == b or (pd.isna(a) and pd.isna(b))):
                out.append({"ts": str(ts), "column": column, "stored": a, "refetched": b})
    return out


def _hour_gaps(last: pd.Timestamp, index: pd.DatetimeIndex) -> list[dict[str, Any]]:
    gaps = []
    prev = last
    for ts in index:
        if ts - prev != HOUR:
            gaps.append({
                "after": str(prev), "before": str(ts),
                "missing_hours": int((ts - prev) / HOUR) - 1,
            })
        prev = ts
    return gaps


def _append_candles(
    root: Path, ccy: str, exchange: Any, symbol: str, item: dict[str, Any], *, now_ms: int
) -> dict[str, Any]:
    path = okx_dir(root, ccy) / "ohlcv_1h.parquet"
    existing = pd.read_parquet(path)
    _check_series_frame(existing, f"{ccy} ohlcv_1h")
    last = existing.index[-1]
    fresh = _fetch_candle_pages(
        exchange.fetch_ohlcv, symbol, "1h", _to_ms(last - CANDLE_OVERLAP),
        max_pages=MAX_CANDLE_PAGES, limit=300,
        rate_limit_ms=int(getattr(exchange, "rateLimit", 0) or 0),
        include_volume=True, now_ms=now_ms,
    )
    fresh = _conform(fresh, existing) if not fresh.empty else existing.iloc[0:0]
    mismatches = _overlap_mismatches(
        existing, fresh, list(existing.columns), since=last - CANDLE_OVERLAP
    )
    new = fresh.loc[fresh.index > last]
    gaps = _hour_gaps(last, new.index)
    if not new.empty:
        merged = pd.concat([existing, new])
        _check_series_frame(merged, f"{ccy} ohlcv_1h after append")
        _atomic_write_parquet(path, merged)
    item["ohlcv_last"] = str(new.index[-1] if not new.empty else last)
    item["ohlcv_checked_at"] = str(_now_naive(now_ms))
    item["ohlcv_appended_rows"] = int(item.get("ohlcv_appended_rows", 0)) + len(new)
    item["ohlcv_gaps"] = list(item.get("ohlcv_gaps", [])) + gaps
    if mismatches:
        item["ohlcv_overlap_mismatches"] = list(item.get("ohlcv_overlap_mismatches", [])) + [
            {"checked_at": str(_now_naive(now_ms)), "rows": mismatches[:20]}
        ]
    return {"appended": len(new), "last": item["ohlcv_last"], "gaps": gaps,
            "overlap_mismatches": len(mismatches)}


def fetch_funding_back_to(
    exchange: Any, symbol: str, *, stop: pd.Timestamp, now_ms: int, max_pages: int = MAX_FUNDING_PAGES
) -> pd.DataFrame:
    """Realized funding, newest first, paged backward with `after` until `stop` is reached."""
    records: dict[int, float] = {}
    stop_ms = _to_ms(stop)
    after: int | None = None
    for _ in range(max_pages):
        params = {"after": str(after)} if after is not None else {}
        rows = exchange.fetch_funding_rate_history(symbol, limit=100, params=params) or []
        stamps = sorted(int(r["timestamp"]) for r in rows if r.get("timestamp") is not None)
        if not stamps:
            break
        for row in rows:
            if row.get("timestamp") is None:
                continue
            ts = int(row["timestamp"])
            rate = row.get("fundingRate")
            if rate is None:
                raise PaperDataError(f"{symbol}: funding row at {ts} has no realized rate")
            if ts <= now_ms:
                records[ts] = float(rate)
        oldest = stamps[0]
        if oldest <= stop_ms:
            break
        if after is not None and oldest >= after:
            raise PaperDataError(f"{symbol}: funding pagination did not move back")
        after = oldest
    if not records:
        return pd.DataFrame(columns=["rate", "source"])
    stamps = sorted(records)
    index = pd.DatetimeIndex([pd.Timestamp(ts, unit="ms") for ts in stamps])
    return pd.DataFrame(
        {"rate": [records[ts] for ts in stamps], "source": "okx_realized"}, index=index
    )


def _append_funding(
    root: Path, ccy: str, exchange: Any, symbol: str, item: dict[str, Any], *, now_ms: int
) -> dict[str, Any]:
    if item.get("funding_blocked"):
        return {"appended": 0, "blocked": item["funding_blocked"]}
    path = okx_dir(root, ccy) / "funding.parquet"
    existing = pd.read_parquet(path)
    _check_series_frame(existing, f"{ccy} funding")
    last = existing.index[-1]
    fresh = fetch_funding_back_to(exchange, symbol, stop=last - FUNDING_OVERLAP, now_ms=now_ms)
    if fresh.empty:
        # No claim of completeness without rows: the fetch time is not advanced.
        raise PaperDataError(f"{ccy}: the funding-history fetch returned no rows")
    fresh = _conform(fresh, existing)
    new = fresh.loc[fresh.index > last]
    # Continuity is only proven when the newest-first walk reached a stored settlement.
    reached = fresh.index.min() <= last
    blocked = None
    if not reached:
        blocked = (
            f"funding history no longer reaches the last stored settlement {last} "
            f"(oldest returned {fresh.index.min()})"
        )
    elif not new.empty and new.index[0] - last > FUNDING_GAP_LIMIT:
        blocked = f"funding tail starts {new.index[0] - last} after the last stored settlement {last}"
    if blocked:
        item["funding_blocked"] = {"at": str(_now_naive(now_ms)), "reason": blocked}
        return {"appended": 0, "blocked": item["funding_blocked"]}
    compare_since = max(last - FUNDING_OVERLAP, fresh.index.min() - pd.Timedelta(microseconds=1))
    mismatches = _overlap_mismatches(existing, fresh, ["rate"], since=compare_since)
    if not new.empty:
        merged = pd.concat([existing, new])
        _check_series_frame(merged, f"{ccy} funding after append")
        _atomic_write_parquet(path, merged)
    item["funding_last"] = str(new.index[-1] if not new.empty else last)
    item["funding_checked_at"] = str(_now_naive(now_ms))
    item["funding_appended_rows"] = int(item.get("funding_appended_rows", 0)) + len(new)
    if mismatches:
        item["funding_overlap_mismatches"] = list(item.get("funding_overlap_mismatches", [])) + [
            {"checked_at": str(_now_naive(now_ms)), "rows": mismatches[:20]}
        ]
    return {"appended": len(new), "last": item["funding_last"],
            "overlap_mismatches": len(mismatches)}


def update_okx_tail(
    *,
    root: Path | str | None = None,
    symbols: Iterable[str] | None = None,
    exchange: Any = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Append closed bars and realized funding after the stored rows (public REST only)."""
    target = _root(root)
    selected = _symbols(symbols)
    state = _require_seeded(target, selected)
    if exchange is None:
        from quantbox.data.crypto import make_exchange

        exchange = make_exchange("okx", options={"defaultType": "swap"})
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    results: dict[str, Any] = {}
    for ccy in selected:
        item = state[ccy]
        try:
            market = resolve_swap_market(exchange, f"{ccy}/USDT")
            if str(market.get("id")) != item["inst_id"]:
                raise PaperDataError(f"{ccy}: resolved {market.get('id')}, expected {item['inst_id']}")
            symbol = str(market["symbol"])
            results[ccy] = {
                "ohlcv": _append_candles(target, ccy, exchange, symbol, item, now_ms=now),
                "funding": _append_funding(target, ccy, exchange, symbol, item, now_ms=now),
            }
            item["last_error"] = None
        except Exception as exc:  # one symbol must not hide the others
            item["last_error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
            results[ccy] = {"error": item["last_error"]}
        item["updates"] = int(item.get("updates", 0)) + 1
        _atomic_write_json(target / OKX_STATE_FILE, state)
    errors = {ccy: r["error"] for ccy, r in results.items() if "error" in r}
    blocked = {ccy: state[ccy]["funding_blocked"] for ccy in selected if state[ccy].get("funding_blocked")}
    return {
        "ok": not errors and not blocked,
        "checked_at": str(_now_naive(now)),
        "appended_bars": sum(r.get("ohlcv", {}).get("appended", 0) for r in results.values()),
        "appended_funding": sum(r.get("funding", {}).get("appended", 0) for r in results.values()),
        "errors": errors,
        "funding_blocked": blocked,
        "symbols": results,
    }


# ----------------------------------------------------------------------------
# Binance Vision forward archives
# ----------------------------------------------------------------------------


def _archive_name(symbol: str, day: date) -> str:
    return f"{symbol}-metrics-{day.isoformat()}.zip"


def _download_archive(
    root: Path, symbol: str, day: date, getter: Callable[[str], bytes]
) -> tuple[str, str | None, str | None]:
    name = _archive_name(symbol, day)
    key = f"data/futures/um/daily/metrics/{symbol}/{name}"
    try:
        payload = getter(VISION_BASE + key)
        checksum = getter(VISION_BASE + key + ".CHECKSUM").decode("utf-8")
    except HTTPError as exc:
        if exc.code == 404:
            return "missing", None, "HTTP 404"
        return "error", None, f"HTTP {exc.code}"
    except Exception as exc:
        return "error", None, f"{type(exc).__name__}: {str(exc)[:160]}"
    try:
        digest = verify_checksum(payload, checksum, name)
        parse_metrics_csv(_read_zip_single_csv(payload))
    except Exception as exc:
        return "error", None, f"{type(exc).__name__}: {str(exc)[:160]}"
    _atomic_write_bytes(archive_dir(root, symbol) / name, payload)
    return "ok", digest, None


def update_binance_forward(
    *,
    root: Path | str | None = None,
    symbols: Iterable[str] | None = None,
    http_get: Callable[[str], bytes] | None = None,
    today: date | None = None,
    max_workers: int = 8,
) -> dict[str, Any]:
    """Download every forward Vision day not yet kept, up to yesterday (UTC)."""
    target = _root(root)
    selected = _symbols(symbols)
    getter = http_get or _http_get
    state_path = target / BINANCE_STATE_FILE
    state = _read_json(state_path, {}) or {}
    last_day = (today or datetime.now(timezone.utc).date()) - timedelta(days=1)
    days = [
        FORWARD_ARCHIVE_START + timedelta(days=i)
        for i in range((last_day - FORWARD_ARCHIVE_START).days + 1)
    ]
    jobs: list[tuple[str, str, date]] = []
    for ccy in selected:
        symbol = BINANCE_SYMBOL_MAP[ccy]["symbol"]
        item = state.setdefault(ccy, {"symbol": symbol, "archives": {}, "missing": {}})
        if item.get("symbol") != symbol:
            raise PaperDataError(f"{ccy}: binance state is for {item.get('symbol')}, expected {symbol}")
        for day in days:
            if day.isoformat() not in item["archives"]:
                jobs.append((ccy, symbol, day))
    errors: dict[str, str] = {}
    downloaded = 0
    if jobs:
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futures = {
                pool.submit(_download_archive, target, symbol, day, getter): (ccy, day)
                for ccy, symbol, day in jobs
            }
            for future in as_completed(futures):
                ccy, day = futures[future]
                status, digest, error = future.result()
                item = state[ccy]
                if status == "ok":
                    item["archives"][day.isoformat()] = digest
                    item["missing"].pop(day.isoformat(), None)
                    downloaded += 1
                elif status == "missing":
                    item["missing"][day.isoformat()] = error
                else:
                    errors[f"{ccy}:{day.isoformat()}"] = str(error)
    for ccy in selected:
        state[ccy]["archives"] = dict(sorted(state[ccy]["archives"].items()))
        state[ccy]["missing"] = dict(sorted(state[ccy]["missing"].items()))
    _atomic_write_json(state_path, state)
    return {
        "ok": not errors,
        "last_day_requested": last_day.isoformat(),
        "downloaded": downloaded,
        "errors": dict(sorted(errors.items())[:20]),
        "n_errors": len(errors),
        "panel_end": str(metrics_panel_end(state, selected)),
    }


def metrics_panel_end(state: dict[str, Any], symbols: Iterable[str]) -> pd.Timestamp | None:
    """23:00 of the last day every symbol has an archive for, all earlier days settled.

    A day is settled for a symbol when it is archived, or when it is missing while an
    archive at least PERMANENT_GAP_DAYS later exists (a permanent Vision gap).  A day that
    is merely not published yet stops the panel: its hours would otherwise change later.
    """
    selected = tuple(symbols)
    complete: list[date] = []
    archived_sets: list[set[str]] = []
    for ccy in selected:
        item = state.get(ccy) or {}
        archived = set(item.get("archives") or {})
        archived_sets.append(archived)
        if not archived:
            return None
        latest = max(date.fromisoformat(d) for d in archived)
        day = FORWARD_ARCHIVE_START
        through: date | None = None
        while day <= latest:
            key = day.isoformat()
            if key in archived or latest >= day + timedelta(days=PERMANENT_GAP_DAYS):
                through = day
                day += timedelta(days=1)
                continue
            break
        if through is None:
            return None
        complete.append(through)
    bound = min(complete)
    day = bound
    while day >= FORWARD_ARCHIVE_START:
        if all(day.isoformat() in archived for archived in archived_sets):
            return pd.Timestamp(day) + pd.Timedelta(hours=23)
        day -= timedelta(days=1)
    return None


def _archive_frame(root: Path, symbol: str, days: list[str]) -> pd.DataFrame:
    """Parsed archives in date order; the later file wins on identical timestamps."""
    frames = []
    for day in sorted(days):
        payload = (archive_dir(root, symbol) / _archive_name(symbol, date.fromisoformat(day))).read_bytes()
        frames.append(parse_metrics_csv(_read_zip_single_csv(payload)))
    if not frames:
        raise PaperDataError(f"{symbol}: no forward archives")
    merged = pd.concat(frames)
    return merged[~merged.index.duplicated(keep="last")].sort_index()


def _verified_archive_days(root: Path, symbol: str, archives: dict[str, str]) -> list[str]:
    for day, digest in archives.items():
        path = archive_dir(root, symbol) / _archive_name(symbol, date.fromisoformat(day))
        if not path.is_file() or sha256_bytes(path.read_bytes()) != digest:
            raise PaperDataError(f"{symbol}: archive {path.name} missing or altered")
    return sorted(archives)


def _load_v1_panel(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    provenance = _read_json(path.with_suffix(".provenance.json"))
    if not isinstance(provenance, dict) or not provenance.get("ready"):
        raise PaperDataError(f"v1 metrics panel provenance missing or not ready: {path}")
    if provenance.get("panel_sha256") != sha256_file(path):
        raise PaperDataError("v1 metrics panel differs from its provenance")
    panel = pd.read_parquet(path)
    if list(panel.index.names) != PANEL_INDEX_NAMES or list(panel.columns) != PANEL_COLUMNS:
        raise PaperDataError("v1 metrics panel layout changed")
    return panel, provenance


def _normalise_panel_rows(frame: pd.DataFrame, like: pd.DataFrame) -> pd.DataFrame:
    """Forward rows with the v1 panel's datetime units (values untouched)."""
    out = frame.copy()
    unit = pd.DatetimeIndex(like.index.get_level_values("decision_ts")).unit
    out.index = pd.DatetimeIndex(out.index).as_unit(unit)
    out.index.name = "decision_ts"
    out["source_ts"] = pd.to_datetime(out["source_ts"]).astype(like["source_ts"].dtype)
    return out[PANEL_COLUMNS]


def _panel_rows_equal(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    if len(left) != len(right) or not pd.DatetimeIndex(left.index).equals(pd.DatetimeIndex(right.index)):
        return False
    for column in PANEL_COLUMNS:
        a, b = left[column], right[column]
        if column == "source_ts":
            a = pd.to_datetime(a).astype("datetime64[ns]")
            b = pd.to_datetime(b).astype("datetime64[ns]")
            if not a.reset_index(drop=True).equals(b.reset_index(drop=True)):
                return False
            continue
        x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        if not ((x == y) | (pd.isna(x) & pd.isna(y))).all():
            return False
    return True


def build_paper_metrics_panel(
    *,
    root: Path | str | None = None,
    symbols: Iterable[str] | None = None,
    v1_panel_path: Path | str | None = None,
) -> dict[str, Any]:
    """v1 rows through 2026-08-20 23:00 + forward rows, after the overlap-day check."""
    target = _root(root)
    selected = _symbols(symbols)
    state = _read_json(target / BINANCE_STATE_FILE, {}) or {}
    end = metrics_panel_end(state, selected)
    if end is None or end < V1_LAST_DECISION:
        raise PaperDataError(f"forward archives do not cover the overlap day yet (panel end {end})")
    v1_path = Path(v1_panel_path) if v1_panel_path is not None else V1_METRICS_PANEL_PATH
    v1, v1_provenance = _load_v1_panel(v1_path)
    decisions = pd.DatetimeIndex(v1.index.get_level_values("decision_ts"))
    ccys = v1.index.get_level_values("ccy")
    v1_start = _naive_utc(v1_provenance["start"])
    v1_sel = v1.loc[ccys.isin(selected) & (decisions <= V1_LAST_DECISION)].sort_index()
    del v1
    forward_grid = pd.date_range(OVERLAP_FIRST_DECISION, end, freq="1h", name="decision_ts")
    parts = [v1_sel]
    overlap: dict[str, Any] = {}
    archive_counts: dict[str, int] = {}
    for ccy in selected:
        symbol = BINANCE_SYMBOL_MAP[ccy]["symbol"]
        days = [d for d in _verified_archive_days(target, symbol, state[ccy]["archives"])
                if date.fromisoformat(d) <= end.date()]
        archive_counts[ccy] = len(days)
        raw = _archive_frame(target, symbol, days)
        raw = raw.loc[forward_grid[0] - DEFAULT_MAX_SOURCE_AGE:forward_grid[-1]]
        aligned = align_metrics_asof(
            raw, forward_grid.as_unit(raw.index.unit), max_source_age=DEFAULT_MAX_SOURCE_AGE
        )
        v1_rows = v1_sel.xs(ccy, level="ccy")
        aligned = _normalise_panel_rows(aligned, v1_sel)
        overlap_rows = aligned.loc[OVERLAP_FIRST_DECISION:V1_LAST_DECISION]
        v1_day = v1_rows.loc[OVERLAP_FIRST_DECISION:V1_LAST_DECISION]
        if not _panel_rows_equal(overlap_rows, v1_day):
            raise PaperDataError(
                f"{ccy}: 2026-08-20 re-aligned from the forward archives differs from v1; "
                "the forward panel is not built"
            )
        overlap[ccy] = int(len(overlap_rows))
        forward = aligned.loc[aligned.index > V1_LAST_DECISION].copy()
        forward["ccy"] = ccy
        parts.append(forward.set_index("ccy", append=True))
    panel = pd.concat(parts).sort_index()
    panel.index = panel.index.set_names(PANEL_INDEX_NAMES)
    report = audit_hourly_metrics_panel(
        panel, start=v1_start, end=end, ccys=selected, max_source_age=DEFAULT_MAX_SOURCE_AGE
    )
    if not report["passed"]:
        failed = [name for name, ok in report["checks"].items() if not ok]
        raise PaperDataError(f"forward metrics panel failed its audit: {failed}")
    output = panel_path(target)
    _atomic_write_parquet(output, panel)
    digest = sha256_file(output)
    provenance = {
        "kind": PANEL_KIND,
        "schema_version": 1,
        "protocol_id": PAPER_PROTOCOL_ID,
        # The three keys `binance_metrics_v3_join._load_metrics_panel` requires.
        "ready": True,
        "panel_sha256": digest,
        "data_inputs_registered": False,
        "research_only": True,
        "hypothesis_count_increment": 0,
        "start": str(v1_start),
        "end": str(end),
        "ccys": list(selected),
        "v1_panel": {"path": str(v1_path), "sha256": v1_provenance["panel_sha256"],
                     "rows_through": str(V1_LAST_DECISION)},
        "forward_rows_from": str(V1_LAST_DECISION + HOUR),
        "overlap_check": {"day": "2026-08-20", "rows_equal_per_ccy": overlap},
        "forward_archives_per_ccy": archive_counts,
        "binance_state_sha256": sha256_file(target / BINANCE_STATE_FILE),
        "max_source_age_seconds": float(DEFAULT_MAX_SOURCE_AGE.total_seconds()),
        "panel_audit": {k: report[k] for k in ("rows", "expected_rows", "matched_rows",
                                               "missing_rows", "checks")},
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": "no prices, no returns; forward rows use the unchanged align_metrics_asof",
    }
    _atomic_write_json(output.with_suffix(".provenance.json"), provenance)
    return {"path": str(output), "sha256": digest, "start": str(v1_start), "end": str(end),
            "rows": report["rows"], "matched_rows": report["matched_rows"]}


# ----------------------------------------------------------------------------
# Coverage (timestamps only) and the paper loader
# ----------------------------------------------------------------------------


def paper_coverage(
    *, root: Path | str | None = None, symbols: Iterable[str] | None = None
) -> dict[str, Any]:
    """What a read could cover now.  Reads timestamps and state files, never a value."""
    target = _root(root)
    selected = _symbols(symbols)
    problems: list[str] = []
    if _read_json(target / CORPUS_FILE) is None:
        return {"seeded": False, "as_of": None, "problems": ["paper corpus not seeded"]}
    state = _require_seeded(target, selected)
    provenance = _read_json(panel_path(target).with_suffix(".provenance.json"))
    panel_end: pd.Timestamp | None = None
    panel_sha: str | None = None
    if isinstance(provenance, dict) and provenance.get("kind") == PANEL_KIND:
        panel_end = _naive_utc(provenance["end"])
        panel_sha = provenance.get("panel_sha256")
        if provenance.get("ccys") != list(selected):
            problems.append("metrics panel was built for a different symbol set")
    else:
        problems.append("forward metrics panel not built")
    okx: dict[str, Any] = {}
    for ccy in selected:
        item = state[ccy]
        last_bar = _naive_utc(item["ohlcv_last"])
        funding_fetch = _naive_utc(item["funding_checked_at"])
        funding_ok_through = (funding_fetch - HOUR).floor("h")
        okx[ccy] = {
            "last_closed_bar": str(last_bar),
            "funding_checked_at": str(funding_fetch),
            "horizon": str(min(last_bar, funding_ok_through)),
            "decision_limit": str(min(last_bar - HOUR, funding_ok_through)),
            "funding_blocked": item.get("funding_blocked"),
            "last_error": item.get("last_error"),
            "gaps_after_seed": len(item.get("ohlcv_gaps") or []),
        }
        if item.get("funding_blocked"):
            problems.append(f"{ccy}: funding blocked ({item['funding_blocked'].get('reason')})")
    limits = [_naive_utc(v["decision_limit"]) for v in okx.values()]
    horizons = [_naive_utc(v["horizon"]) for v in okx.values()]
    as_of = min([panel_end, *limits]) if panel_end is not None else None
    return {
        "seeded": True,
        "as_of": str(as_of) if as_of is not None else None,
        "metrics_panel_end": str(panel_end) if panel_end is not None else None,
        "metrics_panel_sha256": panel_sha,
        "min_horizon": str(min(horizons)),
        "max_horizon": str(max(horizons)),
        "okx": okx,
        "okx_state_sha256": sha256_file(target / OKX_STATE_FILE),
        "binance_state_sha256": (
            sha256_file(target / BINANCE_STATE_FILE)
            if (target / BINANCE_STATE_FILE).exists() else None
        ),
        "problems": problems,
    }


def _load_known_gaps(path: Path) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """The shell's `_load_known_gaps`, pointed at a paper directory."""
    if not path.exists():
        return []
    doc = json.loads(path.read_text(encoding="utf-8"))
    return [(pd.Timestamp(g["after"]), pd.Timestamp(g["before"])) for g in doc.get("gaps", [])]


def load_paper_symbol(root: Path | str, ccy: str, *, cutoff: pd.Timestamp) -> SymbolData:
    """`v2_execution_shell.load_symbol(require_funding=True)` on the paper copy.

    Same files, same truncation (rows <= cutoff), same gap clipping; only the directory
    and the ceiling differ.  A test pins it to `load_symbol` inside the sandbox.
    """
    folder = okx_dir(root, ccy)
    stamp = _naive_utc(cutoff)
    ohlcv = pq.read_table(folder / "ohlcv_1h.parquet").to_pandas()
    if not isinstance(ohlcv.index, pd.DatetimeIndex):
        raise PaperDataError(f"{ccy}: ohlcv_1h.parquet has no DatetimeIndex")
    ohlcv = ohlcv[ohlcv.index <= stamp]
    funding = pq.read_table(folder / "funding.parquet").to_pandas()
    if not isinstance(funding.index, pd.DatetimeIndex):
        raise PaperDataError(f"{ccy}: funding.parquet has no DatetimeIndex")
    funding = funding[funding.index <= stamp][["rate"]]
    gaps = _load_known_gaps(folder / "funding_known_gaps.json")
    in_window = [
        (max(gs, ohlcv.index.min()), min(ge, ohlcv.index.max()))
        for gs, ge in gaps
        if gs < ohlcv.index.max() and ge > ohlcv.index.min()
    ]
    return SymbolData(ccy, ohlcv, funding, in_window, None)


# ----------------------------------------------------------------------------
# One call for the CLI
# ----------------------------------------------------------------------------


def update_paper_data(
    *,
    root: Path | str | None = None,
    symbols: Iterable[str] | None = None,
    research_okx_root: Path | str | None = None,
    v1_panel_path: Path | str | None = None,
    skip_okx: bool = False,
    skip_binance: bool = False,
    exchange: Any = None,
    http_get: Callable[[str], bytes] | None = None,
    today: date | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Seed (once), append the OKX tail, fetch forward Vision days, rebuild the panel."""
    target = _root(root)
    selected = _symbols(symbols)
    report: dict[str, Any] = {
        "seed": seed_paper_corpus(root=target, research_okx_root=research_okx_root, symbols=selected)
    }
    report["okx"] = (
        {"skipped": True} if skip_okx
        else update_okx_tail(root=target, symbols=selected, exchange=exchange, now_ms=now_ms)
    )
    report["binance"] = (
        {"skipped": True} if skip_binance
        else update_binance_forward(root=target, symbols=selected, http_get=http_get, today=today)
    )
    try:
        report["panel"] = build_paper_metrics_panel(
            root=target, symbols=selected, v1_panel_path=v1_panel_path
        )
    except PaperDataError as exc:
        report["panel"] = {"error": str(exc)}
    report["coverage"] = paper_coverage(root=target, symbols=selected)
    report["ok"] = bool(
        report["okx"].get("ok", True)
        and report["binance"].get("ok", True)
        and "error" not in report["panel"]
        and not report["coverage"]["problems"]
    )
    return report


__all__ = [
    "DEFAULT_PAPER_ROOT",
    "PAPER_SYMBOLS",
    "PaperDataError",
    "build_paper_metrics_panel",
    "fetch_funding_back_to",
    "load_paper_symbol",
    "metrics_panel_end",
    "okx_dir",
    "okx_root",
    "panel_path",
    "paper_coverage",
    "seed_paper_corpus",
    "update_binance_forward",
    "update_okx_tail",
    "update_paper_data",
]
