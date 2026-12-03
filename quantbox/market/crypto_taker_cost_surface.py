"""Read-only taker cost surface from public OKX 5-second execution buckets.

This is a diagnostic view, not a maturity gate and not an order path.  It walks
observed BBO/books5/trades, reports quantile costs, and never authenticates,
reads an account, interpolates missing buckets, or places an order.  Maker
queueing is intentionally absent; IOC is disclosed only as an optional worst
price cap, not implemented here.
"""

from __future__ import annotations

import bisect
import json
import math
import re
from array import array
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quantbox.core.hashing import sha256_payload
from quantbox.data.okx_microstructure import (
    BUCKET_KIND,
    DEFAULT_STREAM_NAME,
    SCHEMA_VERSION as MICRO_SCHEMA_VERSION,
    TRUST_MODE,
    UNIVERSE_STREAM_NAME,
    normalize_inst_id,
    normalize_stream_name,
    stream_dir,
    symbol_dir,
)
from quantbox.market.crypto_taker_admission import (
    CryptoTakerAdmissionError,
    load_taker_admission_config,
    walk_taker_book_impact,
)
from quantbox.paths import DATA_DIR, REPORTS_DIR


# v2 (2026-09-28): streaming accumulation (no retained rows), --stream with a
# research-universe diagnostic view, and prefix-snapshot reads of the active UTC day.
# The numbers for the default stream are computed exactly as in v1.
SURFACE_SCHEMA_VERSION = 2
SURFACE_KIND = "crypto_taker_cost_surface_v1"
SURFACE_PROTOCOL_VERSION = "crypto_taker_cost_surface_v1"
DEFAULT_NOTIONALS_USDT = (50.0, 100.0, 250.0, 500.0, 1000.0)
DEFAULT_HOLDING_HOURS = 24.0
QUANTILES = (0.50, 0.90, 0.99)
_DAY_FILE_RE = re.compile(r"^micro_(\d{8})\.jsonl$")
_REQUIRED_COMPLETE_UTC_DAYS = 90
_SEMANTICS = {
    "observation_only": True,
    "account_access": False,
    "demo_account_access": False,
    "order_entry": False,
    "live_order_allowed": False,
    "maker_allowed": False,
    "eligible_for_promotion": False,
    "eligible_for_formal_judgment": False,
    "this_surface_is_not_the_maturity_gate": True,
    "maturity_gate_command": "perp-data taker-shadow-status",
    "ioc_role": "optional_worst_price_cap_not_implemented",
}


class CryptoTakerCostSurfaceError(RuntimeError):
    """Public execution evidence is missing, mutated, or unsafe to summarize."""


def _utc(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise CryptoTakerCostSurfaceError(f"invalid UTC timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise CryptoTakerCostSurfaceError("timestamp must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return _utc(value).isoformat().replace("+00:00", "Z")


def _finite(value: Any, name: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool):
        raise CryptoTakerCostSurfaceError(f"{name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CryptoTakerCostSurfaceError(f"{name} must be numeric") from exc
    if not math.isfinite(number):
        raise CryptoTakerCostSurfaceError(f"{name} must be finite")
    if positive and number <= 0:
        raise CryptoTakerCostSurfaceError(f"{name} must be positive")
    if nonnegative and number < 0:
        raise CryptoTakerCostSurfaceError(f"{name} must be non-negative")
    return number


def _nearest_rank(values: list[float], quantile: float) -> float:
    if not values:
        raise CryptoTakerCostSurfaceError("quantile sample is empty")
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _ranked(ordered: list[float], quantile: float) -> float:
    """Nearest-rank on an already sorted sample (same index rule as _nearest_rank)."""
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _quantile_block(values) -> dict[str, float | int | None]:
    if not values:
        return {
            "n": 0,
            "p50": None,
            "p90": None,
            "p99": None,
            "worst": None,
        }
    ordered = sorted(values)
    return {
        "n": len(ordered),
        "p50": round(_ranked(ordered, 0.50), 8),
        "p90": round(_ranked(ordered, 0.90), 8),
        "p99": round(_ranked(ordered, 0.99), 8),
        "worst": round(ordered[-1], 8),
    }


def parse_notional_grid(raw: str | None) -> tuple[float, ...]:
    if raw is None or not str(raw).strip():
        return DEFAULT_NOTIONALS_USDT
    values = []
    for part in str(raw).split(","):
        number = _finite(part.strip(), "notional_usdt", positive=True)
        values.append(number)
    if not values:
        raise CryptoTakerCostSurfaceError("notional grid is empty")
    if values != sorted(set(values)):
        raise CryptoTakerCostSurfaceError("notional grid must be unique and ascending")
    return tuple(values)


_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


class _MetricError(CryptoTakerCostSurfaceError):
    """A row is unsafe to summarize (crossed book, inverted range...): fail the build.

    Kept distinct from read/contract errors, which only mark one instrument as
    unavailable, so streaming does not soften the v1 behaviour for bad rows.
    """


def _epoch_us(value: datetime) -> int:
    return (_utc(value) - _EPOCH) // timedelta(microseconds=1)


def _iter_snapshot_lines(path: Path, *, active: bool, label: str):
    """Yield the lines of an append-only JSONL file exactly as it was when opened.

    Closed files must not change at all while they are read (unchanged v1 rule).
    The active UTC day is still being appended by the collector: read the prefix
    fixed at open, drop a trailing partial row (an append in flight), and fail
    closed only if the file shrank or was replaced.  v1 compared size/mtime for the
    active file too, so a routine append during the read made the whole instrument
    ``microstructure_unavailable`` about one run in three (2026-09-28 server probe).
    """
    before = path.stat()
    limit = int(before.st_size)
    consumed = 0
    with path.open("rb") as handle:
        while consumed < limit:
            line = handle.readline(limit - consumed)
            if not line:
                break
            consumed += len(line)
            if active and not line.endswith(b"\n"):
                break
            yield line
    after = path.stat()
    if active:
        if int(after.st_ino) != int(before.st_ino) or int(after.st_size) < limit:
            raise CryptoTakerCostSurfaceError(
                f"{label} was truncated or replaced while reading: {path.name}"
            )
    elif (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise CryptoTakerCostSurfaceError(f"{label} changed while reading: {path.name}")


def _load_blind_windows(
    root: Path,
    stream: str = DEFAULT_STREAM_NAME,
) -> list[tuple[datetime, datetime, str]]:
    path = stream_dir(root, stream) / "_stream" / "blind_windows.jsonl"
    if not path.exists():
        return []
    if path.is_symlink() or not path.is_file():
        raise CryptoTakerCostSurfaceError("blind window ledger is not a regular file")
    windows: list[tuple[datetime, datetime, str]] = []
    try:
        # The ledger is append-only and the collector may add a row mid-read.
        for line_no, line in enumerate(
            _iter_snapshot_lines(path, active=True, label="blind window ledger"), 1
        ):
            if not line.strip():
                raise CryptoTakerCostSurfaceError(f"blank blind window row: {line_no}")
            row = json.loads(line)
            start = _utc(row.get("started_at"))
            end = _utc(row.get("ended_at"))
            if end < start:
                raise CryptoTakerCostSurfaceError("blind window interval is inverted")
            windows.append((start, end, str(row.get("reason") or "")))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CryptoTakerCostSurfaceError("invalid blind window ledger") from exc
    return windows


class _BlindIndex:
    """Inclusive interval lookup in integer microseconds (v1 did a linear scan)."""

    def __init__(self, windows: list[tuple[datetime, datetime, str]]) -> None:
        merged: list[list[int]] = []
        for start, end in sorted((_epoch_us(s), _epoch_us(e)) for s, e, _reason in windows):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        self._starts = [item[0] for item in merged]
        self._ends = [item[1] for item in merged]

    def contains_ms(self, ts_ms: int) -> bool:
        point = int(ts_ms) * 1000
        index = bisect.bisect_right(self._starts, point) - 1
        return index >= 0 and point <= self._ends[index]


def _spread_bps(row: dict) -> float | None:
    bbo = row.get("bbo") or {}
    last = bbo.get("last") or {}
    try:
        bid = _finite(last["bid"][0], "best bid", positive=True)
        ask = _finite(last["ask"][0], "best ask", positive=True)
    except (KeyError, TypeError, IndexError, CryptoTakerCostSurfaceError):
        return None
    if ask < bid:
        raise CryptoTakerCostSurfaceError("execution BBO is crossed")
    mid = (bid + ask) / 2.0
    return (ask - bid) / mid * 10_000.0


def _trade_range_bps(row: dict, mid: float) -> float | None:
    trades = row.get("trades") or {}
    if not trades:
        return None
    try:
        low = _finite(trades.get("price_min"), "trade price_min", positive=True)
        high = _finite(trades.get("price_max"), "trade price_max", positive=True)
    except CryptoTakerCostSurfaceError:
        return None
    if high < low:
        raise CryptoTakerCostSurfaceError("trade price range is inverted")
    return (high - low) / mid * 10_000.0


def _taker_imbalance(row: dict) -> float | None:
    trades = row.get("trades") or {}
    try:
        buy = _finite(trades.get("buy_contracts", 0.0), "buy_contracts", nonnegative=True)
        sell = _finite(trades.get("sell_contracts", 0.0), "sell_contracts", nonnegative=True)
    except CryptoTakerCostSurfaceError:
        return None
    total = buy + sell
    if total <= 0:
        return None
    return (buy - sell) / total


def _scan_symbol_buckets(
    root: Path,
    inst_id: str,
    *,
    as_of: datetime,
    lookback_days: int | None,
    stream: str = DEFAULT_STREAM_NAME,
    on_row=None,
) -> dict:
    """Validate every bucket row and hand usable ones to ``on_row``; keep none.

    v1 retained every usable row dict (~6-7 KB each) and needed ~4 GB for the full
    35-day BTC history on a 1.9 GiB host.  The validation rules are unchanged.
    """
    folder = symbol_dir(root, inst_id, stream)
    if folder.is_symlink() or not folder.is_dir():
        raise CryptoTakerCostSurfaceError(
            f"missing microstructure folder for {inst_id}: {folder}"
        )
    cutoff_day = None
    if lookback_days is not None:
        if lookback_days <= 0:
            raise CryptoTakerCostSurfaceError("lookback_days must be positive when set")
        cutoff_day = (as_of.date() - timedelta(days=lookback_days - 1))
    blinds = _load_blind_windows(root, stream)
    blind_index = _BlindIndex(blinds)
    as_of_limit_us = _epoch_us(as_of) + 2_000_000
    used = 0
    last_bucket = None
    closed_days: set[date] = set()
    incomplete_days: set[date] = set()
    excluded_blind = 0
    after_as_of = 0
    files_read = 0
    for path in sorted(folder.glob("micro_*.jsonl")):
        match = _DAY_FILE_RE.fullmatch(path.name)
        if path.is_symlink() or match is None:
            raise CryptoTakerCostSurfaceError(f"invalid microstructure file: {path.name}")
        try:
            file_day = datetime.strptime(match.group(1), "%Y%m%d").date()
        except ValueError as exc:
            raise CryptoTakerCostSurfaceError(f"invalid microstructure date: {path.name}") from exc
        if file_day > as_of.date():
            raise CryptoTakerCostSurfaceError(f"future microstructure file: {path.name}")
        if cutoff_day is not None and file_day < cutoff_day:
            continue
        files_read += 1
        active = file_day >= as_of.date()
        if active:
            incomplete_days.add(file_day)
        else:
            closed_days.add(file_day)
        day_start_ms = _epoch_us(
            datetime.combine(file_day, datetime.min.time(), tzinfo=timezone.utc)
        ) // 1000
        day_end_ms = day_start_ms + 86_400_000
        past_as_of = False
        try:
            for line_no, line in enumerate(
                _iter_snapshot_lines(path, active=active, label="microstructure"), 1
            ):
                if past_as_of:
                    # Rows are in bucket order, so everything after the first row
                    # observed after ``as_of`` is later too; keep draining the
                    # snapshot so its truncation check still runs.
                    after_as_of += 1
                    continue
                if not line.strip():
                    raise CryptoTakerCostSurfaceError(
                        f"blank microstructure row: {path.name}:{line_no}"
                    )
                row = json.loads(line)
                if (
                    row.get("schema_version") != MICRO_SCHEMA_VERSION
                    or row.get("kind") != BUCKET_KIND
                    or row.get("trust_mode") != TRUST_MODE
                    or normalize_inst_id(row.get("inst_id")) != inst_id
                ):
                    raise CryptoTakerCostSurfaceError(
                        f"microstructure row contract mismatch: {path.name}:{line_no}"
                    )
                bucket_ms = int(row.get("bucket_ms"))
                source_ms = int(row.get("source_last_ts_ms"))
                if not day_start_ms <= bucket_ms < day_end_ms:
                    raise CryptoTakerCostSurfaceError(
                        f"microstructure row time mismatch: {path.name}:{line_no}"
                    )
                if source_ms * 1000 > as_of_limit_us:
                    if not active:
                        raise CryptoTakerCostSurfaceError(
                            f"microstructure row time mismatch: {path.name}:{line_no}"
                        )
                    # The collector kept appending after ``as_of`` while earlier
                    # days were being read (a full-history run takes ~45 s per
                    # instrument).  Those rows are outside this surface, not an
                    # integrity failure; v1 raised here and lost the instrument.
                    past_as_of = True
                    after_as_of += 1
                    continue
                if last_bucket is not None and bucket_ms <= last_bucket:
                    raise CryptoTakerCostSurfaceError(
                        "microstructure buckets are duplicated or reversed"
                    )
                last_bucket = bucket_ms
                if blind_index.contains_ms(source_ms):
                    excluded_blind += 1
                    continue
                if row.get("bbo") and row.get("books5"):
                    used += 1
                    if on_row is not None:
                        on_row(row)
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            if isinstance(exc, CryptoTakerCostSurfaceError):
                raise
            raise CryptoTakerCostSurfaceError(f"invalid microstructure JSONL: {path.name}") from exc
    return {
        "files_read": files_read,
        "closed_utc_days": sorted(day.isoformat() for day in closed_days),
        "incomplete_utc_days": sorted(day.isoformat() for day in incomplete_days),
        "buckets_used": used,
        "buckets_excluded_blind": excluded_blind,
        "active_day_rows_after_as_of": after_as_of,
        "blind_windows": [
            {
                "started_at": _iso(start),
                "ended_at": _iso(end),
                "reason": reason,
            }
            for start, end, reason in blinds
        ],
    }


def _funding_from_snapshot(snapshot: dict, config: dict, *, freshness: str, detail: str | None) -> dict:
    interval = _finite(snapshot.get("settlement_interval_hours"), "funding interval", positive=True)
    observations = [
        _finite(value, "funding rate observation")
        for value in (snapshot.get("rate_observation") or {}).values()
        if value is not None
    ]
    if not observations:
        raise CryptoTakerCostSurfaceError("funding regime lacks rate observations")
    cap_bps = max(
        abs(_finite(snapshot.get("min_funding_rate"), "min funding cap")),
        abs(_finite(snapshot.get("max_funding_rate"), "max funding cap")),
    ) * 10_000.0
    cost_cfg = config["cost"]
    observed_bps = max(abs(rate) for rate in observations) * 10_000.0
    settlements = int(math.ceil(DEFAULT_HOLDING_HOURS / interval))
    reserve_per_settlement = min(
        cap_bps,
        max(
            float(cost_cfg["funding_floor_bps_per_settlement"]),
            observed_bps * float(cost_cfg["funding_observation_multiplier"]),
        ),
    )
    payload = {
        "status": "ok" if freshness == "ok" else "stale",
        "freshness": freshness,
        "settlement_interval_hours": interval,
        "settlements_reserved": settlements,
        "observed_abs_bps": round(observed_bps, 8),
        "base_reserve_bps": round(settlements * reserve_per_settlement, 8),
        "cap_stress_bps": round(settlements * cap_bps, 8),
        "directional_credit_bps": 0.0,
        "snapshot_sha256": snapshot.get("snapshot_sha256"),
    }
    if detail:
        payload["detail"] = detail
    return payload


def _instrument_and_funding(
    root: Path,
    inst_id: str,
    *,
    as_of: datetime,
    config: dict,
) -> dict:
    from quantbox.data.perpetual import (
        load_current_funding_regime,
        load_current_instrument_spec,
    )

    symbol = inst_id.removesuffix("-SWAP").replace("-", "/")
    # Diagnostic surface may use the last hash-valid spec.  Admission's 48h
    # max_age measures time since the last *content* change; BTC/ETH ctVal can
    # sit unchanged for weeks while daily refresh still ran.
    try:
        spec = load_current_instrument_spec(
            symbol,
            root=root,
            now=as_of,
            max_age=None,
        )
        unified = spec.get("unified") or {}
        okx = spec.get("okx") or {}
        contract_size = _finite(unified.get("contractSize"), "contractSize", positive=True)
        ct_val = _finite(okx.get("ctVal"), "ctVal", positive=True)
        ct_mult = _finite(okx.get("ctMult") or 1, "ctMult", positive=True)
        if not math.isclose(contract_size, ct_val * ct_mult, rel_tol=1e-9, abs_tol=1e-12):
            raise CryptoTakerCostSurfaceError("unified contractSize disagrees with OKX ctVal*ctMult")
        fee_rate = _finite(unified.get("taker"), "public taker fee rate", positive=True)
        captured = _utc(spec.get("captured_at"))
        age_hours = (as_of - captured).total_seconds() / 3600.0
        if age_hours < 0:
            raise CryptoTakerCostSurfaceError("instrument spec is future-dated")
        spec_limit = float(config["metadata"]["instrument_max_age_hours"])
        spec_freshness = "ok" if age_hours <= spec_limit else "stale_last_content_change"
    except (OSError, ValueError, RuntimeError, CryptoTakerCostSurfaceError) as exc:
        return {"status": "instrument_metadata_unavailable", "detail": str(exc)[:300]}

    funding_limit = timedelta(hours=float(config["metadata"]["funding_regime_max_age_hours"]))
    try:
        snapshot = load_current_funding_regime(
            symbol, root=root, now=as_of, max_age=funding_limit,
        )
        funding = _funding_from_snapshot(snapshot, config, freshness="ok", detail=None)
    except (OSError, ValueError, RuntimeError, CryptoTakerCostSurfaceError) as fresh_exc:
        try:
            snapshot = load_current_funding_regime(
                symbol, root=root, now=as_of, max_age=None,
            )
            funding = _funding_from_snapshot(
                snapshot, config, freshness="stale", detail=str(fresh_exc)[:300],
            )
        except (OSError, ValueError, RuntimeError, CryptoTakerCostSurfaceError) as exc:
            funding = {"status": "funding_metadata_unavailable", "detail": str(exc)[:300]}

    return {
        "status": "ok",
        "symbol": symbol,
        "contract_size_base": contract_size,
        "taker_fee_rate": fee_rate,
        "spec_hash": spec.get("spec_hash"),
        "spec_captured_at": _iso(captured),
        "spec_age_hours": round(age_hours, 4),
        "spec_freshness": spec_freshness,
        "funding": funding,
    }


def _contracts_for_notional(notional: float, mid: float, contract_size: float) -> float:
    if mid <= 0 or contract_size <= 0:
        raise CryptoTakerCostSurfaceError("cannot convert notional without positive mid and ctVal")
    return notional / (mid * contract_size)


class _SurfaceAccumulator:
    """Per-instrument streaming state: compact float arrays, never row dicts.

    The arithmetic is v1's ``_summarize_notional`` split in two: notional-independent
    series (spread, range, imbalance, depth) are collected once instead of once per
    notional, and the per-notional impact walks append to ``array('d')``.
    """

    def __init__(
        self,
        notionals: tuple[float, ...],
        *,
        contract_size: float,
        max_shadow_notional: float,
    ) -> None:
        self.notionals = tuple(notionals)
        self.contract_size = float(contract_size)
        self.max_shadow_notional = float(max_shadow_notional)
        self.live = tuple(item for item in self.notionals if item <= self.max_shadow_notional)
        self.rows = 0
        self.last_mid: float | None = None
        self.spreads = array("d")
        self.ranges = array("d")
        self.imbalances = array("d")
        self.depths = array("d")
        self.buy = {item: array("d") for item in self.live}
        self.sell = {item: array("d") for item in self.live}
        self.round_trips = {item: array("d") for item in self.live}
        self.unfillable_buy = dict.fromkeys(self.live, 0)
        self.unfillable_sell = dict.fromkeys(self.live, 0)

    def add(self, row: dict) -> None:
        try:
            self._add(row)
        except _MetricError:
            raise
        except CryptoTakerCostSurfaceError as exc:
            raise _MetricError(str(exc)) from exc

    def _add(self, row: dict) -> None:
        self.rows += 1
        try:
            last_mid = (
                float(row["bbo"]["last"]["bid"][0]) + float(row["bbo"]["last"]["ask"][0])
            ) / 2.0
        except (KeyError, TypeError, IndexError, ValueError):
            last_mid = None
        self.last_mid = last_mid
        if not self.live:
            return
        spread = _spread_bps(row)
        if spread is None:
            return
        self.spreads.append(spread)
        if last_mid is None:
            return
        mid_price = last_mid
        trade_range = _trade_range_bps(row, mid_price)
        if trade_range is not None:
            self.ranges.append(trade_range)
        imbalance = _taker_imbalance(row)
        if imbalance is not None:
            self.imbalances.append(imbalance)
        books = row.get("books5") or {}
        ask_depth = float(books.get("ask_depth_contracts") or 0.0)
        bid_depth = float(books.get("bid_depth_contracts") or 0.0)
        self.depths.append((ask_depth + bid_depth) * self.contract_size * mid_price)
        for notional in self.live:
            size = _contracts_for_notional(notional, mid_price, self.contract_size)
            buy = sell = None
            try:
                buy = walk_taker_book_impact(row, "buy", size)
                self.buy[notional].append(float(buy["impact_bps"]))
            except CryptoTakerAdmissionError:
                self.unfillable_buy[notional] += 1
            try:
                sell = walk_taker_book_impact(row, "sell", size)
                self.sell[notional].append(float(sell["impact_bps"]))
            except CryptoTakerAdmissionError:
                self.unfillable_sell[notional] += 1
            if buy is not None and sell is not None:
                self.round_trips[notional].append(
                    float(buy["impact_bps"]) + float(sell["impact_bps"])
                )

    def summaries(
        self,
        *,
        fee_round_trip: float,
        funding_reserve: float | None,
        funding_stress: float | None,
        safety: float,
    ) -> list[dict]:
        common = {
            "spread_bps": _quantile_block(self.spreads),
            "short_vol_bps": _quantile_block(self.ranges),
            "taker_imbalance": _quantile_block(self.imbalances),
            "top5_available_usdt": _quantile_block(self.depths),
        }
        out = []
        for notional in self.notionals:
            if notional > self.max_shadow_notional:
                out.append({
                    "notional_usdt": notional,
                    "status": "above_shadow_notional_cap",
                    "detail": (
                        f"notional {notional} exceeds max_shadow_notional_usdt "
                        f"{self.max_shadow_notional}"
                    ),
                })
                continue
            buy_impacts = self.buy[notional]
            sell_impacts = self.sell[notional]
            all_in = None
            stress = None
            if buy_impacts and sell_impacts:
                p99_both = _nearest_rank(buy_impacts, 0.99) + _nearest_rank(sell_impacts, 0.99)
                if funding_reserve is not None:
                    all_in = fee_round_trip + p99_both + funding_reserve + safety
                if funding_stress is not None:
                    stress = fee_round_trip + p99_both + funding_stress + safety
            out.append({
                "notional_usdt": notional,
                "status": "ok",
                "size_contracts_at_last_mid": (
                    round(_contracts_for_notional(notional, self.last_mid, self.contract_size), 8)
                    if self.rows and self.last_mid is not None else None
                ),
                "buckets_considered": self.rows,
                "fillable_round_trip": min(len(buy_impacts), len(sell_impacts)),
                "unfillable_buy": self.unfillable_buy[notional],
                "unfillable_sell": self.unfillable_sell[notional],
                **common,
                "buy_impact_bps": _quantile_block(buy_impacts),
                "sell_impact_bps": _quantile_block(sell_impacts),
                "round_trip_impact_bps": _quantile_block(self.round_trips[notional]),
                "all_in_conservative_round_trip_bps": None if all_in is None else round(all_in, 8),
                "all_in_funding_cap_stress_bps": None if stress is None else round(stress, 8),
                "components_bps": {
                    "taker_fee_round_trip": round(fee_round_trip, 8),
                    "funding_base_reserve": funding_reserve,
                    "funding_cap_stress": funding_stress,
                    "safety_buffer": safety,
                    "impact_quantile": 0.99,
                    "note": (
                        "all-in uses p99 buy impact + p99 sell impact + fee floor/public "
                        "taker + funding reserve + safety; unfillable books are counted, "
                        "never assumed filled"
                    ),
                },
            })
        return out


def _instrument_surface(
    root: Path,
    inst_id: str,
    *,
    as_of: datetime,
    config: dict,
    notionals: tuple[float, ...],
    lookback_days: int | None,
    stream: str = DEFAULT_STREAM_NAME,
) -> dict:
    # The contract size must be known before streaming (impact walks need it), so
    # metadata is read first; the v1 precedence of the reported status is kept:
    # missing microstructure > no usable buckets > metadata unavailable.
    meta = _instrument_and_funding(root, inst_id, as_of=as_of, config=config)
    accumulator = None
    if meta.get("status") == "ok":
        accumulator = _SurfaceAccumulator(
            notionals,
            contract_size=float(meta["contract_size_base"]),
            max_shadow_notional=float(config["execution"]["max_shadow_notional_usdt"]),
        )
    try:
        inventory = _scan_symbol_buckets(
            root,
            inst_id,
            as_of=as_of,
            lookback_days=lookback_days,
            stream=stream,
            on_row=None if accumulator is None else accumulator.add,
        )
    except _MetricError:
        raise
    except CryptoTakerCostSurfaceError as exc:
        return {
            "inst_id": inst_id,
            "status": "microstructure_unavailable",
            "detail": str(exc)[:300],
            "expected_path": str(symbol_dir(root, inst_id, stream)),
        }
    if not inventory["buckets_used"]:
        return {
            "inst_id": inst_id,
            "status": "no_executable_depth_samples",
            "inventory": inventory,
        }
    if meta.get("status") != "ok" or accumulator is None:
        return {
            "inst_id": inst_id,
            "status": meta["status"],
            "detail": meta.get("detail"),
            "inventory": inventory,
        }
    fee_per_side = max(
        float(meta["taker_fee_rate"]) * 10_000.0,
        float(config["cost"]["taker_fee_floor_bps_per_side"]),
    )
    funding = meta.get("funding") or {}
    funding_usable = funding.get("status") in {"ok", "stale"}
    reserve = funding.get("base_reserve_bps") if funding_usable else None
    stress = funding.get("cap_stress_bps") if funding_usable else None
    notionals_out = accumulator.summaries(
        fee_round_trip=2.0 * fee_per_side,
        funding_reserve=None if reserve is None else float(reserve),
        funding_stress=None if stress is None else float(stress),
        safety=float(config["cost"]["safety_buffer_bps"]),
    )
    return {
        "inst_id": inst_id,
        "status": "ok",
        "symbol": meta["symbol"],
        "contract_size_base": meta["contract_size_base"],
        "taker_fee_rate": meta["taker_fee_rate"],
        "spec_hash": meta.get("spec_hash"),
        "spec_captured_at": meta.get("spec_captured_at"),
        "spec_age_hours": meta.get("spec_age_hours"),
        "spec_freshness": meta.get("spec_freshness"),
        "funding": funding,
        "inventory": inventory,
        "notionals": notionals_out,
    }


def build_taker_cost_surface(
    *,
    root: str | Path = DATA_DIR,
    config_path: str | Path | None = None,
    as_of: datetime | None = None,
    inst_ids: list[str] | None = None,
    notionals: tuple[float, ...] | None = None,
    lookback_days: int | None = None,
    stream: str = DEFAULT_STREAM_NAME,
) -> dict:
    """Build a diagnostic taker cost surface.  Never admits or executes.

    ``stream`` selects the evidence: the default BTC/ETH five-second stream (the
    admission universe) or the 29-coin research-universe stream.  The latter is a
    measurement of what research candidates would pay; it is never admission
    evidence and never feeds the 90 complete UTC-day clock.
    """
    if config_path is None:
        config, config_sha = load_taker_admission_config()
    else:
        config, config_sha = load_taker_admission_config(config_path)
    current = _utc(as_of or datetime.now(timezone.utc))
    try:
        stream = normalize_stream_name(stream)
    except ValueError as exc:
        raise CryptoTakerCostSurfaceError(str(exc)) from exc
    if stream == DEFAULT_STREAM_NAME:
        universe = list(config["eligible_inst_ids"])
        universe_label = "admission universe"
    elif stream == UNIVERSE_STREAM_NAME:
        from quantbox.data.crypto_universe import RESEARCH_ADMITTED

        universe = sorted(normalize_inst_id(f"{ccy}/USDT") for ccy in RESEARCH_ADMITTED)
        universe_label = "research-admitted diagnostic universe"
    else:
        raise CryptoTakerCostSurfaceError(f"unsupported cost surface stream: {stream}")
    wanted = [normalize_inst_id(item) for item in (inst_ids or universe)]
    if not wanted:
        raise CryptoTakerCostSurfaceError("inst_ids is empty")
    unknown = [item for item in wanted if item not in universe]
    if unknown:
        raise CryptoTakerCostSurfaceError(f"inst_ids not in {universe_label}: {unknown}")
    # Notionals above the shadow cap are still listed; their rows disclose the cap.
    grid = notionals or DEFAULT_NOTIONALS_USDT
    data_root = Path(root)
    instruments = [
        _instrument_surface(
            data_root,
            inst_id,
            as_of=current,
            config=config,
            notionals=grid,
            lookback_days=lookback_days,
            stream=stream,
        )
        for inst_id in wanted
    ]
    closed_days = sorted({
        day
        for item in instruments
        for day in (item.get("inventory") or {}).get("closed_utc_days") or []
    })
    incomplete_days = sorted({
        day
        for item in instruments
        for day in (item.get("inventory") or {}).get("incomplete_utc_days") or []
    })
    usable = [item for item in instruments if item.get("status") == "ok"]
    payload = {
        "schema_version": SURFACE_SCHEMA_VERSION,
        "kind": SURFACE_KIND,
        "protocol_version": SURFACE_PROTOCOL_VERSION,
        "generated_at": _iso(current),
        "config_sha256": config_sha,
        "data_root": str(data_root),
        "stream": stream,
        "instrument_universe": universe_label,
        "lookback_days": lookback_days,
        "notional_grid_usdt": list(grid),
        "holding_hours_for_funding": DEFAULT_HOLDING_HOURS,
        "quantiles": list(QUANTILES),
        "sample": {
            "instruments_ok": len(usable),
            "instruments_total": len(instruments),
            "closed_utc_days": closed_days,
            "incomplete_utc_days": incomplete_days,
            "complete_utc_day_count": len(closed_days),
            "required_complete_utc_days": (
                _REQUIRED_COMPLETE_UTC_DAYS if stream == DEFAULT_STREAM_NAME else None
            ),
            "includes_incomplete_utc_day": bool(incomplete_days),
        },
        "maturity": {
            "execution_data_ready": False,
            "eligible_for_promotion": False,
            "reason": (
                "diagnostic surface only; official 90 complete UTC-day clock is "
                "perp-data taker-shadow-status.  Partial samples may be shown "
                "but cannot support Demo, canary or live authorization."
                + (
                    "  The research-universe stream is never admission evidence."
                    if stream != DEFAULT_STREAM_NAME else ""
                )
            ),
        },
        "instruments": instruments,
        "semantics": {
            **_SEMANTICS,
            "stream": stream,
            "diagnostic_universe_not_admission_universe": stream != DEFAULT_STREAM_NAME,
        },
    }
    payload["surface_sha256"] = sha256_payload(payload)
    return payload


def write_taker_cost_surface(
    result: dict,
    *,
    reports_root: str | Path = REPORTS_DIR,
) -> Path:
    """Persist one immutable diagnostic surface; collisions must match exactly."""
    body = dict(result)
    observed = body.pop("surface_sha256", None)
    if observed != sha256_payload(body):
        raise CryptoTakerCostSurfaceError("cost surface hash mismatch")
    stamp = _utc(result["generated_at"]).strftime("%Y%m%dT%H%M%SZ")
    root = Path(reports_root) / "automation" / "crypto_taker_cost_surface"
    path = root / stamp / "surface.json"
    resolved_root = root.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.resolve().relative_to(resolved_root)
    except ValueError as exc:
        raise CryptoTakerCostSurfaceError("cost surface artifact escapes reports root") from exc
    encoded = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.is_symlink() or path.read_text(encoding="utf-8") != encoded:
            raise CryptoTakerCostSurfaceError("immutable cost surface artifact collision")
        return path
    staging = path.with_name(f".{path.name}.tmp")
    try:
        staging.write_text(encoded, encoding="utf-8", newline="\n")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path
