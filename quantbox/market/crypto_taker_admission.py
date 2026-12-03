"""Fail-closed, observation-only taker/IOC admission for crypto shadow trials.

This module never authenticates and never places an order.  It combines a
pre-registered edge estimate with public OKX instrument metadata, funding caps,
and the forward-only BBO/books5 stream.  Maker execution is deliberately absent.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quantbox.core.hashing import sha256_payload
from quantbox.data.okx_microstructure import (
    BUCKET_KIND,
    CHANNELS,
    SCHEMA_VERSION as MICRO_SCHEMA_VERSION,
    TRUST_MODE,
    audit_okx_microstructure,
    normalize_inst_id,
    stream_dir,
    symbol_dir,
)
from quantbox.paths import DATA_DIR, REPORTS_DIR


ADMISSION_SCHEMA_VERSION = 3
ADMISSION_PROTOCOL_VERSION = "crypto_taker_admission_v3"
CANDIDATE_KIND = "crypto_taker_candidate_v3"
ADMISSION_KIND = "crypto_taker_admission_v3"
DEFAULT_CONFIG_PATH = (
    Path(__file__).resolve().parents[1]
    / "production"
    / "configs"
    / "crypto_taker_admission_v3.json"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_CANDIDATE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,79}$")


class CryptoTakerAdmissionError(RuntimeError):
    """Candidate, configuration, or public execution evidence is invalid."""


def _utc(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        try:
            parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except (TypeError, ValueError) as exc:
            raise CryptoTakerAdmissionError(f"invalid UTC timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise CryptoTakerAdmissionError("timestamp must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return _utc(value).isoformat().replace("+00:00", "Z")


def _finite(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise CryptoTakerAdmissionError(f"{name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CryptoTakerAdmissionError(f"{name} must be numeric") from exc
    if not math.isfinite(number) or (positive and number <= 0):
        raise CryptoTakerAdmissionError(f"{name} must be finite and positive")
    return number


def load_taker_admission_config(
    path: str | Path = DEFAULT_CONFIG_PATH,
) -> tuple[dict, str]:
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoTakerAdmissionError(f"invalid taker admission config: {exc}") from exc
    if config.get("schema_version") != ADMISSION_SCHEMA_VERSION:
        raise CryptoTakerAdmissionError("taker admission config schema mismatch")
    if config.get("protocol_version") != ADMISSION_PROTOCOL_VERSION:
        raise CryptoTakerAdmissionError("taker admission protocol mismatch")
    eligible = config.get("eligible_inst_ids")
    if not isinstance(eligible, list) or not eligible:
        raise CryptoTakerAdmissionError("eligible_inst_ids must be non-empty")
    if eligible != sorted(set(normalize_inst_id(item) for item in eligible)):
        raise CryptoTakerAdmissionError("eligible_inst_ids must be normalized, sorted and unique")
    execution = config.get("execution") or {}
    if execution.get("entry_mode") != "taker_market_or_ioc":
        raise CryptoTakerAdmissionError("only taker_market_or_ioc is supported")
    if execution.get("maker_allowed") is not False:
        raise CryptoTakerAdmissionError("maker execution must remain disabled")
    for name in (
        "quote_ttl_seconds", "channel_silent_after_seconds", "lookback_minutes",
        "min_depth_samples", "min_depth_coverage", "exit_impact_quantile",
        "stress_impact_quantile", "min_notional_usdt", "max_shadow_notional_usdt",
    ):
        _finite(execution.get(name), f"execution.{name}", positive=True)
    for name in ("min_depth_coverage", "exit_impact_quantile", "stress_impact_quantile"):
        if float(execution[name]) > 1:
            raise CryptoTakerAdmissionError(f"execution.{name} must be <= 1")
    if float(execution["max_shadow_notional_usdt"]) < float(execution["min_notional_usdt"]):
        raise CryptoTakerAdmissionError("shadow notional bounds are inverted")
    metadata = config.get("metadata") or {}
    for name in ("instrument_max_age_hours", "funding_regime_max_age_hours"):
        _finite(metadata.get(name), f"metadata.{name}", positive=True)
    cost = config.get("cost") or {}
    for name in (
        "taker_fee_floor_bps_per_side", "funding_observation_multiplier",
        "funding_floor_bps_per_settlement", "safety_buffer_bps",
        "min_edge_over_cost_ratio",
    ):
        _finite(cost.get(name), f"cost.{name}", positive=True)
    for name in ("min_net_edge_bps", "min_stress_net_edge_bps"):
        _finite(cost.get(name), f"cost.{name}")
    semantics = config.get("semantics") or {}
    required_semantics = {
        "observation_only": True,
        "account_access": False,
        "order_entry": False,
        "live_order_allowed": False,
        "maker_allowed": False,
    }
    if any(semantics.get(key) is not value for key, value in required_semantics.items()):
        raise CryptoTakerAdmissionError("taker admission semantics must remain observation-only")
    return config, sha256_payload(config)


def _validate_candidate(candidate: dict, *, require_hash: bool) -> None:
    if not isinstance(candidate, dict):
        raise CryptoTakerAdmissionError("candidate must be an object")
    required = {
        "schema_version", "kind", "protocol_version", "candidate_id", "inst_id",
        "side", "order_size_contracts", "holding_hours", "expected_gross_edge_bps",
        "research_evidence_sha256", "edge_window_end", "registered_at",
        "execution_mode", "maker_allowed", "live_order_allowed",
    }
    missing = sorted(required - set(candidate))
    if missing:
        raise CryptoTakerAdmissionError(f"candidate missing fields: {missing}")
    if candidate.get("schema_version") != ADMISSION_SCHEMA_VERSION:
        raise CryptoTakerAdmissionError("candidate schema mismatch")
    if candidate.get("kind") != CANDIDATE_KIND:
        raise CryptoTakerAdmissionError("candidate kind mismatch")
    if candidate.get("protocol_version") != ADMISSION_PROTOCOL_VERSION:
        raise CryptoTakerAdmissionError("candidate protocol mismatch")
    if not _CANDIDATE_ID_RE.fullmatch(str(candidate.get("candidate_id") or "")):
        raise CryptoTakerAdmissionError("candidate_id is invalid")
    try:
        normalize_inst_id(candidate.get("inst_id"))
    except (TypeError, ValueError) as exc:
        raise CryptoTakerAdmissionError("candidate inst_id is invalid") from exc
    if candidate.get("side") not in {"long", "short"}:
        raise CryptoTakerAdmissionError("candidate side must be long or short")
    for name in ("order_size_contracts", "holding_hours", "expected_gross_edge_bps"):
        _finite(candidate.get(name), name, positive=True)
    if not _SHA256_RE.fullmatch(str(candidate.get("research_evidence_sha256") or "")):
        raise CryptoTakerAdmissionError("research_evidence_sha256 is invalid")
    registered = _utc(candidate.get("registered_at"))
    if _utc(candidate.get("edge_window_end")) > registered:
        raise CryptoTakerAdmissionError("edge estimation window ends after registration")
    if candidate.get("execution_mode") != "taker_market_or_ioc":
        raise CryptoTakerAdmissionError("candidate execution mode must be taker/IOC")
    if candidate.get("maker_allowed") is not False:
        raise CryptoTakerAdmissionError("candidate must disable maker")
    if candidate.get("live_order_allowed") is not False:
        raise CryptoTakerAdmissionError("candidate must not authorize live orders")
    if require_hash:
        body = dict(candidate)
        observed = body.pop("candidate_sha256", None)
        if observed != sha256_payload(body):
            raise CryptoTakerAdmissionError("candidate_sha256 mismatch")


def seal_taker_candidate(candidate: dict) -> dict:
    """Seal a pre-registered shadow candidate; this does not admit or execute it."""
    body = dict(candidate)
    body.pop("candidate_sha256", None)
    _validate_candidate(body, require_hash=False)
    body["candidate_sha256"] = sha256_payload(body)
    return body


def load_taker_candidate(path: str | Path) -> dict:
    try:
        candidate = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoTakerAdmissionError(f"invalid taker candidate: {exc}") from exc
    _validate_candidate(candidate, require_hash=True)
    return candidate


def _rejection(
    *,
    candidate: dict,
    config: dict,
    config_sha256: str,
    as_of: datetime,
    code: str,
    detail: str | None = None,
) -> dict:
    payload = {
        "schema_version": ADMISSION_SCHEMA_VERSION,
        "kind": ADMISSION_KIND,
        "protocol_version": ADMISSION_PROTOCOL_VERSION,
        "generated_at": _iso(as_of),
        "candidate_id": candidate["candidate_id"],
        "candidate_sha256": candidate["candidate_sha256"],
        "config_sha256": config_sha256,
        "decision": "reject",
        "reason_codes": [code],
        "detail": detail[:300] if detail else None,
        "market": None,
        "costs_bps": None,
        "gates": None,
        "semantics": dict(config["semantics"]),
    }
    payload["admission_sha256"] = sha256_payload(payload)
    return payload


def _latest_health(root: Path, inst_id: str, as_of: datetime, config: dict) -> dict:
    execution = config["execution"]
    report = audit_okx_microstructure(
        root,
        now=as_of,
        stale_after_s=int(execution["quote_ttl_seconds"]),
        blind_open_after_s=0,
        channel_silent_after_s=int(execution["channel_silent_after_seconds"]),
    )
    if not report.get("passed"):
        raise CryptoTakerAdmissionError(f"microstructure health rejected: {report.get('reason')}")
    health_path = Path(report["health_path"])
    try:
        health = json.loads(health_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoTakerAdmissionError("cannot bind microstructure health") from exc
    required = {f"{inst_id}:{channel}" for channel in CHANNELS}
    expected = set(health.get("expected_subscriptions") or [])
    if not required.issubset(expected):
        raise CryptoTakerAdmissionError("candidate subscriptions are absent from health contract")
    if health.get("open_blind_since") is not None:
        raise CryptoTakerAdmissionError("microstructure blind window is open")
    if health.get("last_error") is not None:
        raise CryptoTakerAdmissionError("microstructure collector has a last_error")
    return health


def _recent_buckets(
    root: Path,
    inst_id: str,
    *,
    as_of: datetime,
    lookback: timedelta,
) -> list[dict]:
    folder = symbol_dir(root, inst_id)
    if folder.is_symlink() or not folder.is_dir():
        raise CryptoTakerAdmissionError(f"missing microstructure folder for {inst_id}")
    cutoff = as_of - lookback
    rows: list[dict] = []
    last_bucket = None
    for path in sorted(folder.glob("micro_*.jsonl")):
        match = re.fullmatch(r"micro_(\d{8})\.jsonl", path.name)
        if path.is_symlink() or match is None:
            raise CryptoTakerAdmissionError(f"invalid microstructure file: {path.name}")
        try:
            file_day = datetime.strptime(match.group(1), "%Y%m%d").date()
        except ValueError as exc:
            raise CryptoTakerAdmissionError(f"invalid microstructure date: {path.name}") from exc
        if file_day < cutoff.date() or file_day > as_of.date():
            continue
        before = path.stat()
        try:
            with path.open("r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    if not line.strip():
                        raise CryptoTakerAdmissionError(f"blank microstructure row: {path.name}:{line_no}")
                    row = json.loads(line)
                    if (
                        row.get("schema_version") != MICRO_SCHEMA_VERSION
                        or row.get("kind") != BUCKET_KIND
                        or row.get("trust_mode") != TRUST_MODE
                        or normalize_inst_id(row.get("inst_id")) != inst_id
                    ):
                        raise CryptoTakerAdmissionError(
                            f"microstructure row contract mismatch: {path.name}:{line_no}"
                        )
                    bucket_ms = int(row.get("bucket_ms"))
                    source_ms = int(row.get("source_last_ts_ms"))
                    bucket_dt = datetime.fromtimestamp(bucket_ms / 1000, timezone.utc)
                    source_dt = datetime.fromtimestamp(source_ms / 1000, timezone.utc)
                    if bucket_dt.date() != file_day or source_dt > as_of + timedelta(seconds=2):
                        raise CryptoTakerAdmissionError(
                            f"microstructure row time mismatch: {path.name}:{line_no}"
                        )
                    if last_bucket is not None and bucket_ms <= last_bucket:
                        raise CryptoTakerAdmissionError("microstructure buckets are duplicated or reversed")
                    last_bucket = bucket_ms
                    if source_dt >= cutoff:
                        rows.append(row)
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            if isinstance(exc, CryptoTakerAdmissionError):
                raise
            raise CryptoTakerAdmissionError(f"invalid microstructure JSONL: {path.name}") from exc
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise CryptoTakerAdmissionError(f"microstructure changed while quoting: {path.name}")
    if not rows:
        raise CryptoTakerAdmissionError("no recent microstructure buckets")
    return rows


def _assert_no_blind_overlap(root: Path, cutoff: datetime, as_of: datetime) -> None:
    path = stream_dir(root) / "_stream" / "blind_windows.jsonl"
    if not path.exists():
        return
    if path.is_symlink() or not path.is_file():
        raise CryptoTakerAdmissionError("blind window ledger is not a regular file")
    before = path.stat()
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    raise CryptoTakerAdmissionError("blind window ledger contains a blank row")
                row = json.loads(line)
                start = _utc(row.get("started_at"))
                end = _utc(row.get("ended_at"))
                if end < start:
                    raise CryptoTakerAdmissionError("blind window interval is inverted")
                if start <= as_of and end >= cutoff:
                    raise CryptoTakerAdmissionError("blind window overlaps execution lookback")
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CryptoTakerAdmissionError("invalid blind window ledger") from exc
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise CryptoTakerAdmissionError("blind window ledger changed while quoting")


def _mid_price(row: dict) -> float:
    try:
        bid = _finite(row["bbo"]["last"]["bid"][0], "best bid", positive=True)
        ask = _finite(row["bbo"]["last"]["ask"][0], "best ask", positive=True)
    except (KeyError, TypeError, IndexError) as exc:
        raise CryptoTakerAdmissionError("bucket lacks a valid BBO") from exc
    if ask < bid:
        raise CryptoTakerAdmissionError("execution BBO is crossed")
    return (bid + ask) / 2.0


def walk_taker_book_impact(row: dict, order_side: str, size_contracts: float) -> dict:
    """Walk public top-5 depth.  Never invents a fill past available size."""
    return _walk_impact(row, order_side, size_contracts)


def _walk_impact(row: dict, order_side: str, size_contracts: float) -> dict:
    if order_side not in {"buy", "sell"}:
        raise CryptoTakerAdmissionError("order side must be buy or sell")
    mid = _mid_price(row)
    book_side = "asks" if order_side == "buy" else "bids"
    try:
        levels = row["books5"][book_side]
    except (KeyError, TypeError) as exc:
        raise CryptoTakerAdmissionError("bucket lacks books5 depth") from exc
    if not isinstance(levels, list) or not 1 <= len(levels) <= 5:
        raise CryptoTakerAdmissionError("books5 level count is invalid")
    remaining = size_contracts
    value = 0.0
    available = 0.0
    prices = []
    for level in levels:
        if not isinstance(level, list) or len(level) < 2:
            raise CryptoTakerAdmissionError("books5 level shape is invalid")
        price = _finite(level[0], "depth price", positive=True)
        size = _finite(level[1], "depth size")
        if size < 0:
            raise CryptoTakerAdmissionError("depth size is negative")
        prices.append(price)
        available += size
        take = min(remaining, size)
        value += take * price
        remaining -= take
        if remaining <= 1e-12:
            break
    expected = sorted(prices, reverse=order_side == "sell")
    if prices != expected or len(prices) != len(set(prices)):
        raise CryptoTakerAdmissionError("books5 prices are not strictly ordered")
    if remaining > 1e-9:
        raise CryptoTakerAdmissionError("five-level depth cannot fill requested contracts")
    vwap = value / size_contracts
    impact = (
        (vwap / mid - 1.0) if order_side == "buy"
        else (1.0 - vwap / mid)
    ) * 10_000.0
    if impact < -1e-9:
        raise CryptoTakerAdmissionError("computed taker impact is favorable/crossed")
    return {
        "mid_price": mid,
        "vwap": vwap,
        "impact_bps": max(0.0, impact),
        "available_contracts_top5": available,
    }


def _nearest_rank(values: list[float], quantile: float) -> float:
    if not values:
        raise CryptoTakerAdmissionError("impact sample is empty")
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(quantile * len(ordered)) - 1))
    return ordered[index]


def _instrument_contract(
    root: Path,
    candidate: dict,
    as_of: datetime,
    config: dict,
) -> dict:
    from quantbox.data.perpetual import load_current_instrument_spec

    inst_id = normalize_inst_id(candidate["inst_id"])
    symbol = inst_id.removesuffix("-SWAP").replace("-", "/")
    spec = load_current_instrument_spec(
        symbol,
        root=root,
        now=as_of,
        max_age=timedelta(hours=float(config["metadata"]["instrument_max_age_hours"])),
    )
    unified = spec.get("unified") or {}
    okx = spec.get("okx") or {}
    lifecycle = spec.get("lifecycle") or {}
    if not (
        unified.get("id") == inst_id
        and unified.get("swap") is True
        and unified.get("linear") is True
        and unified.get("active") is True
        and okx.get("state") == "live"
        and lifecycle.get("state") == "live"
        and lifecycle.get("allows_taker_entry") is True
        and lifecycle.get("order_entry_mode") == "taker_and_limit"
    ):
        raise CryptoTakerAdmissionError("instrument lifecycle does not allow taker entry")
    contract_size = _finite(unified.get("contractSize"), "contractSize", positive=True)
    ct_val = _finite(okx.get("ctVal"), "ctVal", positive=True)
    ct_mult = _finite(okx.get("ctMult") or 1, "ctMult", positive=True)
    if not math.isclose(contract_size, ct_val * ct_mult, rel_tol=1e-9, abs_tol=1e-12):
        raise CryptoTakerAdmissionError("unified contractSize disagrees with OKX ctVal*ctMult")
    if okx.get("ctValCcy") != unified.get("base") or okx.get("settleCcy") != "USDT":
        raise CryptoTakerAdmissionError("only linear base-valued USDT-settled swaps are supported")
    size = float(candidate["order_size_contracts"])
    lot = _finite(okx.get("lotSz"), "lotSz", positive=True)
    minimum = _finite(okx.get("minSz"), "minSz", positive=True)
    maximum = _finite(okx.get("maxMktSz"), "maxMktSz", positive=True)
    if size < minimum or size > maximum or not math.isclose(size / lot, round(size / lot), abs_tol=1e-9):
        raise CryptoTakerAdmissionError("candidate contract size violates lot/min/maxMktSz")
    fee_rate = _finite(unified.get("taker"), "public taker fee rate", positive=True)
    return {
        "spec": spec,
        "symbol": symbol,
        "contract_size_base": contract_size,
        "taker_fee_rate": fee_rate,
        "lot_size_contracts": lot,
    }


def _funding_costs(
    root: Path,
    symbol: str,
    candidate: dict,
    as_of: datetime,
    config: dict,
) -> dict:
    from quantbox.data.perpetual import load_current_funding_regime

    snapshot = load_current_funding_regime(
        symbol,
        root=root,
        now=as_of,
        max_age=timedelta(hours=float(config["metadata"]["funding_regime_max_age_hours"])),
    )
    interval = _finite(snapshot.get("settlement_interval_hours"), "funding interval", positive=True)
    settlements = int(math.ceil(float(candidate["holding_hours"]) / interval))
    observations = [
        _finite(value, "funding rate observation")
        for value in (snapshot.get("rate_observation") or {}).values()
        if value is not None
    ]
    if not observations:
        raise CryptoTakerAdmissionError("funding regime lacks rate observations")
    cap_bps = max(
        abs(_finite(snapshot.get("min_funding_rate"), "min funding cap")),
        abs(_finite(snapshot.get("max_funding_rate"), "max funding cap")),
    ) * 10_000.0
    cost_cfg = config["cost"]
    observed_bps = max(abs(rate) for rate in observations) * 10_000.0
    reserve_per_settlement = min(
        cap_bps,
        max(
            float(cost_cfg["funding_floor_bps_per_settlement"]),
            observed_bps * float(cost_cfg["funding_observation_multiplier"]),
        ),
    )
    return {
        "snapshot": snapshot,
        "settlement_interval_hours": interval,
        "settlements_reserved": settlements,
        "observed_abs_bps": observed_bps,
        "base_reserve_bps": settlements * reserve_per_settlement,
        "cap_stress_bps": settlements * cap_bps,
        "directional_credit_bps": 0.0,
    }


def evaluate_taker_admission(
    candidate: dict,
    *,
    root: str | Path = DATA_DIR,
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    as_of: datetime | None = None,
) -> dict:
    """Evaluate one pre-registered candidate; result cannot authorize an order."""
    config, config_sha = load_taker_admission_config(config_path)
    _validate_candidate(candidate, require_hash=True)
    current = _utc(as_of or datetime.now(timezone.utc))
    if _utc(candidate["registered_at"]) > current:
        raise CryptoTakerAdmissionError("candidate registration is future-dated")
    inst_id = normalize_inst_id(candidate["inst_id"])
    if inst_id not in config["eligible_inst_ids"]:
        return _rejection(
            candidate=candidate, config=config, config_sha256=config_sha,
            as_of=current, code="instrument_not_eligible",
        )
    data_root = Path(root)
    try:
        contract = _instrument_contract(data_root, candidate, current, config)
    except (OSError, ValueError, RuntimeError) as exc:
        return _rejection(
            candidate=candidate, config=config, config_sha256=config_sha,
            as_of=current, code="instrument_metadata_unavailable", detail=str(exc),
        )
    try:
        funding = _funding_costs(
            data_root, contract["symbol"], candidate, current, config
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return _rejection(
            candidate=candidate, config=config, config_sha256=config_sha,
            as_of=current, code="funding_metadata_unavailable", detail=str(exc),
        )
    try:
        health = _latest_health(data_root, inst_id, current, config)
        lookback = timedelta(minutes=float(config["execution"]["lookback_minutes"]))
        _assert_no_blind_overlap(data_root, current - lookback, current)
        buckets = _recent_buckets(
            data_root, inst_id, as_of=current, lookback=lookback
        )
    except (OSError, ValueError, CryptoTakerAdmissionError) as exc:
        return _rejection(
            candidate=candidate, config=config, config_sha256=config_sha,
            as_of=current, code="microstructure_unavailable", detail=str(exc),
        )

    order_side = "buy" if candidate["side"] == "long" else "sell"
    exit_side = "sell" if order_side == "buy" else "buy"
    size = float(candidate["order_size_contracts"])
    executable = [row for row in buckets if row.get("bbo") and row.get("books5")]
    if not executable:
        return _rejection(
            candidate=candidate, config=config, config_sha256=config_sha,
            as_of=current, code="no_executable_depth_samples",
        )
    latest = max(executable, key=lambda row: int(row["source_last_ts_ms"]))
    latest_source = datetime.fromtimestamp(int(latest["source_last_ts_ms"]) / 1000, timezone.utc)
    if (current - latest_source).total_seconds() > float(config["execution"]["quote_ttl_seconds"]):
        return _rejection(
            candidate=candidate, config=config, config_sha256=config_sha,
            as_of=current, code="execution_quote_stale",
        )
    try:
        current_entry = _walk_impact(latest, order_side, size)
    except CryptoTakerAdmissionError as exc:
        return _rejection(
            candidate=candidate, config=config, config_sha256=config_sha,
            as_of=current, code="current_depth_insufficient", detail=str(exc),
        )

    entry_impacts: list[float] = []
    exit_impacts: list[float] = []
    impact_samples: list[dict] = []
    for row in executable:
        try:
            entry_impact = _walk_impact(row, order_side, size)["impact_bps"]
            exit_impact = _walk_impact(row, exit_side, size)["impact_bps"]
            entry_impacts.append(entry_impact)
            exit_impacts.append(exit_impact)
            impact_samples.append({
                "bucket_ms": int(row["bucket_ms"]),
                "entry_impact_bps": entry_impact,
                "exit_impact_bps": exit_impact,
            })
        except CryptoTakerAdmissionError:
            continue
    required_samples = int(config["execution"]["min_depth_samples"])
    coverage = min(len(entry_impacts), len(exit_impacts)) / len(executable)
    if (
        len(entry_impacts) < required_samples
        or len(exit_impacts) < required_samples
        or coverage < float(config["execution"]["min_depth_coverage"])
    ):
        return _rejection(
            candidate=candidate, config=config, config_sha256=config_sha,
            as_of=current, code="depth_history_insufficient",
            detail=(
                f"entry={len(entry_impacts)}, exit={len(exit_impacts)}, "
                f"rows={len(executable)}, coverage={coverage:.4f}"
            ),
        )

    mid = float(current_entry["mid_price"])
    notional = size * float(contract["contract_size_base"]) * mid
    minimum_notional = float(config["execution"]["min_notional_usdt"])
    maximum_notional = float(config["execution"]["max_shadow_notional_usdt"])
    if not minimum_notional <= notional <= maximum_notional:
        return _rejection(
            candidate=candidate, config=config, config_sha256=config_sha,
            as_of=current, code="shadow_notional_out_of_bounds",
            detail=f"notional_usdt={notional:.8f}",
        )

    execution_cfg = config["execution"]
    cost_cfg = config["cost"]
    entry_p95 = _nearest_rank(entry_impacts, float(execution_cfg["stress_impact_quantile"]))
    exit_p95 = _nearest_rank(exit_impacts, float(execution_cfg["exit_impact_quantile"]))
    fee_per_side = max(
        float(contract["taker_fee_rate"]) * 10_000.0,
        float(cost_cfg["taker_fee_floor_bps_per_side"]),
    )
    fee_round_trip = 2.0 * fee_per_side
    safety = float(cost_cfg["safety_buffer_bps"])
    base_cost = (
        fee_round_trip
        + float(current_entry["impact_bps"])
        + exit_p95
        + float(funding["base_reserve_bps"])
        + safety
    )
    stress_cost = (
        fee_round_trip
        + entry_p95
        + exit_p95
        + float(funding["cap_stress_bps"])
        + safety
    )
    gross = float(candidate["expected_gross_edge_bps"])
    base_net = gross - base_cost
    stress_net = gross - stress_cost
    edge_over_cost = gross / base_cost if base_cost > 0 else math.inf
    reason_codes = []
    if base_net <= float(cost_cfg["min_net_edge_bps"]):
        reason_codes.append("net_edge_not_positive")
    if edge_over_cost < float(cost_cfg["min_edge_over_cost_ratio"]):
        reason_codes.append("edge_over_cost_below_minimum")
    if stress_net < float(cost_cfg["min_stress_net_edge_bps"]):
        reason_codes.append("funding_cap_stress_not_survived")

    payload = {
        "schema_version": ADMISSION_SCHEMA_VERSION,
        "kind": ADMISSION_KIND,
        "protocol_version": ADMISSION_PROTOCOL_VERSION,
        "generated_at": _iso(current),
        "candidate_id": candidate["candidate_id"],
        "candidate_sha256": candidate["candidate_sha256"],
        "config_sha256": config_sha,
        "decision": "shadow_admit" if not reason_codes else "reject",
        "reason_codes": reason_codes,
        "detail": None,
        "market": {
            "exchange": "okx",
            "inst_id": inst_id,
            "side": candidate["side"],
            "entry_order_side": order_side,
            "entry_mode": "taker_market_or_ioc",
            "maker_allowed": False,
            "size_contracts": size,
            "contract_size_base": contract["contract_size_base"],
            "notional_usdt": round(notional, 8),
            "latest_source_time": _iso(latest_source),
            "latest_bucket_ms": int(latest["bucket_ms"]),
            "latest_bucket_sha256": sha256_payload(latest),
            "depth_sample_sha256": sha256_payload(impact_samples),
            "health_updated_at": health.get("updated_at"),
            "health_sha256": sha256_payload(health),
            "depth_samples_total": len(executable),
            "depth_samples_fillable": min(len(entry_impacts), len(exit_impacts)),
            "depth_coverage": round(coverage, 8),
            "mid_price": round(mid, 12),
            "entry_vwap": round(float(current_entry["vwap"]), 12),
            "top5_available_contracts": round(
                float(current_entry["available_contracts_top5"]), 12
            ),
            "instrument_spec_hash": contract["spec"]["spec_hash"],
            "funding_snapshot_sha256": funding["snapshot"]["snapshot_sha256"],
        },
        "costs_bps": {
            "expected_gross_edge": round(gross, 8),
            "taker_fee_round_trip": round(fee_round_trip, 8),
            "current_entry_impact": round(float(current_entry["impact_bps"]), 8),
            "entry_impact_stress_quantile": round(entry_p95, 8),
            "exit_impact_reserve_quantile": round(exit_p95, 8),
            "funding_base_reserve": round(float(funding["base_reserve_bps"]), 8),
            "funding_cap_stress": round(float(funding["cap_stress_bps"]), 8),
            "funding_directional_credit": 0.0,
            "safety_buffer": round(safety, 8),
            "base_total_cost": round(base_cost, 8),
            "stress_total_cost": round(stress_cost, 8),
            "base_net_edge": round(base_net, 8),
            "stress_net_edge": round(stress_net, 8),
            "edge_over_cost_ratio": round(edge_over_cost, 8),
        },
        "gates": {
            "net_edge_positive": base_net > float(cost_cfg["min_net_edge_bps"]),
            "edge_over_cost": edge_over_cost >= float(cost_cfg["min_edge_over_cost_ratio"]),
            "funding_cap_stress": stress_net >= float(cost_cfg["min_stress_net_edge_bps"]),
            "thresholds": {
                "min_net_edge_bps": cost_cfg["min_net_edge_bps"],
                "min_edge_over_cost_ratio": cost_cfg["min_edge_over_cost_ratio"],
                "min_stress_net_edge_bps": cost_cfg["min_stress_net_edge_bps"],
            },
        },
        "semantics": dict(config["semantics"]),
    }
    payload["admission_sha256"] = sha256_payload(payload)
    return payload


def write_taker_admission_artifact(
    result: dict,
    *,
    reports_root: str | Path = REPORTS_DIR,
) -> Path:
    """Persist one immutable shadow decision; never mutates an existing artifact."""
    body = dict(result)
    observed = body.pop("admission_sha256", None)
    if observed != sha256_payload(body):
        raise CryptoTakerAdmissionError("admission result hash mismatch")
    stamp = _utc(result["generated_at"]).strftime("%Y%m%dT%H%M%SZ")
    candidate_id = str(result["candidate_id"])
    if not _CANDIDATE_ID_RE.fullmatch(candidate_id):
        raise CryptoTakerAdmissionError("result candidate_id is invalid")
    root = Path(reports_root) / "automation" / "crypto_taker_admission"
    path = root / stamp / candidate_id / "admission.json"
    resolved_root = root.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.resolve().relative_to(resolved_root)
    except ValueError as exc:
        raise CryptoTakerAdmissionError("admission artifact escapes reports root") from exc
    encoded = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.is_symlink() or path.read_text(encoding="utf-8") != encoded:
            raise CryptoTakerAdmissionError("immutable admission artifact collision")
        return path
    staging = path.with_name(f".{path.name}.tmp")
    try:
        staging.write_text(encoded, encoding="utf-8")
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)
    return path
