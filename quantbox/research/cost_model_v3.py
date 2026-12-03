"""Measured taker cost model v3 (2026-09-28): per-coin slippage frozen from live books.

User decision 2026-09-28 ("按你的建议来"), decision 3: new candidates are costed with the
taker impact measured on the collectors' public books at the declared per-leg notional,
frozen as a snapshot; every historical spec and verdict keeps the v2.27 tiers
(`v2_execution_shell.SYMBOL_SLIPPAGE_TIER`).  Only specs that declare the validation
channel may (and must) declare this model, so it never becomes a selectable second cost
basis for the same kind of spec.

This module turns one read-only cost-surface summary
(`perp-data taker-cost-surface --stream microstructure_ws_universe --summary-only`) into
that snapshot, and loads it back bound by sha256.  The snapshot is a pure function of the
committed source and the rule below (`tests/test_cost_model_v3.py` rebuilds it).

Rule (the user gave no fee tier and no size, so these defaults were chosen by the
assistant and are recorded in the snapshot):

- per-side slippage = mean(buy p90, sell p90) of the book-walk impact at the notional,
  measured from mid over fillable buckets, plus a 0.5 bps latency allowance;
- if more than 5% of buckets could not fill the notional on either side, fillable
  quantiles understate the cost, so use max(mean(buy p99, sell p99) + allowance, the
  frozen v2.27 tier) instead;
- ceil to 0.1 bps; taker fee 5 bps per side (OKX public tier); funding unchanged.

Honest boundary: the books are from September 2026.  Discovery applies them to 2022-2025
history, where many of these books were thinner; the validation window, where
significance is decided, is contemporaneous with the measurement.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

MODEL_ID = "measured_taker_v3"
SNAPSHOT_KIND = "measured_taker_cost_snapshot"
SNAPSHOT_DIR = Path(__file__).resolve().parent / "cost_models"
# The snapshot new specs are written against.  A spec pins its snapshot by id + sha256, so
# pointing this at a newer snapshot later never changes an existing spec's costs.
CURRENT_SNAPSHOT_ID = "measured_taker_v3_20260928"
SOURCE_STREAM = "microstructure_ws_universe"
SOURCE_SURFACE_SCHEMA = 2

DEFAULT_NOTIONAL_USDT = 1000.0
DEFAULT_TAKER_BPS = 5.0
BASE_QUANTILE = "p90"
FALLBACK_QUANTILE = "p99"
LATENCY_ALLOWANCE_BPS = 0.5
UNFILLABLE_SHARE_LIMIT = 0.05
FUNDING = "settled_per_8h"

DECLARATION_KEYS = frozenset({
    "model", "snapshot_id", "snapshot_sha256", "per_leg_notional_usdt", "taker_bps", "funding",
})
_SNAPSHOT_ID_RE = re.compile(r"^measured_taker_v3_\d{8}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"/releases/([0-9a-f]{40})/")


class CostModelV3Error(RuntimeError):
    """Snapshot source, snapshot or declaration is invalid.  Fail closed."""


def canonical_sha256(doc: Any) -> str:
    """sha256 of the canonical JSON form (line-ending and key-order independent)."""
    text = json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _ceil_tenth(value: float) -> float:
    # round() first so 3.0000000001 from float noise does not become 3.1.
    return round(math.ceil(round(value * 10.0, 6)) / 10.0, 1)


def _finite_non_negative(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CostModelV3Error(f"{what} is not a number: {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise CostModelV3Error(f"{what} must be finite and >= 0: {value!r}")
    return number


# ----------------------------------------------------------------------------
# Build (source surface -> snapshot)
# ----------------------------------------------------------------------------


def _symbol_row(inst: dict[str, Any], notional: float) -> tuple[str, dict[str, Any]]:
    inst_id = str(inst.get("inst_id") or "")
    if not inst_id.endswith("-USDT-SWAP"):
        raise CostModelV3Error(f"unexpected instrument {inst_id!r}")
    symbol = inst_id.split("-", 1)[0]
    if inst.get("status") != "ok":
        raise CostModelV3Error(f"{inst_id}: surface status {inst.get('status')!r}")
    row = next(
        (r for r in inst.get("notionals") or [] if r.get("notional_usdt") == notional),
        None,
    )
    if row is None or row.get("status") != "ok":
        raise CostModelV3Error(f"{inst_id}: no usable ${notional:g} row")
    buckets = int((inst.get("inventory") or {}).get("buckets_used") or 0)
    buy, sell = row.get("buy_impact_bps") or {}, row.get("sell_impact_bps") or {}
    unfillable_buy = int(row.get("unfillable_buy") or 0)
    unfillable_sell = int(row.get("unfillable_sell") or 0)
    # Every considered bucket is either walked or counted unfillable, per side.
    if buckets <= 0 or buy.get("n", 0) + unfillable_buy != buckets or (
        sell.get("n", 0) + unfillable_sell != buckets
    ):
        raise CostModelV3Error(f"{inst_id}: bucket accounting does not add up")
    return symbol, {
        "buckets": buckets,
        "buy_p90": _finite_non_negative(buy.get("p90"), f"{inst_id} buy p90"),
        "sell_p90": _finite_non_negative(sell.get("p90"), f"{inst_id} sell p90"),
        "buy_p99": _finite_non_negative(buy.get("p99"), f"{inst_id} buy p99"),
        "sell_p99": _finite_non_negative(sell.get("p99"), f"{inst_id} sell p99"),
        "unfillable_share": round(max(unfillable_buy, unfillable_sell) / buckets, 6),
    }


def build_snapshot(
    source: dict[str, Any],
    *,
    snapshot_id: str,
    decided_at: str,
    source_file: str,
    symbols: Iterable[str] | None = None,
    v1_tier_bps: dict[str, float] | None = None,
    notional: float = DEFAULT_NOTIONAL_USDT,
    taker_bps: float = DEFAULT_TAKER_BPS,
) -> dict[str, Any]:
    """Pure: the frozen per-coin slippage table for one cost-surface summary."""
    if not _SNAPSHOT_ID_RE.fullmatch(snapshot_id):
        raise CostModelV3Error(f"invalid snapshot_id {snapshot_id!r}")
    if symbols is None or v1_tier_bps is None:
        from quantbox.research.candidate_spec_v2 import AUDIT_PASSED_SYMBOLS
        from quantbox.research.v2_execution_shell import (
            SLIPPAGE_TIER_BPS,
            SYMBOL_SLIPPAGE_TIER,
        )

        symbols = AUDIT_PASSED_SYMBOLS if symbols is None else symbols
        if v1_tier_bps is None:
            v1_tier_bps = {s: SLIPPAGE_TIER_BPS[t] for s, t in SYMBOL_SLIPPAGE_TIER.items()}
    wanted = sorted(set(symbols))
    surface = source.get("surface")
    if not isinstance(surface, dict):
        raise CostModelV3Error("source has no surface")
    if surface.get("stream") != SOURCE_STREAM or surface.get("schema_version") != SOURCE_SURFACE_SCHEMA:
        raise CostModelV3Error(
            f"source must be a schema-{SOURCE_SURFACE_SCHEMA} {SOURCE_STREAM} surface"
        )
    # The source must be observation-only; anything else is not what this model measures.
    if source.get("order_entry") is not False or source.get("account_access") is not False:
        raise CostModelV3Error("source is not an observation-only surface")
    rows = dict(_symbol_row(inst, float(notional)) for inst in surface.get("instruments") or [])
    missing = [s for s in wanted if s not in rows]
    if missing:
        raise CostModelV3Error(f"source does not price {missing}")
    per_symbol: dict[str, dict[str, Any]] = {}
    for symbol in wanted:
        row = rows[symbol]
        tier = float(v1_tier_bps[symbol])
        if row["unfillable_share"] > UNFILLABLE_SHARE_LIMIT:
            measured = (row["buy_p99"] + row["sell_p99"]) / 2.0 + LATENCY_ALLOWANCE_BPS
            slippage = _ceil_tenth(max(measured, tier))
            basis = (
                f"{FALLBACK_QUANTILE}_or_v1_tier(unfillable_share>{UNFILLABLE_SHARE_LIMIT})"
            )
        else:
            measured = (row["buy_p90"] + row["sell_p90"]) / 2.0 + LATENCY_ALLOWANCE_BPS
            slippage = _ceil_tenth(measured)
            basis = BASE_QUANTILE
        per_symbol[symbol] = {
            **row,
            "basis": basis,
            "v1_tier_bps": tier,
            "slippage_bps": slippage,
        }
    sample = surface.get("sample") or {}
    closed = list(sample.get("closed_utc_days") or [])
    if not closed:
        raise CostModelV3Error("source has no closed UTC day")
    commit = _COMMIT_RE.search(str(surface.get("data_root") or ""))
    return {
        "kind": SNAPSHOT_KIND,
        "schema_version": 1,
        "model": MODEL_ID,
        "snapshot_id": snapshot_id,
        "decided_at": decided_at,
        "authority": (
            "User decision 2026-09-28 (decision 3 of the approved plan): new candidates use "
            "measured taker costs at the declared notional, frozen as a snapshot; historical "
            "verdicts keep the v2.27 tiers. Fee tier and size were not supplied by the user; "
            "the defaults below were chosen by the assistant."
        ),
        "rule": {
            "per_leg_notional_usdt": float(notional),
            "taker_bps_per_side": float(taker_bps),
            "impact": "book-walk impact from mid at the notional, fillable buckets only",
            "base_quantile": BASE_QUANTILE,
            "per_side": "mean of buy and sell quantiles",
            "latency_allowance_bps_per_side": LATENCY_ALLOWANCE_BPS,
            "unfillable_share_limit": UNFILLABLE_SHARE_LIMIT,
            "above_limit": (
                f"max(mean(buy {FALLBACK_QUANTILE}, sell {FALLBACK_QUANTILE}) + allowance, "
                "frozen v2.27 tier)"
            ),
            "rounding": "ceil to 0.1 bps",
            "funding": FUNDING,
        },
        "source": {
            "file": source_file,
            "sha256": canonical_sha256(source),
            "command": (
                "quantbox perp-data taker-cost-surface --stream microstructure_ws_universe "
                "--notionals 1000 --summary-only"
            ),
            "code_commit": commit.group(1) if commit else None,
            "generated_at": surface.get("generated_at"),
            "stream": SOURCE_STREAM,
            "closed_utc_days": {"first": closed[0], "last": closed[-1], "count": len(closed)},
            "incomplete_utc_days": list(sample.get("incomplete_utc_days") or []),
            "diagnostic_stream_not_admission_evidence": True,
        },
        "per_symbol": per_symbol,
        "limitations": [
            "Books measured in Sep 2026 are applied to 2022-2025 history in discovery; many "
            "of those books were thinner, so discovery costs can be optimistic. Validation "
            "windows start at 2026-07-12 and are contemporaneous with the measurement.",
            "60-second snapshots of the top of book; impact beyond the captured depth is "
            "counted as unfillable, never assumed filled (hence the fallback rule).",
            "Public taker fee tier; an account tier needs a new snapshot, not an edit.",
            "Not execution evidence: the 90-day taker clock and every order gate are unchanged.",
        ],
    }


# ----------------------------------------------------------------------------
# Load / declaration
# ----------------------------------------------------------------------------


def snapshot_path(snapshot_id: str, directory: Path | None = None) -> Path:
    if not _SNAPSHOT_ID_RE.fullmatch(str(snapshot_id or "")):
        raise CostModelV3Error(f"invalid snapshot_id {snapshot_id!r}")
    return (directory or SNAPSHOT_DIR) / f"{snapshot_id}.json"


def load_snapshot(
    snapshot_id: str,
    *,
    expected_sha256: str | None = None,
    directory: Path | None = None,
) -> dict[str, Any]:
    path = snapshot_path(snapshot_id, directory)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CostModelV3Error(f"cost snapshot {snapshot_id} unreadable: {exc}") from exc
    if (
        doc.get("kind") != SNAPSHOT_KIND
        or doc.get("model") != MODEL_ID
        or doc.get("snapshot_id") != snapshot_id
    ):
        raise CostModelV3Error(f"{path.name} is not the {MODEL_ID} snapshot {snapshot_id}")
    if expected_sha256 is not None and canonical_sha256(doc) != expected_sha256:
        raise CostModelV3Error(
            f"cost snapshot {snapshot_id} does not match the declared sha256 "
            "(the file changed after the spec was written)"
        )
    per_symbol = doc.get("per_symbol")
    if not isinstance(per_symbol, dict) or not per_symbol:
        raise CostModelV3Error(f"cost snapshot {snapshot_id} prices no symbol")
    for symbol, row in per_symbol.items():
        _finite_non_negative((row or {}).get("slippage_bps"), f"{snapshot_id} {symbol} slippage")
    rule = doc.get("rule") or {}
    _finite_non_negative(rule.get("taker_bps_per_side"), f"{snapshot_id} taker fee")
    _finite_non_negative(rule.get("per_leg_notional_usdt"), f"{snapshot_id} notional")
    return doc


def declaration_errors(cost: dict[str, Any], symbols: Iterable[str]) -> list[str]:
    """Spec-gate check of a `cost_assumption` that declares this model (zero N)."""
    errors: list[str] = []
    keys = set(cost)
    if keys != DECLARATION_KEYS:
        missing = sorted(DECLARATION_KEYS - keys)
        extra = sorted(keys - DECLARATION_KEYS)
        errors.append(
            f"cost_assumption for {MODEL_ID} needs exactly {sorted(DECLARATION_KEYS)} "
            f"(missing {missing}, unexpected {extra}; per-coin slippage comes from the snapshot)"
        )
    if cost.get("model") != MODEL_ID:
        errors.append(f"cost_assumption.model={cost.get('model')!r} must be {MODEL_ID!r}")
    if cost.get("funding") != FUNDING:
        errors.append(f"cost_assumption.funding={cost.get('funding')!r} must be {FUNDING!r}")
    sha = cost.get("snapshot_sha256")
    if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
        errors.append("cost_assumption.snapshot_sha256 must be a sha256 hex digest")
        return errors
    try:
        doc = load_snapshot(str(cost.get("snapshot_id") or ""), expected_sha256=sha)
    except CostModelV3Error as exc:
        errors.append(str(exc))
        return errors
    rule = doc["rule"]
    for key, snapshot_key in (
        ("per_leg_notional_usdt", "per_leg_notional_usdt"),
        ("taker_bps", "taker_bps_per_side"),
    ):
        got = cost.get(key)
        if isinstance(got, bool) or not isinstance(got, (int, float)) or (
            float(got) != float(rule[snapshot_key])
        ):
            errors.append(
                f"cost_assumption.{key}={got!r} must equal the snapshot's {rule[snapshot_key]} "
                "(a different size or fee tier needs a new snapshot)"
            )
    unpriced = sorted(set(symbols) - set(doc["per_symbol"]))
    if unpriced:
        errors.append(f"cost snapshot {doc['snapshot_id']} does not price {unpriced}")
    return errors


def declaration_for_snapshot(snapshot_id: str = CURRENT_SNAPSHOT_ID) -> dict[str, Any]:
    """The exact `cost_assumption` a validation-channel spec carries to use a snapshot."""
    doc = load_snapshot(snapshot_id)
    rule = doc["rule"]
    return {
        "model": MODEL_ID,
        "snapshot_id": snapshot_id,
        "snapshot_sha256": canonical_sha256(doc),
        "per_leg_notional_usdt": rule["per_leg_notional_usdt"],
        "taker_bps": rule["taker_bps_per_side"],
        "funding": FUNDING,
    }


def backtest_config_kwargs(cost: dict[str, Any]) -> dict[str, Any]:
    """`BacktestConfig` fields for a declaration the spec gate already accepted."""
    doc = load_snapshot(str(cost["snapshot_id"]), expected_sha256=str(cost["snapshot_sha256"]))
    return {
        "taker_bps": float(doc["rule"]["taker_bps_per_side"]),
        "slippage_overrides": tuple(
            (symbol, float(row["slippage_bps"]))
            for symbol, row in sorted(doc["per_symbol"].items())
        ),
    }
