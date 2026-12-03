"""Consistency check between historical replay and live forward tracking.

Compares replay signals with live forward events/outcomes for the overlapping
time period to validate that the replay methodology produces results consistent
with live observation.

Expected differences (by design):
- Live uses dynamic top-20 universe per hour; replay uses a fixed symbol list.
- Live has real funding rate and open interest; replay sets them to None.
- Live may have slightly different bar timing due to real-time data delays.

This tool quantifies those differences and confirms the scoring logic is
faithfully reproduced.

Design constraints:
- Read-only: never modifies live events, outcomes, or replay artifacts.
- All output marked ``source=replay_consistency_check``.
- Deterministic given the same input data.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.market.crypto_radar_replay_analysis import (
    ReplayAnalysisError,
    load_replay_signals as _load_validated_replay_signals,
)
from quantbox.paths import REPORTS_DIR

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,  # noqa: F401 - 有意 re-export: 调用点与测试按模块私有名导入
    sha256_payload as _sha256_payload,
)

FORWARD_ROOT_NAME = "crypto_radar_forward"
REPLAY_ROOT_NAME = "crypto_radar_replay"
CONSISTENCY_SCHEMA_VERSION = 1


class ReplayConsistencyError(RuntimeError):
    """Fail-closed consistency check error."""
def _iso_z(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_z(value: Any) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _normalize_symbol(symbol: str) -> str:
    """Normalize exchange symbol to display format: 'BTC/USDT:USDT' -> 'BTC/USDT'."""
    if ":" in symbol:
        return symbol.split(":")[0]
    return symbol


def load_live_events(reports_root: Path | str = REPORTS_DIR) -> list[dict]:
    """Load all live forward events."""
    root = Path(reports_root) / "automation" / FORWARD_ROOT_NAME / "events"
    if not root.exists():
        return []
    events = []
    for event_dir in sorted(root.glob("*/*")):
        event_file = event_dir / "event.json"
        if not event_file.exists():
            continue
        try:
            data = json.loads(event_file.read_text(encoding="utf-8"))
            events.append(data)
        except (OSError, json.JSONDecodeError):
            continue
    return events


def load_live_outcomes(reports_root: Path | str = REPORTS_DIR) -> list[dict]:
    """Load all live forward outcomes."""
    root = Path(reports_root) / "automation" / FORWARD_ROOT_NAME / "outcomes"
    if not root.exists():
        return []
    outcomes = []
    for outcome_dir in sorted(root.glob("*")):
        for outcome_file in outcome_dir.glob("*h.json"):
            try:
                data = json.loads(outcome_file.read_text(encoding="utf-8"))
                outcomes.append(data)
            except (OSError, json.JSONDecodeError):
                continue
    return outcomes


def load_replay_signals(reports_root: Path | str = REPORTS_DIR) -> list[dict]:
    """Load replay signals through the shared fail-closed v2 contract."""
    try:
        return _load_validated_replay_signals(reports_root)
    except ReplayAnalysisError as exc:
        raise ReplayConsistencyError(f"invalid replay input: {exc}") from exc


# ---------------------------------------------------------------------------
# Matching logic
# ---------------------------------------------------------------------------

def _match_key(symbol: str, signal_close: str) -> str:
    """Create a matching key from normalized symbol and signal_close."""
    return f"{_normalize_symbol(symbol)}|{signal_close}"


def find_overlapping_signals(
    live_events: list[dict],
    replay_signals: list[dict],
) -> dict:
    """Find signals that appear in both live and replay for the same (symbol, hour).

    Returns matching statistics and paired data for further analysis.
    """
    # Index replay signals by (symbol, signal_close)
    replay_index: dict[str, dict] = {}
    for sig in replay_signals:
        key = _match_key(sig.get("symbol", ""), sig.get("signal_close", ""))
        replay_index[key] = sig

    # Index live events by (symbol, signal_close)
    live_index: dict[str, dict] = {}
    for event in live_events:
        symbol = _normalize_symbol(event.get("exchange_symbol", ""))
        key = _match_key(symbol, event.get("signal_close", ""))
        live_index[key] = event

    # Find overlap
    common_keys = set(replay_index.keys()) & set(live_index.keys())
    live_only_keys = set(live_index.keys()) - set(replay_index.keys())
    replay_only_keys = set(replay_index.keys()) - set(live_index.keys())

    # Score comparison for matched signals
    score_diffs: list[float] = []
    matched_pairs: list[dict] = []
    for key in sorted(common_keys):
        live_ev = live_index[key]
        replay_sig = replay_index[key]
        live_score = live_ev.get("score")
        replay_score = replay_sig.get("score")
        if live_score is not None and replay_score is not None:
            diff = float(replay_score) - float(live_score)
            score_diffs.append(diff)
            matched_pairs.append({
                "key": key,
                "live_score": live_score,
                "replay_score": replay_score,
                "score_diff": round(diff, 4),
                "live_state": live_ev.get("state", live_ev.get("kind", "")),
                "replay_state": replay_sig.get("state", ""),
            })

    # State agreement
    state_agreements = sum(
        1 for p in matched_pairs
        if p["replay_state"] == "starting"
        and p.get("live_state") in ("starting", "crypto_radar_forward_event_v1")
    )

    return {
        "live_event_count": len(live_index),
        "replay_signal_count": len(replay_index),
        "matched_count": len(common_keys),
        "live_only_count": len(live_only_keys),
        "replay_only_count": len(replay_only_keys),
        "overlap_rate_vs_live": round(len(common_keys) / max(len(live_index), 1), 4),
        "score_diffs": score_diffs,
        "matched_pairs_sample": matched_pairs[:20],
        "state_agreement_count": state_agreements,
    }


def compare_outcomes(
    live_outcomes: list[dict],
    replay_signals: list[dict],
    live_events: list[dict] | None = None,
) -> dict:
    """Compare T+24h net returns between live outcomes and replay for matched signals."""
    # Build event_id -> (symbol, signal_close) lookup from events
    event_lookup: dict[str, tuple[str, str]] = {}
    if live_events:
        for ev in live_events:
            eid = ev.get("event_id", "")
            if eid:
                symbol = _normalize_symbol(ev.get("exchange_symbol", ""))
                event_lookup[eid] = (symbol, ev.get("signal_close", ""))

    # Index replay by (symbol, signal_close) -> T+24h net_return
    replay_returns: dict[str, float] = {}
    for sig in replay_signals:
        outcomes = sig.get("outcomes") or {}
        t24 = outcomes.get("T+24h")
        if t24 and t24.get("net_return") is not None:
            key = _match_key(sig.get("symbol", ""), sig.get("signal_close", ""))
            replay_returns[key] = float(t24["net_return"])

    # Match live outcomes (T+24h only)
    paired_returns: list[dict] = []
    for outcome in live_outcomes:
        if outcome.get("horizon_hours") != 24:
            continue
        # Get symbol and signal_close from outcome directly, or via event lookup
        symbol = _normalize_symbol(outcome.get("exchange_symbol", outcome.get("symbol", "")))
        signal_close = outcome.get("signal_close", "")
        if not signal_close or not symbol:
            eid = outcome.get("event_id", "")
            if eid in event_lookup:
                symbol, signal_close = event_lookup[eid]
        if not symbol or not signal_close:
            continue
        key = _match_key(symbol, signal_close)
        if key not in replay_returns:
            continue
        metrics = outcome.get("metrics") or {}
        live_ret = metrics.get("net_return")
        if live_ret is None:
            continue
        replay_ret = replay_returns[key]
        paired_returns.append({
            "key": key,
            "live_return": round(float(live_ret), 6),
            "replay_return": round(replay_ret, 6),
            "diff": round(float(live_ret) - replay_ret, 6),
        })

    if not paired_returns:
        return {"matched_outcomes": 0, "message": "No overlapping T+24h outcomes found."}

    diffs = [p["diff"] for p in paired_returns]
    abs_diffs = [abs(d) for d in diffs]
    mean_diff = sum(diffs) / len(diffs)
    mean_abs_diff = sum(abs_diffs) / len(abs_diffs)
    max_abs_diff = max(abs_diffs)

    # Correlation
    live_rets = [p["live_return"] for p in paired_returns]
    replay_rets = [p["replay_return"] for p in paired_returns]
    correlation = _pearson(live_rets, replay_rets)

    return {
        "matched_outcomes": len(paired_returns),
        "mean_return_diff": round(mean_diff, 6),
        "mean_abs_return_diff": round(mean_abs_diff, 6),
        "max_abs_return_diff": round(max_abs_diff, 6),
        "return_correlation": round(correlation, 4) if correlation is not None else None,
        "sample_pairs": paired_returns[:10],
    }


def _pearson(x: list[float], y: list[float]) -> float | None:
    """Compute Pearson correlation coefficient."""
    n = len(x)
    if n < 3 or n != len(y):
        return None
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y)) / n
    std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x) / n)
    std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y) / n)
    if std_x == 0 or std_y == 0:
        return None
    return cov / (std_x * std_y)


# ---------------------------------------------------------------------------
# Main consistency check
# ---------------------------------------------------------------------------

def run_consistency_check(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> dict:
    """Run full replay-vs-live consistency check.

    Returns a structured report comparing replay signals with live forward data.
    """
    live_events = load_live_events(reports_root)
    live_outcomes = load_live_outcomes(reports_root)
    replay_signals = load_replay_signals(reports_root)

    if not live_events and not replay_signals:
        return {
            "schema_version": CONSISTENCY_SCHEMA_VERSION,
            "source": "replay_consistency_check",
            "status": "no_data",
            "eligible_for_formal_judgment": False,
            "message": "No live events or replay signals found.",
        }

    if not replay_signals:
        return {
            "schema_version": CONSISTENCY_SCHEMA_VERSION,
            "source": "replay_consistency_check",
            "status": "no_replay_data",
            "eligible_for_formal_judgment": False,
            "live_event_count": len(live_events),
            "message": "No replay signals found. Run crypto-radar replay for the live period first.",
        }

    if not live_events:
        return {
            "schema_version": CONSISTENCY_SCHEMA_VERSION,
            "source": "replay_consistency_check",
            "status": "no_live_data",
            "eligible_for_formal_judgment": False,
            "replay_signal_count": len(replay_signals),
            "message": "No live forward events found.",
        }

    # Signal overlap analysis
    overlap = find_overlapping_signals(live_events, replay_signals)

    # Score consistency
    score_diffs = overlap["score_diffs"]
    score_stats = {}
    if score_diffs:
        abs_diffs = [abs(d) for d in score_diffs]
        score_stats = {
            "n": len(score_diffs),
            "mean_diff": round(sum(score_diffs) / len(score_diffs), 4),
            "mean_abs_diff": round(sum(abs_diffs) / len(abs_diffs), 4),
            "max_abs_diff": round(max(abs_diffs), 4),
            "exact_match_count": sum(1 for d in score_diffs if abs(d) < 0.01),
            "exact_match_rate": round(
                sum(1 for d in score_diffs if abs(d) < 0.01) / len(score_diffs), 4
            ),
        }

    # Outcome comparison
    outcome_comparison = compare_outcomes(live_outcomes, replay_signals, live_events=live_events)

    # Time range overlap
    live_times = sorted(set(
        e.get("signal_close", "") for e in live_events if e.get("signal_close")
    ))
    replay_times = sorted(set(
        s.get("signal_close", "") for s in replay_signals if s.get("signal_close")
    ))
    time_overlap = {
        "live_range": [live_times[0], live_times[-1]] if live_times else [],
        "replay_range": [replay_times[0], replay_times[-1]] if replay_times else [],
    }

    result = {
        "schema_version": CONSISTENCY_SCHEMA_VERSION,
        "source": "replay_consistency_check",
        "eligible_for_formal_judgment": False,
        "observation_only": True,
        "generated_at": _iso_z(datetime.now(timezone.utc)),
        "status": "ok",
        "time_ranges": time_overlap,
        "signal_overlap": {
            "live_events": overlap["live_event_count"],
            "replay_signals": overlap["replay_signal_count"],
            "matched": overlap["matched_count"],
            "live_only": overlap["live_only_count"],
            "replay_only": overlap["replay_only_count"],
            "overlap_rate_vs_live": overlap["overlap_rate_vs_live"],
        },
        "score_consistency": score_stats,
        "outcome_comparison": outcome_comparison,
        "expected_differences": [
            "dynamic_universe_vs_fixed_list",
            "live_has_funding_and_oi_replay_does_not",
            "live_may_have_data_delay_replay_uses_complete_bars",
        ],
        "interpretation_guide": {
            "high_overlap_rate": ">0.7 means fixed list captures most live signals",
            "low_score_mae": "<1.0 means scoring logic is faithfully reproduced",
            "high_return_correlation": ">0.9 means outcomes are consistent",
            "expected_live_only": "Symbols outside fixed list or delisted tokens",
            "expected_replay_only": "Symbols not in live top-20 at that hour",
        },
    }

    # Deterministic hash (exclude generated_at)
    hash_body = {k: v for k, v in result.items() if k != "generated_at"}
    result["consistency_sha256"] = _sha256_payload(hash_body)

    return result


def consistency_from_cli(
    *,
    reports_root: str | Path = REPORTS_DIR,
    output: str | Path | None = None,
) -> dict:
    """CLI entry point for consistency check."""
    result = run_consistency_check(reports_root=reports_root)

    if output:
        out_path = Path(output)
        _atomic_write_json(out_path, result)

    return result
