"""Crypto radar replay conditional filter analysis.

Descriptive sub-population analysis: given a set of filter conditions,
compute performance statistics for the matching subset of replay signals
and compare against the full sample.

This is NOT parameter optimization — it reports what historically happened
in a defined sub-population. Multiple comparisons caveat applies.

Constraints:
- Read-only: never modifies replay artifacts or live data.
- Descriptive only: no parameter search, no trade recommendations.
- Deterministic: same input → same output (SHA256 verified).
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.market.crypto_radar_replay_analysis import (
    REPORTS_DIR,
    _filter_starting,
    _stats,
    classify_regime,
    load_replay_signals,
)

FILTER_SCHEMA_VERSION = "1.0.0"


class ReplayFilterError(Exception):
    """Raised when filter specification is invalid."""


# ---------------------------------------------------------------------------
# Filter specification parsing
# ---------------------------------------------------------------------------


def parse_filter_spec(spec: str) -> dict[str, Any]:
    """Parse a filter specification string into structured conditions.

    Supported formats (comma-separated, AND logic):
    - regime=btc_sideways | regime=btc_up | regime=btc_down
    - volume_ratio>=3.0 | volume_ratio>=4.0
    - score>=75 | score>=70 | score<=85
    - symbol=BTC/USDT | symbol=ETH/USDT
    - utc_hour>=2 | utc_hour<=6 | utc_hour=4
    - min_n=20 (minimum sample size for valid output)

    Example: "regime=btc_sideways,volume_ratio>=3.0,score>=70"
    """
    conditions: dict[str, Any] = {}
    if not spec or not spec.strip():
        return conditions

    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue

        # Try >= and <= operators
        for op in (">=", "<="):
            if op in part:
                key, val = part.split(op, 1)
                key = key.strip()
                val = val.strip()
                conditions.setdefault(key, {})
                if op == ">=":
                    conditions[key]["gte"] = _parse_value(val)
                else:
                    conditions[key]["lte"] = _parse_value(val)
                break
        else:
            # Equality: key=value
            if "=" in part:
                key, val = part.split("=", 1)
                key = key.strip()
                val = val.strip()
                conditions[key] = {"eq": _parse_value(val)}
            else:
                raise ReplayFilterError(f"Cannot parse filter part: '{part}'")

    return conditions


def _parse_value(val: str) -> Any:
    """Parse a value string into appropriate type."""
    # Try int
    try:
        return int(val)
    except ValueError:
        pass
    # Try float
    try:
        return float(val)
    except ValueError:
        pass
    # String
    return val


# ---------------------------------------------------------------------------
# Signal matching
# ---------------------------------------------------------------------------


def _extract_features(sig: dict) -> dict[str, Any]:
    """Extract filterable features from a signal."""
    snapshot = sig.get("signal_snapshot") or {}
    volume_ratio = snapshot.get("volume_ratio", 0.0)
    score = sig.get("score", 0.0)
    symbol = sig.get("symbol", "")

    # Parse timestamp for UTC hour
    ts_str = sig.get("signal_close") or sig.get("timestamp", "")
    utc_hour = -1
    if ts_str:
        try:
            dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
            utc_hour = dt.hour
        except (ValueError, TypeError):
            pass

    # BTC regime from relative_btc_24h
    rel_btc = sig.get("relative_btc_24h", 0.0)
    regime = classify_regime(rel_btc)

    return {
        "regime": regime,
        "volume_ratio": float(volume_ratio),
        "score": float(score),
        "symbol": symbol,
        "utc_hour": utc_hour,
    }


def _matches_conditions(features: dict[str, Any], conditions: dict[str, Any]) -> bool:
    """Check if a signal's features match all filter conditions."""
    for key, constraint in conditions.items():
        if key == "min_n":
            continue  # meta-condition, not a signal filter

        actual = features.get(key)
        if actual is None:
            return False

        if isinstance(constraint, dict):
            if "eq" in constraint:
                expected = constraint["eq"]
                if isinstance(expected, float) and isinstance(actual, (int, float)):
                    if abs(float(actual) - expected) > 1e-9:
                        return False
                elif str(actual) != str(expected):
                    return False
            if "gte" in constraint:
                if not isinstance(actual, (int, float)):
                    return False
                if float(actual) < float(constraint["gte"]):
                    return False
            if "lte" in constraint:
                if not isinstance(actual, (int, float)):
                    return False
                if float(actual) > float(constraint["lte"]):
                    return False
        else:
            # Direct equality
            if str(actual) != str(constraint):
                return False

    return True


# ---------------------------------------------------------------------------
# Filter analysis
# ---------------------------------------------------------------------------


def run_filter_analysis(
    *,
    filter_spec: str,
    reports_root: Path | str = REPORTS_DIR,
) -> dict[str, Any]:
    """Run conditional filter analysis on replay signals.

    Returns statistics for the filtered subset vs the full sample.
    """
    conditions = parse_filter_spec(filter_spec)
    signals = load_replay_signals(reports_root)
    starting = _filter_starting(signals)

    # Extract returns for full sample
    full_returns: list[float] = []
    matched_returns: list[float] = []
    matched_signals: list[dict] = []

    for sig in starting:
        outcomes = sig.get("outcomes") or {}
        t24 = outcomes.get("T+24h")
        if not t24 or t24.get("net_return") is None:
            continue
        ret = float(t24["net_return"])
        full_returns.append(ret)

        features = _extract_features(sig)
        if _matches_conditions(features, conditions):
            matched_returns.append(ret)
            matched_signals.append(sig)

    if not full_returns:
        return {
            "source": "replay_filter_analysis",
            "schema_version": FILTER_SCHEMA_VERSION,
            "status": "no_data",
            "message": "No mature T+24h signals found.",
        }

    # Compute stats for both populations
    full_stats = _stats(full_returns)
    matched_stats = _stats(matched_returns) if matched_returns else None

    # Minimum sample check
    min_n = 20
    if "min_n" in conditions:
        min_n_val = conditions["min_n"]
        if isinstance(min_n_val, dict) and "eq" in min_n_val:
            min_n = int(min_n_val["eq"])
        elif isinstance(min_n_val, (int, float)):
            min_n = int(min_n_val)

    n_matched = len(matched_returns)
    sufficient = n_matched >= min_n

    # Compute difference
    diff_mean = None
    if matched_stats and full_stats:
        diff_mean = round((matched_stats.get("mean") or 0) - (full_stats.get("mean") or 0), 6)

    result: dict[str, Any] = {
        "source": "replay_filter_analysis",
        "schema_version": FILTER_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "filter_spec": filter_spec,
        "conditions": conditions,
        "full_sample": {
            "n": len(full_returns),
            "mean": full_stats.get("mean"),
            "median": full_stats.get("median"),
            "positive_ratio": full_stats.get("positive_ratio"),
            "ci_95_lower": full_stats.get("ci_95_lower"),
            "ci_95_upper": full_stats.get("ci_95_upper"),
        },
        "filtered_subset": {
            "n": n_matched,
            "mean": matched_stats.get("mean") if matched_stats else None,
            "median": matched_stats.get("median") if matched_stats else None,
            "positive_ratio": matched_stats.get("positive_ratio") if matched_stats else None,
            "ci_95_lower": matched_stats.get("ci_95_lower") if matched_stats else None,
            "ci_95_upper": matched_stats.get("ci_95_upper") if matched_stats else None,
            "sufficient_sample": sufficient,
        },
        "delta_mean_vs_full": diff_mean,
        "selection_rate": round(n_matched / len(full_returns), 4) if full_returns else 0,
        "observation_only": True,
        "caveats": [
            "Sub-population analysis is descriptive, not prescriptive.",
            "Multiple comparisons inflate false discovery rate.",
            "Small subsets (n<20) have unreliable CI estimates.",
            "Does not constitute trading advice.",
        ],
    }

    # Deterministic hash
    hashable = {k: v for k, v in result.items() if k != "generated_at"}
    result["filter_sha256"] = hashlib.sha256(
        json.dumps(hashable, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()

    return result


def generate_filter_markdown(
    *,
    filter_spec: str,
    reports_root: Path | str = REPORTS_DIR,
) -> str:
    """Generate markdown output for a filter analysis."""
    result = run_filter_analysis(filter_spec=filter_spec, reports_root=reports_root)

    if result.get("status") == "no_data":
        return "# Crypto 雷达回放条件筛选\n\n无可用回放数据。\n"

    full = result["full_sample"]
    subset = result["filtered_subset"]
    n_matched = subset["n"]
    sufficient = subset["sufficient_sample"]

    lines: list[str] = []
    lines.append("## Crypto 雷达 v1 条件筛选分析")
    lines.append("")
    lines.append(f"筛选条件：`{result['filter_spec']}`")
    lines.append(f"生成时间：{result['generated_at']}")
    lines.append("")

    # Comparison table
    lines.append("### 全样本 vs 筛选子集")
    lines.append("")
    lines.append("| 指标 | 全样本 | 筛选子集 | 差异 |")
    lines.append("|------|--------|---------|------|")

    full_mean = full.get("mean") or 0
    sub_mean = subset.get("mean") or 0
    delta = result.get("delta_mean_vs_full")
    delta_str = f"{delta*100:+.2f}%" if delta is not None else "—"

    lines.append(f"| n | {full['n']} | {n_matched} | — |")
    lines.append(f"| 均值 | {full_mean*100:.2f}% | {sub_mean*100:.2f}% | {delta_str} |")

    full_med = full.get("median") or 0
    sub_med = subset.get("median") or 0
    lines.append(f"| 中位数 | {full_med*100:.2f}% | {sub_med*100:.2f}% | — |")

    full_pos = full.get("positive_ratio") or 0
    sub_pos = subset.get("positive_ratio") or 0
    lines.append(f"| 正收益比 | {full_pos*100:.1f}% | {sub_pos*100:.1f}% | — |")

    full_ci = f"[{full.get('ci_95_lower', 0)*100:.2f}%, {full.get('ci_95_upper', 0)*100:.2f}%]"
    if subset.get("ci_95_lower") is not None:
        sub_ci = f"[{subset['ci_95_lower']*100:.2f}%, {subset['ci_95_upper']*100:.2f}%]"
    else:
        sub_ci = "—"
    lines.append(f"| 95% CI | {full_ci} | {sub_ci} | — |")
    lines.append("")

    # Selection rate
    lines.append(f"选择率：{result['selection_rate']*100:.1f}%（{n_matched}/{full['n']}）")
    lines.append("")

    # Sufficiency warning
    if not sufficient:
        lines.append(f"⚠ 样本量不足（n={n_matched} < 20），CI 估计不可靠。")
        lines.append("")

    # Interpretation
    lines.append("### 解读")
    lines.append("")
    if delta is not None and delta > 0.002 and sufficient:
        lines.append(
            f"筛选子集均值比全样本高 {delta*100:.2f}%，"
            "但该差异可能受多重比较和过拟合影响，需独立样本验证。"
        )
    elif delta is not None and delta < -0.002 and sufficient:
        lines.append(
            f"筛选子集均值比全样本低 {abs(delta)*100:.2f}%，"
            "该条件组合历史上表现更差。"
        )
    else:
        lines.append("筛选子集与全样本无显著差异，或样本量不足以判断。")
    lines.append("")

    # Caveats
    lines.append("### 局限")
    lines.append("")
    for c in result.get("caveats", []):
        lines.append(f"- {c}")
    lines.append("")
    lines.append(f"---\n*filter_sha256: {result.get('filter_sha256', '?')[:16]}*")

    return "\n".join(lines)
