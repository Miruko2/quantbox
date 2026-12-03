"""Crypto radar replay temporal trend analysis.

Analyzes how replay performance evolved over time: monthly/weekly
breakdowns, trend direction, and stability assessment.

Answers: "Is performance getting better or worse? Is it stable?"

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
    load_replay_signals,
)

TREND_SCHEMA_VERSION = "1.0.0"


class TrendAnalysisError(Exception):
    """Raised when trend analysis encounters invalid input."""


# ---------------------------------------------------------------------------
# Temporal bucketing
# ---------------------------------------------------------------------------


def _parse_timestamp(sig: dict) -> datetime | None:
    """Extract UTC datetime from a signal."""
    ts_str = sig.get("signal_close") or sig.get("timestamp", "")
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(str(ts_str).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except (ValueError, TypeError):
        return None


def _month_key(dt: datetime) -> str:
    """Format datetime as YYYY-MM."""
    return f"{dt.year:04d}-{dt.month:02d}"


def _week_key(dt: datetime) -> str:
    """Format datetime as YYYY-Www (ISO week)."""
    iso = dt.isocalendar()
    return f"{iso[0]:04d}-W{iso[1]:02d}"


# ---------------------------------------------------------------------------
# Trend computation
# ---------------------------------------------------------------------------


def compute_period_stats(
    dated_returns: list[tuple[datetime, float]],
    key_fn,
) -> list[dict[str, Any]]:
    """Group returns by period and compute stats for each."""
    buckets: dict[str, list[float]] = {}
    for dt, ret in dated_returns:
        key = key_fn(dt)
        buckets.setdefault(key, []).append(ret)

    results = []
    for key in sorted(buckets.keys()):
        rets = buckets[key]
        stats = _stats(rets)
        results.append({
            "period": key,
            "n": len(rets),
            "mean": stats.get("mean"),
            "median": stats.get("median"),
            "positive_ratio": stats.get("positive_ratio"),
            "ci_95_lower": stats.get("ci_95_lower"),
            "ci_95_upper": stats.get("ci_95_upper"),
        })
    return results


def compute_trend_direction(period_stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Determine trend direction from period means using linear regression slope.

    Returns slope, direction classification, and R².
    """
    if len(period_stats) < 3:
        return {
            "slope_per_period": None,
            "direction": "insufficient_data",
            "r_squared": None,
            "n_periods": len(period_stats),
        }

    # Simple linear regression: y = mean return, x = period index
    n = len(period_stats)
    xs = list(range(n))
    ys = [p.get("mean") or 0 for p in period_stats]

    x_mean = sum(xs) / n
    y_mean = sum(ys) / n

    ss_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    ss_xx = sum((x - x_mean) ** 2 for x in xs)
    ss_yy = sum((y - y_mean) ** 2 for y in ys)

    if ss_xx == 0:
        slope = 0.0
    else:
        slope = ss_xy / ss_xx

    r_squared = (ss_xy ** 2) / (ss_xx * ss_yy) if ss_yy > 0 else 0.0

    # Classify direction
    # Slope is in return-per-period units; threshold at 0.1% per period
    if slope > 0.001:
        direction = "improving"
    elif slope < -0.001:
        direction = "deteriorating"
    else:
        direction = "stable"

    return {
        "slope_per_period": round(slope, 6),
        "direction": direction,
        "r_squared": round(r_squared, 4),
        "n_periods": n,
    }


def compute_stability(period_stats: list[dict[str, Any]]) -> dict[str, Any]:
    """Assess stability of returns across periods.

    Uses coefficient of variation of period means and sign consistency.
    """
    if len(period_stats) < 2:
        return {"stable": None, "reason": "insufficient_periods"}

    means = [p.get("mean") or 0 for p in period_stats]
    n = len(means)
    overall_mean = sum(means) / n

    # Standard deviation of period means
    variance = sum((m - overall_mean) ** 2 for m in means) / n
    std = math.sqrt(variance)

    # Coefficient of variation (if mean is non-zero)
    cv = abs(std / overall_mean) if abs(overall_mean) > 1e-8 else None

    # Sign consistency: what fraction of periods have the same sign as overall?
    if overall_mean > 0:
        same_sign = sum(1 for m in means if m > 0)
    elif overall_mean < 0:
        same_sign = sum(1 for m in means if m < 0)
    else:
        same_sign = 0
    sign_consistency = same_sign / n

    # Classify stability
    if cv is not None and cv < 0.5 and sign_consistency >= 0.8:
        stable = True
    elif sign_consistency < 0.5:
        stable = False
    else:
        stable = None  # uncertain

    return {
        "stable": stable,
        "std_of_period_means": round(std, 6),
        "cv_of_period_means": round(cv, 4) if cv is not None else None,
        "sign_consistency": round(sign_consistency, 4),
        "n_periods": n,
    }


# ---------------------------------------------------------------------------
# Full trend analysis
# ---------------------------------------------------------------------------


def run_trend_analysis(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> dict[str, Any]:
    """Run full temporal trend analysis on replay signals."""
    signals = load_replay_signals(reports_root)
    starting = _filter_starting(signals)

    # Extract dated returns
    dated_returns: list[tuple[datetime, float]] = []
    for sig in starting:
        outcomes = sig.get("outcomes") or {}
        t24 = outcomes.get("T+24h")
        if not t24 or t24.get("net_return") is None:
            continue
        dt = _parse_timestamp(sig)
        if dt is None:
            continue
        dated_returns.append((dt, float(t24["net_return"])))

    if not dated_returns:
        return {
            "source": "replay_trend_analysis",
            "schema_version": TREND_SCHEMA_VERSION,
            "status": "no_data",
            "message": "No mature T+24h signals with timestamps found.",
        }

    dated_returns.sort(key=lambda x: x[0])

    # Monthly and weekly breakdowns
    monthly = compute_period_stats(dated_returns, _month_key)
    weekly = compute_period_stats(dated_returns, _week_key)

    # Trend and stability on monthly data
    monthly_trend = compute_trend_direction(monthly)
    monthly_stability = compute_stability(monthly)

    # Also compute on weekly for finer granularity
    weekly_trend = compute_trend_direction(weekly)

    # Date range
    first_dt = dated_returns[0][0]
    last_dt = dated_returns[-1][0]

    result: dict[str, Any] = {
        "source": "replay_trend_analysis",
        "schema_version": TREND_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "sample_size": len(dated_returns),
        "date_range": {
            "first": first_dt.isoformat(),
            "last": last_dt.isoformat(),
            "days": (last_dt - first_dt).days,
        },
        "monthly": monthly,
        "weekly": weekly,
        "monthly_trend": monthly_trend,
        "monthly_stability": monthly_stability,
        "weekly_trend": weekly_trend,
        "observation_only": True,
    }

    # Deterministic hash
    hashable = {k: v for k, v in result.items() if k != "generated_at"}
    result["trend_sha256"] = hashlib.sha256(
        json.dumps(hashable, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()

    return result


def generate_trend_markdown(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> str:
    """Generate markdown temporal trend report."""
    result = run_trend_analysis(reports_root=reports_root)

    if result.get("status") == "no_data":
        return "# Crypto 雷达回放时间趋势报告\n\n无可用回放数据。\n"

    n = result["sample_size"]
    date_range = result["date_range"]
    monthly = result["monthly"]
    monthly_trend = result["monthly_trend"]
    stability = result["monthly_stability"]

    lines: list[str] = []
    lines.append("## Crypto 雷达 v1 时间趋势分析")
    lines.append("")
    lines.append(f"生成时间：{result['generated_at']}")
    lines.append(
        f"数据范围：{date_range['first'][:10]} ~ {date_range['last'][:10]}"
        f"（{date_range['days']} 天，{n} signals）"
    )
    lines.append("")

    # Trend summary
    lines.append("### 趋势判断")
    lines.append("")
    direction_map = {
        "improving": "改善中（月均收益斜率为正）",
        "deteriorating": "恶化中（月均收益斜率为负）",
        "stable": "稳定（月均收益无明显趋势）",
        "insufficient_data": "数据不足（<3 个月）",
    }
    lines.append(f"**月度趋势：{direction_map.get(monthly_trend['direction'], '?')}**")
    if monthly_trend.get("slope_per_period") is not None:
        lines.append(
            f"  斜率：{monthly_trend['slope_per_period']*100:.3f}%/月，"
            f"R²={monthly_trend['r_squared']}"
        )
    lines.append("")

    # Stability
    stable = stability.get("stable")
    if stable is True:
        lines.append("稳定性：✓ 各月表现一致（符号一致率高，变异系数低）")
    elif stable is False:
        lines.append("稳定性：✗ 各月表现不一致（正负交替频繁）")
    else:
        lines.append("稳定性：不确定（数据有限或处于边界）")
    if stability.get("sign_consistency") is not None:
        lines.append(f"  符号一致率：{stability['sign_consistency']*100:.0f}%")
    lines.append("")

    # Monthly table
    lines.append("### 月度分解")
    lines.append("")
    lines.append("| 月份 | n | 均值 | 中位数 | 正收益比 | 95% CI |")
    lines.append("|------|---|------|--------|---------|--------|")
    for m in monthly:
        ci = f"[{m.get('ci_95_lower', 0)*100:.2f}%, {m.get('ci_95_upper', 0)*100:.2f}%]"
        lines.append(
            f"| {m['period']} | {m['n']} | {(m.get('mean') or 0)*100:.2f}% "
            f"| {(m.get('median') or 0)*100:.2f}% | {(m.get('positive_ratio') or 0)*100:.1f}% "
            f"| {ci} |"
        )
    lines.append("")

    # Weekly summary (just first/last few)
    weekly = result.get("weekly", [])
    if len(weekly) > 6:
        lines.append("### 周度分解（首尾各 3 周）")
        lines.append("")
        lines.append("| 周 | n | 均值 | 正收益比 |")
        lines.append("|---|---|------|---------|")
        for w in weekly[:3] + weekly[-3:]:
            lines.append(
                f"| {w['period']} | {w['n']} | {(w.get('mean') or 0)*100:.2f}% "
                f"| {(w.get('positive_ratio') or 0)*100:.1f}% |"
            )
        lines.append("")

    # Caveats
    lines.append("### 局限")
    lines.append("")
    lines.append("- 月度样本量可能较小（<30），CI 估计不稳定")
    lines.append("- 趋势判断基于线性回归，不捕捉非线性变化")
    lines.append("- 历史趋势不代表未来表现")
    lines.append("- 不构成交易建议")
    lines.append("")
    lines.append(f"---\n*trend_sha256: {result.get('trend_sha256', '?')[:16]}*")

    return "\n".join(lines)
