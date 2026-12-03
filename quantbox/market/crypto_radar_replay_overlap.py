"""Crypto radar replay signal overlap/clustering analysis.

Analyzes temporal clustering of signals: do multiple symbols fire
simultaneously (suggesting market-wide detection) or independently
(suggesting idiosyncratic opportunities)?

Also compares performance of clustered vs isolated signals.

Constraints:
- Read-only: never modifies replay artifacts or live data.
- Descriptive only: no parameter search, no trade recommendations.
- Deterministic: same input → same output (SHA256 verified).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quantbox.market.crypto_radar_replay_analysis import (
    REPORTS_DIR,
    _filter_starting,
    _stats,
    load_replay_signals,
)

OVERLAP_SCHEMA_VERSION = "1.0.0"


class OverlapAnalysisError(Exception):
    """Raised when overlap analysis encounters invalid input."""


# ---------------------------------------------------------------------------
# Temporal clustering
# ---------------------------------------------------------------------------


def _parse_dt(sig: dict) -> datetime | None:
    """Extract UTC datetime from signal."""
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


def compute_clustering(
    timestamps: list[datetime],
    window_hours: int = 4,
) -> dict[str, Any]:
    """Analyze temporal clustering of signal timestamps.

    Groups signals into time windows and computes clustering statistics.
    """
    if not timestamps:
        return {"n_signals": 0, "n_windows": 0, "max_cluster_size": 0}

    timestamps_sorted = sorted(timestamps)
    window = timedelta(hours=window_hours)

    # Group into windows
    clusters: list[list[datetime]] = []
    current_cluster: list[datetime] = [timestamps_sorted[0]]

    for ts in timestamps_sorted[1:]:
        if ts - current_cluster[0] <= window:
            current_cluster.append(ts)
        else:
            clusters.append(current_cluster)
            current_cluster = [ts]
    clusters.append(current_cluster)

    sizes = [len(c) for c in clusters]
    size_dist = Counter(sizes)

    # Isolated = cluster size 1, clustered = size > 1
    n_isolated = size_dist.get(1, 0)
    n_clustered = len(clusters) - n_isolated

    return {
        "n_signals": len(timestamps),
        "n_windows": len(clusters),
        "window_hours": window_hours,
        "max_cluster_size": max(sizes),
        "mean_cluster_size": round(sum(sizes) / len(sizes), 2),
        "median_cluster_size": sorted(sizes)[len(sizes) // 2],
        "n_isolated_windows": n_isolated,
        "n_clustered_windows": n_clustered,
        "cluster_rate": round(n_clustered / len(clusters), 4) if clusters else 0,
        "size_distribution": {str(k): v for k, v in sorted(size_dist.items())},
    }


def compute_overlap_performance(
    signals_with_dt: list[tuple[datetime, str, float]],
    window_hours: int = 4,
) -> dict[str, Any]:
    """Compare returns of signals in clustered vs isolated windows."""
    if not signals_with_dt:
        return {"isolated": None, "clustered": None}

    signals_sorted = sorted(signals_with_dt, key=lambda x: x[0])
    window = timedelta(hours=window_hours)

    # Assign each signal to a cluster
    clusters: list[list[tuple[datetime, str, float]]] = []
    current: list[tuple[datetime, str, float]] = [signals_sorted[0]]

    for item in signals_sorted[1:]:
        if item[0] - current[0][0] <= window:
            current.append(item)
        else:
            clusters.append(current)
            current = [item]
    clusters.append(current)

    isolated_returns = []
    clustered_returns = []

    for cluster in clusters:
        rets = [r for _, _, r in cluster]
        if len(cluster) == 1:
            isolated_returns.extend(rets)
        else:
            clustered_returns.extend(rets)

    iso_stats = _stats(isolated_returns) if isolated_returns else None
    clu_stats = _stats(clustered_returns) if clustered_returns else None

    return {
        "isolated": {
            "n": len(isolated_returns),
            "mean": iso_stats.get("mean") if iso_stats else None,
            "positive_ratio": iso_stats.get("positive_ratio") if iso_stats else None,
        } if isolated_returns else None,
        "clustered": {
            "n": len(clustered_returns),
            "mean": clu_stats.get("mean") if clu_stats else None,
            "positive_ratio": clu_stats.get("positive_ratio") if clu_stats else None,
        } if clustered_returns else None,
    }


def compute_symbol_diversity(
    signals_with_dt: list[tuple[datetime, str, float]],
    window_hours: int = 4,
) -> dict[str, Any]:
    """Analyze symbol diversity within clusters.

    High diversity (many different symbols in one window) suggests
    market-wide detection. Low diversity suggests idiosyncratic.
    """
    if not signals_with_dt:
        return {"mean_symbols_per_window": 0}

    signals_sorted = sorted(signals_with_dt, key=lambda x: x[0])
    window = timedelta(hours=window_hours)

    clusters: list[list[tuple[datetime, str, float]]] = []
    current: list[tuple[datetime, str, float]] = [signals_sorted[0]]

    for item in signals_sorted[1:]:
        if item[0] - current[0][0] <= window:
            current.append(item)
        else:
            clusters.append(current)
            current = [item]
    clusters.append(current)

    # Only look at clustered windows (size > 1)
    multi_clusters = [c for c in clusters if len(c) > 1]
    if not multi_clusters:
        return {
            "mean_symbols_per_window": 1.0,
            "mean_unique_symbols_per_window": 1.0,
            "n_multi_symbol_windows": 0,
        }

    unique_per_window = [len(set(sym for _, sym, _ in c)) for c in multi_clusters]
    total_per_window = [len(c) for c in multi_clusters]

    # Windows with multiple distinct symbols
    n_multi_symbol = sum(1 for u in unique_per_window if u > 1)

    return {
        "mean_symbols_per_window": round(sum(total_per_window) / len(total_per_window), 2),
        "mean_unique_symbols_per_window": round(sum(unique_per_window) / len(unique_per_window), 2),
        "n_multi_symbol_windows": n_multi_symbol,
        "n_clustered_windows": len(multi_clusters),
        "multi_symbol_rate": round(n_multi_symbol / len(multi_clusters), 4),
    }


# ---------------------------------------------------------------------------
# Full overlap analysis
# ---------------------------------------------------------------------------


def run_overlap_analysis(
    *,
    reports_root: Path | str = REPORTS_DIR,
    window_hours: int = 4,
) -> dict[str, Any]:
    """Run full signal overlap/clustering analysis."""
    signals = load_replay_signals(reports_root)
    starting = _filter_starting(signals)

    # Extract timestamps and returns
    signals_with_dt: list[tuple[datetime, str, float]] = []
    for sig in starting:
        outcomes = sig.get("outcomes") or {}
        t24 = outcomes.get("T+24h")
        if not t24 or t24.get("net_return") is None:
            continue
        dt = _parse_dt(sig)
        if dt is None:
            continue
        signals_with_dt.append((dt, sig.get("symbol", "?"), float(t24["net_return"])))

    if not signals_with_dt:
        return {
            "source": "replay_overlap_analysis",
            "schema_version": OVERLAP_SCHEMA_VERSION,
            "status": "no_data",
            "message": "No mature T+24h signals with timestamps found.",
        }

    timestamps = [dt for dt, _, _ in signals_with_dt]

    clustering = compute_clustering(timestamps, window_hours=window_hours)
    performance = compute_overlap_performance(signals_with_dt, window_hours=window_hours)
    diversity = compute_symbol_diversity(signals_with_dt, window_hours=window_hours)

    result: dict[str, Any] = {
        "source": "replay_overlap_analysis",
        "schema_version": OVERLAP_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "sample_size": len(signals_with_dt),
        "window_hours": window_hours,
        "clustering": clustering,
        "performance_by_cluster_type": performance,
        "symbol_diversity": diversity,
        "observation_only": True,
    }

    # Deterministic hash
    hashable = {k: v for k, v in result.items() if k != "generated_at"}
    result["overlap_sha256"] = hashlib.sha256(
        json.dumps(hashable, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()

    return result


def generate_overlap_markdown(
    *,
    reports_root: Path | str = REPORTS_DIR,
    window_hours: int = 4,
) -> str:
    """Generate markdown overlap analysis report."""
    result = run_overlap_analysis(reports_root=reports_root, window_hours=window_hours)

    if result.get("status") == "no_data":
        return "# Crypto 雷达回放信号聚集分析\n\n无可用回放数据。\n"

    n = result["sample_size"]
    clustering = result["clustering"]
    perf = result["performance_by_cluster_type"]
    diversity = result["symbol_diversity"]

    lines: list[str] = []
    lines.append("## Crypto 雷达 v1 信号时间聚集分析")
    lines.append("")
    lines.append(f"生成时间：{result['generated_at']}")
    lines.append(f"样本量：{n} starting signals，窗口={result['window_hours']}h")
    lines.append("")

    # Clustering summary
    lines.append("### 聚集统计")
    lines.append("")
    lines.append(f"- 时间窗口数：{clustering['n_windows']}")
    lines.append(f"- 最大聚集：{clustering['max_cluster_size']} 个信号同时触发")
    lines.append(f"- 平均聚集大小：{clustering['mean_cluster_size']}")
    lines.append(f"- 孤立窗口（仅 1 信号）：{clustering['n_isolated_windows']}")
    lines.append(f"- 聚集窗口（>1 信号）：{clustering['n_clustered_windows']}")
    lines.append(f"- 聚集率：{clustering['cluster_rate']*100:.1f}%")
    lines.append("")

    # Size distribution
    lines.append("窗口大小分布：")
    lines.append("")
    lines.append("| 窗口内信号数 | 窗口数 |")
    lines.append("|------------|--------|")
    for size, count in sorted(clustering["size_distribution"].items(), key=lambda x: int(x[0])):
        lines.append(f"| {size} | {count} |")
    lines.append("")

    # Performance comparison
    lines.append("### 聚集 vs 孤立信号表现")
    lines.append("")
    iso = perf.get("isolated")
    clu = perf.get("clustered")
    lines.append("| 类型 | n | 均值收益 | 正收益比 |")
    lines.append("|------|---|---------|---------|")
    if iso:
        lines.append(f"| 孤立 | {iso['n']} | {(iso.get('mean') or 0)*100:.2f}% | {(iso.get('positive_ratio') or 0)*100:.1f}% |")
    if clu:
        lines.append(f"| 聚集 | {clu['n']} | {(clu.get('mean') or 0)*100:.2f}% | {(clu.get('positive_ratio') or 0)*100:.1f}% |")
    lines.append("")

    # Symbol diversity
    lines.append("### 币种多样性")
    lines.append("")
    lines.append(f"- 聚集窗口平均信号数：{diversity.get('mean_symbols_per_window', 0)}")
    lines.append(f"- 聚集窗口平均独立币种数：{diversity.get('mean_unique_symbols_per_window', 0)}")
    n_multi = diversity.get("n_multi_symbol_windows", 0)
    n_clu = diversity.get("n_clustered_windows", 0)
    if n_clu > 0:
        lines.append(f"- 多币种窗口占比：{n_multi}/{n_clu} ({diversity.get('multi_symbol_rate', 0)*100:.1f}%)")
    lines.append("")

    # Interpretation
    lines.append("### 解读")
    lines.append("")
    multi_rate = diversity.get("multi_symbol_rate", 0)
    if multi_rate > 0.7:
        lines.append("- 高聚集率 + 高多币种比例 → 雷达主要检测市场级事件（如 BTC 波动带动全市场）")
    elif multi_rate < 0.3:
        lines.append("- 低多币种比例 → 信号更偏向币种特异性，非市场级联动")
    else:
        lines.append("- 混合模式：部分为市场级事件，部分为币种特异性信号")

    if iso and clu and iso.get("mean") is not None and clu.get("mean") is not None:
        diff = (clu["mean"] or 0) - (iso["mean"] or 0)
        if diff > 0.002:
            lines.append(f"- 聚集信号表现优于孤立信号 {diff*100:.2f}%（可能反映趋势确认效应）")
        elif diff < -0.002:
            lines.append(f"- 聚集信号表现劣于孤立信号 {abs(diff)*100:.2f}%（可能反映追高/拥挤效应）")
        else:
            lines.append("- 聚集与孤立信号表现无显著差异")
    lines.append("")

    # Caveats
    lines.append("### 局限")
    lines.append("")
    lines.append("- 窗口大小（4h）为固定参数，不同窗口可能给出不同结论")
    lines.append("- 不构成交易建议")
    lines.append("")
    lines.append(f"---\n*overlap_sha256: {result.get('overlap_sha256', '?')[:16]}*")

    return "\n".join(lines)
