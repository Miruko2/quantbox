"""Crypto radar replay feature importance analysis.

Analyzes the relationship between signal features (score components,
volume ratio, BTC regime indicator) and T+24h forward returns.

Descriptive correlation analysis to inform v2 design direction.
NOT parameter optimization — reports observed relationships only.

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

FEATURES_SCHEMA_VERSION = "1.0.0"

# Features to analyze
SCORE_COMPONENTS = ["trend", "volume", "volatility_release", "relative_strength", "risk_penalty"]
CONTINUOUS_FEATURES = ["score", "volume_ratio", "relative_btc_24h"] + SCORE_COMPONENTS


class FeatureAnalysisError(Exception):
    """Raised when feature analysis encounters invalid input."""


# ---------------------------------------------------------------------------
# Correlation functions
# ---------------------------------------------------------------------------


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    """Pearson correlation coefficient."""
    n = len(xs)
    if n < 3:
        return None
    x_mean = sum(xs) / n
    y_mean = sum(ys) / n
    ss_xy = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys))
    ss_xx = sum((x - x_mean) ** 2 for x in xs)
    ss_yy = sum((y - y_mean) ** 2 for y in ys)
    if ss_xx == 0 or ss_yy == 0:
        return None
    return ss_xy / math.sqrt(ss_xx * ss_yy)


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation coefficient."""
    n = len(xs)
    if n < 3:
        return None

    def _rank(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda x: x[1])
        ranks = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j < n - 1 and indexed[j + 1][1] == indexed[i][1]:
                j += 1
            avg_rank = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                ranks[indexed[k][0]] = avg_rank
            i = j + 1
        return ranks

    rx = _rank(xs)
    ry = _rank(ys)
    return _pearson(rx, ry)


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def _extract_feature_vector(sig: dict) -> dict[str, float | None]:
    """Extract all analyzable features from a signal."""
    snapshot = sig.get("signal_snapshot") or {}
    components = sig.get("score_components") or {}

    return {
        "score": sig.get("score"),
        "volume_ratio": snapshot.get("volume_ratio"),
        "relative_btc_24h": sig.get("relative_btc_24h"),
        "trend": components.get("trend"),
        "volume": components.get("volume"),
        "volatility_release": components.get("volatility_release"),
        "relative_strength": components.get("relative_strength"),
        "risk_penalty": components.get("risk_penalty"),
    }


# ---------------------------------------------------------------------------
# Quintile analysis
# ---------------------------------------------------------------------------


def compute_quintile_returns(
    feature_values: list[float],
    returns: list[float],
    n_quantiles: int = 5,
) -> list[dict[str, Any]]:
    """Split signals into quantiles by feature value and compute return stats per quantile."""
    if len(feature_values) < n_quantiles * 2:
        return []

    # Sort by feature value
    paired = sorted(zip(feature_values, returns), key=lambda x: x[0])
    chunk_size = len(paired) // n_quantiles

    results = []
    for q in range(n_quantiles):
        start = q * chunk_size
        end = start + chunk_size if q < n_quantiles - 1 else len(paired)
        chunk_returns = [r for _, r in paired[start:end]]
        chunk_features = [f for f, _ in paired[start:end]]

        stats = _stats(chunk_returns)
        results.append({
            "quantile": q + 1,
            "n": len(chunk_returns),
            "feature_min": round(min(chunk_features), 4),
            "feature_max": round(max(chunk_features), 4),
            "mean_return": stats.get("mean"),
            "positive_ratio": stats.get("positive_ratio"),
        })

    return results


# ---------------------------------------------------------------------------
# Full feature analysis
# ---------------------------------------------------------------------------


def run_feature_analysis(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> dict[str, Any]:
    """Run feature importance analysis on replay signals."""
    signals = load_replay_signals(reports_root)
    starting = _filter_starting(signals)

    # Collect feature vectors and returns
    records: list[tuple[dict[str, float | None], float]] = []
    for sig in starting:
        outcomes = sig.get("outcomes") or {}
        t24 = outcomes.get("T+24h")
        if not t24 or t24.get("net_return") is None:
            continue
        features = _extract_feature_vector(sig)
        ret = float(t24["net_return"])
        records.append((features, ret))

    if not records:
        return {
            "source": "replay_feature_analysis",
            "schema_version": FEATURES_SCHEMA_VERSION,
            "status": "no_data",
            "message": "No mature T+24h signals found.",
        }

    returns = [r for _, r in records]
    n = len(returns)

    # Compute correlations for each feature
    feature_results: dict[str, dict] = {}
    for feat_name in CONTINUOUS_FEATURES:
        # Get paired values (skip None)
        pairs = [(f[feat_name], r) for f, r in records if f.get(feat_name) is not None]
        if len(pairs) < 10:
            feature_results[feat_name] = {
                "n": len(pairs),
                "pearson": None,
                "spearman": None,
                "quintiles": [],
                "note": "insufficient_data",
            }
            continue

        feat_vals = [p[0] for p in pairs]
        ret_vals = [p[1] for p in pairs]

        pearson_r = _pearson(feat_vals, ret_vals)
        spearman_r = _spearman(feat_vals, ret_vals)
        quintiles = compute_quintile_returns(feat_vals, ret_vals)

        feature_results[feat_name] = {
            "n": len(pairs),
            "pearson": round(pearson_r, 4) if pearson_r is not None else None,
            "spearman": round(spearman_r, 4) if spearman_r is not None else None,
            "quintiles": quintiles,
        }

    # Rank features by absolute Spearman correlation
    ranked = sorted(
        [(name, data) for name, data in feature_results.items() if data.get("spearman") is not None],
        key=lambda x: abs(x[1]["spearman"]),
        reverse=True,
    )
    importance_ranking = [
        {"feature": name, "abs_spearman": abs(data["spearman"]), "spearman": data["spearman"]}
        for name, data in ranked
    ]

    result: dict[str, Any] = {
        "source": "replay_feature_analysis",
        "schema_version": FEATURES_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "status": "ok",
        "sample_size": n,
        "features": feature_results,
        "importance_ranking": importance_ranking,
        "observation_only": True,
        "caveats": [
            "Correlation does not imply causation.",
            "Multiple comparisons inflate false discovery rate.",
            "Historical relationships may not persist.",
            "Does not constitute trading advice or parameter recommendations.",
        ],
    }

    # Deterministic hash
    hashable = {k: v for k, v in result.items() if k != "generated_at"}
    result["features_sha256"] = hashlib.sha256(
        json.dumps(hashable, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()

    return result


def generate_features_markdown(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> str:
    """Generate markdown feature importance report."""
    result = run_feature_analysis(reports_root=reports_root)

    if result.get("status") == "no_data":
        return "# Crypto 雷达回放特征分析\n\n无可用回放数据。\n"

    n = result["sample_size"]
    ranking = result.get("importance_ranking", [])
    features = result.get("features", {})

    lines: list[str] = []
    lines.append("## Crypto 雷达 v1 特征重要性分析")
    lines.append("")
    lines.append(f"生成时间：{result['generated_at']}")
    lines.append(f"样本量：{n} starting signals（T+24h 已结算）")
    lines.append("")

    # Importance ranking
    lines.append("### 特征排序（按 |Spearman| 降序）")
    lines.append("")
    lines.append("| 排名 | 特征 | Spearman ρ | Pearson r | 解读 |")
    lines.append("|------|------|-----------|----------|------|")
    for i, item in enumerate(ranking, 1):
        feat = item["feature"]
        feat_data = features.get(feat, {})
        spearman = item["spearman"]
        pearson = feat_data.get("pearson")
        pearson_str = f"{pearson:.4f}" if pearson is not None else "—"

        # Interpretation
        abs_s = abs(spearman)
        if abs_s < 0.02:
            interp = "几乎无关联"
        elif abs_s < 0.05:
            interp = "极弱关联"
        elif abs_s < 0.10:
            interp = "弱关联"
        else:
            interp = "中等关联"
        if spearman < 0:
            interp += "（负向）"

        lines.append(f"| {i} | {feat} | {spearman:.4f} | {pearson_str} | {interp} |")
    lines.append("")

    # Quintile analysis for top features
    top_features = [item["feature"] for item in ranking[:3]]
    if top_features:
        lines.append("### 分位数分析（Top 3 特征）")
        lines.append("")
        for feat_name in top_features:
            feat_data = features.get(feat_name, {})
            quintiles = feat_data.get("quintiles", [])
            if not quintiles:
                continue
            lines.append(f"#### {feat_name}")
            lines.append("")
            lines.append("| 分位 | n | 特征范围 | 均值收益 | 正收益比 |")
            lines.append("|------|---|---------|---------|---------|")
            for q in quintiles:
                lines.append(
                    f"| Q{q['quantile']} | {q['n']} "
                    f"| [{q['feature_min']:.2f}, {q['feature_max']:.2f}] "
                    f"| {(q.get('mean_return') or 0)*100:.2f}% "
                    f"| {(q.get('positive_ratio') or 0)*100:.1f}% |"
                )
            lines.append("")

    # Key observations
    lines.append("### 观察")
    lines.append("")
    if ranking:
        top = ranking[0]
        lines.append(
            f"- 最强关联特征：{top['feature']}（Spearman={top['spearman']:.4f}）"
        )
        # Check if any feature has meaningful correlation
        meaningful = [r for r in ranking if abs(r["spearman"]) >= 0.05]
        if meaningful:
            lines.append(
                f"- {len(meaningful)} 个特征有弱以上关联（|ρ|≥0.05）："
                + "、".join(r["feature"] for r in meaningful)
            )
        else:
            lines.append("- 所有特征与 T+24h 收益的关联均极弱（|ρ|<0.05）")
            lines.append("- 这表明 v1 评分组件对短期收益几乎没有预测力")
    lines.append("")

    # Caveats
    lines.append("### 局限")
    lines.append("")
    for c in result.get("caveats", []):
        lines.append(f"- {c}")
    lines.append("")
    lines.append(f"---\n*features_sha256: {result.get('features_sha256', '?')[:16]}*")

    return "\n".join(lines)
