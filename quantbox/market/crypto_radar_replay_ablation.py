"""Crypto radar replay score-component ablation analysis.

Answers: "If we removed/reweighted a scoring component, would signal
selection quality improve?"  Purely descriptive — ranks signals by
alternative scores and compares top-N forward returns.

Design constraints:
- Read-only: never modifies replay artifacts or live data.
- Descriptive only: no parameter search, no trade recommendations.
- Deterministic: same input → same output (SHA256 verified).
- Does NOT constitute v2 parameter selection; reports observed relationships.
"""

from __future__ import annotations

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

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,  # noqa: F401 - 有意 re-export: 调用点与测试按模块私有名导入
    sha256_payload as _sha256_payload,
)

ABLATION_SCHEMA_VERSION = "1.0.0"

# Default score components in v1 radar
DEFAULT_COMPONENTS = ["trend", "volume", "volatility_release", "relative_strength", "risk_penalty"]


class AblationError(Exception):
    """Raised when ablation analysis encounters invalid input."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation."""
    n = len(xs)
    if n < 5:
        return None

    def _rank(vals: list[float]) -> list[float]:
        indexed = sorted(enumerate(vals), key=lambda t: t[1])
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
    # Pearson on ranks
    rx_mean = sum(rx) / n
    ry_mean = sum(ry) / n
    ss_xy = sum((a - rx_mean) * (b - ry_mean) for a, b in zip(rx, ry))
    ss_xx = sum((a - rx_mean) ** 2 for a in rx)
    ss_yy = sum((b - ry_mean) ** 2 for b in ry)
    if ss_xx == 0 or ss_yy == 0:
        return None
    return ss_xy / math.sqrt(ss_xx * ss_yy)


def _extract_component(sig: dict, component: str) -> float:
    """Extract a score component value from a signal."""
    sc = sig.get("score_components") or {}
    return float(sc.get(component, 0.0))


def _total_score(sig: dict) -> float:
    """Get the total score from a signal."""
    return float(sig.get("score", 0.0))


def _net_return_t24(sig: dict) -> float | None:
    """Extract T+24h net return."""
    outcomes = sig.get("outcomes") or {}
    t24 = outcomes.get("T+24h")
    if t24 is None:
        return None
    nr = t24.get("net_return")
    return float(nr) if nr is not None else None


# ---------------------------------------------------------------------------
# Core ablation logic
# ---------------------------------------------------------------------------


def compute_ablated_score(sig: dict, *, drop: list[str] | None = None,
                          weights: dict[str, float] | None = None) -> float:
    """Compute an alternative score by dropping or reweighting components.

    Args:
        sig: Signal dict with score_components.
        drop: List of component names to zero out.
        weights: Dict of component→multiplier (applied after drop).

    Returns:
        Alternative total score.
    """
    sc = sig.get("score_components") or {}
    total = 0.0
    for comp in DEFAULT_COMPONENTS:
        val = float(sc.get(comp, 0.0))
        if drop and comp in drop:
            val = 0.0
        if weights and comp in weights:
            val *= weights[comp]
        total += val
    return total


def compute_ranking_quality(signals: list[dict], score_fn, top_pct: float = 0.25) -> dict:
    """Rank signals by score_fn and compute top-N performance stats.

    Args:
        signals: List of signal dicts (already filtered to starting + T+24).
        score_fn: Callable(sig) → float, the scoring function to evaluate.
        top_pct: Fraction of signals considered "top picks" (default 25%).

    Returns:
        Dict with ranking quality metrics.
    """
    if not signals:
        return {"n": 0, "status": "no_data"}

    # Compute scores and returns
    scored = []
    for sig in signals:
        ret = _net_return_t24(sig)
        if ret is None:
            continue
        scored.append((score_fn(sig), ret))

    if len(scored) < 10:
        return {"n": len(scored), "status": "insufficient_sample"}

    # Sort by score descending
    scored.sort(key=lambda x: x[0], reverse=True)
    scores = [s[0] for s in scored]
    returns = [s[1] for s in scored]

    # Overall correlation
    rho = _spearman(scores, returns)

    # Top-N performance
    top_n = max(1, int(len(scored) * top_pct))
    top_returns = returns[:top_n]
    bottom_returns = returns[-top_n:]

    top_stats = _stats(top_returns)
    bottom_stats = _stats(bottom_returns)
    all_stats = _stats(returns)

    return {
        "n": len(scored),
        "status": "ok",
        "spearman_score_return": round(rho, 4) if rho is not None else None,
        "top_pct": top_pct,
        "top_n": top_n,
        "top_stats": top_stats,
        "bottom_stats": bottom_stats,
        "all_stats": all_stats,
        "top_minus_bottom_mean": round(
            top_stats.get("mean", 0) - bottom_stats.get("mean", 0), 6
        ),
    }


def run_ablation_analysis(
    *,
    reports_root: Path | str = REPORTS_DIR,
    top_pct: float = 0.25,
) -> dict[str, Any]:
    """Run full ablation analysis across all default components.

    For each component, tests:
    1. Drop: remove the component entirely
    2. Double: multiply the component by 2
    3. Half: multiply the component by 0.5

    Also tests composite variants:
    - drop_trend_boost_volume: drop trend, double volume
    - no_trend: drop trend only
    - volume_only: only volume component counts

    Returns:
        Structured analysis result with SHA256 hash.
    """
    signals = load_replay_signals(reports_root=reports_root)
    starting = _filter_starting(signals)

    if len(starting) < 10:
        return {
            "schema_version": ABLATION_SCHEMA_VERSION,
            "status": "no_data" if not starting else "insufficient_sample",
            "n_signals": len(starting),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    # Baseline: original score
    baseline = compute_ranking_quality(starting, _total_score, top_pct=top_pct)

    # Per-component ablations
    component_results: dict[str, Any] = {}
    for comp in DEFAULT_COMPONENTS:
        # Drop this component
        drop_result = compute_ranking_quality(
            starting,
            lambda sig, c=comp: compute_ablated_score(sig, drop=[c]),
            top_pct=top_pct,
        )
        # Double this component
        double_result = compute_ranking_quality(
            starting,
            lambda sig, c=comp: compute_ablated_score(sig, weights={c: 2.0}),
            top_pct=top_pct,
        )
        # Half this component
        half_result = compute_ranking_quality(
            starting,
            lambda sig, c=comp: compute_ablated_score(sig, weights={c: 0.5}),
            top_pct=top_pct,
        )
        component_results[comp] = {
            "drop": drop_result,
            "double": double_result,
            "half": half_result,
        }

    # Composite variants
    composite_results: dict[str, Any] = {}

    # Drop trend + boost volume
    composite_results["drop_trend_boost_volume"] = compute_ranking_quality(
        starting,
        lambda sig: compute_ablated_score(sig, drop=["trend"], weights={"volume": 2.0}),
        top_pct=top_pct,
    )

    # No trend (just drop it)
    composite_results["no_trend"] = compute_ranking_quality(
        starting,
        lambda sig: compute_ablated_score(sig, drop=["trend"]),
        top_pct=top_pct,
    )

    # Volume only (drop everything else)
    composite_results["volume_only"] = compute_ranking_quality(
        starting,
        lambda sig: compute_ablated_score(
            sig, drop=["trend", "volatility_release", "relative_strength", "risk_penalty"]
        ),
        top_pct=top_pct,
    )

    # No risk_penalty (remove the penalty)
    composite_results["no_risk_penalty"] = compute_ranking_quality(
        starting,
        lambda sig: compute_ablated_score(sig, drop=["risk_penalty"]),
        top_pct=top_pct,
    )

    # Rank variants by spearman improvement over baseline
    baseline_rho = baseline.get("spearman_score_return")
    rankings = []
    for comp, variants in component_results.items():
        for variant_name, result in variants.items():
            rho = result.get("spearman_score_return")
            if rho is not None and baseline_rho is not None:
                rankings.append({
                    "variant": f"{comp}_{variant_name}",
                    "spearman": rho,
                    "delta_vs_baseline": round(rho - baseline_rho, 4),
                    "top_mean": result.get("top_stats", {}).get("mean"),
                })
    for name, result in composite_results.items():
        rho = result.get("spearman_score_return")
        if rho is not None and baseline_rho is not None:
            rankings.append({
                "variant": name,
                "spearman": rho,
                "delta_vs_baseline": round(rho - baseline_rho, 4),
                "top_mean": result.get("top_stats", {}).get("mean"),
            })

    # Sort by delta descending (best improvement first)
    rankings.sort(key=lambda x: x.get("delta_vs_baseline", 0), reverse=True)

    result = {
        "schema_version": ABLATION_SCHEMA_VERSION,
        "status": "ok",
        "n_signals": len(starting),
        "top_pct": top_pct,
        "baseline": baseline,
        "component_ablations": component_results,
        "composite_variants": composite_results,
        "rankings_by_improvement": rankings[:10],  # Top 10 improvements
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    # Deterministic hash (exclude generated_at)
    hash_payload = {k: v for k, v in result.items() if k != "generated_at"}
    result["ablation_sha256"] = _sha256_payload(hash_payload)

    return result


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def generate_ablation_markdown(
    *,
    reports_root: Path | str = REPORTS_DIR,
    top_pct: float = 0.25,
) -> str:
    """Generate a human-readable markdown report of ablation analysis."""
    result = run_ablation_analysis(reports_root=reports_root, top_pct=top_pct)

    if result.get("status") in ("no_data", "insufficient_sample"):
        return (
            "# Crypto 雷达 v1 分数消融分析\n\n"
            f"状态：{result.get('status')}（样本量 {result.get('n_signals', 0)}）\n\n"
            "需要至少 10 个有效 starting 信号才能进行消融分析。\n"
        )

    now = datetime.now(timezone.utc).isoformat()
    n = result["n_signals"]
    baseline = result["baseline"]

    lines: list[str] = []
    lines.append("# Crypto 雷达 v1 分数消融分析")
    lines.append("")
    lines.append(f"生成时间：{now}")
    lines.append(f"样本量：{n} starting signals | Top 分位：{top_pct*100:.0f}%")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Baseline
    lines.append("## 基线（原始 v1 总分）")
    lines.append("")
    rho = baseline.get("spearman_score_return")
    lines.append(f"Spearman(总分, T+24h收益)：{rho if rho is not None else 'N/A'}")
    top_s = baseline.get("top_stats", {})
    bot_s = baseline.get("bottom_stats", {})
    lines.append(
        f"Top {top_pct*100:.0f}% 平均收益：{top_s.get('mean', 0)*100:.2f}% | "
        f"Bottom {top_pct*100:.0f}%：{bot_s.get('mean', 0)*100:.2f}%"
    )
    lines.append(f"Top−Bottom 差值：{baseline.get('top_minus_bottom_mean', 0)*100:.2f}%")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Rankings table
    lines.append("## 变体排名（按 Spearman 改善排序）")
    lines.append("")
    lines.append("| 变体 | Spearman | Δ vs 基线 | Top均值 |")
    lines.append("|------|----------|-----------|---------|")
    for r in result.get("rankings_by_improvement", []):
        variant = r["variant"]
        sp = r.get("spearman")
        delta = r.get("delta_vs_baseline", 0)
        top_mean = r.get("top_mean")
        sp_str = f"{sp:.4f}" if sp is not None else "N/A"
        delta_str = f"{delta:+.4f}"
        tm_str = f"{top_mean*100:.2f}%" if top_mean is not None else "N/A"
        lines.append(f"| {variant} | {sp_str} | {delta_str} | {tm_str} |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Per-component detail
    lines.append("## 逐组件消融详情")
    lines.append("")
    for comp, variants in result.get("component_ablations", {}).items():
        lines.append(f"### {comp}")
        lines.append("")
        for vname, vresult in variants.items():
            v_rho = vresult.get("spearman_score_return")
            v_top = vresult.get("top_stats", {}).get("mean")
            v_tb = vresult.get("top_minus_bottom_mean")
            rho_str = f"{v_rho:.4f}" if v_rho is not None else "N/A"
            top_str = f"{v_top*100:.2f}%" if v_top is not None else "N/A"
            tb_str = f"{v_tb*100:.2f}%" if v_tb is not None else "N/A"
            lines.append(f"- **{vname}**：ρ={rho_str}，Top均值={top_str}，Top−Bot={tb_str}")
        lines.append("")

    # Composite variants
    lines.append("## 组合变体")
    lines.append("")
    for name, vresult in result.get("composite_variants", {}).items():
        v_rho = vresult.get("spearman_score_return")
        v_top = vresult.get("top_stats", {}).get("mean")
        v_tb = vresult.get("top_minus_bottom_mean")
        rho_str = f"{v_rho:.4f}" if v_rho is not None else "N/A"
        top_str = f"{v_top*100:.2f}%" if v_top is not None else "N/A"
        tb_str = f"{v_tb*100:.2f}%" if v_tb is not None else "N/A"
        lines.append(f"- **{name}**：ρ={rho_str}，Top均值={top_str}，Top−Bot={tb_str}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Interpretation
    lines.append("## 解读")
    lines.append("")
    rankings = result.get("rankings_by_improvement", [])
    if rankings:
        best = rankings[0]
        lines.append(
            f"改善最大的变体是 **{best['variant']}**"
            f"（Δρ={best['delta_vs_baseline']:+.4f}）。"
        )
        # Check if any variant has positive top mean
        positive_top = [r for r in rankings if (r.get("top_mean") or 0) > 0]
        if positive_top:
            lines.append(
                f"有 {len(positive_top)} 个变体的 Top 分位平均收益为正，"
                f"最佳为 {positive_top[0]['variant']}（{positive_top[0]['top_mean']*100:.2f}%）。"
            )
        else:
            lines.append("所有变体的 Top 分位平均收益均为负——v1 信号整体不具备正期望。")
    lines.append("")
    lines.append("*本分析为描述性研究，不构成参数选择或交易建议。*")
    lines.append("")

    # Footer
    lines.append("---")
    lines.append("")
    lines.append(f"*校验哈希：{result.get('ablation_sha256', '?')[:16]}*")
    lines.append("")

    return "\n".join(lines)
