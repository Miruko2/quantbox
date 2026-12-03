"""Crypto radar replay multi-horizon comparison analysis.

Answers: "Is T+24h the optimal holding period?" by comparing signal
performance across T+1h, T+4h, T+24h, and T+72h horizons.

Design constraints:
- Read-only: never modifies replay artifacts or live data.
- Descriptive only: no parameter search, no trade recommendations.
- Deterministic: same input → same output (SHA256 verified).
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

HORIZON_SCHEMA_VERSION = "1.0.0"
HORIZONS = ["T+1h", "T+4h", "T+24h", "T+72h"]


class HorizonError(Exception):
    """Raised when horizon analysis encounters invalid input."""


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
    rx_mean = sum(rx) / n
    ry_mean = sum(ry) / n
    ss_xy = sum((a - rx_mean) * (b - ry_mean) for a, b in zip(rx, ry))
    ss_xx = sum((a - rx_mean) ** 2 for a in rx)
    ss_yy = sum((b - ry_mean) ** 2 for b in ry)
    if ss_xx == 0 or ss_yy == 0:
        return None
    return ss_xy / math.sqrt(ss_xx * ss_yy)


def _extract_returns(signals: list[dict], horizon: str) -> list[float]:
    """Extract net returns for a given horizon."""
    returns = []
    for sig in signals:
        outcomes = sig.get("outcomes") or {}
        h = outcomes.get(horizon)
        if h and h.get("net_return") is not None:
            returns.append(float(h["net_return"]))
    return returns


def _extract_score_return_pairs(signals: list[dict], horizon: str) -> tuple[list[float], list[float]]:
    """Extract (score, return) pairs for ranking quality analysis."""
    scores = []
    returns = []
    for sig in signals:
        outcomes = sig.get("outcomes") or {}
        h = outcomes.get(horizon)
        if h and h.get("net_return") is not None:
            scores.append(float(sig.get("score", 0)))
            returns.append(float(h["net_return"]))
    return scores, returns


def _volume_ratio(sig: dict) -> float:
    """Extract volume_ratio from signal snapshot."""
    snap = sig.get("signal_snapshot") or {}
    return float(snap.get("volume_ratio", 0.0))


# ---------------------------------------------------------------------------
# Core analysis
# ---------------------------------------------------------------------------


def compute_horizon_stats(signals: list[dict], horizon: str) -> dict:
    """Compute performance statistics for a single horizon."""
    returns = _extract_returns(signals, horizon)
    if not returns:
        return {"n": 0, "status": "no_data"}
    stats = _stats(returns)
    stats["status"] = "ok"
    return stats


def compute_ranking_by_horizon(signals: list[dict], horizon: str) -> dict:
    """Compute ranking quality (Spearman) for a single horizon."""
    scores, returns = _extract_score_return_pairs(signals, horizon)
    if len(scores) < 10:
        return {"n": len(scores), "status": "insufficient_sample"}
    rho = _spearman(scores, returns)
    return {
        "n": len(scores),
        "status": "ok",
        "spearman_score_return": round(rho, 4) if rho is not None else None,
    }


def compute_volume_ranking_by_horizon(signals: list[dict], horizon: str) -> dict:
    """Compute ranking quality using volume_ratio as the scoring function."""
    pairs = []
    for sig in signals:
        outcomes = sig.get("outcomes") or {}
        h = outcomes.get(horizon)
        if h and h.get("net_return") is not None:
            pairs.append((_volume_ratio(sig), float(h["net_return"])))
    if len(pairs) < 10:
        return {"n": len(pairs), "status": "insufficient_sample"}
    vols = [p[0] for p in pairs]
    rets = [p[1] for p in pairs]
    rho = _spearman(vols, rets)
    return {
        "n": len(pairs),
        "status": "ok",
        "spearman_volume_return": round(rho, 4) if rho is not None else None,
    }


def compute_horizon_decay(signals: list[dict]) -> dict:
    """Analyze how signal performance decays across horizons.

    Computes cumulative return at each horizon and the incremental
    return between consecutive horizons.
    """
    horizon_means = {}
    for h in HORIZONS:
        returns = _extract_returns(signals, h)
        if returns:
            horizon_means[h] = sum(returns) / len(returns)

    if len(horizon_means) < 2:
        return {"status": "insufficient_data"}

    # Incremental returns between horizons
    increments = {}
    prev_h = None
    prev_mean = None
    for h in HORIZONS:
        if h in horizon_means:
            if prev_mean is not None:
                increments[f"{prev_h}->{h}"] = round(horizon_means[h] - prev_mean, 6)
            prev_h = h
            prev_mean = horizon_means[h]

    # Find peak horizon
    best_h = max(horizon_means, key=horizon_means.get)
    worst_h = min(horizon_means, key=horizon_means.get)

    return {
        "status": "ok",
        "horizon_means": {k: round(v, 6) for k, v in horizon_means.items()},
        "increments": increments,
        "best_horizon": best_h,
        "worst_horizon": worst_h,
        "best_mean": round(horizon_means[best_h], 6),
        "worst_mean": round(horizon_means[worst_h], 6),
    }


def run_horizon_analysis(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> dict[str, Any]:
    """Run full multi-horizon comparison analysis.

    Returns:
        Structured analysis with per-horizon stats, ranking quality,
        volume ranking, and decay analysis.
    """
    signals = load_replay_signals(reports_root=reports_root)
    starting = _filter_starting(signals)

    if len(starting) < 10:
        return {
            "schema_version": HORIZON_SCHEMA_VERSION,
            "status": "no_data" if not starting else "insufficient_sample",
            "n_signals": len(starting),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    # Per-horizon analysis
    per_horizon: dict[str, Any] = {}
    for h in HORIZONS:
        per_horizon[h] = {
            "returns": compute_horizon_stats(starting, h),
            "ranking_score": compute_ranking_by_horizon(starting, h),
            "ranking_volume": compute_volume_ranking_by_horizon(starting, h),
        }

    # Decay analysis
    decay = compute_horizon_decay(starting)

    # Determine optimal horizon (by mean return, considering significance)
    optimal = _determine_optimal_horizon(per_horizon)

    result = {
        "schema_version": HORIZON_SCHEMA_VERSION,
        "status": "ok",
        "n_signals": len(starting),
        "horizons_analyzed": HORIZONS,
        "per_horizon": per_horizon,
        "decay": decay,
        "optimal": optimal,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    # Deterministic hash
    hash_payload = {k: v for k, v in result.items() if k != "generated_at"}
    result["horizon_sha256"] = _sha256_payload(hash_payload)

    return result


def _determine_optimal_horizon(per_horizon: dict) -> dict:
    """Determine which horizon shows the best risk-adjusted performance."""
    candidates = []
    for h, data in per_horizon.items():
        ret_stats = data.get("returns", {})
        if ret_stats.get("status") != "ok":
            continue
        mean = ret_stats.get("mean", 0)
        std = ret_stats.get("std", 1)
        n = ret_stats.get("n", 0)
        # Sharpe-like ratio (mean/std * sqrt(n) for significance weighting)
        sharpe = mean / std if std > 0 else 0
        candidates.append({
            "horizon": h,
            "mean": mean,
            "std": std,
            "sharpe_ratio": round(sharpe, 4),
            "positive_ratio": ret_stats.get("positive_ratio", 0),
            "volume_rho": data.get("ranking_volume", {}).get("spearman_volume_return"),
        })

    if not candidates:
        return {"status": "no_data"}

    # Best by Sharpe ratio
    best_sharpe = max(candidates, key=lambda c: c["sharpe_ratio"])
    # Best by volume ranking
    best_vol = max(
        [c for c in candidates if c.get("volume_rho") is not None],
        key=lambda c: c["volume_rho"],
        default=None,
    )

    return {
        "status": "ok",
        "best_sharpe": best_sharpe,
        "best_volume_ranking": best_vol,
        "all_candidates": candidates,
    }


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def generate_horizon_markdown(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> str:
    """Generate a human-readable markdown report of horizon analysis."""
    result = run_horizon_analysis(reports_root=reports_root)

    if result.get("status") in ("no_data", "insufficient_sample"):
        return (
            "# Crypto 雷达 v1 多持有期对比\n\n"
            f"状态：{result.get('status')}（样本量 {result.get('n_signals', 0)}）\n\n"
            "需要至少 10 个有效信号才能进行持有期分析。\n"
        )

    now = datetime.now(timezone.utc).isoformat()
    n = result["n_signals"]

    lines: list[str] = []
    lines.append("# Crypto 雷达 v1 多持有期对比")
    lines.append("")
    lines.append(f"生成时间：{now}")
    lines.append(f"样本量：{n} starting signals")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Summary table
    lines.append("## 各持有期表现总览")
    lines.append("")
    lines.append("| 持有期 | 均值 | 中位数 | 正收益比 | 95% CI | Sharpe |")
    lines.append("|--------|------|--------|----------|--------|--------|")
    for h in HORIZONS:
        data = result["per_horizon"].get(h, {})
        ret = data.get("returns", {})
        if ret.get("status") != "ok":
            lines.append(f"| {h} | N/A | N/A | N/A | N/A | N/A |")
            continue
        mean = ret.get("mean", 0)
        median = ret.get("median", 0)
        pos_ratio = ret.get("positive_ratio", 0)
        ci_lo = ret.get("ci_95_lower", 0)
        ci_hi = ret.get("ci_95_upper", 0)
        std = ret.get("std", 1)
        sharpe = mean / std if std > 0 else 0
        lines.append(
            f"| {h} | {mean*100:.2f}% | {median*100:.2f}% | "
            f"{pos_ratio*100:.1f}% | [{ci_lo*100:.2f}%, {ci_hi*100:.2f}%] | "
            f"{sharpe:.3f} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Ranking quality by horizon
    lines.append("## 排名质量（Spearman 相关）")
    lines.append("")
    lines.append("| 持有期 | ρ(总分, 收益) | ρ(放量比, 收益) |")
    lines.append("|--------|---------------|-----------------|")
    for h in HORIZONS:
        data = result["per_horizon"].get(h, {})
        score_rho = data.get("ranking_score", {}).get("spearman_score_return")
        vol_rho = data.get("ranking_volume", {}).get("spearman_volume_return")
        score_str = f"{score_rho:.4f}" if score_rho is not None else "N/A"
        vol_str = f"{vol_rho:.4f}" if vol_rho is not None else "N/A"
        lines.append(f"| {h} | {score_str} | {vol_str} |")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Decay analysis
    decay = result.get("decay", {})
    if decay.get("status") == "ok":
        lines.append("## 收益衰减分析")
        lines.append("")
        lines.append("各持有期累积均值：")
        lines.append("")
        for h, mean in decay.get("horizon_means", {}).items():
            lines.append(f"- {h}：{mean*100:.3f}%")
        lines.append("")
        lines.append("增量收益（相邻持有期之差）：")
        lines.append("")
        for pair, inc in decay.get("increments", {}).items():
            direction = "↑" if inc > 0 else "↓"
            lines.append(f"- {pair}：{inc*100:.3f}% {direction}")
        lines.append("")
        lines.append(f"最佳持有期：{decay.get('best_horizon')}（{decay.get('best_mean', 0)*100:.3f}%）")
        lines.append(f"最差持有期：{decay.get('worst_horizon')}（{decay.get('worst_mean', 0)*100:.3f}%）")
        lines.append("")
        lines.append("---")
        lines.append("")

    # Optimal horizon
    optimal = result.get("optimal", {})
    if optimal.get("status") == "ok":
        lines.append("## 最优持有期判定")
        lines.append("")
        best_s = optimal.get("best_sharpe", {})
        lines.append(f"按 Sharpe 比：{best_s.get('horizon')}（Sharpe={best_s.get('sharpe_ratio', 0):.4f}）")
        best_v = optimal.get("best_volume_ranking")
        if best_v:
            lines.append(f"按放量比排名质量：{best_v.get('horizon')}（ρ_vol={best_v.get('volume_rho', 0):.4f}）")
        lines.append("")

        # Interpretation
        lines.append("解读：")
        lines.append("")
        if best_s.get("horizon") != "T+24h":
            lines.append(
                f"- T+24h 并非最优持有期；{best_s.get('horizon')} 的风险调整收益更佳。"
            )
        else:
            lines.append("- T+24h 确认为最优持有期（风险调整意义下）。")
        if best_v and best_v.get("horizon") != best_s.get("horizon"):
            lines.append(
                f"- 注意：放量比在 {best_v.get('horizon')} 排名质量最高，"
                f"与 Sharpe 最优（{best_s.get('horizon')}）不一致，"
                "说明不同指标对'最优'的定义不同。"
            )
        lines.append("")
        lines.append("---")
        lines.append("")

    # Disclaimer
    lines.append("*本分析为描述性研究，不构成持有期选择或交易建议。*")
    lines.append("")
    lines.append(f"*校验哈希：{result.get('horizon_sha256', '?')[:16]}*")
    lines.append("")

    return "\n".join(lines)
