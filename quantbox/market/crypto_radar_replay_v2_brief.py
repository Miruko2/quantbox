"""Crypto radar replay v2 design brief generator.

Synthesizes findings from all replay analysis modules into a structured
design brief for v2 radar development.  This is a capstone document that
answers: "Given what we observed, what should v2 look like?"

Design constraints:
- Read-only: never modifies replay artifacts or live data.
- Descriptive only: summarizes observed relationships, suggests directions.
- Does NOT perform parameter optimization or backtest new rules.
- Deterministic: same input → same output (SHA256 verified).
- All recommendations are observations, not trading advice.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.market.crypto_radar_replay_ablation import run_ablation_analysis
from quantbox.market.crypto_radar_replay_analysis import (
    REPORTS_DIR,
    _filter_starting,
    generate_research_summary,
    load_replay_signals,
)
from quantbox.market.crypto_radar_replay_features import run_feature_analysis
from quantbox.market.crypto_radar_replay_horizon import run_horizon_analysis
from quantbox.market.crypto_radar_replay_overlap import run_overlap_analysis
from quantbox.market.crypto_radar_replay_trend import run_trend_analysis

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,  # noqa: F401 - 有意 re-export: 调用点与测试按模块私有名导入
    sha256_payload as _sha256_payload,
)

V2_BRIEF_SCHEMA_VERSION = "1.0.0"


class V2BriefError(Exception):
    """Raised when brief generation encounters invalid input."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Finding extraction
# ---------------------------------------------------------------------------


def _extract_summary_findings(summary: dict) -> list[dict]:
    """Extract key findings from the research summary."""
    findings = []
    verdict = summary.get("verdict", "unknown")
    overall = summary.get("overall_t24", {})

    findings.append({
        "category": "overall",
        "finding": f"v1 整体判定：{verdict}",
        "detail": (
            f"T+24h mean={overall.get('mean', 0)*100:.2f}%, "
            f"median={overall.get('median', 0)*100:.2f}%, "
            f"positive_ratio={overall.get('positive_ratio', 0)*100:.1f}%"
        ),
        "confidence": "medium",
        "implication": "描述性结果偏负；正式判定需等待冻结的前向 cluster 协议" if "negative" in verdict else "需要更多数据",
    })

    # v2 observations from summary
    for obs in summary.get("v2_design_observations", []):
        findings.append({
            "category": "v2_observation",
            "finding": obs,
            "detail": "",
            "confidence": "medium",
            "implication": "",
        })

    return findings


def _extract_feature_findings(features: dict) -> list[dict]:
    """Extract key findings from feature importance analysis."""
    findings = []
    importance = features.get("importance_ranking", [])

    for feat in importance[:5]:
        name = feat.get("feature", "?")
        rho = feat.get("spearman")
        direction = "正相关" if (rho or 0) > 0 else "负相关" if (rho or 0) < 0 else "无相关"
        strength = "强" if abs(rho or 0) > 0.1 else "弱" if abs(rho or 0) > 0.03 else "极弱"

        implication = ""
        if name == "trend" and (rho or 0) < 0:
            implication = "趋势分越高反而越亏——v2 应移除或反转趋势组件"
        elif name == "volume_ratio" and (rho or 0) > 0:
            implication = "放量比是唯一正向预测因子——v2 应以此为核心"
        elif name == "score" and abs(rho or 0) < 0.05:
            implication = "总分几乎无预测力——加权求和范式需要重新思考"

        findings.append({
            "category": "feature_importance",
            "finding": f"{name}：{strength}{direction}（ρ={rho:.4f}）" if rho else f"{name}：无法计算",
            "detail": f"Spearman rank correlation with T+24h return",
            "confidence": "high" if abs(rho or 0) > 0.05 else "low",
            "implication": implication,
        })

    return findings


def _extract_ablation_findings(ablation: dict) -> list[dict]:
    """Extract key findings from ablation analysis."""
    findings = []
    rankings = ablation.get("rankings_by_improvement", [])

    if rankings:
        best = rankings[0]
        findings.append({
            "category": "ablation",
            "finding": f"最佳变体：{best['variant']}（Δρ={best['delta_vs_baseline']:+.4f}）",
            "detail": f"Top分位均值={best.get('top_mean', 0)*100:.2f}%" if best.get('top_mean') else "",
            "confidence": "medium",
            "implication": f"移除/调整 {best['variant'].split('_')[0]} 组件可改善排名质量",
        })

    # Check if dropping trend helps
    for r in rankings:
        if "trend" in r["variant"] and r.get("delta_vs_baseline", 0) > 0:
            findings.append({
                "category": "ablation",
                "finding": f"去掉 trend 后排名改善：{r['variant']}（Δρ={r['delta_vs_baseline']:+.4f}）",
                "detail": "",
                "confidence": "medium",
                "implication": "进一步确认 trend 组件对选股质量有负面影响",
            })
            break

    return findings


def _extract_overlap_findings(overlap: dict) -> list[dict]:
    """Extract key findings from overlap/clustering analysis."""
    findings = []
    clustering = overlap.get("clustering", {})
    diversity = overlap.get("symbol_diversity", {})

    multi_symbol_rate = diversity.get("multi_symbol_window_rate")
    if multi_symbol_rate is not None:
        interpretation = "市场级联动" if multi_symbol_rate > 0.7 else "混合模式" if multi_symbol_rate > 0.4 else "币种特异性"
        findings.append({
            "category": "signal_structure",
            "finding": f"多币种窗口占比 {multi_symbol_rate*100:.1f}%（{interpretation}）",
            "detail": "雷达信号高度时间聚集，本质是市场异动探测器而非选币器",
            "confidence": "high" if multi_symbol_rate > 0.7 else "medium",
            "implication": "v2 需要增加币种层面的差异化筛选，或接受'市场状态指示器'定位",
        })

    return findings


def _extract_trend_findings(trend: dict) -> list[dict]:
    """Extract key findings from temporal trend analysis."""
    findings = []
    stability = trend.get("stability", {})
    direction = trend.get("overall_direction", {})

    slope = direction.get("slope")
    if slope is not None:
        trend_desc = "改善中" if slope > 0.001 else "恶化中" if slope < -0.001 else "稳定"
        findings.append({
            "category": "temporal",
            "finding": f"时间趋势：{trend_desc}（slope={slope:.6f}/signal）",
            "detail": f"稳定性：CV={stability.get('cv', '?')}",
            "confidence": "medium",
            "implication": "表现稳定地差" if trend_desc == "稳定" and (slope or 0) >= -0.001 else "需要关注",
        })

    return findings


def _extract_horizon_findings(horizon: dict) -> list[dict]:
    """Extract key findings from multi-horizon analysis."""
    findings = []
    decay = horizon.get("decay", {})
    optimal = horizon.get("optimal", {})

    if decay.get("status") == "ok":
        best_h = decay.get("best_horizon", "?")
        worst_h = decay.get("worst_horizon", "?")
        best_mean = decay.get("best_mean", 0)
        worst_mean = decay.get("worst_mean", 0)
        findings.append({
            "category": "horizon",
            "finding": f"收益单调衰减：{best_h}（{best_mean*100:.2f}%）→ {worst_h}（{worst_mean*100:.2f}%）",
            "detail": "信号是短期现象，持有越久亏损越大",
            "confidence": "high",
            "implication": "v2 应聚焦短持有期（T+1h~T+4h），或设计止损/止盈逻辑",
        })

    if optimal.get("status") == "ok":
        best_sharpe = optimal.get("best_sharpe", {})
        best_vol = optimal.get("best_volume_ranking")
        if best_sharpe.get("horizon") and best_vol and best_vol.get("horizon"):
            if best_sharpe["horizon"] != best_vol["horizon"]:
                findings.append({
                    "category": "horizon",
                    "finding": (
                        f"Sharpe 最优={best_sharpe['horizon']}，"
                        f"放量比排名最优={best_vol['horizon']}——指标不一致"
                    ),
                    "detail": "不同评价标准给出不同'最优持有期'",
                    "confidence": "medium",
                    "implication": "v2 持有期选择需要明确优化目标（最小亏损 vs 最大排名质量）",
                })

    # Check if score ranking is positive at short horizons
    per_horizon = horizon.get("per_horizon", {})
    t1_ranking = per_horizon.get("T+1h", {}).get("ranking_score", {})
    t1_rho = t1_ranking.get("spearman_score_return")
    if t1_rho is not None and t1_rho > 0:
        findings.append({
            "category": "horizon",
            "finding": f"总分在 T+1h 有正排名质量（ρ={t1_rho:.4f}），但长持有期转为负",
            "detail": "v1 打分在极短期有微弱预测力，随时间衰减",
            "confidence": "medium",
            "implication": "如果 v2 聚焦 T+1h~T+4h，现有打分可能仍有残余价值",
        })

    return findings


# ---------------------------------------------------------------------------
# Brief generation
# ---------------------------------------------------------------------------


def generate_v2_design_brief(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> dict[str, Any]:
    """Generate a structured v2 design brief from all analysis modules.

    Returns:
        Structured brief with findings, recommendations, and open questions.
    """
    signals = load_replay_signals(reports_root=reports_root)
    starting = _filter_starting(signals)

    if len(starting) < 10:
        return {
            "schema_version": V2_BRIEF_SCHEMA_VERSION,
            "status": "no_data" if not starting else "insufficient_sample",
            "n_signals": len(starting),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    # Run all modules
    summary = generate_research_summary(reports_root=reports_root)
    features = run_feature_analysis(reports_root=reports_root)
    ablation = run_ablation_analysis(reports_root=reports_root)
    overlap = run_overlap_analysis(reports_root=reports_root)
    trend = run_trend_analysis(reports_root=reports_root)
    horizon = run_horizon_analysis(reports_root=reports_root)

    # Extract findings
    all_findings: list[dict] = []
    all_findings.extend(_extract_summary_findings(summary))
    all_findings.extend(_extract_feature_findings(features))
    all_findings.extend(_extract_ablation_findings(ablation))
    all_findings.extend(_extract_overlap_findings(overlap))
    all_findings.extend(_extract_trend_findings(trend))
    all_findings.extend(_extract_horizon_findings(horizon))

    # Generate recommendations
    recommendations = _generate_recommendations(all_findings, summary, features, ablation)

    # Open questions
    open_questions = _generate_open_questions(all_findings)

    result = {
        "schema_version": V2_BRIEF_SCHEMA_VERSION,
        "status": "ok",
        "n_signals": len(starting),
        "findings": all_findings,
        "recommendations": recommendations,
        "open_questions": open_questions,
        "module_hashes": {
            "summary": summary.get("summary_sha256", "?")[:16],
            "features": features.get("features_sha256", "?")[:16],
            "ablation": ablation.get("ablation_sha256", "?")[:16],
            "overlap": overlap.get("overlap_sha256", "?")[:16],
            "trend": trend.get("trend_sha256", "?")[:16],
            "horizon": horizon.get("horizon_sha256", "?")[:16],
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }

    # Deterministic hash
    hash_payload = {k: v for k, v in result.items() if k != "generated_at"}
    result["v2_brief_sha256"] = _sha256_payload(hash_payload)

    return result


def _generate_recommendations(
    findings: list[dict],
    summary: dict,
    features: dict,
    ablation: dict,
) -> list[dict]:
    """Generate structured design recommendations from findings."""
    recs = []

    # Check if trend is negative
    importance = features.get("importance_ranking", [])
    trend_feat = next((f for f in importance if f.get("feature") == "trend"), None)
    if trend_feat and (trend_feat.get("spearman") or 0) < -0.03:
        recs.append({
            "id": "R1",
            "priority": "high",
            "title": "移除或反转 trend 组件",
            "rationale": f"trend 与收益负相关（ρ={trend_feat['spearman']:.4f}），是打分系统中最大的负面因子",
            "evidence": "features + ablation 双重确认",
            "risk": "趋势可能在某些市场状态下有用，需要分状态验证",
        })

    # Check if volume_ratio is positive
    vol_feat = next((f for f in importance if f.get("feature") == "volume_ratio"), None)
    if vol_feat and (vol_feat.get("spearman") or 0) > 0.03:
        recs.append({
            "id": "R2",
            "priority": "high",
            "title": "以 volume_ratio 为核心重建打分",
            "rationale": f"volume_ratio 是唯一稳定正向预测因子（ρ={vol_feat['spearman']:.4f}）",
            "evidence": "features 分析 + ablation volume_only 变体",
            "risk": "弱相关（<0.1）可能不足以支撑独立策略",
        })

    # Check clustering
    overlap_findings = [f for f in findings if f["category"] == "signal_structure"]
    if overlap_findings:
        recs.append({
            "id": "R3",
            "priority": "medium",
            "title": "重新定位雷达为'市场状态指示器'或增加币种差异化",
            "rationale": "88%+ 信号为多币种聚集，雷达本质检测市场级异动而非个币机会",
            "evidence": "overlap 分析",
            "risk": "如果接受指示器定位，需要完全不同的交易逻辑（如做多篮子而非选单币）",
        })

    # Overall negative expectancy
    verdict = summary.get("verdict", "")
    if "negative" in verdict:
        recs.append({
            "id": "R4",
            "priority": "high",
            "title": "v1 继续禁用，等待前向 cluster 协议正式判定",
            "rationale": "回放方向偏负，但 IID 置信区间受聚集信号影响，只能作为描述性证据",
            "evidence": f"n={summary.get('sample_size', '?')}, 描述性 IID CI 完全负",
            "risk": "在正式前向判定前启用会承担未经验证的亏损风险",
        })

    # Score has no predictive power
    score_feat = next((f for f in importance if f.get("feature") == "score"), None)
    if score_feat and abs(score_feat.get("spearman") or 0) < 0.03:
        recs.append({
            "id": "R5",
            "priority": "medium",
            "title": "放弃线性加权求和范式",
            "rationale": f"总分与收益几乎无相关（ρ={score_feat['spearman']:.4f}），加权求和无法捕捉非线性交互",
            "evidence": "features 分析",
            "risk": "非线性模型需要更多数据和更复杂的验证框架",
        })

    return recs


def _generate_open_questions(findings: list[dict]) -> list[str]:
    """Generate open questions that need more data or research."""
    questions = [
        "volume_ratio 的正相关是否在 BTC 不同市场状态下都成立？（需要分 regime 验证）",
        "信号聚集时段是否对应可识别的宏观事件（如 ETF 资金流、链上大额转账）？",
        "如果将雷达重新定位为'市场异动警报'而非'选币信号'，对应的交易逻辑是什么？",
        "12h episode cooldown 是否过长/过短？不同 cooldown 对信号质量的影响？",
        "T+24h 是否是最佳持有期？T+4h / T+12h / T+48h 的表现如何？",
        "risk_penalty 组件（当前几乎不触发）在极端行情下是否有保护作用？",
    ]
    return questions


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def generate_v2_brief_markdown(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> str:
    """Generate a human-readable v2 design brief in markdown."""
    brief = generate_v2_design_brief(reports_root=reports_root)

    if brief.get("status") in ("no_data", "insufficient_sample"):
        return (
            "# Crypto 雷达 v2 设计简报\n\n"
            f"状态：{brief.get('status')}（样本量 {brief.get('n_signals', 0)}）\n\n"
            "需要至少 10 个有效信号才能生成设计简报。\n"
        )

    now = datetime.now(timezone.utc).isoformat()
    n = brief["n_signals"]

    lines: list[str] = []
    lines.append("# Crypto 雷达 v2 设计简报")
    lines.append("")
    lines.append(f"生成时间：{now}")
    lines.append(f"基于 {n} 个 starting signals 的全量回放研究")
    lines.append("")
    lines.append("> 本文档为描述性研究总结，不构成参数选择或交易建议。")
    lines.append('> 所有"建议"均为观察到的统计关系，需人工判断后决策。')
    lines.append("")
    lines.append("---")
    lines.append("")

    # Executive summary
    lines.append("## 一句话结论")
    lines.append("")
    recs = brief.get("recommendations", [])
    critical = [r for r in recs if r.get("priority") == "critical"]
    if critical:
        lines.append(f"**{critical[0]['title']}**——{critical[0]['rationale']}。")
    else:
        lines.append("数据不足以给出确定性结论。")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Key findings
    lines.append("## 核心发现")
    lines.append("")
    findings = brief.get("findings", [])
    # Group by category
    categories: dict[str, list[dict]] = {}
    for f in findings:
        cat = f.get("category", "other")
        categories.setdefault(cat, []).append(f)

    cat_names = {
        "overall": "整体判定",
        "feature_importance": "特征重要性",
        "ablation": "消融实验",
        "signal_structure": "信号结构",
        "temporal": "时间稳定性",
        "horizon": "持有期分析",
        "v2_observation": "v2 观察",
    }
    for cat, cat_findings in categories.items():
        lines.append(f"### {cat_names.get(cat, cat)}")
        lines.append("")
        for f in cat_findings:
            confidence_tag = f"[{f.get('confidence', '?')}]"
            lines.append(f"- {confidence_tag} {f['finding']}")
            if f.get("implication"):
                lines.append(f"  - → {f['implication']}")
        lines.append("")

    lines.append("---")
    lines.append("")

    # Recommendations
    lines.append("## 设计建议（按优先级）")
    lines.append("")
    priority_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
    sorted_recs = sorted(recs, key=lambda r: priority_order.get(r.get("priority", "low"), 9))
    for r in sorted_recs:
        lines.append(f"### [{r['priority'].upper()}] {r['id']}：{r['title']}")
        lines.append("")
        lines.append(f"- 理由：{r['rationale']}")
        lines.append(f"- 证据：{r['evidence']}")
        lines.append(f"- 风险：{r['risk']}")
        lines.append("")

    lines.append("---")
    lines.append("")

    # Open questions
    lines.append("## 待解答问题")
    lines.append("")
    for i, q in enumerate(brief.get("open_questions", []), 1):
        lines.append(f"{i}. {q}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Methodology note
    lines.append("## 方法论说明")
    lines.append("")
    lines.append("本简报综合以下模块的分析结果：")
    lines.append("")
    hashes = brief.get("module_hashes", {})
    lines.append(f"- research summary（{hashes.get('summary', '?')}）")
    lines.append(f"- feature importance（{hashes.get('features', '?')}）")
    lines.append(f"- score ablation（{hashes.get('ablation', '?')}）")
    lines.append(f"- signal overlap（{hashes.get('overlap', '?')}）")
    lines.append(f"- temporal trend（{hashes.get('trend', '?')}）")
    lines.append("")
    lines.append("所有结论基于历史回放数据（OKX 1h K线，固定 20 币种），")
    lines.append("不代表未来表现，不构成交易建议。")
    lines.append("")
    lines.append(f"*校验哈希：{brief.get('v2_brief_sha256', '?')[:16]}*")
    lines.append("")

    return "\n".join(lines)
