"""Crypto radar replay full research report orchestrator.

Combines all replay analysis modules into a single comprehensive document:
- Return analysis (5-dimensional breakdown)
- Risk/drawdown metrics
- Temporal trend
- Research summary with significance classification

This is the "one command" capstone for replay research output.

Constraints:
- Read-only: never modifies replay artifacts or live data.
- Descriptive only: no parameter search, no trade recommendations.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.market.crypto_radar_replay_ablation import (
    generate_ablation_markdown,
    run_ablation_analysis,
)
from quantbox.market.crypto_radar_replay_analysis import (
    REPORTS_DIR,
    generate_markdown_report,
    generate_research_summary,
    run_analysis,
)
from quantbox.market.crypto_radar_replay_drawdown import (
    generate_drawdown_markdown,
    run_drawdown_analysis,
)
from quantbox.market.crypto_radar_replay_features import (
    generate_features_markdown,
    run_feature_analysis,
)
from quantbox.market.crypto_radar_replay_horizon import (
    generate_horizon_markdown,
    run_horizon_analysis,
)
from quantbox.market.crypto_radar_replay_trend import (
    generate_trend_markdown,
    run_trend_analysis,
)


def generate_full_report(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> str:
    """Generate a comprehensive research report combining all analysis modules.

    Sections:
    1. Executive summary (from research summary)
    2. Return analysis (5-dimensional breakdown)
    3. Risk/drawdown analysis
    4. Temporal trend analysis
    5. Methodology & caveats
    """
    # Check if we have data at all
    summary = generate_research_summary(reports_root=reports_root)
    if summary.get("status") == "no_data":
        return "# Crypto 雷达 v1 回放综合研究报告\n\n无可用回放数据。\n"

    now = datetime.now(timezone.utc).isoformat()
    n = summary.get("sample_size", 0)
    episodes = summary.get("episode_starts", 0)
    verdict = summary.get("verdict", "unknown")

    lines: list[str] = []

    # Title
    lines.append("# Crypto 雷达 v1 回放综合研究报告")
    lines.append("")
    lines.append(f"生成时间：{now}")
    lines.append(f"样本量：{n} starting signals，{episodes} independent episodes")
    lines.append(f"数据来源：OKX 1h K线历史回放，固定 20 币种")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 1: Executive summary
    lines.append("## 1. 执行摘要")
    lines.append("")
    verdict_map = {
        "descriptive_negative_direction": "描述性结果偏负（IID 置信区间不构成正式结论）",
        "descriptive_positive_direction": "描述性结果偏正（IID 置信区间不构成正式结论）",
        "inconclusive_overall": "尚不确定（CI 包含零）",
    }
    overall = summary.get("overall_t24", {})
    lines.append(f"**结论：{verdict_map.get(verdict, verdict)}**")
    lines.append("")
    lines.append(
        f"T+24h 净收益：mean={overall.get('mean', 0)*100:.2f}%，"
        f"median={overall.get('median', 0)*100:.2f}%，"
        f"正收益比={overall.get('positive_ratio', 0)*100:.1f}%"
    )
    ci = overall.get("ci_95", [0, 0])
    lines.append(f"95% CI：[{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]")
    lines.append("")

    # Key findings
    pos = summary.get("descriptive_positive_conditions", [])
    neg = summary.get("descriptive_negative_conditions", [])
    lines.append(f"描述性偏正条件：{len(pos)} 个 | 描述性偏负条件：{len(neg)} 个")
    lines.append("")

    # v2 observations
    obs = summary.get("v2_design_observations", [])
    if obs:
        lines.append("v2 设计方向观察：")
        lines.append("")
        for o in obs:
            lines.append(f"- {o}")
        lines.append("")

    lines.append("---")
    lines.append("")

    # Section 2: Return analysis (use existing markdown report)
    lines.append("## 2. 收益分解分析")
    lines.append("")
    return_md = generate_markdown_report(reports_root=reports_root)
    # Strip the title from the sub-report since we have our own
    return_lines = return_md.split("\n")
    # Skip the first title line and blank line
    start_idx = 0
    for i, l in enumerate(return_lines):
        if l.startswith("## "):
            start_idx = i + 1
            break
    # Demote ### to #### for nesting
    for l in return_lines[start_idx:]:
        if l.startswith("### "):
            lines.append("###" + l[3:])
        else:
            lines.append(l)
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 3: Risk/drawdown
    lines.append("## 3. 风险与回撤")
    lines.append("")
    drawdown_md = generate_drawdown_markdown(reports_root=reports_root)
    dd_lines = drawdown_md.split("\n")
    start_idx = 0
    for i, l in enumerate(dd_lines):
        if l.startswith("## "):
            start_idx = i + 1
            break
    for l in dd_lines[start_idx:]:
        if l.startswith("### "):
            lines.append("###" + l[3:])
        else:
            lines.append(l)
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 4: Temporal trend
    lines.append("## 4. 时间趋势")
    lines.append("")
    trend_md = generate_trend_markdown(reports_root=reports_root)
    trend_lines = trend_md.split("\n")
    start_idx = 0
    for i, l in enumerate(trend_lines):
        if l.startswith("## "):
            start_idx = i + 1
            break
    for l in trend_lines[start_idx:]:
        if l.startswith("### "):
            lines.append("###" + l[3:])
        else:
            lines.append(l)
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 5: Feature importance
    lines.append("## 5. 特征重要性")
    lines.append("")
    features_md = generate_features_markdown(reports_root=reports_root)
    feat_lines = features_md.split("\n")
    start_idx = 0
    for i, l in enumerate(feat_lines):
        if l.startswith("## "):
            start_idx = i + 1
            break
    for l in feat_lines[start_idx:]:
        if l.startswith("### "):
            lines.append("###" + l[3:])
        elif l.startswith("#### "):
            lines.append("####" + l[4:])
        else:
            lines.append(l)
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 6: Score ablation
    lines.append("## 6. 分数消融分析")
    lines.append("")
    ablation_md = generate_ablation_markdown(reports_root=reports_root)
    abl_lines = ablation_md.split("\n")
    start_idx = 0
    for i, l in enumerate(abl_lines):
        if l.startswith("## "):
            start_idx = i + 1
            break
    for l in abl_lines[start_idx:]:
        if l.startswith("### "):
            lines.append("###" + l[3:])
        else:
            lines.append(l)
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 7: Multi-horizon comparison
    lines.append("## 7. 多持有期对比")
    lines.append("")
    horizon_md = generate_horizon_markdown(reports_root=reports_root)
    hor_lines = horizon_md.split("\n")
    start_idx = 0
    for i, l in enumerate(hor_lines):
        if l.startswith("## "):
            start_idx = i + 1
            break
    for l in hor_lines[start_idx:]:
        if l.startswith("### "):
            lines.append("###" + l[3:])
        else:
            lines.append(l)
    lines.append("")
    lines.append("---")
    lines.append("")

    # Section 8: Methodology
    lines.append("## 8. 方法论与局限")
    lines.append("")
    lines.append("- 历史回放使用固定 20 币种列表，非实时动态 universe")
    lines.append("- 无历史 funding rate / open interest 数据（偏保守）")
    lines.append("- 入场规则：signal bar close 后下一根 K 线开盘价，20bps 往返成本")
    lines.append("- 12h episode cooldown 与实时雷达一致")
    lines.append("- 多重比较未校正（各桶 CI 独立计算）")
    lines.append("- 回撤按信号序号计算，非按日历时间")
    lines.append("- 趋势判断基于线性回归，不捕捉非线性变化")
    lines.append("- 本报告不构成交易建议，不替代实时前向积累的正式判定")
    lines.append("")

    # Footer with hashes
    lines.append("---")
    lines.append("")
    lines.append("*校验哈希：*")
    lines.append(f"- summary: {summary.get('summary_sha256', '?')[:16]}")

    dd_result = run_drawdown_analysis(reports_root=reports_root)
    lines.append(f"- drawdown: {dd_result.get('drawdown_sha256', '?')[:16]}")

    trend_result = run_trend_analysis(reports_root=reports_root)
    lines.append(f"- trend: {trend_result.get('trend_sha256', '?')[:16]}")

    analysis = run_analysis(reports_root=reports_root)
    lines.append(f"- analysis: {analysis.get('analysis_sha256', '?')[:16]}")

    feat_result = run_feature_analysis(reports_root=reports_root)
    lines.append(f"- features: {feat_result.get('features_sha256', '?')[:16]}")

    abl_result = run_ablation_analysis(reports_root=reports_root)
    lines.append(f"- ablation: {abl_result.get('ablation_sha256', '?')[:16]}")

    hor_result = run_horizon_analysis(reports_root=reports_root)
    lines.append(f"- horizon: {hor_result.get('horizon_sha256', '?')[:16]}")

    return "\n".join(lines)
