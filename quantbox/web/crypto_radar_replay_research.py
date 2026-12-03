"""Dashboard API: crypto radar replay research summary.

Exposes a lightweight research summary for the web dashboard.
Read-only, fail-closed. Does not recompute on every request —
reads cached replay data and returns structured summary.

Endpoint: GET /api/crypto-radar-replay-research
"""

from __future__ import annotations

from typing import Any

from quantbox.paths import REPORTS_DIR


def crypto_radar_replay_research_status() -> dict[str, Any]:
    """Return replay research summary for dashboard display.

    Fail-closed: returns degraded status on any error.
    """
    try:
        from quantbox.market.crypto_radar_replay_analysis import (
            generate_research_summary,
        )
        from quantbox.market.crypto_radar_replay_drawdown import run_drawdown_analysis
        from quantbox.market.crypto_radar_replay_features import run_feature_analysis
        from quantbox.market.crypto_radar_replay_trend import run_trend_analysis

        summary = generate_research_summary(reports_root=REPORTS_DIR)
        if summary.get("status") == "no_data":
            return {
                "status": "no_data",
                "message": "No replay data available on this server.",
            }

        # Lightweight subset for dashboard
        overall = summary.get("overall_t24", {})
        drawdown = run_drawdown_analysis(reports_root=REPORTS_DIR)
        trend = run_trend_analysis(reports_root=REPORTS_DIR)
        features = run_feature_analysis(reports_root=REPORTS_DIR)

        # Top 3 features by importance
        ranking = features.get("importance_ranking", [])
        top_features = [
            {"feature": r["feature"], "spearman": r["spearman"]}
            for r in ranking[:3]
        ]

        return {
            "status": "ok",
            "verdict": summary.get("verdict"),
            "sample_size": summary.get("sample_size"),
            "episode_starts": summary.get("episode_starts"),
            "overall_t24": {
                "mean": overall.get("mean"),
                "median": overall.get("median"),
                "positive_ratio": overall.get("positive_ratio"),
                "ci_95": overall.get("ci_95"),
                "iid_interval_direction": overall.get("iid_interval_direction"),
            },
            "descriptive_positive_conditions": len(
                summary.get("descriptive_positive_conditions", [])
            ),
            "descriptive_negative_conditions": len(
                summary.get("descriptive_negative_conditions", [])
            ),
            "max_drawdown": drawdown.get("overall", {}).get("max_drawdown"),
            "max_loss_streak": drawdown.get("overall", {}).get("streaks", {}).get("max_loss_streak"),
            "trend_direction": trend.get("monthly_trend", {}).get("direction"),
            "top_features": top_features,
            "v2_observations": summary.get("v2_design_observations", []),
            "eligible_for_formal_judgment": False,
            "observation_only": True,
            "summary_sha256": summary.get("summary_sha256", "")[:16],
        }

    except Exception as exc:
        return {
            "status": "degraded",
            "error": f"{type(exc).__name__}: {str(exc)[:200]}",
            "eligible_for_formal_judgment": False,
            "observation_only": True,
        }
