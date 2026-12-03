"""Crypto radar forward pipeline progress tracker.

Shows maturity gate progress, projected completion dates, and pipeline
health in a human-friendly format.  Reads from the same forward summary
artifacts as the web endpoint.

Design constraints:
- Read-only: never modifies forward artifacts.
- No network access: reads local summary files only.
- Deterministic given the same input files.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quantbox.paths import REPORTS_DIR


def compute_forward_progress(
    *,
    reports_root: Path | str = REPORTS_DIR,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute forward pipeline progress toward maturity gates.

    Returns:
        Structured progress report with gate status, projections, and health.
    """
    from quantbox.web.crypto_radar_forward import crypto_radar_forward_status

    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)

    status = crypto_radar_forward_status(reports_root=reports_root, now=current)

    run_status = status.get("run_status", "unknown")
    if run_status in ("absent", "invalid", "failed"):
        return {
            "status": "unavailable",
            "reason": f"forward pipeline status: {run_status}",
            "errors": status.get("errors", []),
        }

    maturity = status.get("maturity", {})
    ledger = status.get("ledger", {})
    reliability = status.get("reliability", {})
    requirements = maturity.get("requirements", {})
    gates = maturity.get("gates", {})

    calendar_days = maturity.get("calendar_days", ledger.get("calendar_days", 0))
    episodes = maturity.get("starting_episode_starts", ledger.get("starting_episode_starts", 0))
    first_signal = ledger.get("first_signal_close")
    last_signal = ledger.get("last_signal_close")

    # Compute signal rate (episodes per day)
    episodes_per_day = episodes / max(calendar_days, 1)

    # Gate progress
    gate_progress = {}
    gate_defs = [
        ("preliminary", requirements.get("preliminary_min_calendar_days", 7),
         requirements.get("preliminary_min_starting_episodes", 10)),
        ("formal", requirements.get("formal_min_calendar_days", 30),
         requirements.get("formal_min_starting_episodes", 30)),
        ("preferred", requirements.get("preferred_min_calendar_days", 60),
         requirements.get("preferred_min_starting_episodes", 60)),
    ]

    for gate_name, req_days, req_episodes in gate_defs:
        passed = gates.get(gate_name, False)
        days_pct = min(calendar_days / req_days, 1.0) if req_days > 0 else 1.0
        ep_pct = min(episodes / req_episodes, 1.0) if req_episodes > 0 else 1.0

        # Project completion date
        days_remaining = max(req_days - calendar_days, 0)
        episodes_remaining = max(req_episodes - episodes, 0)
        days_for_episodes = (episodes_remaining / episodes_per_day) if episodes_per_day > 0 else float("inf")
        binding_days = max(days_remaining, days_for_episodes)
        projected_date = None
        if not passed and binding_days < 365:
            projected_date = (current + timedelta(days=binding_days)).strftime("%Y-%m-%d")

        gate_progress[gate_name] = {
            "passed": passed,
            "req_calendar_days": req_days,
            "req_episodes": req_episodes,
            "current_days": calendar_days,
            "current_episodes": episodes,
            "days_progress_pct": round(days_pct * 100, 1),
            "episodes_progress_pct": round(ep_pct * 100, 1),
            "days_remaining": days_remaining,
            "episodes_remaining": episodes_remaining,
            "projected_date": projected_date,
            "binding_constraint": "calendar_days" if days_remaining >= days_for_episodes else "episodes",
        }

    # Pipeline health
    health = {
        "status": reliability.get("status", "unknown"),
        "permanent_missing": reliability.get("permanent_missing", 0),
        "refresh_failed_symbols": reliability.get("refresh_failed_symbols", 0),
        "overdue_pending": reliability.get("overdue_pending", 0),
        "pipeline_health_48h": gates.get("pipeline_health_48h", False),
        "age_minutes": status.get("age_minutes"),
    }

    # Summary
    next_gate = None
    for gate_name, _, _ in gate_defs:
        if not gates.get(gate_name, False):
            next_gate = gate_name
            break

    return {
        "status": "ok",
        "maturity_status": maturity.get("status", "collecting"),
        "calendar_days": calendar_days,
        "episodes": episodes,
        "episodes_per_day": round(episodes_per_day, 2),
        "first_signal": first_signal,
        "last_signal": last_signal,
        "total_events": ledger.get("events", 0),
        "starting_events": ledger.get("starting_events", 0),
        "next_gate": next_gate,
        "gate_progress": gate_progress,
        "health": health,
        "alpha_validated": maturity.get("alpha_validated", False),
        "conclusion": maturity.get("conclusion"),
    }


def format_forward_progress(progress: dict) -> str:
    """Format progress report as human-readable text."""
    if progress.get("status") != "ok":
        return f"前向管道不可用：{progress.get('reason', 'unknown')}"

    lines: list[str] = []
    lines.append("═══ Crypto 雷达前向管道进度 ═══")
    lines.append("")
    lines.append(f"状态：{progress['maturity_status']} | 已运行 {progress['calendar_days']} 天 | {progress['episodes']} episodes（{progress['episodes_per_day']}/天）")
    lines.append(f"信号范围：{progress.get('first_signal', '?')[:10]} → {progress.get('last_signal', '?')[:10]}")
    lines.append(f"事件总量：{progress['total_events']}（starting: {progress['starting_events']}）")
    lines.append("")

    # Gate progress
    lines.append("── 成熟度门槛 ──")
    gate_names = {"preliminary": "初步判定", "formal": "正式判定", "preferred": "优选判定"}
    for gate_name, gp in progress.get("gate_progress", {}).items():
        label = gate_names.get(gate_name, gate_name)
        if gp["passed"]:
            lines.append(f"  ✓ {label}：已通过")
        else:
            bar_len = 20
            filled = int(gp["days_progress_pct"] / 100 * bar_len)
            bar = "█" * filled + "░" * (bar_len - filled)
            constraint = "天数" if gp["binding_constraint"] == "calendar_days" else "episodes"
            proj = gp.get("projected_date", "?")
            lines.append(
                f"  ○ {label}：{bar} {gp['days_progress_pct']:.0f}%"
                f"（{gp['current_days']}/{gp['req_calendar_days']}天，"
                f"{gp['current_episodes']}/{gp['req_episodes']}ep）"
                f" → 预计 {proj}（瓶颈：{constraint}）"
            )
    lines.append("")

    # Health
    health = progress.get("health", {})
    lines.append("── 管道健康 ──")
    h_status = health.get("status", "?")
    h_icon = "✓" if h_status == "healthy" else "△" if h_status == "degraded" else "✗"
    lines.append(f"  {h_icon} 状态：{h_status}")
    if health.get("permanent_missing", 0) > 0:
        lines.append(f"    永久缺失：{health['permanent_missing']} 条")
    if health.get("refresh_failed_symbols", 0) > 0:
        lines.append(f"    刷新失败：{health['refresh_failed_symbols']} 个币种")
    lines.append(f"    48h 健康门：{'通过' if health.get('pipeline_health_48h') else '未通过'}")
    if health.get("age_minutes") is not None:
        lines.append(f"    数据年龄：{health['age_minutes']:.0f} 分钟")
    lines.append("")

    # Next milestone
    next_gate = progress.get("next_gate")
    if next_gate:
        gp = progress["gate_progress"][next_gate]
        label = gate_names.get(next_gate, next_gate)
        lines.append(f"→ 下一里程碑：{label}（还差 {gp['days_remaining']} 天）")
    else:
        lines.append("→ 所有成熟度门槛已通过")

    if progress.get("conclusion"):
        lines.append(f"→ 结论：{progress['conclusion']}")

    return "\n".join(lines)
