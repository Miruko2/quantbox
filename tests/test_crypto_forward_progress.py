"""Tests for crypto_forward_progress module."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from quantbox.market.crypto_forward_progress import (
    compute_forward_progress,
    format_forward_progress,
)


@pytest.fixture
def empty_root(tmp_path):
    return tmp_path


class TestComputeForwardProgress:
    def test_unavailable_when_no_data(self, empty_root):
        result = compute_forward_progress(reports_root=empty_root)
        assert result["status"] == "unavailable"
        assert "reason" in result

    def test_format_unavailable(self, empty_root):
        result = compute_forward_progress(reports_root=empty_root)
        text = format_forward_progress(result)
        assert "不可用" in text


class TestFormatForwardProgress:
    def test_format_ok_structure(self):
        progress = {
            "status": "ok",
            "maturity_status": "collecting",
            "calendar_days": 6,
            "episodes": 40,
            "episodes_per_day": 6.67,
            "first_signal": "2026-07-16T11:00:00Z",
            "last_signal": "2026-07-21T18:00:00Z",
            "total_events": 2537,
            "starting_events": 66,
            "next_gate": "preliminary",
            "gate_progress": {
                "preliminary": {
                    "passed": False,
                    "req_calendar_days": 7,
                    "req_episodes": 10,
                    "current_days": 6,
                    "current_episodes": 40,
                    "days_progress_pct": 85.7,
                    "episodes_progress_pct": 100.0,
                    "days_remaining": 1,
                    "episodes_remaining": 0,
                    "projected_date": "2026-07-23",
                    "binding_constraint": "calendar_days",
                },
                "formal": {
                    "passed": False,
                    "req_calendar_days": 30,
                    "req_episodes": 30,
                    "current_days": 6,
                    "current_episodes": 40,
                    "days_progress_pct": 20.0,
                    "episodes_progress_pct": 100.0,
                    "days_remaining": 24,
                    "episodes_remaining": 0,
                    "projected_date": "2026-08-15",
                    "binding_constraint": "calendar_days",
                },
                "preferred": {
                    "passed": False,
                    "req_calendar_days": 60,
                    "req_episodes": 60,
                    "current_days": 6,
                    "current_episodes": 40,
                    "days_progress_pct": 10.0,
                    "episodes_progress_pct": 66.7,
                    "days_remaining": 54,
                    "episodes_remaining": 20,
                    "projected_date": "2026-09-14",
                    "binding_constraint": "calendar_days",
                },
            },
            "health": {
                "status": "degraded",
                "permanent_missing": 15,
                "refresh_failed_symbols": 1,
                "overdue_pending": 0,
                "pipeline_health_48h": True,
                "age_minutes": 47.8,
            },
            "alpha_validated": False,
            "conclusion": None,
        }
        text = format_forward_progress(progress)
        assert "前向管道进度" in text
        assert "collecting" in text
        assert "6 天" in text
        assert "40 episodes" in text
        assert "初步判定" in text
        assert "正式判定" in text
        assert "优选判定" in text
        assert "degraded" in text
        assert "永久缺失" in text
        assert "下一里程碑" in text
