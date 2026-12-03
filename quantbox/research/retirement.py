"""退役（kill criteria）只读评估器。

晋级门早就冻结了，退役门此前只存在于口头。没有退役门时，"继续观察"永远是最安全
也最容易选的答案。本模块按 `strategy_retirement_v1` 冻结的条件读取既有制品并报告
status，**永不**自动停任务、删数据、改配置或晋级。

缺制品固定报 `insufficient_data`：不用"没数据"推断任何方向。
"""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

from quantbox.paths import REPORTS_DIR

PROTOCOL_PATH = (
    Path(__file__).parent / "protocols" / "strategy_retirement_v1.json"
)

STATUS_INSUFFICIENT = "insufficient_data"
STATUS_ACTIVE = "active_observation"
STATUS_RETIRE = "retire_recommended"
STATUS_FIX_OR_RETIRE = "retire_or_fix_pipeline"
STATUS_REVIEW = "retire_candidate_review"

ASHARE_OBSERVATION_DEADLINE = date(2026, 12, 31)
ASHARE_MIN_DIRECTION_CHECK_DATES = 20
CRYPTO_OBSERVATION_LIMIT_DAYS = 180


def load_retirement_protocol() -> dict:
    try:
        return json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"retirement protocol unreadable: {exc}") from exc


def _latest_strict_audit(reports_root: Path) -> dict | None:
    audit_dir = reports_root / "automation" / "strict_pit_replay"
    if not audit_dir.is_dir():
        return None
    files = sorted(audit_dir.glob("audit_*.json"))
    for path in reversed(files):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
    return None


def _track_record(reports_root: Path) -> dict | None:
    path = reports_root / "track_record.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def evaluate_ashare(
    reports_root: Path | str = REPORTS_DIR,
    *,
    today: date | None = None,
) -> dict:
    """A 股冻结 v1 的退役评估（只读）。"""
    reports_root = Path(reports_root)
    today = today or datetime.now(timezone.utc).date()
    payload = _latest_strict_audit(reports_root)
    if payload is None:
        return {
            "target": "ashare_frozen_v1",
            "status": STATUS_INSUFFICIENT,
            "reason": "no strict PIT replay audit artifact found",
            "independent_signal_dates": 0,
            "observation_deadline": ASHARE_OBSERVATION_DEADLINE.isoformat(),
        }

    audit = payload.get("audit") or {}
    dates = list(audit.get("signal_dates_used") or [])
    blockers = list(audit.get("blockers") or [])
    result = {
        "target": "ashare_frozen_v1",
        "independent_signal_dates": len(dates),
        "blockers": blockers,
        "observation_deadline": ASHARE_OBSERVATION_DEADLINE.isoformat(),
        "direction_check_ready": len(dates) >= ASHARE_MIN_DIRECTION_CHECK_DATES,
        "production_outcome_direction": None,
    }

    track = _track_record(reports_root)
    if track:
        rolling = (track.get("rolling") or {})
        # 任一榜的 T+5/T+20 平均超额都为负才算"两个口径同向为负"的生产侧证据。
        exc5 = [
            s.get("avg_exc_5") for s in rolling.values()
            if isinstance(s, dict) and s.get("avg_exc_5") is not None
        ]
        exc20 = [
            s.get("avg_exc_20") for s in rolling.values()
            if isinstance(s, dict) and s.get("avg_exc_20") is not None
        ]
        if exc5 and exc20:
            result["production_outcome_direction"] = (
                "negative" if max(exc5) < 0 and max(exc20) < 0 else "mixed_or_positive"
            )

    if today > ASHARE_OBSERVATION_DEADLINE and len(dates) < ASHARE_MIN_DIRECTION_CHECK_DATES:
        result["status"] = STATUS_FIX_OR_RETIRE
        result["reason"] = (
            f"observation deadline {ASHARE_OBSERVATION_DEADLINE.isoformat()} passed "
            f"with only {len(dates)} independent T+5 signal dates; decide between "
            "fixing the pipeline and retiring instead of collecting indefinitely"
        )
        return result

    result["status"] = STATUS_ACTIVE
    result["reason"] = (
        "still accumulating independent signal dates; formal gate not evaluable yet"
        if len(dates) < ASHARE_MIN_DIRECTION_CHECK_DATES
        else "direction check window reached; formal gate needs the A3 adjudicator"
    )
    return result


def evaluate_crypto(
    reports_root: Path | str = REPORTS_DIR,
    *,
    today: date | None = None,
) -> dict:
    """Crypto 冻结 v1 雷达的退役评估（只读）。"""
    reports_root = Path(reports_root)
    today = today or datetime.now(timezone.utc).date()
    try:
        from quantbox.market.crypto_radar_forward_analysis import read_forward_analysis

        analysis = read_forward_analysis(reports_root)
    except Exception as exc:  # noqa: BLE001 制品损坏也必须诚实报出
        return {
            "target": "crypto_radar_v1",
            "status": STATUS_INSUFFICIENT,
            "reason": f"forward analysis unreadable: {type(exc).__name__}: {exc}",
        }
    if analysis is None:
        return {
            "target": "crypto_radar_v1",
            "status": STATUS_INSUFFICIENT,
            "reason": "no forward analysis artifact yet",
            "observation_limit_days": CRYPTO_OBSERVATION_LIMIT_DAYS,
        }

    readiness = analysis.get("readiness") or {}
    calendar_days = int(readiness.get("calendar_days") or 0)
    result = {
        "target": "crypto_radar_v1",
        "analysis_status": analysis.get("status"),
        "analysis_decision": analysis.get("decision"),
        "calendar_days": calendar_days,
        "observation_limit_days": CRYPTO_OBSERVATION_LIMIT_DAYS,
        "unmet": list(readiness.get("unmet") or []),
    }

    if analysis.get("status") == "ready_reject":
        result["status"] = STATUS_RETIRE
        result["reason"] = (
            "readiness satisfied and the frozen primary test rejected "
            "(decision=reject_not_demonstrated); retire frozen radar v1"
        )
        return result
    if calendar_days > CRYPTO_OBSERVATION_LIMIT_DAYS and analysis.get("status") != "ready_pass":
        result["status"] = STATUS_FIX_OR_RETIRE
        result["reason"] = (
            f"{calendar_days} calendar days of forward observation without reaching "
            "readiness; the threshold/universe combination is not testable in a "
            "reasonable time"
        )
        return result

    result["status"] = STATUS_ACTIVE
    result["reason"] = "readiness not yet satisfied; keep collecting, no verdict"
    return result


def evaluate_all(
    reports_root: Path | str = REPORTS_DIR,
    *,
    today: date | None = None,
) -> dict:
    protocol = load_retirement_protocol()
    lines = [
        evaluate_ashare(reports_root, today=today),
        evaluate_crypto(reports_root, today=today),
    ]
    actionable = [row for row in lines if row["status"] in (
        STATUS_RETIRE, STATUS_FIX_OR_RETIRE, STATUS_REVIEW,
    )]
    return {
        "protocol_id": protocol["protocol_id"],
        "automatic_action": False,
        "requires_user_authorization": True,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "targets": lines,
        "action_required": bool(actionable),
    }
