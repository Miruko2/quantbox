"""Read-only A-share observation status for the dashboard (S2).

Surfaces the fixed-config observation pipeline's latest run status and the
metadata of the most recently published immutable observation, without ever
re-running the pipeline.  Fail-closed: corruption becomes a structured error,
never a 500.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from quantbox.paths import REPORTS_DIR

_AUTOMATION = "automation"
_STATUS_NAME = "ashare_observer_status.json"
_LATEST_NAME = "latest_observation.json"


def _read_json(path: Path) -> tuple[dict | None, str | None]:
    if not path.exists():
        return None, None
    if path.is_symlink():
        return None, f"{path.name} is a symlink"
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: cannot read {path.name}"
    if not isinstance(value, dict):
        return None, f"{path.name} root is not an object"
    return value, None


def ashare_observation_status(
    reports_root: Path | str = REPORTS_DIR,
    *,
    now: datetime | None = None,
) -> dict:
    """Combine last run status + latest published observation metadata."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    automation = Path(reports_root) / _AUTOMATION
    errors: list[str] = []

    status_raw, status_err = _read_json(automation / _STATUS_NAME)
    if status_err:
        errors.append(f"run_status: {status_err}")
    if status_raw is None:
        run = {"status": "absent", "note": "尚无固定观察运行记录。"}
    else:
        run = {
            "status": str(status_raw.get("status") or "unknown"),
            "stage": status_raw.get("stage"),
            "run_id": status_raw.get("run_id"),
            "report_date": status_raw.get("report_date"),
            "started_at": status_raw.get("started_at"),
            "ended_at": status_raw.get("ended_at"),
            "exit_code": status_raw.get("exit_code"),
            "reason": status_raw.get("reason"),
            "idempotent_reuse": bool(status_raw.get("idempotent_reuse")),
            "inputs": status_raw.get("inputs") or {},
        }

    latest_raw, latest_err = _read_json(automation / _LATEST_NAME)
    if latest_err:
        errors.append(f"latest_observation: {latest_err}")
    observation: dict = {"status": "absent"}
    if latest_raw is not None:
        observation = {
            "status": "present",
            "report_date": latest_raw.get("report_date"),
            "config_version": latest_raw.get("config_version"),
            "config_sha256": latest_raw.get("config_sha256"),
            "observation_sha256": latest_raw.get("observation_sha256"),
            "generated_at": latest_raw.get("generated_at"),
            "artifact": latest_raw.get("artifact"),
        }
        # Best-effort enrich with bound input hashes + data warnings from artifact.
        artifact_rel = str(latest_raw.get("artifact") or "")
        if artifact_rel:
            artifact_path = Path(reports_root) / artifact_rel
            art, art_err = _read_json(artifact_path)
            if art_err:
                errors.append(f"artifact: {art_err}")
            elif art is not None:
                inputs = art.get("inputs") if isinstance(art.get("inputs"), dict) else {}
                pit = inputs.get("pit") if isinstance(inputs.get("pit"), dict) else {}
                events = inputs.get("events") if isinstance(inputs.get("events"), dict) else {}
                note = inputs.get("data_note") if isinstance(inputs.get("data_note"), dict) else {}
                observation["pit_sha256"] = pit.get("sha256")
                observation["event_sha256"] = events.get("sha256")
                observation["code_commit"] = art.get("code_commit")
                observation["data_warnings"] = list(note.get("warnings") or [])
                screen = art.get("screen") if isinstance(art.get("screen"), dict) else {}
                picks = screen.get("picks")
                observation["n_picks"] = len(picks) if isinstance(picks, list) else None

    return {
        "as_of": current.isoformat(),
        "pipeline": "fixed_observation_v1",
        "public_market_data_only": True,
        "account_access": False,
        "order_entry": False,
        "run": run,
        "latest_observation": observation,
        "errors": errors,
        "note": "观察报告，不构成推荐或交易信号。",
    }
