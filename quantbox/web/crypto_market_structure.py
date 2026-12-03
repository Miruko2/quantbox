"""只读市场结构简报的 web 投影。不联网、不重算。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from quantbox.paths import REPORTS_DIR

BRIEF_STALE_HOURS = 36
EXPECTED_SCHEMA_VERSION = "1.0.0"


def _integrity_warnings(brief: dict) -> list[str]:
    """校验 schema 版本与 payload 哈希。重算哈希≠重算简报（不读语料、不联网）。

    没有这一步时，制品被手工改过或写坏（哈希与内容不符）也照样以 ok 投影出去。
    """
    from quantbox.core.hashing import sha256_payload
    from quantbox.market.crypto_market_structure_brief import DOCUMENT_ONLY_FIELDS

    warnings: list[str] = []
    if str(brief.get("schema_version")) != EXPECTED_SCHEMA_VERSION:
        warnings.append("schema_version_mismatch")
    digest = brief.get("payload_sha256")
    if not digest:
        warnings.append("payload_sha256_absent")
        return warnings
    payload = {k: v for k, v in brief.items() if k not in DOCUMENT_ONLY_FIELDS}
    if sha256_payload(payload) != digest:
        warnings.append("payload_sha256_mismatch")
    return warnings


def _latest_brief_path(reports_root: Path) -> Path | None:
    folder = reports_root / "crypto_market_structure"
    if not folder.exists():
        return None
    files = sorted(folder.glob("brief_*.json"))
    return files[-1] if files else None


def crypto_market_structure_status(
    *,
    reports_root: Path | str = REPORTS_DIR,
    now: datetime | None = None,
) -> dict:
    """返回最新简报；制品缺失则 absent。请求内不写盘、不读交易所。"""
    path = _latest_brief_path(Path(reports_root))
    if path is None:
        return {
            "schema_version": 1,
            "status": "absent",
            "brief": None,
            "errors": ["no_brief_artifact"],
            "semantics": {"label": "只读状态分位数，不构成交易建议"},
        }
    try:
        brief = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "schema_version": 1,
            "status": "invalid",
            "brief": None,
            "errors": [str(exc)],
            "semantics": {"label": "只读状态分位数，不构成交易建议"},
        }
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    status = "ok"
    warnings: list[str] = []
    integrity = _integrity_warnings(brief)
    if integrity:
        # 完整性问题不是"过期"，是制品不可信：直接 invalid，但仍把制品交出去，
        # 让人能看见哪里不对（fail-closed 的是状态，不是可见性）。
        status = "invalid"
        warnings.extend(integrity)
    try:
        generated = datetime.fromisoformat(str(brief["generated_at"]).replace("Z", "+00:00"))
        age_h = max((current - generated).total_seconds() / 3600.0, 0.0)
        if age_h > BRIEF_STALE_HOURS:
            status = "stale"
            warnings.append("brief_stale")
    except (KeyError, TypeError, ValueError):
        status = "invalid"
        warnings.append("invalid_generated_at")
        age_h = None
    as_of_age_h = None
    try:
        as_of = datetime.fromisoformat(str(brief["as_of"]).replace("Z", "+00:00"))
        if as_of.tzinfo is None:
            as_of = as_of.replace(tzinfo=timezone.utc)
        as_of_age_h = max((current - as_of).total_seconds() / 3600.0, 0.0)
        if as_of_age_h > BRIEF_STALE_HOURS:
            if status == "ok":
                status = "stale"
            warnings.append("stale_inputs")
    except (KeyError, TypeError, ValueError):
        warnings.append("invalid_as_of")
    intra = brief.get("stale_inputs") or {}
    if intra.get("n_stale") or intra.get("n_missing"):
        if "stale_inputs" not in warnings:
            warnings.append("stale_inputs")
        if status == "ok":
            status = "stale"
    # 采集器自述：续采/采集当次失败时页面必须说出来，而不是等语料变旧才变黄。
    # 这是"制品能显示 refresh_failed"那条要求的落点。
    collector = brief.get("collector_status") or {}
    if collector.get("n_not_ready"):
        warnings.append(
            f"collector_not_ready:{collector['n_not_ready']}"
            f"({','.join((collector.get('ccys_not_ready') or [])[:6])})"
        )
        if status == "ok":
            status = "stale"
    return {
        "schema_version": 1,
        "status": status,
        "age_hours": round(age_h, 2) if age_h is not None else None,
        "as_of_age_hours": round(as_of_age_h, 2) if as_of_age_h is not None else None,
        "path": str(path),
        "brief": brief,
        "warnings": warnings,
        "errors": [],
        "semantics": {"label": "只读状态分位数，不构成交易建议"},
    }
