"""Read-only A-share track-outcome status for the dashboard (S3).

Surfaces the T+5/T+20 forward-tracking outcome pipeline: how many outcomes are
pending vs matured, per-track coverage / win-rate / avg excess, and the latest
few outcome artifacts. Never re-runs the pipeline. Fail-closed: corruption
becomes a structured error, never a 500.

Semantics mirror observer_status.py: read-only, no account access, no order
entry, "追踪结果，不构成交易建议".
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from quantbox.paths import REPORTS_DIR

_AUTOMATION = "automation"
_OUTCOMES_DIR = "outcomes"
_AGGREGATE_NAME = "track_record.json"
_TRACKING_STATUS_NAME = "ashare_tracking_status.json"
_OUTCOME_KIND = "ashare-track-outcome"

# 展示最近 N 期(避免前端拉全量)。
_LATEST_N = 5
# 少样本阈值(与 track_record._MIN_PERIODS_FOR_VERDICT 一致)。
_MIN_PERIODS_FOR_VERDICT = 5


def _read_json(path: Path) -> tuple[dict | None, str | None]:
    """Fail-closed JSON read: missing/symlink/corrupt/non-dict 都返回结构化错误。"""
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


def _load_outcomes(reports_root: Path) -> tuple[list[dict], list[str]]:
    """枚举 outcomes 目录下所有不可变 artifact(只读, 不重算)。

    跳过 symlink 与非 outcome kind; 校验自引用 hash 一致(防篡改),
    hash 不匹配的收集到 errors 但不中断(其余 artifact 仍展示)。
    """
    outcomes_dir = reports_root / _AUTOMATION / _OUTCOMES_DIR
    outcomes: list[dict] = []
    errors: list[str] = []
    if not outcomes_dir.is_dir():
        return outcomes, errors
    from quantbox.research.track_record import (
        OUTCOME_SCHEMA_VERSION,
        _iter_outcome_artifact_paths,
        _outcome_filename_matches_schema,
        _outcome_sha,
        _schema_version,
        _select_highest_schema_versions,
    )

    for p in _iter_outcome_artifact_paths(outcomes_dir):
        if p.is_symlink() or not p.is_file():
            continue
        raw, err = _read_json(p)
        if err:
            errors.append(f"{p.name}: {err}")
            continue
        if raw.get("kind") != _OUTCOME_KIND:
            continue
        if not (
            0 < _schema_version(raw) <= OUTCOME_SCHEMA_VERSION
            and _outcome_filename_matches_schema(p, raw)
        ):
            errors.append(f"{p.name}: unsupported schema or filename mismatch")
            continue
        # 校验自引用 hash(对齐 observer 的防篡改); 不一致收集错误但不纳入统计。
        if raw.get("outcome_sha256") != _outcome_sha(raw):
            errors.append(f"{p.name}: outcome_sha256 mismatch (tampered)")
            continue
        outcomes.append(raw)
    return _select_highest_schema_versions(outcomes), errors


def _latest_per_report(outcomes: list[dict]) -> list[dict]:
    """Keep one latest immutable as-of snapshot per signal-date cluster.

    A report receives a new immutable version each closed session while its
    T+5/T+20 horizons mature.  Counting all historical as-of versions would
    inflate one signal date into many independent samples.
    """
    latest: dict[str, dict] = {}
    for outcome in outcomes:
        key = str(outcome.get("signal_date") or outcome.get("report_sha256") or "")
        if not key:
            continue
        previous = latest.get(key)
        current_order = (
            str(outcome.get("evaluation_as_of") or ""),
            str(outcome.get("generated_at") or ""),
        )
        previous_order = (
            str(previous.get("evaluation_as_of") or "") if previous else "",
            str(previous.get("generated_at") or "") if previous else "",
        )
        if previous is None or current_order > previous_order:
            latest[key] = outcome
    return list(latest.values())


def _outcome_horizon_status(o: dict) -> dict[str, str]:
    """取一个 outcome 的各 horizon 状态(以 smart track 为代表, 无 smart 取第一个)。"""
    per_track = o.get("per_track") or {}
    if "smart" in per_track:
        track = per_track["smart"]
    elif per_track:
        track = next(iter(per_track.values()))
    else:
        return {}
    horizons = track.get("horizons") or {}
    return {h: (hv.get("status") or "unknown") for h, hv in horizons.items() if isinstance(hv, dict)}


def ashare_track_outcomes_status(
    reports_root: Path | str = REPORTS_DIR,
    *,
    now: datetime | None = None,
) -> dict:
    """Combine outcome artifact enumeration + aggregate cache into a dashboard view."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    root = Path(reports_root)
    errors: list[str] = []

    all_outcomes, oc_errors = _load_outcomes(root)
    errors.extend(oc_errors)
    outcomes = _latest_per_report(all_outcomes)

    tracking_run, tracking_err = _read_json(
        root / _AUTOMATION / _TRACKING_STATUS_NAME
    )
    if tracking_err:
        errors.append(f"tracking_status: {tracking_err}")

    # 聚合缓存(可重建, 含 source_artifacts / inconclusive 标记)
    agg, agg_err = _read_json(root / _AGGREGATE_NAME)
    if agg_err:
        errors.append(f"aggregate: {agg_err}")
    inconclusive = bool(agg.get("inconclusive_small_sample")) if agg else True
    latest_as_of = max(
        (str(o.get("evaluation_as_of") or "") for o in outcomes), default="",
    )
    evaluation_as_of = latest_as_of or (agg.get("evaluation_as_of") if agg else None)

    # 统计 outcome 状态(从 artifacts 实时枚举, 不只信聚合)
    n_total = len(outcomes)
    n_matured = 0  # 至少一个 horizon matured
    n_pending_only = 0  # 全部 horizon pending
    n_failed = 0  # 含 index_missing/不可恢复状态
    by_track: dict[str, dict] = {}

    for o in outcomes:
        h_status = _outcome_horizon_status(o)
        if not h_status:
            continue
        statuses = set(h_status.values())
        if "matured" in statuses:
            n_matured += 1
        elif statuses <= {"pending"}:
            n_pending_only += 1
        elif statuses & {"index_missing", "failed"}:
            n_failed += 1
        else:
            # 混合(matured+pending): 按 matured 计
            if any(s == "matured" for s in statuses):
                n_matured += 1
            else:
                n_pending_only += 1

        # 按 track 聚合覆盖率/胜率/平均超额(从 artifact 的 per_track 取)
        for tkey, tp in (o.get("per_track") or {}).items():
            if tkey not in by_track:
                by_track[tkey] = {"n_dates": 0, "n_filled": 0, "n_targeted": 0,
                                  "exc5_list": [], "exc20_list": []}
            bt = by_track[tkey]
            bt["n_dates"] += 1
            bt["n_targeted"] += tp.get("n_targeted", 0)
            bt["n_filled"] += tp.get("n_filled", 0)
            # One report date is one statistical unit.  Average the filled
            # symbols inside that date before adding a value to the rolling
            # list; individual stocks from the same list are not independent
            # experiments.
            for n in (5, 20):
                period_excess = []
                for sym in tp.get("per_symbol") or []:
                    sh = (sym.get("horizons") or {}).get(str(n)) or {}
                    exc = sh.get("exc")
                    if exc is not None:
                        period_excess.append(float(exc))
                if period_excess:
                    bt[f"exc{n}_list"].append(sum(period_excess) / len(period_excess))

    # 汇总 by_track 统计
    by_track_out: dict[str, dict] = {}
    for tkey, bt in by_track.items():
        coverage = round(bt["n_filled"] / bt["n_targeted"], 4) if bt["n_targeted"] else 0.0
        out: dict = {
            "n_dates": bt["n_dates"],
            "fill_coverage": coverage,
            "n_filled": bt["n_filled"],
            "n_targeted": bt["n_targeted"],
        }
        for n in (5, 20):
            lst = bt[f"exc{n}_list"]
            if lst and len(lst) >= _MIN_PERIODS_FOR_VERDICT:
                wins = [x for x in lst if x > 0]
                out[f"win_rate_{n}"] = round(len(wins) / len(lst), 4)
                out[f"avg_exc_{n}"] = round(sum(lst) / len(lst), 4)
                out[f"n_periods_{n}"] = len(lst)
            else:
                # 少样本: 不下"有效/无效"结论, 统计字段标 null
                out[f"win_rate_{n}"] = None
                out[f"avg_exc_{n}"] = None
                out[f"n_periods_{n}"] = len(lst)
        by_track_out[tkey] = out

    # 最近 N 期(按 signal_date 降序)
    latest = [
        {
            "signal_date": o.get("signal_date"),
            "entry_day": o.get("entry_day"),
            "evaluation_as_of": o.get("evaluation_as_of"),
            "report_sha256": o.get("report_sha256"),
            "outcome_sha256": o.get("outcome_sha256"),
            "horizons": _outcome_horizon_status(o),
            "due_dates": {
                h: hv.get("eval_day")
                for h, hv in (
                    ((o.get("per_track") or {}).get("smart")
                     or next(iter((o.get("per_track") or {}).values()), {}))
                    .get("horizons", {})
                ).items()
                if isinstance(hv, dict)
            },
            "per_track_summary": {
                tkey: {
                    "n_filled": tp.get("n_filled"),
                    "n_targeted": tp.get("n_targeted"),
                    "fill_coverage": tp.get("fill_coverage"),
                    "mark_to_market": tp.get("mark_to_market") or {
                        "diagnostic_only": True,
                        "status": "unavailable",
                        "reason": "outcome_schema_has_no_mark_diagnostic",
                    },
                }
                for tkey, tp in (o.get("per_track") or {}).items()
            },
        }
        for o in sorted(outcomes, key=lambda x: x.get("signal_date") or "", reverse=True)[:_LATEST_N]
    ]

    return {
        "as_of": current.isoformat(),
        "pipeline": "track_outcomes_v1",
        "public_market_data_only": True,
        "account_access": False,
        "order_entry": False,
        "run": tracking_run or {
            "status": "absent",
            "stage": "not_run",
            "reason": "tracking cycle has not run yet",
        },
        "evaluation_as_of": evaluation_as_of,
        "outcomes": {
            "total": n_total,
            "matured": n_matured,
            "pending_only": n_pending_only,
            "failed": n_failed,
        },
        "by_track": by_track_out,
        "latest_outcomes": latest,
        "inconclusive_small_sample": inconclusive or n_total < _MIN_PERIODS_FOR_VERDICT,
        "mark_to_market_policy": {
            "diagnostic_only": True,
            "counts_as_independent_sample": False,
            "eligible_for_promotion": False,
        },
        "errors": errors,
        "note": (
            "追踪结果，不构成交易建议。期数少(<5)时统计字段为 null；"
            "观察中盯市不计入独立样本或晋级证据。"
        ),
    }
