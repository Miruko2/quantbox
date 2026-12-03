"""Pre-registered statistical decision layer for crypto radar forward evidence.

This module is deliberately separate from the signal/event protocol.  It may
summarize immutable outcomes after fixed readiness gates, but it cannot change
signals, select a horizon, promote a champion, read an account, or place an
order.
"""

from __future__ import annotations

import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quantbox.market.crypto_radar import signal_bar_close
from quantbox.market.crypto_radar_forward import (
    FORWARD_ROOT_NAME,
    _atomic_write_json,
    _forward_root,
    _iso_z,
    _parse_z,
    _self_hash,
    _sha256_payload,
    load_forward_config,
    read_forward_summary,
    scan_events,
    scan_outcomes,
)
from quantbox.paths import REPORTS_DIR


DEFAULT_ANALYSIS_PROTOCOL_PATH = (
    Path(__file__).resolve().parents[1]
    / "production"
    / "configs"
    / "crypto_radar_forward_analysis_v1.json"
)
ANALYSIS_KIND = "crypto_radar_forward_analysis_v1"
ANALYSIS_FILE = "analysis.json"


class CryptoRadarForwardAnalysisError(RuntimeError):
    """A fail-closed analysis protocol or evidence-binding error."""


def _number(value: Any, name: str, *, minimum: float | None = None,
            maximum: float | None = None) -> float:
    if isinstance(value, bool):
        raise CryptoRadarForwardAnalysisError(f"{name} must be numeric")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise CryptoRadarForwardAnalysisError(f"{name} must be numeric") from exc
    if not math.isfinite(number):
        raise CryptoRadarForwardAnalysisError(f"{name} must be finite")
    if minimum is not None and number < minimum:
        raise CryptoRadarForwardAnalysisError(f"{name} must be >= {minimum}")
    if maximum is not None and number > maximum:
        raise CryptoRadarForwardAnalysisError(f"{name} must be <= {maximum}")
    return number


def load_analysis_protocol(
    path: Path | str = DEFAULT_ANALYSIS_PROTOCOL_PATH,
) -> tuple[dict, str]:
    try:
        protocol = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoRadarForwardAnalysisError(f"invalid analysis protocol: {exc}") from exc
    required = {
        "schema_version", "analysis_version", "source_forward_protocol_version",
        "source_forward_config_sha256", "locked_at", "evidence_disclosure",
        "primary", "readiness", "decision", "secondary", "semantics",
    }
    missing = sorted(required - set(protocol))
    if missing:
        raise CryptoRadarForwardAnalysisError(f"analysis protocol missing fields: {missing}")
    if protocol["schema_version"] != 1 or protocol["analysis_version"] != ANALYSIS_KIND:
        raise CryptoRadarForwardAnalysisError("unexpected analysis protocol version")
    _parse_z(protocol["locked_at"])

    forward_config, forward_sha = load_forward_config()
    if protocol["source_forward_protocol_version"] != forward_config["protocol_version"]:
        raise CryptoRadarForwardAnalysisError("analysis protocol forward version mismatch")
    if protocol["source_forward_config_sha256"] != forward_sha:
        raise CryptoRadarForwardAnalysisError("analysis protocol forward config binding mismatch")

    disclosure = protocol["evidence_disclosure"]
    if disclosure.get("starting_events_observed_before_lock") != 0:
        raise CryptoRadarForwardAnalysisError("analysis protocol disclosure must record zero starting events")
    if disclosure.get("watch_t1_outcomes_observed_before_lock") != 20:
        raise CryptoRadarForwardAnalysisError("analysis protocol disclosure must record observed watch T+1")

    primary = protocol["primary"]
    expected_primary = {
        "population": "starting_episode_starts",
        "horizon_hours": 24,
        "independent_unit": "signal_close_cluster",
        "within_cluster_aggregation": "equal_weight_mean",
        "endpoint": "relative_btc_return",
        "guardrail": "net_return_after_frozen_cost",
        "alternative": "greater_than_zero",
    }
    for name, expected in expected_primary.items():
        if primary.get(name) != expected:
            raise CryptoRadarForwardAnalysisError(f"primary.{name} is frozen to {expected}")
    ci = primary.get("confidence_interval") or {}
    if ci.get("method") != "percentile_cluster_bootstrap":
        raise CryptoRadarForwardAnalysisError("primary confidence interval method is frozen")
    if ci.get("sidedness") != "one_sided_lower":
        raise CryptoRadarForwardAnalysisError("primary confidence interval sidedness is frozen")
    _number(ci.get("confidence_level"), "confidence_level", minimum=0.8, maximum=0.999)
    if not isinstance(ci.get("resamples"), int) or ci["resamples"] < 1000:
        raise CryptoRadarForwardAnalysisError("bootstrap resamples must be an integer >= 1000")
    if not isinstance(ci.get("seed"), int):
        raise CryptoRadarForwardAnalysisError("bootstrap seed must be an integer")

    readiness = protocol["readiness"]
    for name in (
        "min_calendar_days", "min_starting_episode_starts",
        "min_mature_primary_outcomes", "min_primary_signal_clusters",
    ):
        if not isinstance(readiness.get(name), int) or readiness[name] <= 0:
            raise CryptoRadarForwardAnalysisError(f"readiness.{name} must be a positive integer")
    _number(readiness.get("min_primary_outcome_coverage"), "min coverage", minimum=0, maximum=1)
    _number(readiness.get("max_primary_missing_rate"), "max missing rate", minimum=0, maximum=1)
    if readiness.get("require_artifact_count_consistent") is not True:
        raise CryptoRadarForwardAnalysisError("artifact count consistency must be required")
    if readiness.get("max_overdue_pending") != 0:
        raise CryptoRadarForwardAnalysisError("overdue pending tolerance is frozen to zero")

    decision = protocol["decision"]
    if decision.get("ready_but_pass_not_met") != "reject_not_demonstrated":
        raise CryptoRadarForwardAnalysisError("ready rejection rule is frozen")
    if decision.get("not_ready") != "inconclusive_not_ready":
        raise CryptoRadarForwardAnalysisError("not-ready rule is frozen")
    if decision.get("data_quality_blocked") != "inconclusive_data_quality":
        raise CryptoRadarForwardAnalysisError("data-quality rule is frozen")
    _number(decision.get("primary_lower_confidence_bound_gt"), "primary threshold")
    _number(decision.get("cluster_mean_net_return_gt"), "net guardrail")

    secondary = protocol["secondary"]
    if secondary.get("population") != "starting_episode_starts":
        raise CryptoRadarForwardAnalysisError("secondary population is frozen")
    if secondary.get("horizons_hours") != [1, 4, 72]:
        raise CryptoRadarForwardAnalysisError("secondary horizons are frozen")
    if secondary.get("test") != "one_sided_cluster_sign_flip":
        raise CryptoRadarForwardAnalysisError("secondary test is frozen")
    if secondary.get("multiple_testing_correction") != "holm_bonferroni":
        raise CryptoRadarForwardAnalysisError("secondary correction is frozen")
    if secondary.get("promotion_eligible") is not False:
        raise CryptoRadarForwardAnalysisError("secondary horizons cannot be promotion eligible")
    if not isinstance(secondary.get("resamples"), int) or secondary["resamples"] < 1000:
        raise CryptoRadarForwardAnalysisError("secondary resamples must be an integer >= 1000")
    if not isinstance(secondary.get("seed"), int):
        raise CryptoRadarForwardAnalysisError("secondary seed must be an integer")
    _number(secondary.get("family_alpha"), "secondary family alpha", minimum=0.001, maximum=0.2)

    semantics = protocol["semantics"]
    if semantics.get("observation_only") is not True:
        raise CryptoRadarForwardAnalysisError("analysis must remain observation-only")
    if any(semantics.get(name) is not False for name in (
        "automatic_parameter_search", "automatic_horizon_selection",
        "champion_promotion", "account_access", "order_entry",
    )):
        raise CryptoRadarForwardAnalysisError("analysis protocol contains forbidden automation")
    return protocol, _sha256_payload(protocol)


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _cluster_values(rows: list[dict], key: str) -> list[float]:
    clusters: dict[str, list[float]] = {}
    for row in rows:
        clusters.setdefault(row["signal_close"], []).append(float(row[key]))
    return [float(_mean(values)) for _, values in sorted(clusters.items())]


def _bootstrap_lower(values: list[float], *, confidence: float,
                     resamples: int, seed: int) -> float:
    rng = random.Random(seed)
    size = len(values)
    draws = [
        sum(values[rng.randrange(size)] for _ in range(size)) / size
        for _ in range(resamples)
    ]
    draws.sort()
    index = min(max(int((1.0 - confidence) * resamples), 0), resamples - 1)
    return float(draws[index])


def _sign_flip_p(values: list[float], *, resamples: int, seed: int) -> float:
    observed = float(_mean(values))
    rng = random.Random(seed)
    at_least_observed = 0
    for _ in range(resamples):
        simulated = sum(value if rng.getrandbits(1) else -value for value in values) / len(values)
        if simulated >= observed:
            at_least_observed += 1
    return (at_least_observed + 1) / (resamples + 1)


def _holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni：实现已抽到 research.multiple_testing 作为唯一事实来源。

    行为与此前逐字等价（同排序、同阶梯、同上界），只是不再有第二份拷贝。
    """
    from quantbox.research.multiple_testing import holm_adjust

    adjusted = holm_adjust(p_values)
    return {name: adjusted[name] for name in p_values}


def _population_rows(
    events: list[dict],
    outcomes: list[dict],
    *,
    horizon: int,
    forward_config: dict,
    now: datetime,
) -> tuple[list[dict], int, int]:
    current_close = signal_bar_close(now)
    grace = timedelta(hours=float(forward_config["data_grace_hours"]))
    outcome_index = {
        (item.get("event_id"), int(item.get("horizon_hours") or 0)): item
        for item in outcomes
    }
    mature: list[dict] = []
    due = 0
    missing = 0
    for event in events:
        if event.get("state") != "starting":
            continue
        if not (event.get("episode") or {}).get("is_starting_episode_start"):
            continue
        ready_at = (
            _parse_z(event["next_bar_open_time"])
            + timedelta(hours=horizon)
            + grace
        )
        if current_close < ready_at:
            continue
        due += 1
        outcome = outcome_index.get((event["event_id"], horizon))
        metrics = (outcome or {}).get("metrics") or {}
        benchmark = (outcome or {}).get("benchmark") or {}
        net = metrics.get("net_return")
        relative = benchmark.get("relative_btc_return")
        if (
            (outcome or {}).get("status") != "mature"
            or isinstance(net, bool) or isinstance(relative, bool)
            or net is None or relative is None
        ):
            missing += 1
            continue
        try:
            net_value = float(net)
            relative_value = float(relative)
        except (TypeError, ValueError):
            missing += 1
            continue
        if not math.isfinite(net_value) or not math.isfinite(relative_value):
            missing += 1
            continue
        mature.append({
            "event_id": event["event_id"],
            "signal_close": event["signal_close"],
            "net_return": net_value,
            "relative_btc_return": relative_value,
        })
    return mature, due, missing


def _primary_result(rows: list[dict], protocol: dict) -> dict:
    relative = _cluster_values(rows, "relative_btc_return")
    net = _cluster_values(rows, "net_return")
    ci = protocol["primary"]["confidence_interval"]
    return {
        "horizon_hours": int(protocol["primary"]["horizon_hours"]),
        "population": protocol["primary"]["population"],
        "independent_unit": protocol["primary"]["independent_unit"],
        "signal_time_clusters": len(relative),
        "cluster_mean_relative_btc_return": _mean(relative),
        "cluster_mean_net_return": _mean(net),
        "positive_relative_cluster_rate": sum(value > 0 for value in relative) / len(relative),
        "lower_confidence_bound": _bootstrap_lower(
            relative,
            confidence=float(ci["confidence_level"]),
            resamples=int(ci["resamples"]),
            seed=int(ci["seed"]),
        ),
        "confidence_level": float(ci["confidence_level"]),
        "confidence_method": ci["method"],
    }


def _secondary_results(events: list[dict], outcomes: list[dict], *,
                       protocol: dict, forward_config: dict,
                       now: datetime) -> dict[str, dict]:
    readiness = protocol["readiness"]
    secondary = protocol["secondary"]
    results: dict[str, dict] = {}
    raw_p: dict[str, float] = {}
    for horizon in secondary["horizons_hours"]:
        rows, due, missing = _population_rows(
            events, outcomes, horizon=int(horizon),
            forward_config=forward_config, now=now,
        )
        clusters = _cluster_values(rows, "relative_btc_return")
        coverage = len(rows) / due if due else None
        missing_rate = missing / due if due else None
        ready = (
            len(rows) >= int(readiness["min_mature_primary_outcomes"])
            and len(clusters) >= int(readiness["min_primary_signal_clusters"])
            and coverage is not None
            and coverage >= float(readiness["min_primary_outcome_coverage"])
            and missing_rate is not None
            and missing_rate <= float(readiness["max_primary_missing_rate"])
        )
        item = {
            "status": "ready_diagnostic" if ready else "inconclusive_not_ready",
            "horizon_hours": int(horizon),
            "mature_outcomes": len(rows),
            "signal_time_clusters": len(clusters),
            "coverage": coverage,
            "missing_rate": missing_rate,
            "promotion_eligible": False,
        }
        if ready:
            p_value = _sign_flip_p(
                clusters,
                resamples=int(secondary["resamples"]),
                seed=int(secondary["seed"]) + int(horizon),
            )
            item.update({
                "cluster_mean_relative_btc_return": _mean(clusters),
                "raw_p_value": p_value,
            })
            raw_p[str(horizon)] = p_value
        results[str(horizon)] = item
    adjusted = _holm_adjust(raw_p)
    for horizon, value in adjusted.items():
        results[horizon]["holm_adjusted_p_value"] = value
        results[horizon]["diagnostic_reject_null"] = (
            value <= float(secondary["family_alpha"])
        )
    return results


def build_forward_analysis(
    events: list[dict],
    outcomes: list[dict],
    *,
    forward_summary: dict,
    protocol: dict,
    protocol_sha256: str,
    now: datetime,
) -> dict:
    forward_config, forward_sha = load_forward_config()
    if protocol.get("source_forward_config_sha256") != forward_sha:
        raise CryptoRadarForwardAnalysisError("analysis protocol no longer binds current forward config")
    if forward_summary.get("forward_config_sha256") != forward_sha:
        raise CryptoRadarForwardAnalysisError("forward summary config binding mismatch")
    current = now if now.tzinfo else now.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    primary_horizon = int(protocol["primary"]["horizon_hours"])
    primary_rows, primary_due, primary_missing = _population_rows(
        events, outcomes, horizon=primary_horizon,
        forward_config=forward_config, now=current,
    )
    calendar_days = len({str(event.get("signal_close") or "")[:10] for event in events})
    starts = [
        event for event in events
        if event.get("state") == "starting"
        and (event.get("episode") or {}).get("is_starting_episode_start")
    ]
    clusters = _cluster_values(primary_rows, "relative_btc_return")
    coverage = len(primary_rows) / primary_due if primary_due else None
    missing_rate = primary_missing / primary_due if primary_due else None
    requirements = protocol["readiness"]
    unmet: list[str] = []
    if calendar_days < int(requirements["min_calendar_days"]):
        unmet.append("calendar_days")
    if len(starts) < int(requirements["min_starting_episode_starts"]):
        unmet.append("starting_episode_starts")
    if len(primary_rows) < int(requirements["min_mature_primary_outcomes"]):
        unmet.append("mature_primary_outcomes")
    if len(clusters) < int(requirements["min_primary_signal_clusters"]):
        unmet.append("primary_signal_clusters")

    reliability = forward_summary.get("reliability") or {}
    blockers: list[str] = []
    if (
        requirements["require_artifact_count_consistent"]
        and reliability.get("artifact_count_consistent") is not True
    ):
        blockers.append("artifact_count_consistent")
    if int(reliability.get("overdue_pending") or 0) > int(requirements["max_overdue_pending"]):
        blockers.append("overdue_pending")
    if primary_due and (
        coverage is None or coverage < float(requirements["min_primary_outcome_coverage"])
    ):
        blockers.append("primary_outcome_coverage")
    if primary_due and (
        missing_rate is None or missing_rate > float(requirements["max_primary_missing_rate"])
    ):
        blockers.append("primary_missing_rate")

    primary_result = None
    if blockers:
        status = "data_quality_blocked"
        decision = protocol["decision"]["data_quality_blocked"]
    elif unmet:
        status = "not_ready"
        decision = protocol["decision"]["not_ready"]
    else:
        primary_result = _primary_result(primary_rows, protocol)
        passed = (
            float(primary_result["lower_confidence_bound"])
            > float(protocol["decision"]["primary_lower_confidence_bound_gt"])
            and float(primary_result["cluster_mean_net_return"])
            > float(protocol["decision"]["cluster_mean_net_return_gt"])
        )
        status = "ready_pass" if passed else "ready_reject"
        decision = "pass" if passed else protocol["decision"]["ready_but_pass_not_met"]

    secondary_results = (
        _secondary_results(
            events, outcomes, protocol=protocol,
            forward_config=forward_config, now=current,
        )
        if not blockers and not unmet else {}
    )
    analysis = {
        "schema_version": 1,
        "kind": ANALYSIS_KIND,
        "status": status,
        "decision": decision,
        "generated_at": _iso_z(current),
        "locked_at": protocol["locked_at"],
        "analysis_protocol_sha256": protocol_sha256,
        "source_forward_config_sha256": forward_sha,
        "source_forward_summary_sha256": forward_summary.get("summary_sha256"),
        "source_event_set_sha256": (forward_summary.get("source_artifacts") or {}).get("event_set_sha256"),
        "source_outcome_set_sha256": (forward_summary.get("source_artifacts") or {}).get("outcome_set_sha256"),
        "evidence_disclosure": protocol["evidence_disclosure"],
        "primary_protocol": protocol["primary"],
        "readiness": {
            "requirements": requirements,
            "calendar_days": calendar_days,
            "starting_episode_starts": len(starts),
            "due_primary_outcomes": primary_due,
            "mature_primary_outcomes": len(primary_rows),
            "missing_primary_outcomes": primary_missing,
            "primary_signal_clusters": len(clusters),
            "primary_outcome_coverage": coverage,
            "primary_missing_rate": missing_rate,
            "unmet_sample_gates": unmet,
            "data_quality_blockers": blockers,
            "ready": not unmet and not blockers,
        },
        "primary_result": primary_result,
        "secondary_protocol": protocol["secondary"],
        "secondary_results": secondary_results,
        "observation_only": True,
        "automatic_parameter_search": False,
        "automatic_horizon_selection": False,
        "alpha_validated": decision == "pass",
        "champion_promotion": False,
        "account_access": False,
        "order_entry": False,
    }
    analysis["analysis_sha256"] = _self_hash(analysis, "analysis_sha256")
    return analysis


def update_forward_analysis(
    *,
    reports_root: Path | str = REPORTS_DIR,
    protocol_path: Path | str = DEFAULT_ANALYSIS_PROTOCOL_PATH,
    now: datetime | None = None,
    events: list[dict] | None = None,
    outcomes: list[dict] | None = None,
) -> dict:
    reports_root = Path(reports_root)
    summary = read_forward_summary(reports_root)
    if summary is None:
        raise CryptoRadarForwardAnalysisError("forward summary is absent")
    forward_config_sha = summary.get("forward_config_sha256")
    # Immutable ledgers can contain artifacts from earlier frozen protocols.
    # The derived forward summary intentionally reports only its own config,
    # so the analysis binding must use that exact same population.  The
    # in-process caller already loaded and hash-verified the same artifacts;
    # re-scanning the full ledger here would double peak memory (the small
    # production box OOM-killed this exact chain in 2026-08), so caller-owned
    # populations are filtered to the same frozen protocol instead.
    if events is None:
        events = scan_events(reports_root)
    if outcomes is None:
        outcomes = scan_outcomes(reports_root)
    events = [
        event for event in events
        if event.get("forward_config_sha256") == forward_config_sha
    ]
    outcomes = [
        outcome for outcome in outcomes
        if outcome.get("forward_config_sha256") == forward_config_sha
    ]
    # 两条路径必须逐位等价。当前制品布局下顺序本来就一致（报告路径按 config sha
    # 分目录，同一小时同 config 只可能有一份，所以 ingest 顺序 = 扫盘顺序），
    # 但那是布局的副产品而不是这里的前提：调用方给什么顺序都必须得到同一份分析，
    # 所以在这里显式归一。改动报告路径方案的人不该顺带改变分析结果。
    events.sort(key=lambda item: (item["signal_close"], item["symbol"], item["event_id"]))
    outcomes.sort(key=lambda item: (item["signal_close"], item["symbol"], item["horizon_hours"]))
    source = summary.get("source_artifacts") or {}
    event_set_sha = _sha256_payload({
        "hashes": sorted(event["event_sha256"] for event in events)
    })
    outcome_set_sha = _sha256_payload({
        "hashes": sorted(item["outcome_sha256"] for item in outcomes)
    })
    if source.get("event_count") != len(events) or source.get("event_set_sha256") != event_set_sha:
        raise CryptoRadarForwardAnalysisError("forward event set no longer matches summary")
    if source.get("outcome_count") != len(outcomes) or source.get("outcome_set_sha256") != outcome_set_sha:
        raise CryptoRadarForwardAnalysisError("forward outcome set no longer matches summary")
    protocol, protocol_sha = load_analysis_protocol(protocol_path)
    current = now or datetime.now(timezone.utc)
    analysis = build_forward_analysis(
        events,
        outcomes,
        forward_summary=summary,
        protocol=protocol,
        protocol_sha256=protocol_sha,
        now=current,
    )
    root = _forward_root(reports_root)
    _atomic_write_json(root, root / ANALYSIS_FILE, analysis)
    return analysis


def read_forward_analysis(
    reports_root: Path | str = REPORTS_DIR,
    *,
    protocol_path: Path | str = DEFAULT_ANALYSIS_PROTOCOL_PATH,
) -> dict | None:
    path = Path(reports_root) / "automation" / FORWARD_ROOT_NAME / ANALYSIS_FILE
    if not path.exists():
        return None
    try:
        analysis = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CryptoRadarForwardAnalysisError(f"invalid forward analysis: {exc}") from exc
    if analysis.get("kind") != ANALYSIS_KIND:
        raise CryptoRadarForwardAnalysisError("unexpected forward analysis kind")
    if analysis.get("analysis_sha256") != _self_hash(analysis, "analysis_sha256"):
        raise CryptoRadarForwardAnalysisError("forward analysis hash mismatch")
    protocol, protocol_sha = load_analysis_protocol(protocol_path)
    if analysis.get("analysis_protocol_sha256") != protocol_sha:
        raise CryptoRadarForwardAnalysisError("forward analysis protocol binding mismatch")
    if analysis.get("source_forward_config_sha256") != protocol["source_forward_config_sha256"]:
        raise CryptoRadarForwardAnalysisError("forward analysis config binding mismatch")
    return analysis
