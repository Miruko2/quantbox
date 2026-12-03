"""Aggregate analysis of crypto radar historical replay results.

Reads one or more replay signal files and produces a structured breakdown
of forward performance by symbol, BTC regime, UTC hour, score bucket, and
volume-ratio bucket.  This is purely descriptive research tooling.

Design constraints:
- Read-only: never modifies replay artifacts or live data.
- No parameter optimization: reports what happened, does not search.
- All output marked ``source=replay_analysis``, ``eligible_for_formal_judgment=false``.
- Deterministic given the same input files (sha256 verified).
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quantbox.market.crypto_radar_replay import (
    REPLAY_SCHEMA_DIR,
    REPLAY_SCHEMA_VERSION,
    SETTLEMENT_SEMANTICS_ID,
)
from quantbox.paths import REPORTS_DIR

# 内容寻址哈希：唯一实现在 quantbox/core/hashing.py。此处保留私有别名以免
# 改动调用点与测试导入；不要在本文件重新实现，副本漂移会让跨模块交叉校验失效。
from quantbox.core.hashing import (
    canonical_json as _canonical_bytes,  # noqa: F401 - 有意 re-export: 调用点与测试按模块私有名导入
    sha256_payload as _sha256_payload,
)

REPLAY_ROOT_NAME = "crypto_radar_replay"
ANALYSIS_SCHEMA_VERSION = 2

# Regime thresholds from frozen forward config v1
BTC_TREND_THRESHOLD = 0.02
BTC_HIGH_RANGE = 0.08


class ReplayAnalysisError(RuntimeError):
    """Fail-closed analysis error."""
def _iso_z(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_z(value: Any) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_replay_signals(reports_root: Path | str = REPORTS_DIR) -> list[dict]:
    """Load a coherent set of v2 replay runs or fail closed.

    Legacy v1 artifacts intentionally live outside ``REPLAY_SCHEMA_DIR`` and
    are never considered by this loader.  Within the v2 namespace, malformed
    schema, mixed configs, overlapping windows, and duplicate signal keys are
    hard errors rather than silently biased aggregates.
    """
    replay_root = Path(reports_root) / "automation" / REPLAY_ROOT_NAME
    root = replay_root / REPLAY_SCHEMA_DIR
    legacy_files = sorted(replay_root.glob("*/signals.json")) if replay_root.exists() else []
    if not root.exists():
        if legacy_files:
            raise ReplayAnalysisError(
                "legacy replay v1 artifacts are invalidated; no valid v2 replay is available"
            )
        return []

    if not root.is_dir():
        raise ReplayAnalysisError(f"replay v2 namespace is not a directory: {root}")
    entries = sorted(root.iterdir(), key=lambda path: path.name)
    unexpected = [path for path in entries if not path.is_dir()]
    if unexpected:
        raise ReplayAnalysisError(f"unexpected artifact in replay v2 namespace: {unexpected[0]}")

    runs: list[dict] = []
    for run_dir in entries:
        signals_file = run_dir / "signals.json"
        summary_file = run_dir / "summary.json"
        if not signals_file.is_file() or not summary_file.is_file():
            raise ReplayAnalysisError(f"partial replay run is not analyzable: {run_dir}")
        try:
            data = json.loads(signals_file.read_text(encoding="utf-8"))
            summary = json.loads(summary_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ReplayAnalysisError(f"invalid replay artifact in {run_dir}: {exc}") from exc
        if not isinstance(data, dict):
            raise ReplayAnalysisError(f"replay artifact is not an object: {signals_file}")
        if not isinstance(summary, dict):
            raise ReplayAnalysisError(f"replay artifact is not an object: {summary_file}")
        if data.get("schema_version") != REPLAY_SCHEMA_VERSION:
            raise ReplayAnalysisError(
                f"unsupported replay schema in {signals_file}: {data.get('schema_version')}"
            )
        if data.get("source") != "historical_replay":
            raise ReplayAnalysisError(f"unexpected replay source in {signals_file}")
        if data.get("settlement_semantics") != SETTLEMENT_SEMANTICS_ID:
            raise ReplayAnalysisError(f"replay settlement semantics mismatch in {signals_file}")
        run_id = data.get("run_id")
        if not isinstance(run_id, str) or run_id != run_dir.name:
            raise ReplayAnalysisError(f"replay run id/path mismatch in {signals_file}")
        config_sha = data.get("config_sha256")
        if not isinstance(config_sha, str) or re.fullmatch(r"[0-9a-f]{64}", config_sha) is None:
            raise ReplayAnalysisError(f"replay config hash must be 64 lowercase hex in {signals_file}")
        raw_signals = data.get("signals")
        if not isinstance(raw_signals, list) or data.get("count") != len(raw_signals):
            raise ReplayAnalysisError(f"replay signal count mismatch in {signals_file}")
        artifact_sha = data.get("signals_sha256")
        if not isinstance(artifact_sha, str) or re.fullmatch(r"[0-9a-f]{64}", artifact_sha) is None:
            raise ReplayAnalysisError(f"replay artifact hash missing or malformed in {signals_file}")
        hash_body = {k: v for k, v in data.items() if k != "signals_sha256"}
        if artifact_sha != _sha256_payload(hash_body):
            raise ReplayAnalysisError(f"replay artifact hash mismatch in {signals_file}")
        window = data.get("replay_window")
        if not isinstance(window, dict):
            raise ReplayAnalysisError(f"replay window missing in {signals_file}")
        try:
            start = _parse_z(window.get("start"))
            end = _parse_z(window.get("end"))
        except (TypeError, ValueError) as exc:
            raise ReplayAnalysisError(f"invalid replay window in {signals_file}") from exc
        if start >= end:
            raise ReplayAnalysisError(f"empty replay window in {signals_file}")

        summary_sha = summary.get("replay_sha256")
        if not isinstance(summary_sha, str) or re.fullmatch(r"[0-9a-f]{64}", summary_sha) is None:
            raise ReplayAnalysisError(f"replay summary hash missing or malformed in {summary_file}")
        summary_hash_body = {
            key: value for key, value in summary.items()
            if key not in {"replay_sha256", "generated_at"}
        }
        if summary_sha != _sha256_payload(summary_hash_body):
            raise ReplayAnalysisError(f"replay summary hash mismatch in {summary_file}")
        summary_window = summary.get("replay_window")
        if not isinstance(summary_window, dict):
            raise ReplayAnalysisError(f"replay summary window missing in {summary_file}")
        summary_bindings = (
            summary.get("schema_version") == REPLAY_SCHEMA_VERSION
            and summary.get("source") == "historical_replay"
            and summary.get("settlement_semantics") == SETTLEMENT_SEMANTICS_ID
            and summary.get("run_id") == run_id
            and summary.get("config_sha256") == config_sha
            and summary.get("signals_sha256") == artifact_sha
            and summary_window.get("start") == window.get("start")
            and summary_window.get("end") == window.get("end")
        )
        if not summary_bindings:
            raise ReplayAnalysisError(f"replay summary/signals binding mismatch in {run_dir}")
        runs.append({
            "run_id": run_id,
            "config_sha256": config_sha,
            "start": start,
            "end": end,
            "signals": raw_signals,
        })

    if not runs:
        if legacy_files:
            raise ReplayAnalysisError(
                "legacy replay v1 artifacts are invalidated; no valid v2 replay is available"
            )
        return []
    config_hashes = {run["config_sha256"] for run in runs}
    if len(config_hashes) != 1:
        raise ReplayAnalysisError(
            f"mixed replay configs are not aggregatable: {sorted(config_hashes)}"
        )

    ordered = sorted(runs, key=lambda run: (run["start"], run["end"], run["run_id"]))
    for previous, current in zip(ordered, ordered[1:]):
        if current["start"] < previous["end"]:
            raise ReplayAnalysisError(
                "overlapping replay windows are not aggregatable: "
                f"{previous['run_id']} and {current['run_id']}"
            )

    signals: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()
    for run in ordered:
        for raw_signal in run["signals"]:
            if not isinstance(raw_signal, dict):
                raise ReplayAnalysisError(f"non-object signal in replay run {run['run_id']}")
            symbol = str(raw_signal.get("symbol") or "")
            signal_close = str(raw_signal.get("signal_close") or "")
            try:
                signal_time = _parse_z(signal_close)
            except (TypeError, ValueError) as exc:
                raise ReplayAnalysisError(
                    f"invalid signal timestamp in replay run {run['run_id']}"
                ) from exc
            if not symbol or not (run["start"] <= signal_time < run["end"]):
                raise ReplayAnalysisError(
                    f"signal outside replay window in run {run['run_id']}: {symbol}|{signal_close}"
                )
            canonical_signal_close = _iso_z(signal_time)
            key = (symbol, canonical_signal_close)
            if key in seen_keys:
                raise ReplayAnalysisError(
                    f"duplicate replay signal key: {symbol}|{canonical_signal_close}"
                )
            seen_keys.add(key)
            signal = dict(raw_signal)
            signal["_run_id"] = run["run_id"]
            signal["_config_sha256"] = run["config_sha256"]
            signals.append(signal)
    return signals


def _filter_starting(signals: list[dict]) -> list[dict]:
    """Keep only starting-state signals with mature T+24 outcomes."""
    result = []
    for sig in signals:
        if sig.get("state") != "starting":
            continue
        outcomes = sig.get("outcomes") or {}
        t24 = outcomes.get("T+24h")
        if t24 is None or t24.get("net_return") is None:
            continue
        result.append(sig)
    return result


# ---------------------------------------------------------------------------
# Regime classification
# ---------------------------------------------------------------------------

def classify_regime(relative_btc_24h: float | None) -> str:
    """Classify BTC regime based on 24h relative performance."""
    if relative_btc_24h is None:
        return "unknown"
    if relative_btc_24h > BTC_TREND_THRESHOLD:
        return "btc_up"
    if relative_btc_24h < -BTC_TREND_THRESHOLD:
        return "btc_down"
    return "btc_sideways"


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def _stats(values: list[float]) -> dict:
    """Compute descriptive statistics for a list of returns."""
    n = len(values)
    if n == 0:
        return {"n": 0}
    mean = sum(values) / n
    sorted_v = sorted(values)
    median = sorted_v[n // 2] if n % 2 == 1 else (sorted_v[n // 2 - 1] + sorted_v[n // 2]) / 2
    positive = sum(1 for v in values if v > 0)
    variance = sum((v - mean) ** 2 for v in values) / n if n > 1 else 0.0
    std = math.sqrt(variance)
    # 95% CI for mean (normal approx)
    ci_half = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean": round(mean, 6),
        "median": round(median, 6),
        "std": round(std, 6),
        "positive_ratio": round(positive / n, 4),
        "ci_95_lower": round(mean - ci_half, 6),
        "ci_95_upper": round(mean + ci_half, 6),
        "min": round(sorted_v[0], 6),
        "max": round(sorted_v[-1], 6),
    }


def _extract_returns(signals: list[dict], horizon: str = "T+24h") -> list[float]:
    """Extract net returns for a given horizon from signal list."""
    returns = []
    for sig in signals:
        outcomes = sig.get("outcomes") or {}
        h = outcomes.get(horizon)
        if h and h.get("net_return") is not None:
            returns.append(float(h["net_return"]))
    return returns


# ---------------------------------------------------------------------------
# Breakdown analysis
# ---------------------------------------------------------------------------

def _group_by(signals: list[dict], key_fn) -> dict[str, list[dict]]:
    """Group signals by a key function."""
    groups: dict[str, list[dict]] = {}
    for sig in signals:
        key = key_fn(sig)
        groups.setdefault(key, []).append(sig)
    return groups


def _breakdown(signals: list[dict], horizon: str = "T+24h") -> dict:
    """Compute stats for a group of signals."""
    returns = _extract_returns(signals, horizon)
    return _stats(returns)


def _symbol_breakdown(signals: list[dict], horizon: str) -> dict:
    groups = _group_by(signals, lambda s: s.get("symbol", "unknown"))
    return {k: _breakdown(v, horizon) for k, v in sorted(groups.items())}


def _regime_breakdown(signals: list[dict], horizon: str) -> dict:
    groups = _group_by(signals, lambda s: classify_regime(s.get("relative_btc_24h")))
    return {k: _breakdown(v, horizon) for k, v in sorted(groups.items())}


def _hour_breakdown(signals: list[dict], horizon: str) -> dict:
    def hour_key(sig):
        try:
            dt = _parse_z(sig["signal_close"])
            return f"{dt.hour:02d}"
        except (KeyError, ValueError):
            return "unknown"
    groups = _group_by(signals, hour_key)
    return {k: _breakdown(v, horizon) for k, v in sorted(groups.items())}


def _score_bucket(score: float | None) -> str:
    if score is None:
        return "unknown"
    if score >= 85:
        return "85+"
    if score >= 75:
        return "75-85"
    if score >= 70:
        return "70-75"
    return "<70"


def _score_breakdown(signals: list[dict], horizon: str) -> dict:
    groups = _group_by(signals, lambda s: _score_bucket(s.get("score")))
    return {k: _breakdown(v, horizon) for k, v in sorted(groups.items())}


def _volume_bucket(ratio: float | None) -> str:
    if ratio is None:
        return "unknown"
    if ratio >= 4.0:
        return "4x+"
    if ratio >= 2.5:
        return "2.5-4x"
    if ratio >= 1.5:
        return "1.5-2.5x"
    return "<1.5x"


def _volume_breakdown(signals: list[dict], horizon: str) -> dict:
    def vol_key(sig):
        snap = sig.get("signal_snapshot") or {}
        return _volume_bucket(snap.get("volume_ratio"))
    groups = _group_by(signals, vol_key)
    return {k: _breakdown(v, horizon) for k, v in sorted(groups.items())}


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def run_analysis(
    *,
    reports_root: Path | str = REPORTS_DIR,
    horizons: list[str] | None = None,
) -> dict:
    """Run full breakdown analysis on all available replay signals.

    Returns a structured analysis report dict.
    """
    if horizons is None:
        horizons = ["T+1h", "T+4h", "T+24h", "T+72h"]

    all_signals = load_replay_signals(reports_root)
    if not all_signals:
        return {
            "schema_version": ANALYSIS_SCHEMA_VERSION,
            "source": "replay_analysis",
            "status": "no_data",
            "eligible_for_formal_judgment": False,
            "message": "No replay signal files found.",
        }

    starting = _filter_starting(all_signals)
    run_ids = sorted(set(s.get("_run_id", "") for s in all_signals))

    # Overall stats per horizon
    overall = {}
    for h in horizons:
        overall[h] = _breakdown(starting, h)

    # Breakdowns (use T+24h as primary)
    primary_h = "T+24h"
    analysis = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "source": "replay_analysis",
        "eligible_for_formal_judgment": False,
        "observation_only": True,
        "generated_at": _iso_z(datetime.now(timezone.utc)),
        "run_ids": run_ids,
        "total_signals_loaded": len(all_signals),
        "starting_with_mature_t24": len(starting),
        "episode_starts": sum(1 for s in starting if s.get("is_episode_start")),
        "horizons_analyzed": horizons,
        "overall": overall,
        "breakdowns_t24": {
            "by_symbol": _symbol_breakdown(starting, primary_h),
            "by_regime": _regime_breakdown(starting, primary_h),
            "by_utc_hour": _hour_breakdown(starting, primary_h),
            "by_score_bucket": _score_breakdown(starting, primary_h),
            "by_volume_ratio": _volume_breakdown(starting, primary_h),
        },
        "regime_thresholds": {
            "btc_trend": BTC_TREND_THRESHOLD,
            "btc_high_range": BTC_HIGH_RANGE,
        },
    }

    # Deterministic hash (exclude generated_at)
    hash_body = {k: v for k, v in analysis.items() if k != "generated_at"}
    analysis["analysis_sha256"] = _sha256_payload(hash_body)

    return analysis


def analysis_from_cli(
    *,
    reports_root: str | Path = REPORTS_DIR,
    output: str | Path | None = None,
    json_output: bool = False,
) -> dict:
    """CLI entry point for replay analysis."""
    result = run_analysis(reports_root=reports_root)

    if output:
        out_path = Path(output)
        _atomic_write_json(out_path, result)

    return result


# ---------------------------------------------------------------------------
# Research summary generation
# ---------------------------------------------------------------------------

def _iid_interval_direction(stats: dict) -> str:
    """Describe whether the unclustered IID interval excludes zero."""
    if stats.get("n", 0) < 20:
        return "insufficient_sample"
    lower = stats.get("ci_95_lower", 0)
    upper = stats.get("ci_95_upper", 0)
    if lower > 0:
        return "iid_descriptive_positive"
    if upper < 0:
        return "iid_descriptive_negative"
    return "inconclusive"


def generate_research_summary(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> dict:
    """Generate a structured research summary from replay analysis.

    Describes buckets whose unclustered IID intervals exclude zero.  Replay
    signals are clustered, so these are directions rather than formal
    significance claims.  This does NOT search for parameters or modify the
    frozen config.
    """
    analysis = run_analysis(reports_root=reports_root)
    if analysis.get("status") == "no_data":
        return {
            "schema_version": ANALYSIS_SCHEMA_VERSION,
            "source": "replay_research_summary",
            "status": "no_data",
            "eligible_for_formal_judgment": False,
        }

    overall_t24 = (analysis.get("overall") or {}).get("T+24h", {})
    breakdowns = analysis.get("breakdowns_t24", {})

    # Classify each breakdown bucket
    findings: list[dict] = []
    for dimension, buckets in breakdowns.items():
        for bucket_name, stats in buckets.items():
            sig = _iid_interval_direction(stats)
            findings.append({
                "dimension": dimension,
                "bucket": bucket_name,
                "n": stats.get("n", 0),
                "mean": stats.get("mean"),
                "positive_ratio": stats.get("positive_ratio"),
                "ci_95": [stats.get("ci_95_lower"), stats.get("ci_95_upper")],
                "iid_interval_direction": sig,
            })

    # Sort descriptive positive direction first, then by mean descending.
    findings.sort(key=lambda f: (
        0 if f["iid_interval_direction"] == "iid_descriptive_positive" else
        1 if f["iid_interval_direction"] == "inconclusive" else
        2 if f["iid_interval_direction"] == "insufficient_sample" else 3,
        -(f["mean"] or -999),
    ))

    # Key observations
    positive_buckets = [
        f for f in findings
        if f["iid_interval_direction"] == "iid_descriptive_positive"
    ]
    negative_buckets = [
        f for f in findings
        if f["iid_interval_direction"] == "iid_descriptive_negative"
    ]
    best_conditions = [f for f in findings if (f["mean"] or -1) > 0 and f["n"] >= 20]
    worst_conditions = [f for f in findings if (f["mean"] or 0) < -0.005 and f["n"] >= 20]

    # Replay rows are clustered around the same episodes and cannot be treated as
    # independent observations.  Keep the IID interval as a descriptive signal,
    # but reserve formal judgment for the frozen forward cluster protocol.
    overall_sig = _iid_interval_direction(overall_t24)
    if overall_sig == "iid_descriptive_negative":
        verdict = "descriptive_negative_direction"
    elif overall_sig == "iid_descriptive_positive":
        verdict = "descriptive_positive_direction"
    else:
        verdict = "inconclusive_overall"

    summary = {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "source": "replay_research_summary",
        "eligible_for_formal_judgment": False,
        "observation_only": True,
        "generated_at": _iso_z(datetime.now(timezone.utc)),
        "sample_size": overall_t24.get("n", 0),
        "episode_starts": analysis.get("episode_starts", 0),
        "overall_t24": {
            "mean": overall_t24.get("mean"),
            "median": overall_t24.get("median"),
            "positive_ratio": overall_t24.get("positive_ratio"),
            "ci_95": [overall_t24.get("ci_95_lower"), overall_t24.get("ci_95_upper")],
            "iid_interval_direction": overall_sig,
        },
        "verdict": verdict,
        "descriptive_positive_conditions": positive_buckets,
        "descriptive_negative_conditions": negative_buckets,
        "best_conditions": best_conditions[:5],
        "worst_conditions": worst_conditions[:5],
        "all_findings": findings,
        "v2_design_observations": _derive_v2_observations(findings, overall_t24),
        "caveats": [
            "historical_replay_not_live_data",
            "iid_interval_is_descriptive_not_formal_due_to_clustered_signals",
            "formal_judgment_requires_frozen_forward_cluster_protocol",
            "no_funding_rate_or_oi_in_replay",
            "fixed_symbol_list_not_dynamic_universe",
            "multiple_comparison_not_corrected",
            "does_not_constitute_trading_advice",
        ],
    }

    hash_body = {k: v for k, v in summary.items() if k != "generated_at"}
    summary["summary_sha256"] = _sha256_payload(hash_body)
    return summary


def _derive_v2_observations(findings: list[dict], overall: dict) -> list[str]:
    """Derive descriptive observations for potential v2 design direction.

    These are observations only — NOT parameter recommendations.
    """
    obs: list[str] = []

    # Regime observation
    regime_findings = [f for f in findings if f["dimension"] == "by_regime"]
    sideways = next((f for f in regime_findings if f["bucket"] == "btc_sideways"), None)
    btc_up = next((f for f in regime_findings if f["bucket"] == "btc_up"), None)
    if sideways and btc_up:
        s_mean = sideways.get("mean") or 0
        u_mean = btc_up.get("mean") or 0
        if s_mean > u_mean + 0.003:
            obs.append(
                f"btc_sideways outperforms btc_up by {(s_mean - u_mean)*100:.2f}% "
                f"(sideways={s_mean*100:.2f}%, up={u_mean*100:.2f}%)"
            )

    # Volume observation
    vol_findings = [f for f in findings if f["dimension"] == "by_volume_ratio"]
    high_vol = next((f for f in vol_findings if f["bucket"] == "4x+"), None)
    low_vol = next((f for f in vol_findings if f["bucket"] == "1.5-2.5x"), None)
    if high_vol and low_vol:
        h_mean = high_vol.get("mean") or 0
        l_mean = low_vol.get("mean") or 0
        if h_mean > l_mean + 0.005:
            obs.append(
                f"volume_ratio>=4x outperforms 1.5-2.5x by {(h_mean - l_mean)*100:.2f}% "
                f"(4x+={h_mean*100:.2f}%, 1.5-2.5x={l_mean*100:.2f}%)"
            )

    # Score observation
    score_findings = [f for f in findings if f["dimension"] == "by_score_bucket"]
    if len(score_findings) >= 2:
        means = [(f["bucket"], f.get("mean") or 0) for f in score_findings if f["n"] >= 20]
        if means:
            means.sort(key=lambda x: -x[1])
            if means[0][1] > means[-1][1] + 0.003:
                obs.append(
                    f"score bucket '{means[0][0]}' best ({means[0][1]*100:.2f}%) vs "
                    f"'{means[-1][0]}' worst ({means[-1][1]*100:.2f}%); "
                    "higher composite score does not monotonically predict returns"
                )

    # Overall
    overall_mean = overall.get("mean") or 0
    if overall_mean < -0.003:
        obs.append(
            f"overall T+24h replay mean is negative ({overall_mean*100:.2f}%); "
            "v1 config as-is unlikely to pass formal judgment"
        )

    if not obs:
        obs.append("insufficient differentiation across conditions in current sample")

    return obs


# ---------------------------------------------------------------------------
# Markdown report generation
# ---------------------------------------------------------------------------

def generate_markdown_report(
    *,
    reports_root: Path | str = REPORTS_DIR,
) -> str:
    """Generate a complete markdown research report from replay data.

    Combines analysis breakdowns, research summary, and consistency check
    into a single human-readable document.
    """
    summary = generate_research_summary(reports_root=reports_root)
    if summary.get("status") == "no_data":
        return "# Crypto 雷达回放研究报告\n\n无可用回放数据。\n"

    analysis = run_analysis(reports_root=reports_root)
    overall = summary.get("overall_t24", {})
    verdict = summary.get("verdict", "unknown")
    n = summary.get("sample_size", 0)
    episodes = summary.get("episode_starts", 0)

    lines: list[str] = []
    lines.append("## Crypto 雷达 v1 历史回放研究报告")
    lines.append("")
    lines.append(f"生成时间：{summary.get('generated_at', '?')}")
    lines.append(f"数据来源：historical_replay（OKX 1h K线，固定 20 币种）")
    lines.append(f"样本量：{n} starting signals，{episodes} independent episodes")
    lines.append("")

    # Executive summary
    lines.append("### 结论")
    lines.append("")
    verdict_map = {
        "descriptive_negative_direction": "描述性结果偏负（IID 置信区间不构成正式结论）",
        "descriptive_positive_direction": "描述性结果偏正（IID 置信区间不构成正式结论）",
        "inconclusive_overall": "尚不确定（CI 包含零）",
    }
    lines.append(f"**{verdict_map.get(verdict, verdict)}**")
    lines.append("")
    lines.append(
        f"T+24h 净收益：mean={overall.get('mean', 0)*100:.2f}%，"
        f"median={overall.get('median', 0)*100:.2f}%，"
        f"正收益比={overall.get('positive_ratio', 0)*100:.1f}%"
    )
    ci = overall.get("ci_95", [0, 0])
    lines.append(f"95% CI：[{ci[0]*100:.2f}%, {ci[1]*100:.2f}%]")
    lines.append("")

    # Breakdown tables
    breakdowns = analysis.get("breakdowns_t24", {})
    dim_names = {
        "by_regime": "BTC 市场环境",
        "by_score_bucket": "雷达分数",
        "by_volume_ratio": "量比",
        "by_symbol": "币种",
        "by_utc_hour": "UTC 时段",
    }
    for dim_key, dim_label in dim_names.items():
        buckets = breakdowns.get(dim_key, {})
        if not buckets:
            continue
        lines.append(f"### 按{dim_label}")
        lines.append("")
        lines.append("| 条件 | n | 均值 | 中位数 | 正收益比 | 95% CI |")
        lines.append("|------|---|------|--------|---------|--------|")
        for name, stats in sorted(buckets.items(), key=lambda x: -(x[1].get("mean") or 0)):
            if stats.get("n", 0) == 0:
                continue
            s_ci = [stats.get("ci_95_lower", 0), stats.get("ci_95_upper", 0)]
            lines.append(
                f"| {name} | {stats['n']} | {stats.get('mean', 0)*100:.2f}% "
                f"| {stats.get('median', 0)*100:.2f}% | {stats.get('positive_ratio', 0)*100:.1f}% "
                f"| [{s_ci[0]*100:.2f}%, {s_ci[1]*100:.2f}%] |"
            )
        lines.append("")

    # v2 observations
    obs = summary.get("v2_design_observations", [])
    if obs:
        lines.append("### v2 设计方向观察")
        lines.append("")
        for o in obs:
            lines.append(f"- {o}")
        lines.append("")

    # Caveats
    lines.append("### 方法论与局限")
    lines.append("")
    lines.append("- 历史回放使用固定 20 币种列表，非实时动态 universe")
    lines.append("- 无历史 funding rate / open interest 数据（偏保守）")
    lines.append("- 入场规则：signal bar close 后下一根 K 线开盘价，20bps 往返成本")
    lines.append("- 12h episode cooldown 与实时雷达一致")
    lines.append("- 多重比较未校正（各桶 CI 独立计算）")
    lines.append("- 不构成交易建议，不替代实时前向积累的正式判定")
    lines.append("")
    lines.append(f"---\n*report_sha256: {summary.get('summary_sha256', '?')[:16]}*")

    return "\n".join(lines)
