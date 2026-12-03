"""按冻结协议执行严格 PIT 回放（参数全部来自协议，不由人手输）。

为什么需要这一层：v72–v74 的做法是把"固定命令"写在交接文档里，靠人把
`--rebalance 5 --top 10 --cash 1000000 --start-date ... --as-of ...` 抄对。
协议是预注册的，参数漂移一旦发生，事后再校验只能拒绝，不能挽回；把参数从协议 JSON
里读出来，漂移就变成不可能，而不是"需要检查"。

本模块只做编排：读协议 -> 组装参数 -> 跑 ScreenBacktest -> 写审计 + 不可变证据包。
它不含任何阈值/权重，也不做任何晋级判断。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from quantbox.core.fees import ASHARE_FEES
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.research.strict_evidence import (
    build_evidence,
    check_protocol_conformance,
    load_protocol,
    write_evidence,
)

AUDIT_SUBDIR = ("automation", "strict_pit_replay")
EVIDENCE_SUBDIR = ("automation", "strict_pit_evidence")

# 协议 windows 里的 window_id -> 键名
WINDOW_KEYS = {"A2": "minimum_window", "A3": "expanding_window"}


class StrictRunError(RuntimeError):
    """协议执行失败（参数/窗口/证据任一环 fail-closed）。"""


def resolve_window(window_id: str, *, as_of: str | None = None,
                   protocol: dict | None = None) -> dict:
    """把 window_id 解析成 {start_date, as_of, verdict_type}。

    A2 的 as_of 由协议钉死。A3 只允许向前扩展，因此必须显式给出 as_of，
    且不得早于 A2 的 as_of（由 check_protocol_conformance 复核）。
    """
    proto = protocol if protocol is not None else load_protocol()
    windows = proto.get("windows") or {}
    key = WINDOW_KEYS.get(window_id.upper())
    if key is None or key not in windows:
        raise StrictRunError(
            f"unknown window_id {window_id!r}; protocol declares "
            f"{sorted(WINDOW_KEYS)}"
        )
    window = windows[key]
    start_date = window.get("start_date")
    if not start_date:
        raise StrictRunError(f"protocol window {key} has no frozen start_date")
    resolved_as_of = window.get("as_of") or as_of
    if window.get("as_of") and as_of and as_of != window["as_of"]:
        raise StrictRunError(
            f"window {window_id} freezes as_of={window['as_of']}; refusing "
            f"caller-supplied as_of={as_of}"
        )
    if not resolved_as_of:
        raise StrictRunError(
            f"window {window_id} requires an explicit --as-of "
            "(only_forward_expansion); protocol does not freeze one"
        )
    return {
        "window_id": window.get("window_id", window_id.upper()),
        "start_date": start_date,
        "as_of": resolved_as_of,
        "verdict_type": window.get("verdict_type"),
    }


def protocol_parameters(*, protocol: dict | None = None) -> dict:
    """协议冻结参数 -> ScreenBacktest / 证据包参数集（不含 config_hash）。"""
    proto = protocol if protocol is not None else load_protocol()
    fixed = proto.get("fixed_parameters") or {}
    missing = [
        key for key in (
            "rebalance_days", "top_n", "cash", "primary_config", "with_events",
            "pit_aware", "strict_pit_replay", "min_technical_history_bars",
            "max_stale_days",
        )
        if key not in fixed
    ]
    if missing:
        raise StrictRunError(f"protocol fixed_parameters missing {missing}")
    return {
        "primary_config": fixed["primary_config"],
        "rebalance_days": int(fixed["rebalance_days"]),
        "top_n": int(fixed["top_n"]),
        "cash": float(fixed["cash"]),
        "with_events": bool(fixed["with_events"]),
        "pit_aware": bool(fixed["pit_aware"]),
        "strict_pit_replay": bool(fixed["strict_pit_replay"]),
        "min_technical_history_bars": int(fixed["min_technical_history_bars"]),
        "max_stale_days": int(fixed["max_stale_days"]),
        "fees": {
            "commission_rate": ASHARE_FEES.commission_rate,
            "min_commission": ASHARE_FEES.min_commission,
            "stamp_tax_sell": ASHARE_FEES.stamp_tax_sell,
            "slippage_bps": float(ASHARE_FEES.slippage_bps),
        },
    }


def write_strict_audit(
    audit: dict, parameters: dict, *, valid: bool,
    report_root: Path | str = REPORTS_DIR,
) -> Path:
    """通过与否都落审计 JSON：通过却不留制品会让结果只存在于终端。"""
    payload = {
        "schema_version": 1,
        "kind": "ashare-strict-pit-replay-audit",
        "status": (
            "passed_data_gates_diagnostic_only" if valid
            else "blocked_not_valid_for_inference"
        ),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "parameters": parameters,
        "audit": audit,
        "metrics_published": False,
        "eligible_for_parameter_selection": False,
        "eligible_for_validation": False,
        "eligible_for_holdout": False,
        "eligible_for_promotion": False,
    }
    audit_dir = Path(report_root).joinpath(*AUDIT_SUBDIR)
    audit_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    audit_path = audit_dir / f"audit_{stamp}.json"
    tmp = audit_path.with_name(audit_path.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(audit_path)
    return audit_path


def write_strict_evidence(
    *, audit: dict, parameters: dict, result: dict,
    start_date: str, as_of: str, metrics: dict | None,
    report_root: Path | str = REPORTS_DIR,
) -> Path:
    price_manifest = result.get("price_manifest")
    if price_manifest is None:
        raise StrictRunError(
            "strict evidence requires price_manifest from ScreenBacktest.run(); "
            "as_of must be set"
        )
    evidence = build_evidence(
        audit=audit,
        parameters=parameters,
        signal_dates=audit.get("signal_dates_used") or [],
        start_date=start_date,
        as_of=as_of,
        price_manifest=price_manifest,
        price_physical_manifest=result.get("price_physical_manifest"),
        metrics=metrics,
    )
    return write_evidence(Path(report_root).joinpath(*EVIDENCE_SUBDIR), evidence)


def run_protocol_window(
    window_id: str,
    *,
    as_of: str | None = None,
    data_root: Path | str = DATA_DIR,
    report_root: Path | str = REPORTS_DIR,
    backtest_factory=None,
) -> dict:
    """按协议跑一个预注册窗口，返回结构化结果（不打印、不判定晋级）。

    返回 {window, parameters, valid_for_inference, blockers, audit_path,
    evidence_path, evidence_error, metrics}。任何参数/窗口违反协议在跑之前就失败。
    """
    from quantbox.research.registry import config_hash

    protocol = load_protocol()
    window = resolve_window(window_id, as_of=as_of, protocol=protocol)
    parameters = protocol_parameters(protocol=protocol)
    parameters["start_date"] = window["start_date"]
    parameters["as_of"] = window["as_of"]
    parameters["window_id"] = window["window_id"]

    violations = check_protocol_conformance(
        parameters, start_date=window["start_date"], as_of=window["as_of"],
        protocol=protocol,
    )
    if violations:
        raise StrictRunError(
            "protocol parameters do not conform (refusing to run): "
            + "; ".join(violations)
        )
    parameters["config_hash"] = config_hash(parameters)

    if backtest_factory is None:
        import pandas as pd

        from quantbox.data.store import DataStore
        from quantbox.research.screen_backtest import ScreenBacktest

        def backtest_factory(params: dict):
            return ScreenBacktest(
                months=1,
                rebalance_days=params["rebalance_days"],
                top_n=params["top_n"],
                cash=params["cash"],
                with_events=params["with_events"],
                pit_aware=params["pit_aware"],
                strict_pit_replay=params["strict_pit_replay"],
                max_stale_days=params["max_stale_days"],
                store=DataStore(Path(data_root)),
                start_date=pd.Timestamp(params["start_date"]),
                as_of=pd.Timestamp(params["as_of"]),
            )

    backtest = backtest_factory(parameters)
    result = backtest.run()
    audit = result.get("strict_replay_audit") or {}
    valid = bool(audit.get("valid_for_inference"))

    audit_path = write_strict_audit(
        audit, parameters, valid=valid, report_root=report_root,
    )
    metrics = None
    if valid:
        metrics = (
            (result.get("sims") or {}).get(parameters["primary_config"]) or {}
        ).get("metrics")

    evidence_path: Path | None = None
    evidence_error: str | None = None
    try:
        evidence_path = write_strict_evidence(
            audit=audit, parameters=parameters, result=result,
            start_date=window["start_date"], as_of=window["as_of"],
            metrics=metrics, report_root=report_root,
        )
    except (RuntimeError, StrictRunError) as exc:
        evidence_error = str(exc)

    return {
        "window": window,
        "parameters": parameters,
        "valid_for_inference": valid,
        "blockers": list(audit.get("blockers") or []),
        "signal_dates": list(audit.get("signal_dates_used") or []),
        "audit_path": audit_path,
        "evidence_path": evidence_path,
        "evidence_error": evidence_error,
        "metrics": metrics,
        "eligible_for_parameter_selection": False,
        "eligible_for_validation": False,
        "eligible_for_holdout": False,
        "eligible_for_promotion": False,
    }
