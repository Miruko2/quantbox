"""A3-adjudicator：把冻结协议的正式门变成可执行判定。

此前 `ScreenBacktest.run()` 只产出 base sims 和 Rank IC，而协议
`ashare_strict_pit_decision_v1.verdict_rules.formal_gate_two_complete_months`
要求六个门：主指标、2x 成本后超额、Beta 调整 alpha、至少两个正超额月、
单月贡献 <80%、单股贡献 <50%。数据齐了但没有判定器 = 白等两个月，所以这一层要提前建好。

三条纪律写在代码里而不是文档里：
1. **阈值全部复用 `harness`** 里已冻结的实现（`_tradability_stats` / `_tradability_failure` /
   `MIN_POSITIVE_EXCESS_MONTHS` 等），不在这里另写一套数字；
2. **完整月定义按协议**：该月每个交易日都有 accepted PIT/events，且该月最后一个交易日的
   T+rebalance 也已在窗口内成熟；不足两个完整月固定 `blocked_continue_collecting`；
3. **结果三选一且不可人为挑选**：全过 → `needs_validation`（不是晋级、不是交易许可）；
   样本充足而任一门失败 → `reject_frozen_v1`；数据不足 → `blocked_continue_collecting`。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantbox.core.provenance import describe_code_commit_source
from quantbox.paths import DATA_DIR, REPORTS_DIR
from quantbox.research.strict_evidence import (
    _canonical_json,
    _sha256_bytes,
    build_price_manifest,
    check_protocol_conformance,
    compute_price_logical_sha,
    get_code_commit,
    get_code_commit_provenance,
    load_protocol,
    protocol_sha256,
)
from quantbox.research.strict_runner import (
    StrictRunError,
    protocol_parameters,
    resolve_window,
)

ADJUDICATION_SUBDIR = ("automation", "strict_pit_adjudication")
ADJUDICATION_KIND = "ashare_strict_pit_adjudication"
COST_STRESS_MULTIPLE = 2.0
DISCLOSURE_COST_STRESS_MULTIPLE = 5.0
MIN_COMPLETE_MONTHS = 2
ADJUDICATION_POLICY_PATH = (
    Path(__file__).parent
    / "protocols"
    / "ashare_strict_pit_adjudication_safety_v1.json"
)

# 正式门的权威语料默认月份。冻结协议预注册的首对月份原为 8+9 月，但
# 2026-08-13 已确认是永久语料缺口，8 月不可能满足冻结的“完整月”定义；因此
# 顺延到首个可行组合 9+10 月。这里只改变 corpus authority 的默认分母月份，
# 不改变协议的“任意两个完整月”规则、六个正式门或其阈值。
FORMAL_WINDOW_ID = "A3"
FORMAL_MONTHS = ("2026-09", "2026-10")

VERDICT_NEEDS_VALIDATION = "needs_validation"
VERDICT_REJECT = "reject_frozen_v1"
VERDICT_BLOCKED = "blocked_continue_collecting"


class AdjudicationError(RuntimeError):
    """判定无法在可信输入上进行（fail-closed，不产出 verdict）。"""


def load_adjudication_policy() -> dict:
    """读取并校验 A3 安全附录；它不替代也不修改冻结 v1 协议。"""
    try:
        policy = json.loads(ADJUDICATION_POLICY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdjudicationError(
            f"adjudication safety policy unreadable: {exc}"
        ) from exc
    expected = {
        "policy_id": "ashare_strict_pit_adjudication_safety_v1",
        "status": "frozen",
    }
    for key, value in expected.items():
        if policy.get(key) != value:
            raise AdjudicationError(
                f"adjudication safety policy {key}={policy.get(key)!r}; "
                f"expected {value!r}"
            )
    scope = policy.get("scope") or {}
    if scope.get("protocol_id") != "ashare_strict_pit_decision_v1":
        raise AdjudicationError("adjudication safety policy protocol scope mismatch")
    if scope.get("window_id") != FORMAL_WINDOW_ID:
        raise AdjudicationError("adjudication safety policy window scope mismatch")
    schedule = policy.get("formal_month_schedule") or {}
    if tuple(schedule.get("authority_default_months") or ()) != FORMAL_MONTHS:
        raise AdjudicationError("adjudication safety policy month schedule mismatch")
    disclosure = policy.get("cost_stress_disclosure") or {}
    if float(disclosure.get("multiple") or 0) != DISCLOSURE_COST_STRESS_MULTIPLE:
        raise AdjudicationError("adjudication safety policy 5x multiple mismatch")
    if disclosure.get("blocking_alpha_gate") is not False:
        raise AdjudicationError("5x disclosure must remain a non-blocking alpha gate")
    if disclosure.get("eligible_to_change_verdict") is not False:
        raise AdjudicationError("5x disclosure must not be eligible to change verdict")
    if float(disclosure.get("formal_gate_cost_multiple") or 0) != COST_STRESS_MULTIPLE:
        raise AdjudicationError("formal alpha gates must remain on the frozen 2x cost")
    guard = policy.get("lookahead_guard") or {}
    if guard.get("blocking") is not True:
        raise AdjudicationError("lookahead guard must remain blocking")
    if guard.get("failure_action") != "raise_without_verdict_or_artifact":
        raise AdjudicationError("lookahead guard failure action must remain fail-closed")
    return policy


def adjudication_policy_sha256(policy: dict | None = None) -> str:
    """安全附录的规范化 SHA；换行风格不应改变策略身份。"""
    return _sha256_bytes(_canonical_json(policy or load_adjudication_policy()))


def _normalised_day(value) -> pd.Timestamp:
    """把日频标签规范化为无时区日期，供前视边界比较。"""
    day = pd.Timestamp(value)
    if pd.isna(day):
        raise ValueError("date is NaT")
    if day.tzinfo is not None:
        day = day.tz_localize(None)
    return day.normalize()


def evaluate_lookahead_guard(
    *,
    prep: dict,
    audit: dict,
    as_of: str,
    rebalance_days: int,
) -> dict:
    """证明正式判定实际消费的日期投影没有越过 ``as_of``。

    磁盘上允许存在 as_of 之后的 PIT/events 文件（历史窗口重跑时很常见）；
    它们只能作为未消费 inventory 出现在 audit 中，不能进入价格、指数、日历、
    信号日或打分键。任一消费路径越界都返回失败，由编排层在计算指标前抛错。
    """
    boundary = _normalised_day(as_of)
    errors: list[str] = []
    evidence: dict[str, object] = {"as_of": str(boundary.date())}

    def _bounds(values, label: str) -> tuple[str | None, str | None, int]:
        days: list[pd.Timestamp] = []
        for value in values:
            try:
                days.append(_normalised_day(value))
            except (TypeError, ValueError):
                errors.append(f"{label}:invalid_date:{value!r}")
        if not days:
            return None, None, 0
        future = sorted({str(day.date()) for day in days if day > boundary})
        if future:
            errors.append(f"{label}:after_as_of:{','.join(future)}")
        return str(min(days).date()), str(max(days).date()), len(days)

    universe = prep.get("universe") or {}
    price_min: pd.Timestamp | None = None
    price_max: pd.Timestamp | None = None
    price_rows = 0
    future_price_symbols: list[str] = []
    for symbol, frame in sorted(universe.items(), key=lambda item: str(item[0])):
        index = getattr(frame, "index", None)
        if index is None or len(index) == 0:
            continue
        try:
            days = [_normalised_day(value) for value in index]
        except (TypeError, ValueError):
            errors.append(f"universe_price:{symbol}:invalid_index")
            continue
        symbol_min, symbol_max = min(days), max(days)
        price_min = symbol_min if price_min is None else min(price_min, symbol_min)
        price_max = symbol_max if price_max is None else max(price_max, symbol_max)
        price_rows += len(days)
        if symbol_max > boundary:
            future_price_symbols.append(str(symbol))
    if future_price_symbols:
        preview = ",".join(future_price_symbols[:10])
        suffix = "..." if len(future_price_symbols) > 10 else ""
        errors.append(f"universe_price:after_as_of:{preview}{suffix}")
    evidence["universe_price_projection"] = {
        "symbols": len(universe),
        "rows": price_rows,
        "min_date": str(price_min.date()) if price_min is not None else None,
        "max_date": str(price_max.date()) if price_max is not None else None,
        "future_symbol_count": len(future_price_symbols),
    }

    index_min, index_max, index_n = _bounds(
        getattr(prep.get("idx_close"), "index", []), "index_bars",
    )
    evidence["index_projection"] = {
        "rows": index_n, "min_date": index_min, "max_date": index_max,
    }
    raw_calendar = prep.get("calendar")
    cal_values = list(raw_calendar) if raw_calendar is not None else []
    cal_min, cal_max, cal_n = _bounds(cal_values, "calendar")
    evidence["calendar_projection"] = {
        "rows": cal_n, "min_date": cal_min, "max_date": cal_max,
    }
    raw_signal_days = prep.get("signal_days")
    signal_values = list(raw_signal_days) if raw_signal_days is not None else []
    sig_min, sig_max, sig_n = _bounds(signal_values, "signal_days")
    evidence["signal_projection"] = {
        "rows": sig_n, "min_date": sig_min, "max_date": sig_max,
    }
    scored_values = list((prep.get("scored_by_day") or {}).keys())
    scored_min, scored_max, scored_n = _bounds(scored_values, "scored_dates")
    evidence["scored_projection"] = {
        "rows": scored_n, "min_date": scored_min, "max_date": scored_max,
    }
    audit_signal_values = list(audit.get("signal_dates_used") or [])
    audit_min, audit_max, audit_n = _bounds(
        audit_signal_values, "audit_signal_dates",
    )
    evidence["audit_signal_projection"] = {
        "rows": audit_n, "min_date": audit_min, "max_date": audit_max,
    }

    signal_set = {_normalised_day(value) for value in signal_values}
    scored_set = {_normalised_day(value) for value in scored_values}
    audit_signal_set = {_normalised_day(value) for value in audit_signal_values}
    if signal_set != audit_signal_set:
        missing = sorted(str(day.date()) for day in signal_set - audit_signal_set)
        extra = sorted(str(day.date()) for day in audit_signal_set - signal_set)
        errors.append(
            "audit_signal_dates:mismatch:"
            f"missing={','.join(missing)}:extra={','.join(extra)}"
        )
    if scored_set != signal_set:
        missing = sorted(str(day.date()) for day in signal_set - scored_set)
        extra = sorted(str(day.date()) for day in scored_set - signal_set)
        errors.append(
            "scored_dates:mismatch:"
            f"missing={','.join(missing)}:extra={','.join(extra)}"
        )

    calendar_days = [_normalised_day(value) for value in cal_values]
    positions = {day: i for i, day in enumerate(calendar_days)}
    settlements: dict[str, str] = {}
    for raw_signal in signal_values:
        signal = _normalised_day(raw_signal)
        position = positions.get(signal)
        if position is None:
            errors.append(f"signal_days:not_in_calendar:{signal.date()}")
            continue
        settle_position = position + int(rebalance_days)
        if settle_position >= len(calendar_days):
            errors.append(f"signal_days:forward_not_matured:{signal.date()}")
            continue
        settlement = calendar_days[settle_position]
        settlements[str(signal.date())] = str(settlement.date())
        if settlement > boundary:
            errors.append(
                f"signal_days:settlement_after_as_of:{signal.date()}->{settlement.date()}"
            )
    evidence["forward_settlements"] = settlements

    # audit inventory 可以含未来文件，但把数量和边界显式披露，避免误读为“磁盘无未来数据”。
    future_inventory: list[str] = []
    for value in audit.get("accepted_dates") or []:
        try:
            day = _normalised_day(value)
        except (TypeError, ValueError):
            errors.append(f"accepted_inventory:invalid_date:{value!r}")
            continue
        if day > boundary:
            future_inventory.append(str(day.date()))
    evidence["unconsumed_future_accepted_inventory"] = {
        "allowed": True,
        "count": len(set(future_inventory)),
        "dates": sorted(set(future_inventory)),
    }
    return {
        "passed": not errors,
        "blocking": True,
        "failure_action": "raise_without_verdict_or_artifact",
        "errors": errors,
        "evidence": evidence,
    }


def build_cost_stress_disclosure(stats: dict, *, multiple: float) -> dict:
    """把 harness 的 2x 命名归一为通用的非阻断成本压力披露。"""
    metrics = dict(stats or {})
    if "two_x_cost_excess_return" in metrics:
        metrics["cost_stress_excess_return"] = metrics.pop(
            "two_x_cost_excess_return"
        )
    return {
        "multiple": float(multiple),
        "blocking_alpha_gate": False,
        "eligible_to_change_verdict": False,
        "metrics": metrics,
    }


def complete_months(
    calendar,
    accepted_dates,
    rebalance_days: int,
) -> dict:
    """按协议判断哪些自然月是"完整月"。

    完整月 = 该月在窗口日历内的每个交易日都有 accepted 快照，且该月最后一个交易日
    的 T+rebalance 也落在日历内（即前向已成熟）。
    """
    cal = [pd.Timestamp(day).normalize() for day in calendar]
    accepted = {str(pd.Timestamp(d).date()) for d in accepted_dates}
    positions = {day: i for i, day in enumerate(cal)}

    by_month: dict[str, list[pd.Timestamp]] = {}
    for day in cal:
        by_month.setdefault(f"{day.year:04d}-{day.month:02d}", []).append(day)

    details: list[dict] = []
    complete: list[str] = []
    for month, days in sorted(by_month.items()):
        missing = [str(d.date()) for d in days if str(d.date()) not in accepted]
        last = days[-1]
        matured = positions[last] + int(rebalance_days) < len(cal)
        is_complete = not missing and matured
        details.append({
            "month": month,
            "trading_days_in_window": len(days),
            "missing_accepted_dates": missing,
            "last_trading_day": str(last.date()),
            "last_day_forward_matured": matured,
            "complete": is_complete,
        })
        if is_complete:
            complete.append(month)
    return {
        "complete_months": complete,
        "minimum_required": MIN_COMPLETE_MONTHS,
        "satisfied": len(complete) >= MIN_COMPLETE_MONTHS,
        "definition": (
            "every trading day in the month has an accepted PIT/events snapshot and "
            "the month's last trading day has a matured T+rebalance forward"
        ),
        "months": details,
    }


def evaluate_gates(
    *,
    ic_stats: dict,
    tradability: dict,
    primary_metric: str = "event_rank_ic",
) -> dict:
    """六个正式门的逐条判定。阈值来自 harness 的冻结常量。"""
    from quantbox.research.harness import (
        MAX_MONTH_EXCESS_SHARE,
        MAX_SYMBOL_PROFIT_SHARE,
        MIN_POSITIVE_EXCESS_MONTHS,
        _tradability_failure,
    )

    event_ic = (ic_stats or {}).get("event") or {}
    ic_mean = event_ic.get("ic_mean")
    ic_n = int(event_ic.get("n") or 0)
    gates: list[dict] = [{
        "id": "primary_metric_positive",
        "metric": primary_metric,
        "observed": ic_mean,
        "threshold": "> 0",
        "n": ic_n,
        "passed": bool(ic_n > 0 and ic_mean is not None and ic_mean > 0),
        "evaluable": ic_n > 0 and ic_mean is not None,
    }]

    def _gate(gate_id: str, key: str, threshold: str, passed_fn) -> dict:
        observed = tradability.get(key)
        return {
            "id": gate_id,
            "metric": key,
            "observed": observed,
            "threshold": threshold,
            "passed": bool(observed is not None and passed_fn(observed)),
            "evaluable": observed is not None,
        }

    gates.append(_gate(
        "excess_after_2x_cost_positive", "two_x_cost_excess_return", "> 0",
        lambda v: v > 0,
    ))
    gates.append(_gate(
        "beta_adjusted_alpha_positive", "beta_adjusted_alpha_annualized", "> 0",
        lambda v: v > 0,
    ))
    positive_months = tradability.get("positive_excess_months")
    n_months = tradability.get("n_months")
    gates.append({
        "id": "at_least_two_positive_excess_months",
        "metric": "positive_excess_months",
        "observed": positive_months,
        "n_months": n_months,
        "threshold": f">= {MIN_POSITIVE_EXCESS_MONTHS}",
        "passed": bool(
            positive_months is not None and n_months is not None
            and int(n_months) >= MIN_POSITIVE_EXCESS_MONTHS
            and int(positive_months) >= MIN_POSITIVE_EXCESS_MONTHS
        ),
        "evaluable": positive_months is not None and n_months is not None,
    })
    gates.append(_gate(
        "single_month_contribution_below_80pct", "max_positive_month_excess_share",
        f"<= {MAX_MONTH_EXCESS_SHARE}", lambda v: v <= MAX_MONTH_EXCESS_SHARE,
    ))
    gates.append(_gate(
        "single_stock_contribution_below_50pct", "top_symbol_profit_share",
        f"<= {MAX_SYMBOL_PROFIT_SHARE}", lambda v: v <= MAX_SYMBOL_PROFIT_SHARE,
    ))

    failures = [gate["id"] for gate in gates if not gate["passed"]]
    return {
        "gates": gates,
        "all_passed": not failures,
        "failed_gates": failures,
        "not_evaluable_gates": [g["id"] for g in gates if not g["evaluable"]],
        # harness 的原始失败文案保留下来，便于和 validation/holdout 口径对照
        "harness_first_failure": _tradability_failure(
            {"tradability": tradability, "cost_stress": {}}
        ),
        "cost_stress_multiple": COST_STRESS_MULTIPLE,
    }


def decide_verdict(*, months: dict, gates: dict, data_gates_valid: bool,
                   blockers: list[str] | None = None) -> dict:
    """协议规定的三选一，不允许在数字之间人为挑选。"""
    blockers = list(blockers or [])
    if not data_gates_valid:
        return {
            "verdict": VERDICT_BLOCKED,
            "reason": "strict data gates not satisfied: " + (
                ", ".join(blockers) or "valid_for_inference=false"
            ),
        }
    if not months.get("satisfied"):
        return {
            "verdict": VERDICT_BLOCKED,
            "reason": (
                f"{len(months.get('complete_months') or [])} complete month(s) < "
                f"{MIN_COMPLETE_MONTHS} required by the frozen protocol"
            ),
        }
    if gates.get("not_evaluable_gates"):
        return {
            "verdict": VERDICT_BLOCKED,
            "reason": "gates not evaluable on this sample: "
                      + ", ".join(gates["not_evaluable_gates"]),
        }
    if gates.get("all_passed"):
        return {
            "verdict": VERDICT_NEEDS_VALIDATION,
            "reason": "all six formal gates passed on >=2 complete months",
        }
    return {
        "verdict": VERDICT_REJECT,
        "reason": "sufficient data and at least one formal gate failed: "
                  + ", ".join(gates.get("failed_gates") or []),
    }


def write_adjudication(
    payload: dict,
    report_root: Path | str = REPORTS_DIR,
) -> Path:
    """不可变判定制品：同 run_id 内容不同 fail-closed，相同内容幂等。"""
    run_id = payload.get("run_id")
    if not run_id:
        raise AdjudicationError("adjudication payload missing run_id")
    target_dir = Path(report_root).joinpath(*ADJUDICATION_SUBDIR) / run_id
    target = target_dir / "adjudication.json"
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise AdjudicationError(
                f"existing adjudication at {target} is corrupt"
            ) from exc
        if existing.get("adjudication_sha256") != payload.get("adjudication_sha256"):
            raise AdjudicationError(
                f"adjudication run_id={run_id} already exists with different content; "
                "fail-closed to prevent overwriting a recorded verdict"
            )
        return target
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name("adjudication.json.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(target)
    return target


def adjudicate_protocol_window(
    window_id: str,
    *,
    as_of: str | None = None,
    data_root: Path | str = DATA_DIR,
    report_root: Path | str = REPORTS_DIR,
    backtest_factory=None,
    require_corpus_authority: bool | None = None,
    formal_months: list[str] | None = None,
    ledger_path: Path | str | None = None,
    calendar_dir: Path | str | None = None,
) -> dict:
    """按协议对一个预注册窗口执行正式门判定并落不可变制品。

    ``require_corpus_authority`` 默认按窗口决定：A3 强制，A2 不强制。
    """
    from quantbox.research.harness import _scaled_fees, _tradability_stats
    from quantbox.research.registry import config_hash

    protocol = load_protocol()
    window = resolve_window(window_id, as_of=as_of, protocol=protocol)
    safety_policy: dict | None = None
    safety_policy_sha: str | None = None
    if window["window_id"] == FORMAL_WINDOW_ID:
        safety_policy = load_adjudication_policy()
        safety_policy_sha = adjudication_policy_sha256(safety_policy)
    parameters = protocol_parameters(protocol=protocol)
    parameters["start_date"] = window["start_date"]
    parameters["as_of"] = window["as_of"]
    parameters["window_id"] = window["window_id"]
    parameters["cost_stress_multiple"] = COST_STRESS_MULTIPLE

    violations = check_protocol_conformance(
        parameters, start_date=window["start_date"], as_of=window["as_of"],
        protocol=protocol,
    )
    if violations:
        raise StrictRunError(
            "protocol parameters do not conform (refusing to adjudicate): "
            + "; ".join(violations)
        )
    parameters["config_hash"] = config_hash(parameters)

    if backtest_factory is None:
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

    # A3（正式门）必须绑定权威语料：日期集合只能来自 ledger，且逐日与磁盘双向核对。
    # A2 是 minimum-window diagnostic，走旧分支——已封存的 A2 证据不得因为新增对象
    # 而失效（有测试钉住）。
    corpus: dict | None = None
    if require_corpus_authority is None:
        require_corpus_authority = window["window_id"] == FORMAL_WINDOW_ID
    if require_corpus_authority:
        from quantbox.production.corpus_ledger import (
            CorpusLedgerError,
            build_corpus_authority_binding,
        )
        try:
            corpus = build_corpus_authority_binding(
                months=list(formal_months or FORMAL_MONTHS),
                as_of=window["as_of"],
                rebalance_days=parameters["rebalance_days"],
                data_root=data_root,
                ledger_path=ledger_path,
                calendar_dir=calendar_dir,
            )
        except CorpusLedgerError as exc:
            raise AdjudicationError(
                f"authoritative corpus binding failed: {exc}"
            ) from exc

    backtest = backtest_factory(parameters)
    prep = backtest.prepare()
    audit = dict(prep.get("strict_replay_audit") or {})
    calendar = prep["calendar"]
    idx_close = prep["idx_close"]

    months = complete_months(
        calendar,
        audit.get("accepted_dates") or audit.get("signal_dates_used") or [],
        parameters["rebalance_days"],
    )

    lookahead_guard: dict | None = None
    if safety_policy is not None:
        lookahead_guard = evaluate_lookahead_guard(
            prep=prep,
            audit=audit,
            as_of=window["as_of"],
            rebalance_days=parameters["rebalance_days"],
        )
        if not lookahead_guard["passed"]:
            raise AdjudicationError(
                "lookahead guard failed before metric computation: "
                + "; ".join(lookahead_guard["errors"])
            )

    # 2x 成本压力下的主配置组合：门槛用的是保守成本口径，不是 base 成本。
    sim_2x = backtest._simulate(
        prep["universe"], calendar, prep["signal_days"], prep["scored_by_day"],
        parameters["primary_config"], idx_close=idx_close,
        fees=_scaled_fees(COST_STRESS_MULTIPLE),
    )
    benchmark = idx_close.loc[calendar[0]:calendar[-1]]
    tradability = _tradability_stats(sim_2x, benchmark)
    analytics = backtest._factor_analytics(
        prep["universe"], calendar, prep["signal_days"], prep["scored_by_day"],
    )
    gates = evaluate_gates(
        ic_stats=analytics.get("ic") or {},
        tradability=tradability,
        primary_metric=(protocol.get("fixed_parameters") or {}).get(
            "primary_metric", "event_rank_ic",
        ),
    )
    verdict = decide_verdict(
        months=months, gates=gates,
        data_gates_valid=bool(audit.get("valid_for_inference")),
        blockers=audit.get("blockers"),
    )

    # 5x 只作预注册稳健性披露。它不进入 evaluate_gates/decide_verdict，
    # 无论好坏都不得改写冻结 v1 的正式判定。
    cost_stress_disclosure: dict | None = None
    if safety_policy is not None:
        sim_5x = backtest._simulate(
            prep["universe"], calendar, prep["signal_days"], prep["scored_by_day"],
            parameters["primary_config"], idx_close=idx_close,
            fees=_scaled_fees(DISCLOSURE_COST_STRESS_MULTIPLE),
        )
        cost_stress_disclosure = build_cost_stress_disclosure(
            _tradability_stats(sim_5x, benchmark),
            multiple=DISCLOSURE_COST_STRESS_MULTIPLE,
        )

    price_manifest = build_price_manifest(
        prep["universe"], as_of=window["as_of"],
    )
    code_commit = get_code_commit()
    if not code_commit or code_commit == "unknown":
        raise AdjudicationError(
            "adjudication requires a resolvable code_commit; fail-closed "
            f"({get_code_commit_provenance()['detail']})"
        )

    body = {
        "schema_version": 2 if safety_policy is not None else 1,
        "kind": ADJUDICATION_KIND,
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": protocol_sha256(),
        "code_commit": code_commit,
        # 非绑定留痕，理由同 strict_evidence：不进 run_id 的哈希载荷。
        "code_commit_source": describe_code_commit_source(code_commit),
        "config_hash": parameters["config_hash"],
        "parameters": parameters,
        "window": window,
        "signal_dates": list(audit.get("signal_dates_used") or []),
        "complete_months": months,
        "tradability_2x_cost": tradability,
        "rank_ic": analytics.get("ic") or {},
        "quintile_fwd_ret": analytics.get("quintile_fwd_ret") or {},
        "formal_gates": gates,
        "verdict": verdict["verdict"],
        "verdict_reason": verdict["reason"],
        "price_logical_sha256": compute_price_logical_sha(price_manifest),
        "strict_replay_audit": audit,
        # needs_validation 只是"可以进入 validation"，不是晋级也不是交易许可。
        "eligible_for_parameter_selection": False,
        "eligible_for_validation": verdict["verdict"] == VERDICT_NEEDS_VALIDATION,
        "eligible_for_holdout": False,
        "eligible_for_promotion": False,
        "requires_user_authorization_before_trading": True,
    }
    if safety_policy is not None:
        body["adjudication_safety_policy"] = {
            "policy_id": safety_policy["policy_id"],
            "policy_sha256": safety_policy_sha,
            "status": safety_policy["status"],
            "formal_month_schedule": safety_policy["formal_month_schedule"],
        }
        body["lookahead_guard"] = lookahead_guard
        body["tradability_5x_cost_disclosure"] = cost_stress_disclosure
    if corpus is not None:
        body["corpus_authority_binding"] = corpus["binding"]
        # 非绑定：ledger 每日增长，最新 tail 不得影响同一 as_of 的 run_id。
        body["corpus_authority_diagnostics"] = corpus["diagnostics"]
    # A3 的 run_id 必须绑定权威语料视图：contract SHA / genesis / 稳定 anchor /
    # 逐月分母条目 SHA / 逐日 accepted 条目与四个文件 SHA 都在 authority_view_sha256
    # 里。放在展示字段等于这份判定"基于哪份语料"可以被替换而不被察觉。
    #
    # A2 缺这个对象时 run_id 载荷里不出现该键，因此旧 A2 制品的 run_id 逐字节不变。
    run_id_payload = {
        "protocol_id": body["protocol_id"],
        "window": window,
        "config_hash": body["config_hash"],
        "signal_dates": sorted(body["signal_dates"]),
        "price_logical_sha256": body["price_logical_sha256"],
    }
    if corpus is not None:
        run_id_payload["corpus_authority_view_sha256"] = (
            corpus["binding"]["authority_view_sha256"]
        )
    if safety_policy_sha is not None:
        run_id_payload["adjudication_safety_policy_sha256"] = safety_policy_sha
    body["run_id"] = _sha256_bytes(_canonical_json(run_id_payload))[:24]
    body["generated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    body["adjudication_sha256"] = _sha256_bytes(_canonical_json(
        {k: v for k, v in body.items() if k not in ("generated_at",)}
    ))
    path = write_adjudication(body, report_root=report_root)
    return {"adjudication": body, "path": path}
