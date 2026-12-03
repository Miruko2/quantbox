"""A3-adjudicator 测试：正式门必须按协议判定，且不能被人为挑选结果。"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from quantbox.research.strict_adjudicator import (
    COST_STRESS_MULTIPLE,
    DISCLOSURE_COST_STRESS_MULTIPLE,
    FORMAL_MONTHS,
    MIN_COMPLETE_MONTHS,
    VERDICT_BLOCKED,
    VERDICT_NEEDS_VALIDATION,
    VERDICT_REJECT,
    AdjudicationError,
    adjudicate_protocol_window,
    adjudication_policy_sha256,
    build_cost_stress_disclosure,
    complete_months,
    decide_verdict,
    evaluate_gates,
    evaluate_lookahead_guard,
    load_adjudication_policy,
    write_adjudication,
)


def _passing_tradability() -> dict:
    return {
        "two_x_cost_excess_return": 0.05,
        "portfolio_beta": 0.9,
        "beta_adjusted_alpha_annualized": 0.08,
        "n_months": 2,
        "positive_excess_months": 2,
        "max_positive_month_excess_share": 0.6,
        "n_profitable_symbols": 8,
        "top_symbol_profit_share": 0.3,
    }


class TestCompleteMonths:
    def test_month_is_complete_only_when_every_day_accepted_and_matured(self):
        calendar = list(pd.bdate_range("2026-08-03", "2026-09-30"))
        accepted = [str(d.date()) for d in calendar]
        result = complete_months(calendar, accepted, 5)
        # 8月每个交易日都 accepted 且末日前向成熟 -> 完整；9月末日 T+5 超出窗口 -> 不完整
        assert "2026-08" in result["complete_months"]
        assert "2026-09" not in result["complete_months"]

    def test_missing_snapshot_breaks_the_month(self):
        calendar = list(pd.bdate_range("2026-08-03", "2026-09-30"))
        accepted = [str(d.date()) for d in calendar if d != calendar[3]]
        result = complete_months(calendar, accepted, 5)
        assert "2026-08" not in result["complete_months"]
        august = next(m for m in result["months"] if m["month"] == "2026-08")
        assert august["missing_accepted_dates"] == [str(calendar[3].date())]

    def test_two_months_required(self):
        calendar = list(pd.bdate_range("2026-08-03", "2026-08-31"))
        accepted = [str(d.date()) for d in calendar]
        result = complete_months(calendar, accepted, 5)
        assert result["minimum_required"] == MIN_COMPLETE_MONTHS
        assert result["satisfied"] is False


class TestGates:
    def test_all_six_gates_present(self):
        gates = evaluate_gates(
            ic_stats={"event": {"n": 20, "ic_mean": 0.03}},
            tradability=_passing_tradability(),
        )
        ids = [g["id"] for g in gates["gates"]]
        assert ids == [
            "primary_metric_positive",
            "excess_after_2x_cost_positive",
            "beta_adjusted_alpha_positive",
            "at_least_two_positive_excess_months",
            "single_month_contribution_below_80pct",
            "single_stock_contribution_below_50pct",
        ]
        assert gates["all_passed"] is True
        assert gates["cost_stress_multiple"] == COST_STRESS_MULTIPLE

    def test_negative_ic_fails_primary_gate(self):
        gates = evaluate_gates(
            ic_stats={"event": {"n": 20, "ic_mean": -0.01}},
            tradability=_passing_tradability(),
        )
        assert gates["all_passed"] is False
        assert "primary_metric_positive" in gates["failed_gates"]

    def test_thresholds_come_from_harness(self):
        from quantbox.research.harness import (
            MAX_MONTH_EXCESS_SHARE,
            MAX_SYMBOL_PROFIT_SHARE,
        )

        tradability = _passing_tradability()
        tradability["max_positive_month_excess_share"] = MAX_MONTH_EXCESS_SHARE + 0.01
        tradability["top_symbol_profit_share"] = MAX_SYMBOL_PROFIT_SHARE + 0.01
        gates = evaluate_gates(
            ic_stats={"event": {"n": 20, "ic_mean": 0.03}}, tradability=tradability,
        )
        assert "single_month_contribution_below_80pct" in gates["failed_gates"]
        assert "single_stock_contribution_below_50pct" in gates["failed_gates"]

    def test_missing_metric_is_not_evaluable(self):
        gates = evaluate_gates(ic_stats={"event": {"n": 0}}, tradability={})
        assert gates["all_passed"] is False
        assert gates["not_evaluable_gates"]


class TestVerdict:
    def _months(self, satisfied: bool) -> dict:
        return {
            "complete_months": ["2026-08", "2026-09"] if satisfied else ["2026-08"],
            "minimum_required": MIN_COMPLETE_MONTHS,
            "satisfied": satisfied,
        }

    def test_all_pass_yields_needs_validation(self):
        gates = evaluate_gates(
            ic_stats={"event": {"n": 20, "ic_mean": 0.03}},
            tradability=_passing_tradability(),
        )
        out = decide_verdict(months=self._months(True), gates=gates,
                             data_gates_valid=True)
        assert out["verdict"] == VERDICT_NEEDS_VALIDATION

    def test_gate_failure_with_enough_data_yields_reject(self):
        tradability = _passing_tradability()
        tradability["beta_adjusted_alpha_annualized"] = -0.02
        gates = evaluate_gates(
            ic_stats={"event": {"n": 20, "ic_mean": 0.03}}, tradability=tradability,
        )
        out = decide_verdict(months=self._months(True), gates=gates,
                             data_gates_valid=True)
        assert out["verdict"] == VERDICT_REJECT
        assert "beta_adjusted_alpha_positive" in out["reason"]

    def test_insufficient_months_blocks(self):
        gates = evaluate_gates(
            ic_stats={"event": {"n": 20, "ic_mean": 0.03}},
            tradability=_passing_tradability(),
        )
        out = decide_verdict(months=self._months(False), gates=gates,
                             data_gates_valid=True)
        assert out["verdict"] == VERDICT_BLOCKED

    def test_failed_data_gates_block_before_any_metric(self):
        gates = evaluate_gates(
            ic_stats={"event": {"n": 20, "ic_mean": 0.03}},
            tradability=_passing_tradability(),
        )
        out = decide_verdict(
            months=self._months(True), gates=gates, data_gates_valid=False,
            blockers=["fewer_than_5_independent_snapshot_dates"],
        )
        assert out["verdict"] == VERDICT_BLOCKED
        assert "fewer_than_5" in out["reason"]

    def test_unevaluable_gate_blocks_instead_of_rejecting(self):
        gates = evaluate_gates(ic_stats={"event": {"n": 0}}, tradability={})
        out = decide_verdict(months=self._months(True), gates=gates,
                             data_gates_valid=True)
        assert out["verdict"] == VERDICT_BLOCKED


class TestAdjudicationSafety:
    def _safe_prep(self) -> tuple[dict, dict]:
        calendar = pd.DatetimeIndex(pd.bdate_range("2026-09-01", "2026-09-30"))
        signal_days = [calendar[0], calendar[5]]
        frame = pd.DataFrame(
            {"close": range(len(calendar))}, index=calendar,
        )
        audit = {
            "accepted_dates": [
                *[str(day.date()) for day in calendar],
                "2026-10-01",
            ],
            "signal_dates_used": [str(day.date()) for day in signal_days],
        }
        prep = {
            "universe": {"600000": frame},
            "idx_close": frame["close"],
            "calendar": calendar,
            "signal_days": signal_days,
            "scored_by_day": {day: pd.DataFrame() for day in signal_days},
        }
        return prep, audit

    def test_policy_freezes_first_feasible_months_and_nonblocking_5x(self):
        policy = load_adjudication_policy()
        assert tuple(
            policy["formal_month_schedule"]["authority_default_months"]
        ) == FORMAL_MONTHS == ("2026-09", "2026-10")
        assert policy["cost_stress_disclosure"]["multiple"] == 5.0
        assert policy["cost_stress_disclosure"]["blocking_alpha_gate"] is False
        assert len(adjudication_policy_sha256(policy)) == 64

    def test_guard_allows_unconsumed_future_inventory(self):
        prep, audit = self._safe_prep()
        result = evaluate_lookahead_guard(
            prep=prep, audit=audit, as_of="2026-09-30", rebalance_days=5,
        )
        assert result["passed"] is True
        future = result["evidence"]["unconsumed_future_accepted_inventory"]
        assert future == {"allowed": True, "count": 1, "dates": ["2026-10-01"]}

    def test_guard_rejects_future_price_before_metric_computation(self):
        prep, audit = self._safe_prep()
        future = pd.Timestamp("2026-10-01")
        prep["universe"]["600000"].loc[future, "close"] = 999
        result = evaluate_lookahead_guard(
            prep=prep, audit=audit, as_of="2026-09-30", rebalance_days=5,
        )
        assert result["passed"] is False
        assert any("universe_price:after_as_of" in error for error in result["errors"])

    def test_guard_rejects_signal_audit_mismatch(self):
        prep, audit = self._safe_prep()
        audit["signal_dates_used"] = [audit["signal_dates_used"][0]]
        result = evaluate_lookahead_guard(
            prep=prep, audit=audit, as_of="2026-09-30", rebalance_days=5,
        )
        assert result["passed"] is False
        assert any("audit_signal_dates:mismatch" in error for error in result["errors"])

    def test_5x_disclosure_renames_metric_and_cannot_change_verdict(self):
        disclosure = build_cost_stress_disclosure(
            {"two_x_cost_excess_return": -0.99},
            multiple=DISCLOSURE_COST_STRESS_MULTIPLE,
        )
        assert disclosure == {
            "multiple": 5.0,
            "blocking_alpha_gate": False,
            "eligible_to_change_verdict": False,
            "metrics": {"cost_stress_excess_return": -0.99},
        }
        gates = evaluate_gates(
            ic_stats={"event": {"n": 20, "ic_mean": 0.03}},
            tradability=_passing_tradability(),
        )
        verdict = decide_verdict(
            months={"complete_months": ["2026-09", "2026-10"], "satisfied": True},
            gates=gates,
            data_gates_valid=True,
        )
        assert verdict["verdict"] == VERDICT_NEEDS_VALIDATION

class TestArtifact:
    def _payload(self, **overrides) -> dict:
        payload = {
            "run_id": "abc123",
            "kind": "ashare_strict_pit_adjudication",
            "verdict": VERDICT_BLOCKED,
            "adjudication_sha256": "a" * 64,
        }
        payload.update(overrides)
        return payload

    def test_write_is_idempotent(self, tmp_path):
        payload = self._payload()
        first = write_adjudication(payload, report_root=tmp_path)
        second = write_adjudication(payload, report_root=tmp_path)
        assert first == second

    def test_different_verdict_same_run_id_fails_closed(self, tmp_path):
        write_adjudication(self._payload(), report_root=tmp_path)
        with pytest.raises(AdjudicationError, match="already exists"):
            write_adjudication(
                self._payload(verdict=VERDICT_REJECT, adjudication_sha256="b" * 64),
                report_root=tmp_path,
            )

    def test_missing_run_id_fails_closed(self, tmp_path):
        with pytest.raises(AdjudicationError, match="missing run_id"):
            write_adjudication({"kind": "x"}, report_root=tmp_path)


class TestOrchestration:
    """端到端：参数来自协议，2x 成本口径，判定落不可变制品。"""

    def _stub_factory(self, *, valid: bool, complete: bool):
        # 8月与9月都要完整：9月末日的 T+5 必须仍在窗口内，所以日历延到 10 月中。
        calendar = list(pd.bdate_range("2026-08-03", "2026-10-15"))
        accepted = [str(d.date()) for d in calendar] if complete else [
            str(calendar[0].date())
        ]
        # 构造 beta≈1、alpha>0 的净值：策略日收益 = 基准 + 5bps，避免与基准完全共线
        bench_rets = [0.0003 + (0.0002 if i % 2 else -0.0002)
                      for i in range(len(calendar))]
        strat_rets = [r + 0.0005 for r in bench_rets]
        bench_px, strat_px = [4000.0], [1_000_000.0]
        for i in range(1, len(calendar)):
            bench_px.append(bench_px[-1] * (1 + bench_rets[i]))
            strat_px.append(strat_px[-1] * (1 + strat_rets[i]))
        equity = pd.Series(strat_px, index=pd.DatetimeIndex(calendar))
        bench = pd.Series(bench_px, index=pd.DatetimeIndex(calendar))
        captured: dict = {}

        class _Stub:
            def __init__(self, params):
                captured.update(params)

            def prepare(self):
                signal_days = [calendar[0], calendar[5]]
                return {
                    "universe": {},
                    "idx_close": bench,
                    "calendar": pd.DatetimeIndex(calendar),
                    "signal_days": signal_days,
                    "scored_by_day": {
                        day: pd.DataFrame(index=["600000"]) for day in signal_days
                    },
                    "strict_replay_audit": {
                        "accepted_dates": accepted,
                        "signal_dates_used": [str(day.date()) for day in signal_days],
                        "blockers": [] if valid else ["pit_symbols_missing_price_history"],
                        "valid_for_inference": valid,
                    },
                }

            def _simulate(self, *args, **kwargs):
                captured.setdefault("fee_calls", []).append(kwargs.get("fees"))
                return {
                    "equity": equity,
                    "trades": [
                        {"symbol": "600000", "pnl": 900.0},
                        {"symbol": "000001", "pnl": 800.0},
                        {"symbol": "300750", "pnl": 700.0},
                    ],
                    "metrics": {},
                }

            def _factor_analytics(self, *args, **kwargs):
                return {
                    "ic": {"event": {"n": 12, "ic_mean": 0.031}},
                    "quintile_fwd_ret": {},
                }

        return _Stub, captured

    def _patches(self):
        return (
            patch(
                "quantbox.research.strict_adjudicator.get_code_commit",
                return_value="cafebabe",
            ),
            patch(
                "quantbox.research.strict_adjudicator.build_price_manifest",
                return_value={"600000": "a" * 64},
            ),
        )

    def test_needs_validation_path_writes_artifact(self, tmp_path):
        factory, captured = self._stub_factory(valid=True, complete=True)
        commit_patch, manifest_patch = self._patches()
        with commit_patch, manifest_patch:
            out = adjudicate_protocol_window(
                "A3", as_of="2026-10-15", report_root=tmp_path,
                require_corpus_authority=False,
                backtest_factory=factory,
            )
        body = out["adjudication"]
        # 参数来自协议，不是调用方
        assert captured["rebalance_days"] == 5
        assert captured["top_n"] == 10
        assert captured["start_date"] == "2026-07-13"
        # 2x 成本口径
        from quantbox.core.fees import ASHARE_FEES

        assert captured["fee_calls"][0].slippage_bps == ASHARE_FEES.slippage_bps * 2
        assert captured["fee_calls"][1].slippage_bps == ASHARE_FEES.slippage_bps * 5
        assert body["verdict"] == VERDICT_NEEDS_VALIDATION
        assert body["schema_version"] == 2
        assert body["lookahead_guard"]["passed"] is True
        disclosure = body["tradability_5x_cost_disclosure"]
        assert disclosure["blocking_alpha_gate"] is False
        assert disclosure["eligible_to_change_verdict"] is False
        assert body["eligible_for_validation"] is True
        assert body["eligible_for_promotion"] is False
        assert body["requires_user_authorization_before_trading"] is True
        assert out["path"].exists()
        saved = json.loads(Path(out["path"]).read_text(encoding="utf-8"))
        assert saved["adjudication_sha256"] == body["adjudication_sha256"]

    def test_failed_data_gates_block(self, tmp_path):
        factory, _ = self._stub_factory(valid=False, complete=True)
        commit_patch, manifest_patch = self._patches()
        with commit_patch, manifest_patch:
            out = adjudicate_protocol_window(
                "A3", as_of="2026-10-15", report_root=tmp_path,
                require_corpus_authority=False,
                backtest_factory=factory,
            )
        assert out["adjudication"]["verdict"] == VERDICT_BLOCKED
        assert out["adjudication"]["eligible_for_validation"] is False

    def test_incomplete_months_block(self, tmp_path):
        factory, _ = self._stub_factory(valid=True, complete=False)
        commit_patch, manifest_patch = self._patches()
        with commit_patch, manifest_patch:
            out = adjudicate_protocol_window(
                "A3", as_of="2026-10-15", report_root=tmp_path,
                require_corpus_authority=False,
                backtest_factory=factory,
            )
        assert out["adjudication"]["verdict"] == VERDICT_BLOCKED

    def test_future_consumed_bar_fails_before_simulation(self, tmp_path):
        factory, captured = self._stub_factory(valid=True, complete=True)

        def leaking_factory(params):
            backtest = factory(params)
            original_prepare = backtest.prepare

            def prepare():
                prep = original_prepare()
                leaked = prep["idx_close"].copy()
                leaked.loc[pd.Timestamp("2026-10-16")] = leaked.iloc[-1]
                prep["idx_close"] = leaked
                return prep

            backtest.prepare = prepare
            return backtest

        with pytest.raises(AdjudicationError, match="lookahead guard failed"):
            adjudicate_protocol_window(
                "A3", as_of="2026-10-15", report_root=tmp_path,
                require_corpus_authority=False,
                backtest_factory=leaking_factory,
            )
        assert "fee_calls" not in captured
        assert not list(tmp_path.rglob("adjudication.json"))

    def test_unknown_commit_fails_closed(self, tmp_path):
        factory, _ = self._stub_factory(valid=True, complete=True)
        with patch(
            "quantbox.research.strict_adjudicator.get_code_commit",
            return_value="unknown",
        ), patch(
            "quantbox.research.strict_adjudicator.build_price_manifest",
            return_value={"600000": "a" * 64},
        ):
            with pytest.raises(AdjudicationError, match="code_commit"):
                adjudicate_protocol_window(
                    "A3", as_of="2026-10-15", report_root=tmp_path,
                require_corpus_authority=False,
                    backtest_factory=factory,
                )

    def test_a2_window_is_not_adjudicable_yet(self, tmp_path):
        """A2 只有 5 个信号日，不可能满足两个完整月：必须 blocked 而不是 reject。"""
        factory, _ = self._stub_factory(valid=True, complete=False)
        commit_patch, manifest_patch = self._patches()
        with commit_patch, manifest_patch:
            out = adjudicate_protocol_window(
                "A2", report_root=tmp_path, backtest_factory=factory,
            )
        assert out["adjudication"]["verdict"] == VERDICT_BLOCKED
        assert out["adjudication"]["window"]["as_of"] == "2026-07-28"
