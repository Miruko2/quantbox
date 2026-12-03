# -*- coding: utf-8 -*-
"""⑤ 批次编排器测试（冻结规则 + fail-closed 路径）。

编排器的价值全在「不许临场判断」：注册日、成员数、窗口、排名、暂停/收官
都必须由代码算。所以这里的测试重点不是 happy path，而是**每一条纪律都真的
拦得住**：补注册、有 blocker 的候选混进注册、账本对不上、同批重复注册、
层③没判就往层④塞人、矿机笨被当成猎场枯竭。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from quantbox.research.v2_batch_orchestrator import (
    DEFAULT_FORWARD_DAYS,
    MAX_FORWARD_DAYS,
    MAX_LAYER3_MEMBERS,
    OrchestratorError,
    diagnose_batch,
    forward_window_days,
    hunting_ground_death_distribution,
    judge_layer3,
    program_status,
    rank_candidates,
    reconcile_miner_log,
    register_batch,
    select_layer3_members,
    select_layer4_entrants,
)
from quantbox.research.v2_trial_ledger import GlobalTrialLedger, trial_id_for_spec

NOW = datetime(2026, 8, 20, 9, 0, tzinfo=timezone.utc)


def _spec(spec_id: str, *, start="2022-03-01", end="2025-08-31", k=6):
    return {
        "spec_id": spec_id,
        "created_at": "2026-08-20T00:00:00+00:00",
        "hunting_ground": "funding_extreme_reversion",
        "symbols": ["BTC", "ETH", "SOL"],
        "entry_rule": {
            "description": "d", "data_inputs": ["ohlcv_1h", "funding"],
            "leverage": 5, "stop_fraction": 0.5, "k_periods": k,
        },
        "exit_rule": {"description": "x"},
        "cost_assumption": {"taker_bps": 5, "slippage_bps": 5},
        "economic_mechanism": "m",
        "falsifiable_prediction": {
            "statement": "s", "check_method": "edge_increases_in_entry_abs_z",
        },
        "orthogonality_claim": "o",
        "backtest_window": {"start": start, "end": end},
    }


def _audit(spec, *, dsr=0.97, edge=3.5, n_events=81, blockers=()):
    return {
        "spec_id": spec["spec_id"],
        "hunting_ground": spec["hunting_ground"],
        "backtest_summary": {"n_events": n_events, "edge_over_cost_ratio": edge},
        "gate_2_multiple_testing": {"dsr": dsr},
        "blockers": list(blockers),
        "eligible_for_validation": not blockers,
    }


def _miner_report(**over):
    base = {
        "kind": "v2_miner_batch_report",
        "counts": {
            "evaluated": 6, "format_invalid": 0, "spec_gate_rejected": 1,
            "near_duplicate": 0, "no_idea": 0, "llm_error": 0,
        },
        "spec_gate_pass_rate": 0.857,
        "near_duplicate_rate": 0.0,
        "gate_death_distribution": {"edge_over_cost_below_3x": 4},
        "tokens_per_evaluated": 3100.0,
        "survivors": ["m1"],
    }
    base.update(over)
    return base


def _write_log(tmp_path, records):
    path = tmp_path / "generations.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return path


def _ledger_with(tmp_path, specs):
    ledger = GlobalTrialLedger(path=tmp_path / "ledger.json")
    for spec in specs:
        ledger.record(spec, source="layer2", stats={}, blockers=[])
    return ledger


# --------------------------------------------
# 前瞻窗口规则（§2.3）
# --------------------------------------------


def test_high_frequency_candidate_gets_default_14d_window():
    spec = _spec("m1")
    window = forward_window_days(spec, n_events=1200)  # ~0.94/天
    assert window["forward_days"] == DEFAULT_FORWARD_DAYS
    assert window["reason"] == "default_14d_frequency_sufficient"


def test_low_frequency_candidate_window_extends_to_cover_eight_episodes():
    spec = _spec("m1")
    window = forward_window_days(spec, n_events=90)  # ~0.07/天 -> 需要 ~114 天
    assert window["forward_days"] == MAX_FORWARD_DAYS
    assert window["reason"] == "capped_at_30d_power_shortfall_declared"
    # 上限仍覆盖不到 8 个 episode 时如实标注，不假装够
    assert window["episodes_expected"] < 8


def test_medium_frequency_candidate_extends_within_cap():
    spec = _spec("m1")
    window = forward_window_days(spec, n_events=300)  # ~0.235/天 -> 需要 34 天?
    assert DEFAULT_FORWARD_DAYS <= window["forward_days"] <= MAX_FORWARD_DAYS
    assert window["reason"] in {
        "extended_for_low_frequency", "capped_at_30d_power_shortfall_declared",
    }


def test_window_sizing_refuses_zero_event_candidate():
    with pytest.raises(OrchestratorError):
        forward_window_days(_spec("m1"), n_events=0)


# --------------------------------------------
# 排名与成员选取（§2.4/§6.5）
# --------------------------------------------


def test_ranking_is_deterministic_dsr_then_edge_then_spec_id():
    audits = [
        _audit(_spec("b"), dsr=0.96, edge=9.0),
        _audit(_spec("a"), dsr=0.99, edge=3.0),
        _audit(_spec("c"), dsr=0.96, edge=9.0),
    ]
    assert [a["spec_id"] for a in rank_candidates(audits)] == ["a", "b", "c"]


def test_layer3_membership_is_capped_at_five():
    audits = [_audit(_spec(f"m{i}"), dsr=0.99 - i / 100) for i in range(9)]
    members = select_layer3_members(audits)
    assert len(members) == MAX_LAYER3_MEMBERS
    assert [m["spec_id"] for m in members] == ["m0", "m1", "m2", "m3", "m4"]


def test_candidate_with_layer2_blocker_cannot_be_registered():
    audits = [_audit(_spec("m1"), blockers=["SHUFFLE_EDGE_NOT_DISTINCTIVE"])]
    with pytest.raises(OrchestratorError, match="layer-2 blockers"):
        select_layer3_members(audits)


# --------------------------------------------
# 层④限量与 Holm（§2.4）
# --------------------------------------------


def test_layer4_entry_is_capped_at_two_and_needs_layer3_pass():
    members = [_audit(_spec(f"m{i}"), dsr=0.99 - i / 100) for i in range(4)]
    out = select_layer4_entrants(
        members,
        consistency_passed={"m0": True, "m1": True, "m2": True},
    )
    assert out["entrants"] == ["m0", "m1"]
    assert out["n_consistency_passed"] == 3


def test_layer4_defaults_to_excluding_unjudged_members():
    """层③没判过的成员不许默认放行。"""
    members = [_audit(_spec("m0")), _audit(_spec("m1"))]
    out = select_layer4_entrants(members, consistency_passed={})
    assert out["entrants"] == []


def test_layer4_holm_counts_all_members_even_without_p_values():
    members = [_audit(_spec(f"m{i}"), dsr=0.99 - i / 100) for i in range(3)]
    out = select_layer4_entrants(
        members,
        consistency_passed={"m0": True},
        p_values={"m0": 0.02},
    )
    decisions = out["holm_decisions"]
    assert set(decisions) == {"m0", "m1", "m2"}   # 族规模不因没 p 值而缩小
    assert decisions["m1"]["raw_p_value"] == 1.0
    assert decisions["m0"]["holm_adjusted_p_value"] >= 0.02


# --------------------------------------------
# 账本对账（§11.2 的正确版本）
# --------------------------------------------


def test_reconciliation_passes_when_evaluated_specs_are_in_ledger(tmp_path):
    s1, s2 = _spec("m1", k=6), _spec("m2", k=8)
    log = _write_log(tmp_path, [
        {"outcome": "evaluated", "spec": s1},
        {"outcome": "evaluated", "spec": s2},
        {"outcome": "format_invalid", "raw_head": "..."},
        {"outcome": "no_idea"},
    ])
    out = reconcile_miner_log(log, _ledger_with(tmp_path, [s1, s2]))
    assert out["passed"] and out["n_evaluated"] == 2
    assert out["outcome_counts"]["format_invalid"] == 1


def test_reconciliation_fails_when_an_evaluated_spec_is_missing_from_ledger(tmp_path):
    s1, s2 = _spec("m1", k=6), _spec("m2", k=8)
    log = _write_log(tmp_path, [
        {"outcome": "evaluated", "spec": s1},
        {"outcome": "evaluated", "spec": s2},
    ])
    out = reconcile_miner_log(log, _ledger_with(tmp_path, [s1]))
    assert not out["passed"]
    assert out["blockers"] == ["LEDGER_RECONCILIATION_MISSING(1)"]


def test_reconciliation_fails_when_non_trial_leaked_into_ledger(tmp_path):
    """格式非法/近重复/内部丢弃混进账本 = N 被灌水（v2.3 语义）。"""
    s1 = _spec("m1", k=6)
    log = _write_log(tmp_path, [{"outcome": "near_duplicate", "spec": s1}])
    out = reconcile_miner_log(log, _ledger_with(tmp_path, [s1]))
    assert not out["passed"]
    assert out["blockers"] == ["LEDGER_RECONCILIATION_LEAKED_NON_TRIALS(1)"]


def test_reconciliation_refuses_missing_log(tmp_path):
    with pytest.raises(OrchestratorError):
        reconcile_miner_log(tmp_path / "nope.jsonl", GlobalTrialLedger(path=tmp_path / "l.json"))


# --------------------------------------------
# 批次注册（§2.3 + §6.4）
# --------------------------------------------


def _register(tmp_path, *, registration_date="2026-09-01", audits=None, specs=None,
              miner_report=None, now=NOW, ledger_specs=None):
    specs = specs or [_spec("m1")]
    audits = audits if audits is not None else [_audit(s) for s in specs]
    log = _write_log(tmp_path, [{"outcome": "evaluated", "spec": s} for s in specs])
    ledger = _ledger_with(tmp_path, ledger_specs if ledger_specs is not None else specs)
    return register_batch(
        audits,
        {s["spec_id"]: s for s in specs},
        miner_report=miner_report or _miner_report(),
        generations_jsonl=log,
        ledger=ledger,
        registration_date=registration_date,
        frozen_parameters={
            "leverage_tier": 5, "stop_fraction": 0.5,
            "dsr_threshold": 0.95, "pbo_threshold": 0.5,
            "miner_temperature": 0.7, "orthogonality_as_of": "2026-07-11",
        },
        code_commit="test",
        batch_dir=tmp_path / "batches",
        now=now,
    )


def test_register_batch_freezes_descriptor_and_writes_artifact(tmp_path):
    doc = _register(tmp_path)
    assert doc["kind"] == "v2_batch_descriptor"
    assert doc["batch_id"] == "202609"
    assert doc["registered_at"] <= doc["forward_start"]
    assert doc["ranking_rule"] and doc["frozen_parameters"]["dsr_threshold"] == 0.95
    assert doc["eligible_for_holdout"] is False
    assert doc["eligible_for_promotion"] is False
    assert doc["layer3_judgment_module"].startswith("quantbox.research.v2_layer3")
    member = doc["members"][0]
    # trial 形状的候选（81 事件 / 3.5 年 ~ 0.06 次每天）本身就是低频：窗口顶到
    # 30 天上限，且功效不足如实标注--这正是层③必须是一致性门而非显著性门的原因
    assert member["forward_days"] == MAX_FORWARD_DAYS
    assert member["window_reason"] == "capped_at_30d_power_shortfall_declared"
    assert member["episodes_expected"] < 8
    assert member["trial_id"] and member["leverage"] == 5
    written = json.loads((tmp_path / "batches" / "batch_202609.json").read_text("utf-8"))
    assert written["batch_id"] == "202609"


def test_registration_date_must_be_first_of_month(tmp_path):
    with pytest.raises(OrchestratorError, match="not the 1st"):
        _register(tmp_path, registration_date="2026-09-15")


def test_registration_in_the_past_is_refused(tmp_path):
    with pytest.raises(OrchestratorError, match="in the past"):
        _register(tmp_path, registration_date="2026-08-01")


def test_same_day_registration_starts_forward_at_freeze_moment(tmp_path):
    """当日注册不许把前瞻回溯到 00:00 白捡半天行情。"""
    doc = _register(
        tmp_path,
        registration_date="2026-09-01",
        now=datetime(2026, 9, 1, 10, 30, tzinfo=timezone.utc),
    )
    assert doc["forward_start"] == "2026-09-01T10:30:00+00:00"
    assert doc["registered_at"] == doc["forward_start"]


def test_register_batch_refuses_unreconciled_ledger(tmp_path):
    specs = [_spec("m1")]
    with pytest.raises(OrchestratorError, match="reconciliation failed"):
        _register(tmp_path, specs=specs, ledger_specs=[])


def test_register_batch_is_append_only(tmp_path):
    _register(tmp_path)
    with pytest.raises(OrchestratorError, match="append-only"):
        _register(tmp_path)


def test_register_batch_refuses_member_without_spec(tmp_path):
    specs = [_spec("m1")]
    log = _write_log(tmp_path, [{"outcome": "evaluated", "spec": specs[0]}])
    with pytest.raises(OrchestratorError, match="cannot freeze"):
        register_batch(
            [_audit(specs[0])],
            {},                       # 故意不给 spec
            miner_report=_miner_report(),
            generations_jsonl=log,
            ledger=_ledger_with(tmp_path, specs),
            registration_date="2026-09-01",
            frozen_parameters={},
            batch_dir=tmp_path / "batches",
            now=NOW,
        )


def test_register_batch_drops_blocked_candidates_and_keeps_survivors(tmp_path):
    good, bad = _spec("m1", k=6), _spec("m2", k=8)
    audits = [_audit(good), _audit(bad, blockers=["DEFLATED_SHARPE_BELOW_0.95(0.02)"])]
    doc = _register(tmp_path, specs=[good, bad], audits=audits)
    assert [m["spec_id"] for m in doc["members"]] == ["m1"]
    # 被拒者仍进猎场死因分布（诊断要完整）
    deaths = doc["hunting_ground_deaths"]["funding_extreme_reversion"]
    assert deaths["DEFLATED_SHARPE_BELOW_0.95"] == 1
    assert deaths["_survived"] == 1


# --------------------------------------------
# 形态 A/B 与矿机质量前置诊断（§4.2 + §12 Q5）
# --------------------------------------------


def test_incompetent_miner_is_diagnosed_before_blaming_the_hunting_ground():
    report = _miner_report(spec_gate_pass_rate=0.4, survivors=[])
    out = diagnose_batch(report)
    assert out["shape"] == "miner_incompetent"
    assert out["miner_competent"] is False
    assert "矿机笨" in out["reading"]


def test_shape_a_is_layer2_zero_output_with_competent_miner():
    report = _miner_report(spec_gate_pass_rate=0.95, survivors=[])
    out = diagnose_batch(report)
    assert out["shape"] == "A_layer2_zero_output"
    assert "换猎场" in out["reading"]


def test_shape_b_is_layer3_wipeout_and_points_at_the_backtest_pipeline():
    report = _miner_report(spec_gate_pass_rate=0.95, survivors=["m1", "m2"])
    out = diagnose_batch(report, layer3_all_failed=True)
    assert out["shape"] == "B_layer3_wipeout"
    assert "不是**换猎场" in out["reading"] or "不是" in out["reading"]


def test_no_evaluations_is_not_shape_a():
    report = _miner_report(
        spec_gate_pass_rate=1.0, survivors=[],
        counts={"evaluated": 0, "format_invalid": 0, "spec_gate_rejected": 0,
                "near_duplicate": 0, "no_idea": 0, "llm_error": 5},
    )
    out = diagnose_batch(report)
    assert out["shape"] == "no_evaluations"


def test_gate2_only_deaths_hint_at_n_semantics_not_barren_ground():
    report = _miner_report(
        spec_gate_pass_rate=0.95, survivors=[],
        gate_death_distribution={"DEFLATED_SHARPE_BELOW_0.95": 6},
    )
    hints = diagnose_batch(report)["death_distribution_hints"]
    assert any("N 口径" in h for h in hints)


def test_cost_and_shuffle_deaths_hint_at_barren_hunting_ground():
    report = _miner_report(
        spec_gate_pass_rate=0.95, survivors=[],
        gate_death_distribution={
            "edge_over_cost_below_3x": 5, "SHUFFLE_EDGE_NOT_DISTINCTIVE": 4,
            "MECHANISM_PREDICTION_NOT_CONFIRMED": 1,
        },
    )
    hints = diagnose_batch(report)["death_distribution_hints"]
    assert any("猎场枯竭本体" in h for h in hints)


def test_orthogonality_deaths_hint_at_relabelled_candidates():
    report = _miner_report(
        spec_gate_pass_rate=0.95, survivors=[],
        gate_death_distribution={
            "ORTHOGONALITY_OVERLAP_WITH_REJECTED_FAMILY": 3,
            "edge_over_cost_below_3x": 1,
        },
    )
    hints = diagnose_batch(report)["death_distribution_hints"]
    assert any("换皮" in h for h in hints)


def test_hunting_ground_death_distribution_separates_templates():
    a = _audit(_spec("m1"), blockers=["edge_over_cost_below_3x(1.2)"])
    b = _audit(_spec("m2"))
    b["hunting_ground"] = "cross_sectional_structure"
    out = hunting_ground_death_distribution([a, b])
    assert out["funding_extreme_reversion"]["edge_over_cost_below_3x"] == 1
    assert out["cross_sectional_structure"]["_survived"] == 1


# --------------------------------------------
# 总止损状态机（§4.2/§4.3）
# --------------------------------------------


def test_program_runs_while_batches_have_survivors():
    batches = [
        {"batch_id": "202609", "members": [{"spec_id": "m1"}]},
        {"batch_id": "202610", "members": []},
    ]
    out = program_status(batches, program_start="2026-09-01", today="2026-10-05")
    assert out["status"] == "running"
    assert out["zero_survivor_streak"] == 1


def test_three_consecutive_zero_survivor_batches_pause_the_program():
    batches = [
        {"batch_id": "202609", "members": [{"spec_id": "m1"}]},
        {"batch_id": "202610", "members": []},
        {"batch_id": "202611", "members": []},
        {"batch_id": "202612", "members": []},
    ]
    out = program_status(batches, program_start="2026-09-01", today="2026-12-02")
    assert out["status"] == "paused"
    assert out["zero_survivor_streak"] == 3
    assert any("形态 A/B" in r for r in out["required_next_actions"])
    assert out["automatic_action"] is False


def test_six_months_without_layer4_concludes_the_program():
    batches = [
        {"batch_id": f"2026{m:02d}", "members": [{"spec_id": "m"}]}
        for m in range(9, 13)
    ]
    out = program_status(batches, program_start="2026-09-01", today="2027-03-01")
    assert out["status"] == "concluded"
    assert "未获足够证据" in out["conclusion_semantics"]


def test_layer4_candidate_prevents_conclusion():
    batches = [
        {"batch_id": "202609", "members": [{"spec_id": "m"}],
         "layer4_entrants": ["m"]},
    ]
    out = program_status(batches, program_start="2026-09-01", today="2027-03-01")
    assert out["status"] == "running"
    assert out["any_layer4_candidate"] is True


# --------------------------------------------
# 层③判决（v2.11 已建成）：编排器只负责接线，判定逻辑在 v2_layer3_consistency
# --------------------------------------------


def test_orchestrator_exposes_the_real_layer3_judge():
    """`judge_layer3` 不再是 fail-closed 占位，而是接到真实判决模块。"""
    import inspect

    from quantbox.research import v2_layer3_consistency as l3

    assert callable(judge_layer3)
    sig = inspect.signature(judge_layer3)
    assert {"member", "registration_as_of", "now_as_of"} <= set(sig.parameters)
    assert callable(l3.judge_layer3_member)


def test_batch_descriptor_points_at_the_built_judge(tmp_path):
    doc = _register(tmp_path)
    assert doc["layer3_judgment_module"].startswith("quantbox.research.v2_layer3")


def test_registered_specs_are_already_in_the_ledger_not_double_counted(tmp_path):
    """编排器收口 = 对账，不是二次登记（二次登记要么幂等要么双计）。"""
    specs = [_spec("m1")]
    ledger = _ledger_with(tmp_path, specs)
    before = ledger.n_trials()
    log = _write_log(tmp_path, [{"outcome": "evaluated", "spec": specs[0]}])
    reconcile_miner_log(log, ledger)
    assert ledger.n_trials() == before
    assert trial_id_for_spec(specs[0]) in {e["trial_id"] for e in ledger.entries}


# --------------------------------------------
# 端到端：矿机真实 jsonl -> 编排器对账 -> 注册
# --------------------------------------------


def test_end_to_end_from_real_miner_log_schema(tmp_path):
    """用矿机**真实产出的** generations.jsonl 走一遍对账与注册。

    这条测试的价值：对账器必须理解矿机实际写出的 jsonl schema，而不是我
    以为的 schema。矿机走 dry_run（假客户端 + 隔离临时账本），层②评估被
    替换成假审计--本测试要验的是编排器与矿机的接缝，不是层②数值。
    """
    from quantbox.research.v2_miner import MinerConfig, run_batch

    captured: dict[str, Any] = {"specs": {}}

    def fake_evaluate(spec, *, as_of, ledger, code_commit):
        """假层②：登记账本（模拟执行壳入口的自动登记）并给零 blocker 审计。"""
        captured["specs"][spec["spec_id"]] = spec
        ledger.record(
            spec, source="layer2",
            stats={"n_events": 400, "edge_over_cost_ratio": 4.2}, blockers=[],
        )
        return {
            "spec_id": spec["spec_id"],
            "hunting_ground": spec["hunting_ground"],
            "backtest_summary": {"n_events": 400, "edge_over_cost_ratio": 4.2},
            "gate_2_multiple_testing": {"dsr": 0.97},
            "blockers": [],
            "eligible_for_validation": True,
        }

    config = MinerConfig(max_generations_per_batch=3, max_evaluations_per_batch=3)
    report = run_batch(config, evaluate_fn=fake_evaluate, dry_run=True)
    batch_dir = Path(report["artifacts"]["batch_dir"])
    assert report["counts"]["evaluated"] >= 1

    # dry-run 的隔离账本就在 batch_dir 的同级临时目录里
    ledger = GlobalTrialLedger.load(batch_dir.parent.parent / "ledger.json")
    assert ledger.entries, "假层②应已把评估过的规格登记进隔离账本"

    recon = reconcile_miner_log(batch_dir / "generations.jsonl", ledger)
    assert recon["passed"], recon
    assert recon["n_evaluated"] == report["counts"]["evaluated"]

    audits = [json.loads(p.read_text("utf-8")) for p in sorted((batch_dir / "audits").glob("*.json"))]
    specs = {
        s["spec_id"]: s
        for s in (json.loads(p.read_text("utf-8")) for p in sorted((batch_dir / "specs").glob("*.json")))
    }
    doc = register_batch(
        audits, specs,
        miner_report=report,
        generations_jsonl=batch_dir / "generations.jsonl",
        ledger=ledger,
        registration_date="2026-09-01",
        frozen_parameters={"source_miner_batch": report["batch_id"]},
        batch_dir=tmp_path / "batches",
        now=NOW,
    )
    assert doc["members"], "零 blocker 的假候选应当被注册进层③"
    assert len(doc["members"]) <= MAX_LAYER3_MEMBERS
    assert doc["reconciliation"]["passed"] is True
    assert doc["diagnosis"]["shape"] in {
        "survivors_pending_layer3", "miner_incompetent",
    }


# --------------------------------------------
# v2.10：机制血统披露必须落进批次描述符
# --------------------------------------------


def test_batch_descriptor_freezes_mechanism_lineage(tmp_path):
    """用户裁定「同源不升级为 blocker」的代价：血统必须落在制品里。"""
    doc = _register(tmp_path)
    lineage = doc["mechanism_lineage"]
    assert len(lineage) == len(doc["members"])
    row = lineage[0]
    assert row["hunting_ground"] == "funding_extreme_reversion"
    assert row["shares_mechanism_with_v1_families"] is True
    assert row["is_blocker"] is False
    assert any("ref6c" in f for f in row["v1_families"])
    assert any("swing-d" in f for f in row["v1_families"])
    written = json.loads(
        (tmp_path / "batches" / "batch_202609.json").read_text("utf-8")
    )
    assert written["mechanism_lineage"] == lineage


def test_seed_count_matches_the_migrated_ledger_artifact():
    """种子常量必须与真实账本制品一致（防代码改了制品没迁移，或反之）。"""
    from pathlib import Path

    from quantbox.research.v2_trial_ledger import (
        SEED_TRIAL_COUNT,
        SEED_V1_CRYPTO_HARNESS_EXPERIMENTS,
        SEED_X5_READONLY_DIAGNOSTICS,
    )

    doc = json.loads(
        Path("reports/v2_global_trial_ledger.json").read_text(encoding="utf-8")
    )
    seed = doc["seed_history"]
    assert doc["schema_version"] >= 5
    assert seed["v1_crypto_harness_experiments"] == SEED_V1_CRYPTO_HARNESS_EXPERIMENTS
    assert seed["x5_readonly_diagnostics_floor"] == SEED_X5_READONLY_DIAGNOSTICS
    assert (
        seed["prior_independent_looks"]
        + seed["v1_replay_explorations"]
        + seed["v1_single_coin_families"]
        + seed["v1_crypto_harness_experiments"]
        + seed["x5_readonly_diagnostics_floor"]
    ) == SEED_TRIAL_COUNT == 51
    assert len(seed["v1_crypto_harness_experiment_artifacts"]) == 6


# ——— 总止损：零幸存批次必须被状态机看见（v2.13 缺口回归测试）———


def _write_batch_report(root, batch_id, *, survivors=0, pass_rate=1.0,
                        evaluated=3, dry_run=False):
    d = root / f"batch_{batch_id}"
    (d / "specs").mkdir(parents=True, exist_ok=True)
    (d / "batch_report.json").write_text(json.dumps({
        "kind": "v2_miner_batch_report",
        "batch_id": batch_id,
        "dry_run": dry_run,
        "counts": {"evaluated": evaluated},
        "spec_gate_pass_rate": pass_rate,
        "survivors": [f"s{i}" for i in range(survivors)],
    }, ensure_ascii=False), encoding="utf-8")
    return d


def test_zero_survivor_batches_are_visible_to_the_stop_loss(tmp_path):
    """零幸存批次不注册，但必须计入连击--否则总止损在它该响的场景里永不触发。

    原缺口：连击数的是**批次描述符**里 members 为空的批次，而描述符只由
    `register_batch` 写入、注册又要求有零 blocker 的幸存者。于是
    零幸存 -> 不注册 -> 无描述符 -> 状态机看不见。形态 A（层②零产出）恰恰就是
    零幸存，所以「连续 3 批零幸存 -> 暂停 + 强制形态 A/B 复盘」永远不会触发；
    实测批次 1（3 评估 / 0 幸存）跑完后 streak 仍为 0。
    """
    from quantbox.research.v2_batch_orchestrator import (
        collect_batch_outcomes,
        program_status,
    )

    root = tmp_path / "v2_miner_log"
    for bid in ("20260901T000000Z", "20261001T000000Z"):
        _write_batch_report(root, bid)

    outcomes = collect_batch_outcomes(root)
    assert [o["n_survivors"] for o in outcomes] == [0, 0]

    # 描述符目录是空的（零幸存从不注册）
    out = program_status(
        [], program_start="2026-09-01", today="2026-10-05", outcomes=outcomes,
    )
    assert out["zero_survivor_streak"] == 2
    assert out["n_batches_run"] == 2
    assert out["n_batches_registered"] == 0
    assert out["streak_source"] == "batch_outcomes"
    assert out["status"] == "running"  # 还没到 3 批

    # 第三批零幸存 -> 必须 paused，并要求先出形态诊断
    _write_batch_report(root, "20261101T000000Z")
    out3 = program_status(
        [], program_start="2026-09-01", today="2026-11-05",
        outcomes=collect_batch_outcomes(root),
    )
    assert out3["status"] == "paused"
    assert out3["zero_survivor_streak"] == 3
    assert len(out3["zero_survivor_batch_ids"]) == 3
    assert any("形态 A/B" in a for a in out3["required_next_actions"])
    assert out3["automatic_action"] is False


def test_survivor_batch_breaks_the_streak(tmp_path):
    from quantbox.research.v2_batch_orchestrator import (
        collect_batch_outcomes,
        program_status,
    )

    root = tmp_path / "v2_miner_log"
    _write_batch_report(root, "20260901T000000Z", survivors=0)
    _write_batch_report(root, "20261001T000000Z", survivors=2)
    _write_batch_report(root, "20261101T000000Z", survivors=0)

    out = program_status(
        [], program_start="2026-09-01", today="2026-11-05",
        outcomes=collect_batch_outcomes(root),
    )
    assert out["zero_survivor_streak"] == 1, "连击只数尾部连续段"
    assert out["zero_survivor_batch_ids"] == ["20261101T000000Z"]


def test_dry_run_batches_never_count_as_batches(tmp_path):
    """试运转不是批次：它连账本都没碰，不能拿它凑连击（也不能拿它掩盖连击）。"""
    from quantbox.research.v2_batch_orchestrator import collect_batch_outcomes

    root = tmp_path / "v2_miner_log"
    _write_batch_report(root, "20260901T000000Z", dry_run=True)
    _write_batch_report(root, "20260902T000000Z", dry_run=False)
    outcomes = collect_batch_outcomes(root)
    assert [o["batch_id"] for o in outcomes] == ["20260902T000000Z"]


def test_status_declares_when_it_falls_back_to_descriptors_only(tmp_path):
    """不传 outcomes 时必须**声明降级**，不许静默给出「连击 0」的假安全结论。"""
    from quantbox.research.v2_batch_orchestrator import program_status

    out = program_status([], program_start="2026-09-01", today="2026-10-05")
    assert out["streak_source"] == "descriptors_only_degraded"
    assert out["n_batches_run"] is None


def test_incompetent_batches_are_flagged_but_still_counted(tmp_path):
    """§14.5 问题 3 未裁定：矿机不合格的批次照样计入连击，但身份要暴露出来。"""
    from quantbox.research.v2_batch_orchestrator import (
        collect_batch_outcomes,
        program_status,
    )

    root = tmp_path / "v2_miner_log"
    _write_batch_report(root, "20260901T000000Z", pass_rate=0.4)
    _write_batch_report(root, "20261001T000000Z", pass_rate=1.0)
    out = program_status(
        [], program_start="2026-09-01", today="2026-10-05",
        outcomes=collect_batch_outcomes(root),
    )
    assert out["zero_survivor_streak"] == 2
    assert out["miner_incompetent_batch_ids"] == ["20260901T000000Z"]


def test_user_conclusion_marker_turns_status_concluded(tmp_path):
    """§36.7：收官此前只在文档里。标记制品在场时状态如实转 concluded 并回显日期。"""
    from quantbox.research.v2_batch_orchestrator import program_status

    marker = {"program_concluded_at": "2026-08-18", "ruling": "user"}
    out = program_status(
        [], program_start="2026-09-01", today="2026-10-05", user_conclusion=marker,
    )
    assert out["status"] == "concluded"
    assert out["program_concluded_at"] == "2026-08-18"
    assert any("用户裁定" in r for r in out["reasons"])

    plain = program_status([], program_start="2026-09-01", today="2026-10-05")
    assert plain["program_concluded_at"] is None
    assert plain["status"] == "running"


def test_unreadable_batch_report_refuses_a_verdict(tmp_path):
    """报告读不回来就不给总止损判定：宁可报错，不要用残缺输入算连击。"""
    from quantbox.research.v2_batch_orchestrator import collect_batch_outcomes

    root = tmp_path / "v2_miner_log"
    d = root / "batch_20260901T000000Z"
    d.mkdir(parents=True)
    (d / "batch_report.json").write_text("{ not json", encoding="utf-8")
    with pytest.raises(OrchestratorError, match="批次报告不可读"):
        collect_batch_outcomes(root)
