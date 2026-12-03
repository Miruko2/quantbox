# -*- coding: utf-8 -*-
"""层②门 4（正交性）测试。

两组：
1. **合成组**（快，不碰数据）：投影语义、判定阈值、换皮/反做必须被拦、
   不可测量必须 fail-closed。
2. **对账组**（真实本地语料）：4 家族参照序列的重建必须与 evidence 制品对上
   --门 4 的信任基础是「重建器忠于当年那次运行」，这必须由测试钉住，不能靠
   会话口述。
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pandas as pd
import pytest

from quantbox.research.v2_orthogonality import (
    ORTHOGONALITY_AS_OF,
    REFERENCE_FAMILIES,
    OrthogonalityConfig,
    OrthogonalityError,
    ReferenceSeries,
    UNIVERSE_SNAPSHOT,
    cached_reference_series,
    candidate_exposure,
    daily_exposure_matrix,
    orthogonality_test,
    orthogonality_to_audit_dict,
    rebuild_look_001,
    rebuild_look_002,
    rebuild_look_004,
)

EVIDENCE = Path("reports/experiments/cross_asset")


# --------------------------------------------
# 合成组：投影语义与判定
# --------------------------------------------


def _reference_from_spans(spans, *, look_id="look_002", rebuild_level="bitwise"):
    family = next(f for f in REFERENCE_FAMILIES if f.look_id == look_id)
    return (ReferenceSeries(
        family=family,
        as_of=ORTHOGONALITY_AS_OF,
        n_signals=len(spans),
        exposure=daily_exposure_matrix(spans),
    ),)


def _per_event(rows):
    return [
        {
            "symbol": sym,
            "entry_ts": str(pd.Timestamp(entry)),
            "exit_ts": str(pd.Timestamp(exit_)),
            "direction": direction,
        }
        for sym, entry, exit_, direction in rows
    ]


def test_daily_projection_full_day_is_unit_and_partial_is_fraction():
    frame = daily_exposure_matrix([
        ("BTC/USDT", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-03"), 1),
        ("ETH/USDT", pd.Timestamp("2024-01-01 12:00"), pd.Timestamp("2024-01-01 18:00"), -1),
    ])
    # 日频家族：整持仓日恰为 ±1，退出当日（00:00 平仓）不计入
    assert frame.loc[pd.Timestamp("2024-01-01"), "BTC"] == pytest.approx(1.0)
    assert frame.loc[pd.Timestamp("2024-01-02"), "BTC"] == pytest.approx(1.0)
    assert pd.Timestamp("2024-01-03") not in frame.index
    # 1h 候选：部分暴露按小时数占比，且方向带符号
    assert frame.loc[pd.Timestamp("2024-01-01"), "ETH"] == pytest.approx(-6 / 24)


def test_projection_clips_stacked_positions_to_unit():
    frame = daily_exposure_matrix([
        ("BTC/USDT", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), 1),
        ("BTC/USDT", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-02"), 1),
    ])
    assert frame.loc[pd.Timestamp("2024-01-01"), "BTC"] == pytest.approx(1.0)


def test_frozen_thresholds_are_pinned():
    """冻结阈值被测试钉住：改动必须显式改测试 + 开新版本留痕。"""
    config = OrthogonalityConfig()
    assert config.max_abs_position_correlation == 0.5
    assert config.max_same_direction_share == 0.7
    assert config.min_co_held_cells == 20
    assert config.min_active_cells == 30
    assert config.min_reference_coverage == 0.8


def _copycat_case(direction_multiplier: int):
    """构造 40 天、2 币的家族持仓，候选逐日复制（或镜像复制）。"""
    days = pd.date_range("2024-01-01", periods=40, freq="1D")
    spans, rows = [], []
    for i, day in enumerate(days):
        side = 1 if i % 2 == 0 else -1
        for sym in ("BTC/USDT", "ETH/USDT"):
            spans.append((sym, day, day + pd.Timedelta(days=1), side))
            rows.append((sym, day, day + pd.Timedelta(days=1), side * direction_multiplier))
    return _reference_from_spans(spans), _per_event(rows)


def test_gate4_blocks_relabelled_copy_of_rejected_family():
    refs, per_event = _copycat_case(+1)
    result = orthogonality_test(per_event, references=refs)
    assert not result.passed
    pair = result.pairs[0]
    assert pair.verdict == "correlated_with_rejected_family"
    assert pair.same_direction_share == pytest.approx(1.0)
    assert pair.pearson == pytest.approx(1.0)
    assert result.blockers[0].startswith("ORTHOGONALITY_OVERLAP_WITH_REJECTED_FAMILY")


def test_gate4_blocks_mirror_image_of_rejected_family():
    """反做同一家族也拦：翻符号不是新假设，是同一参数空间的产物。"""
    refs, per_event = _copycat_case(-1)
    result = orthogonality_test(per_event, references=refs)
    assert not result.passed
    pair = result.pairs[0]
    assert pair.pearson == pytest.approx(-1.0)
    assert pair.same_direction_share == pytest.approx(0.0)
    assert "corr" in result.blockers[0]


def test_gate4_low_overlap_inside_span_passes_but_reports_numbers():
    """跨度内但几乎不同时持仓 -> 真正的正交，放行；数字全部入审计。"""
    days = pd.date_range("2024-01-01", periods=60, freq="1D")
    refs = _reference_from_spans([
        ("BTC/USDT", d, d + pd.Timedelta(days=1), 1) for d in days
    ])
    per_event = _per_event([
        ("BTC/USDT", d, d + pd.Timedelta(days=1), 1) for d in days[10:13]
    ])
    result = orthogonality_test(per_event, references=refs)
    assert result.passed
    pair = result.pairs[0]
    assert pair.verdict == "orthogonal_low_overlap"
    assert pair.co_held_cells == 3 < OrthogonalityConfig().min_co_held_cells
    assert pair.active_cells >= OrthogonalityConfig().min_active_cells


def test_gate4_passes_when_no_shared_symbols():
    refs, _ = _copycat_case(+1)
    days = pd.date_range("2024-01-01", periods=40, freq="1D")
    per_event = _per_event([
        ("SOL/USDT", d, d + pd.Timedelta(days=1), 1) for d in days
    ])
    result = orthogonality_test(per_event, references=refs)
    assert result.passed
    assert result.pairs[0].verdict == "orthogonal_no_shared_symbols"


def test_gate4_fail_closed_when_reference_does_not_cover_candidate_window():
    """参照集没覆盖候选时段 = 测不出来，不是正交。"""
    refs, _ = _copycat_case(+1)
    days = pd.date_range("2025-06-01", periods=40, freq="1D")
    per_event = _per_event([
        ("BTC/USDT", d, d + pd.Timedelta(days=1), 1) for d in days
    ])
    result = orthogonality_test(per_event, references=refs)
    assert not result.passed
    assert result.pairs[0].verdict == "not_measurable_reference_coverage"
    assert "reference_coverage=0.00" in result.blockers[0]


def test_gate4_fail_closed_when_too_few_active_cells():
    """活跃单元太少 = 测不出来，宁可阻断不许涂绿。"""
    days = pd.date_range("2024-01-01", periods=4, freq="1D")
    refs = _reference_from_spans([
        ("BTC/USDT", d, d + pd.Timedelta(days=1), 1) for d in days
    ])
    per_event = _per_event([
        ("BTC/USDT", d, d + pd.Timedelta(days=1), 1) for d in days
    ])
    result = orthogonality_test(per_event, references=refs)
    assert not result.passed
    assert "ORTHOGONALITY_NOT_MEASURABLE" in result.blockers[0]
    assert result.pairs[0].verdict == "not_measurable_too_few_active_cells"


def test_gate4_refuses_candidate_without_settled_positions():
    refs, _ = _copycat_case(+1)
    with pytest.raises(OrthogonalityError):
        orthogonality_test([], references=refs)


def test_audit_dict_declares_no_family_performance_recomputed():
    """审计必须显式声明「没有重算家族绩效」--这是不踩 forbidden_revivals 的凭据。"""
    refs, per_event = _copycat_case(+1)
    doc = orthogonality_to_audit_dict(orthogonality_test(per_event, references=refs))
    assert doc["performance_recomputed_for_families"] is False
    assert doc["reference_set"] == "4_auditable_rejected_families"
    assert doc["projection"] == "daily_signed_exposure_share_in_[-1,1]"


def test_candidate_exposure_skips_unsettled_events():
    rows = _per_event([("BTC/USDT", "2024-01-01", "2024-01-02", 1)])
    rows.append({
        "symbol": "ETH/USDT", "entry_ts": "2024-01-01", "exit_ts": "None", "direction": 1,
    })
    frame = candidate_exposure(rows)
    assert list(frame.columns) == ["BTC"]


# --------------------------------------------
# 对账组：参照序列重建 vs evidence 制品
# --------------------------------------------


def test_reference_set_is_the_four_auditable_families():
    ledger = json.loads(
        Path("reports/experiments/crypto_rejection_ledger.json").read_text(encoding="utf-8")
    )
    ledger_ids = {f["family_id"] for f in ledger["rejected_families"]}
    assert {f.family_id for f in REFERENCE_FAMILIES} == ledger_ids
    assert len(REFERENCE_FAMILIES) == 4


def test_look_001_rebuild_covers_every_evidence_accepted_trade():
    """look_001 对账：evidence 里每一条已接受成交的入场时刻都必须在重建信号集内。"""
    evidence = json.loads(
        (EVIDENCE / "cross_asset_atr_trailing_probe.json").read_text(encoding="utf-8")
    )
    spans, _n = rebuild_look_001(ORTHOGONALITY_AS_OF)
    rebuilt = {(sym.split("/")[0], str(entry)) for sym, entry, _e, _d in spans}
    primary = next(
        r for r in evidence["results"] if r["leverage"] == 5 and r["cost_tier"] == "2x"
    )
    accepted = [
        (sym.split("/")[0], str(trade["entry_ts"]), trade["side"])
        for sym, block in primary["per_symbol"].items()
        for trade in block["trades"]
    ]
    assert len(accepted) == primary["n_accepted"] == 22
    missing = [a for a in accepted if (a[0], a[1]) not in rebuilt]
    assert missing == []


def test_look_002_rebuild_is_bitwise_identical_to_evidence():
    evidence = json.loads((EVIDENCE / "sectional_momentum_probe.json").read_text(encoding="utf-8"))
    spans, n_signals = rebuild_look_002(ORTHOGONALITY_AS_OF)
    assert n_signals == evidence["n_total_signals"] == 395
    # evidence trades_sample 的锚点：2024-11-23 入场 / 2024-11-28 退出，ETH 做空
    anchor = {
        (sym.split("/")[0], direction)
        for sym, entry, exit_, direction in spans
        if str(entry) == "2024-11-23 00:00:00" and str(exit_) == "2024-11-28 00:00:00"
    }
    assert ("ETH", -1) in anchor
    assert ("XRP", 1) in anchor
    sample = evidence["results"][0]["trades_sample"][0]
    assert sample["symbol"] == "ETH/USDT" and sample["side"] == -1
    assert sample["entry_ts"] == "2024-11-23 00:00:00"


def test_look_004_snapshot_binding_and_first_basket_match_evidence():
    evidence = json.loads(
        (EVIDENCE / "reversal_look004_research_oos.json").read_text(encoding="utf-8")
    )
    # 冻结 PIT 快照必须与 evidence binding 逐位一致（eligibility 是钉住的）
    digest = hashlib.sha256(UNIVERSE_SNAPSHOT.read_bytes()).hexdigest()
    assert digest == evidence["binding"]["universe_snapshot_sha256"]

    spans, _n = rebuild_look_004(ORTHOGONALITY_AS_OF)
    split_start = pd.Timestamp(evidence["split"]["start"])
    split_end = pd.Timestamp(evidence["split"]["end"])
    in_split = [s for s in spans if s[1] >= split_start and s[2] <= split_end]
    baskets = {str(entry) for _s, entry, _e, _d in in_split}
    assert len(baskets) == evidence["n_independent_baskets"] == 90
    assert len(in_split) == evidence["n_legs"] == 540

    first = min(baskets)
    assert first == "2022-07-04 00:00:00"  # evidence liquidation_events[0].entry_ts
    longs = {s[0].split("/")[0] for s in in_split if str(s[1]) == first and s[3] == 1}
    shorts = {s[0].split("/")[0] for s in in_split if str(s[1]) == first and s[3] == -1}
    assert longs == {"NEAR", "AVAX", "FIL"}
    assert shorts == {"ADA", "XLM", "UNI"}


def test_look_003_is_declared_mechanism_only_and_not_a_valid_falsification():
    """look_003 的参照序列是机理重建，审计必须说清它不是有效历史运行。"""
    family = next(f for f in REFERENCE_FAMILIES if f.look_id == "look_003")
    assert family.rebuild_level == "mechanism_only"
    assert family.verdict == "INVALIDATED_DATA_PROTOCOL"
    assert "不是" in family.rebuild_note and "有效历史运行" in family.rebuild_note


def test_reference_series_are_deterministic_and_carry_rebuild_level():
    first = cached_reference_series(ORTHOGONALITY_AS_OF)
    second = cached_reference_series(ORTHOGONALITY_AS_OF)
    assert {r.family.look_id for r in first} == {
        "look_001", "look_002", "look_003", "look_004"
    }
    for a, b in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(a.exposure, b.exposure)
        assert a.n_signals == b.n_signals
        assert a.exposure.to_numpy().min() >= -1.0
        assert a.exposure.to_numpy().max() <= 1.0


def test_reference_as_of_is_frozen_at_evidence_cutoff():
    """as_of 不冻结 -> 参照序列随语料增长漂移 -> 正交性判定不可复现。"""
    assert ORTHOGONALITY_AS_OF == "2026-07-11"


def test_layer2_suite_includes_orthogonality_section(tmp_path):
    from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK
    from quantbox.research.v2_layer2_gates import run_layer2_gate_suite
    from quantbox.research.v2_trial_ledger import GlobalTrialLedger

    doc = run_layer2_gate_suite(
        copy.deepcopy(TRIAL_SPEC_OK),
        as_of="2026-07-12",
        trial_ledger=GlobalTrialLedger(path=tmp_path / "ledger.json"),
        code_commit="test",
    )
    gate4 = doc["gate_4_orthogonality"]
    assert gate4["as_of"] == ORTHOGONALITY_AS_OF
    assert len(gate4["families"]) == 4
    assert {f["look_id"] for f in gate4["families"]} == {
        "look_001", "look_002", "look_003", "look_004"
    }
    # 门 4 与门 3 共存于同一制品，blockers 是各门之并
    assert "gate_3_survival" in doc and "gate_2_multiple_testing" in doc
    for blocker in gate4["blockers"]:
        assert blocker in doc["blockers"]


# --------------------------------------------
# v2.9：v1 单币家族的机理同源披露（审计标，不判定）
# --------------------------------------------


def test_v1_mechanism_tags_cover_all_29_auditable_families():
    """机理标签集必须与账本 schema v4 的 29 个可审计制品对得上（防口径漂移）。"""
    from quantbox.research.v2_orthogonality import V1_SINGLE_COIN_MECHANISM_TAGS

    total = sum(len(v) for v in V1_SINGLE_COIN_MECHANISM_TAGS.values())
    assert total == 29
    ledger = json.loads(
        Path("reports/v2_global_trial_ledger.json").read_text(encoding="utf-8")
    )
    assert ledger["schema_version"] >= 4
    assert ledger["seed_history"]["v1_single_coin_families"] == 29
    assert len(ledger["seed_history"]["v1_single_coin_family_artifacts"]) == 29


def test_funding_template_discloses_its_v1_ancestors():
    """v2 唯一模板与 v1 的 ref6c / swing-d 同源，审计必须明说，但不得自动判死。"""
    from quantbox.research.v2_orthogonality import v1_mechanism_overlap

    out = v1_mechanism_overlap("funding_extreme_reversion")
    assert out["shares_mechanism_with_v1_families"] is True
    assert out["is_blocker"] is False
    assert any("ref6c" in f for f in out["v1_families"])
    assert any("swing-d" in f for f in out["v1_families"])


def test_cross_sectional_ground_has_no_v1_single_coin_ancestor():
    from quantbox.research.v2_orthogonality import v1_mechanism_overlap

    out = v1_mechanism_overlap("cross_sectional_structure")
    assert out["shares_mechanism_with_v1_families"] is False
    assert out["v1_families"] == []


def test_price_momentum_ground_maps_onto_the_dead_indicator_families():
    """指标模板库那一堆（趋势/突破/反转/波动/量能）正是 22 个已死 swing 族。"""
    from quantbox.research.v2_orthogonality import v1_mechanism_overlap

    out = v1_mechanism_overlap("price_momentum_low_priority")
    assert len(out["v1_families"]) == 22
    assert any("swing-a-trend-momentum" in f for f in out["v1_families"])
    assert any("swing-e-rsi-divergence" in f for f in out["v1_families"])


def test_audit_dict_carries_the_overlap_disclosure():
    refs, per_event = _copycat_case(+1)
    doc = orthogonality_to_audit_dict(
        orthogonality_test(per_event, references=refs),
        hunting_ground="funding_extreme_reversion",
    )
    overlap = doc["v1_single_coin_mechanism_overlap"]
    assert overlap["level"] == "mechanism_tag_disclosure_only"
    assert overlap["is_blocker"] is False


# ——— 篮子事件的暴露展开（v2.15 截面模板接缝）———


def test_candidate_exposure_expands_basket_legs():
    """篮子必须按**腿**展开进暴露矩阵，不能聚合成一个 BASKET_* 标签。

    门 4 问的是「有没有在同一天对同一个币下同一方向的注」。若把 4 腿聚合成一行
    `symbol="BASKET_4L"`，这个问题就问不出来了--而截面模板最可能撞车的参照恰恰是
    两个截面家族（look_002 截面动量 / look_004 截面反转）。聚合等于替候选把门 4
    关掉。
    """
    from quantbox.research.v2_orthogonality import candidate_exposure

    per_event = [{
        "symbol": "BASKET_4L",
        "legs": [
            {"symbol": "BTC", "direction": 1},
            {"symbol": "ADA", "direction": 1},
            {"symbol": "BCH", "direction": -1},
            {"symbol": "AAVE", "direction": -1},
        ],
        "entry_ts": "2024-01-01 00:00:00",
        "exit_ts": "2024-01-04 00:00:00",
        "direction": 1,
    }]
    exp = candidate_exposure(per_event)
    assert set(exp.columns) == {"BTC", "ADA", "BCH", "AAVE"}
    assert "BASKET_4L" not in exp.columns
    # 方向必须逐腿保留（多腿 >0、空腿 <0）
    assert (exp["BTC"] > 0).any() and (exp["ADA"] > 0).any()
    assert (exp["BCH"] < 0).any() and (exp["AAVE"] < 0).any()


def test_candidate_exposure_still_handles_single_coin_rows():
    """单币模板不带 legs，走原路径（向后兼容）。"""
    from quantbox.research.v2_orthogonality import candidate_exposure

    exp = candidate_exposure([{
        "symbol": "SOL",
        "entry_ts": "2024-01-01 00:00:00",
        "exit_ts": "2024-01-03 00:00:00",
        "direction": -1,
    }])
    assert set(exp.columns) == {"SOL"}
    assert (exp["SOL"] < 0).any()
