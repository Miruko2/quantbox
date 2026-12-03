# -*- coding: utf-8 -*-
"""candidate_spec_v2 的批次 0 回归测试（v2 程序提案 §2.1/§2.2 的 schema 闸门）。"""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

import pytest

from quantbox.research.candidate_spec_v2 import (
    AUDIT_PASSED_SYMBOLS,
    TRIAL_SPEC_BAD,
    TRIAL_SPEC_OK,
    run_trial,
    validate_candidate_spec,
)


def _ok_spec() -> dict:
    return copy.deepcopy(TRIAL_SPEC_OK)


def test_trial_spec_ok_passes_validation():
    assert validate_candidate_spec(_ok_spec()) == []


def test_missing_required_field_rejected():
    spec = _ok_spec()
    del spec["falsifiable_prediction"]
    errors = validate_candidate_spec(spec)
    assert any("missing field" in e for e in errors)


def test_hunting_ground_whitelist_enforced():
    spec = _ok_spec()
    spec["hunting_ground"] = "oi_divergence"  # 数据未补齐，审计 §4 明确 blocked
    errors = validate_candidate_spec(spec)
    assert any("hunting_ground" in e and "not in allowed set" in e for e in errors)


def test_symbol_outside_audit_pool_rejected():
    spec = _ok_spec()
    spec["symbols"] = ["BTC", "LIT"]
    errors = validate_candidate_spec(spec)
    assert any("LIT" in e for e in errors)


def test_audit_pool_excludes_known_unusable():
    for sym in ("ALLO", "BASED", "BEAT", "CAP", "EDGE", "KAT", "LAB", "LIT", "MMT", "OPN"):
        assert sym not in AUDIT_PASSED_SYMBOLS


# ——— 池子与盘上语料的一致性（批次 1 扩池时逼出来的两条守卫）———

_PERP_DIR = Path("data/crypto_perp/okx")
# 判据是「有没有研究语料」，不是「目录在不在」：服务器上只有 `rubik_oi/`（OI 采集）
# 也会让目录存在，那台机器上并没有逐币的 ohlcv/basis，用目录存在当判据会假红。
_HAS_RESEARCH_CORPUS = (_PERP_DIR / "BTC-USDT-SWAP" / "ohlcv_1h.parquet").exists()

# 已登记 funding 空洞的**理由闭集**。新理由必须先经人工核实再进这个集合。
ALLOWED_FUNDING_GAP_REASONS = frozenset({
    "okx_cdn_missing_publish_window_2022-02",
    "okx_cdn_swaprate_stopped_publishing_2025-09-07",
    "okx_cdn_swaprate_stopped_publishing_2025-09-07"
    "_plus_api_lookback_limit_at_backfill_time_2026-08-18",
})


@pytest.mark.skipif(not _HAS_RESEARCH_CORPUS, reason="本机无 crypto 研究语料")
def test_every_pool_symbol_has_the_required_datasets():
    """白名单里的币必须在盘上有齐 ohlcv/basis/funding。

    白名单是**规格闸与执行壳共用的唯一闸源**，往里加一个盘上没数据的币，
    后果是候选过闸 -> 执行壳装载失败 -> 崩溃路径照样计一次 N（v2.3 语义）。
    """
    missing = {}
    for sym in sorted(AUDIT_PASSED_SYMBOLS):
        d = _PERP_DIR / f"{sym}-USDT-SWAP"
        absent = [
            f for f in ("ohlcv_1h.parquet", "basis_1h.parquet", "funding.parquet")
            if not (d / f).exists()
        ]
        if absent:
            missing[sym] = absent
    assert not missing, f"白名单币缺数据集: {missing}"


def test_entry_dispersion_gate_counts_toward_the_measurability_precondition():
    """事件驱动入场必须算进「>=60 个独立篮子」这条前置（v2.28）。

    不算进来的后果与 v2.17 那次一样：候选过了规格闸、进执行壳后事件不足 60
    拿不到判决，**却照样烧一次 N**。这里用 168h + 0.75 档验证——网格点只有 174 个，
    过闸后约 38 个，必须被规格闸拒掉。
    """
    spec = _ok_spec()
    spec["hunting_ground"] = "cross_sectional_structure"
    spec["symbols"] = ["BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LINK", "AVAX"]
    spec["entry_rule"] = {
        "data_inputs": ["ohlcv_1h", "basis_1h"],
        "description": "rank by own-history expanding z of mark_basis_bps",
        "rebalance_hours": 168, "basket_size": 2, "entry_dispersion_pct": 0.75,
    }
    spec["backtest_window"] = {"start": "2022-03-01", "end": "2025-09-06"}
    errors = validate_candidate_spec(spec)
    assert any("independent events" in e and "entry_dispersion_pct" in e
               for e in errors), errors

    # 同一窗口的 72h 档过闸后约 100 个，应当放行（不能一刀切拒掉整个档位）
    spec["entry_rule"]["rebalance_hours"] = 72
    assert not [e for e in validate_candidate_spec(spec) if "independent events" in e]


def test_entry_dispersion_pct_outside_tiers_rejected():
    spec = _ok_spec()
    spec["hunting_ground"] = "cross_sectional_structure"
    spec["symbols"] = ["BTC", "ETH", "SOL", "XRP", "ADA", "DOGE", "LINK", "AVAX"]
    spec["entry_rule"] = {
        "data_inputs": ["ohlcv_1h", "basis_1h"], "description": "x",
        "rebalance_hours": 72, "basket_size": 2, "entry_dispersion_pct": 0.9,
    }
    spec["backtest_window"] = {"start": "2022-03-01", "end": "2025-09-06"}
    assert any("entry_dispersion_pct" in e and "structural tiers" in e
               for e in validate_candidate_spec(spec))


def test_slippage_tier_table_covers_exactly_the_pool():
    """滑点档位表必须恰好覆盖白名单（v2.27）。

    多一个：池子里已经没有这个币，档位是死条目，改池子时会误导人。
    少一个：`slippage_bps_for` 会 fail-closed 取最薄档——方向安全（成本被高估、
    候选更难过门），但那是兜底不是设计，加币时必须同步档位表。
    """
    from quantbox.research.v2_execution_shell import (
        SLIPPAGE_TIER_BPS,
        SYMBOL_SLIPPAGE_TIER,
    )

    assert set(SYMBOL_SLIPPAGE_TIER) == set(AUDIT_PASSED_SYMBOLS), (
        f"档位表多 {sorted(set(SYMBOL_SLIPPAGE_TIER) - AUDIT_PASSED_SYMBOLS)}, "
        f"少 {sorted(AUDIT_PASSED_SYMBOLS - set(SYMBOL_SLIPPAGE_TIER))}"
    )
    assert set(SYMBOL_SLIPPAGE_TIER.values()) <= set(SLIPPAGE_TIER_BPS)


def test_slippage_change_is_a_redistribution_not_a_discount():
    """成本口径变更必须是**双向重分配**，不能是全体打折（v2.27）。

    这条守卫存在的理由：改成本假设是最容易变成「让候选过关的旋钮」的地方。
    三条硬约束——中位币档位恰好是原来的平档值 5bps（锚不动）、必须同时存在比它
    更贵和更便宜的档、且两端都真的有币落进去。
    """
    from quantbox.research.v2_execution_shell import (
        BacktestConfig,
        SLIPPAGE_TIER_BPS,
        SYMBOL_SLIPPAGE_TIER,
    )

    counts = Counter(SYMBOL_SLIPPAGE_TIER.values())
    assert SLIPPAGE_TIER_BPS["normal"] == BacktestConfig().slippage_bps, "锚点被动过"
    assert SLIPPAGE_TIER_BPS["deep"] < SLIPPAGE_TIER_BPS["normal"] \
        < SLIPPAGE_TIER_BPS["thin"], "档位必须单调"
    assert counts["deep"] > 0 and counts["thin"] > 0, (
        f"只有一个方向有币落入（{dict(counts)}）= 单向调整，不是重分配"
    )
    # 中位币必须还在 normal 档：否则「锚不动」只是字面上的
    assert counts["normal"] > (counts["deep"] + counts["thin"]), (
        f"normal 不再是多数档（{dict(counts)}），锚点失去意义"
    )


@pytest.mark.skipif(not _HAS_RESEARCH_CORPUS, reason="本机无 crypto 研究语料")
def test_registered_funding_gap_reasons_are_a_closed_set():
    """已登记空洞的理由必须在闭集内。

    为什么要守这条（2026-08-18 实测）：扩池脚本初版给「任何 >24h 断档」一律贴
    「CDN 停发」的理由，于是把本机代理抖动导致的 CDN 下载失败（复测同一批 ZIP
    15/15 全通）登记成了官方已知空洞。**已登记空洞是永久免检的**——一旦贴上，
    之后没有任何检查会再去看它。理由闭集把「新出现一种断档」强制变成需要人工
    核实的事件，而不是脚本可以自行决定的事。
    """
    bad = []
    for sym in sorted(AUDIT_PASSED_SYMBOLS):
        p = _PERP_DIR / f"{sym}-USDT-SWAP" / "funding_known_gaps.json"
        if not p.exists():
            continue
        for g in json.loads(p.read_text(encoding="utf-8")).get("gaps", []):
            if g.get("reason") not in ALLOWED_FUNDING_GAP_REASONS:
                bad.append((sym, g.get("after"), g.get("reason")))
    assert not bad, f"理由不在闭集内的已登记空洞（需人工核实）: {bad}"


def test_window_invading_forward_zone_rejected():
    spec = _ok_spec()
    spec["backtest_window"] = {"start": "2022-03-01", "end": "2026-08-01"}
    errors = validate_candidate_spec(spec)
    assert any("forward-only zone" in e for e in errors)


def test_window_overlapping_big_funding_gap_rejected():
    spec = _ok_spec()
    spec["backtest_window"] = {"start": "2025-01-01", "end": "2026-06-30"}
    errors = validate_candidate_spec(spec)
    assert any("funding gap" in e for e in errors)


def test_window_overlapping_small_2022_gap_rejected_for_funding_ground():
    spec = _ok_spec()
    spec["backtest_window"] = {"start": "2021-06-01", "end": "2025-08-31"}
    errors = validate_candidate_spec(spec)
    assert any("funding gap" in e for e in errors)


def test_non_funding_ground_may_span_small_gap_but_not_big_one():
    # 窗口约束按 data_inputs 声明判定，不嗅探自由文本：不含 funding 依赖的
    # 截面规格可以跨 2022-02 小空洞；一旦声明 funding 依赖，同一窗口即被拒。
    # 注：这里用 price_momentum_low_priority--它是故意保持「允许注册但无模板」的
    # 猎场，所以会另外吃一条「no signal template」错误；本测试只关心**空洞判定**
    # 这一条，因此按 funding gap 错误的有无来断言。
    # （v2.15 起 cross_sectional_structure 已实现模板，不再适合当这个样板。）
    spec = _ok_spec()
    spec["hunting_ground"] = "price_momentum_low_priority"
    spec["entry_rule"] = {
        "description": "价格截面排名（不含 funding）",
        "data_inputs": ["ohlcv_1h"],
    }
    spec["backtest_window"] = {"start": "2021-06-01", "end": "2025-08-31"}
    errors = validate_candidate_spec(spec)
    assert not any("funding gap" in e for e in errors)
    assert any("no signal template" in e for e in errors)

    spec["entry_rule"]["data_inputs"] = ["ohlcv_1h", "funding"]
    errors = validate_candidate_spec(spec)
    assert any("funding gap" in e for e in errors)


def test_missing_declared_data_inputs_rejected():
    spec = _ok_spec()
    del spec["entry_rule"]["data_inputs"]
    errors = validate_candidate_spec(spec)
    assert any("data_inputs" in e for e in errors)


def test_narrative_without_falsifiable_prediction_rejected():
    spec = _ok_spec()
    spec["falsifiable_prediction"] = {"statement": "效应存在", "check_method": ""}
    errors = validate_candidate_spec(spec)
    assert any("falsifiable_prediction" in e for e in errors)


def test_pipeline_trial_end_to_end():
    result = run_trial()
    assert result["trial_passed"] is True
    assert result["spec_bad_error_count"] >= 2


@pytest.mark.parametrize("leak_field", ["entry_rule", "exit_rule"])
def test_leveraged_spec_carries_structural_stop(leak_field):
    # 提案 §3：5x 默认档必须带结构性止损档位声明（0.5/1.0）。
    spec = _ok_spec()
    assert spec["entry_rule"]["leverage"] == 5
    assert spec["entry_rule"]["stop_fraction"] in (0.5, 1.0)


# --- 模板参数域（矿机宪章承诺的规格闸兑现）---


def test_template_param_bounds_enforced():
    spec = _ok_spec()
    spec["entry_rule"]["z_threshold"] = 9.9  # 域外（1.5~5.0）
    errors = validate_candidate_spec(spec)
    assert any("template bounds" in e for e in errors)

    spec2 = _ok_spec()
    spec2["entry_rule"]["k_periods"] = 1  # 域外（2~24）
    errors2 = validate_candidate_spec(spec2)
    assert any("template bounds" in e for e in errors2)


def test_template_stop_fraction_tier_enforced_at_spec_gate():
    spec = _ok_spec()
    spec["entry_rule"]["stop_fraction"] = 0.7  # 非结构档
    errors = validate_candidate_spec(spec)
    assert any("structural tiers" in e for e in errors)


def test_template_bounds_absent_params_use_defaults():
    # 缺省参数走模板默认值，不因缺字段被拒
    spec = _ok_spec()
    assert validate_candidate_spec(spec) == []


# ——— 门 6 形状 2/3/4 的参数声明 + 窗口严格日期（v2.13）———


def _with_prediction(**fp):
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    spec["falsifiable_prediction"] = fp
    return spec


def test_shape_2_3_4_require_parameter_declaration():
    """声明不全必须拦在规格闸，不能让门 6 用「样本太薄」来表达它。

    区别很实际：门 6 报 thin sample 会进死因分布，而死因分布是形态 A/B 归因的
    输入（提案 §14.1）--「矿机没声明清楚」被读成「机制不成立」会把诊断带偏。
    """
    for check in (
        "edge_monotonic_in_condition_quantile",
        "edge_sign_flip_across_threshold",
        "edge_concentrates_in_regime",
    ):
        errs = validate_candidate_spec(
            _with_prediction(statement="有效应", check_method=check)
        )
        assert any("parameters" in e for e in errs), check


def test_condition_var_and_tier_are_closed_sets():
    bad_var = _with_prediction(
        statement="效应集中在高档",
        check_method="edge_concentrates_in_regime",
        parameters={"var": "my_secret_alpha", "threshold_tier": 0.5},
    )
    assert any("condition variables" in e for e in validate_candidate_spec(bad_var))

    bad_tier = _with_prediction(
        statement="效应集中在高档",
        check_method="edge_concentrates_in_regime",
        parameters={"var": "realized_vol_24h", "threshold_tier": 0.62},
    )
    errs = validate_candidate_spec(bad_tier)
    assert any("structural tiers" in e for e in errs), (
        "自由阈值必须拒：那是在回测上网格搜分界点，与 stop_fraction 同一纪律"
    )

    bad_dir = _with_prediction(
        statement="效应随分位上升",
        check_method="edge_monotonic_in_condition_quantile",
        parameters={"var": "adx_14", "direction": "sideways"},
    )
    assert any("direction" in e for e in validate_candidate_spec(bad_dir))


def test_valid_shape_4_declaration_passes():
    ok = _with_prediction(
        statement="效应集中在 realized_vol 分位 > 0.5 的样本",
        check_method="edge_concentrates_in_regime",
        parameters={"var": "realized_vol_24h", "threshold_tier": 0.5},
    )
    assert validate_candidate_spec(ok) == []


def test_shape_1_still_needs_no_parameters():
    """向后兼容：形状 1 由模板自带 entry_abs_z，不需要声明。"""
    assert validate_candidate_spec(copy.deepcopy(TRIAL_SPEC_OK)) == []


def test_backtest_window_requires_strict_iso_date():
    """窗口必须是严格 YYYY-MM-DD（提案 §20.5 观察 2）。

    实测模型产出过 `2025-09-07T16:00:00`。当前逻辑恰好还能处理，但窗口的前瞻区
    与空洞判定全靠**字符串比较**：`2025-9-7` 这类不补零的写法会让比较给出静默
    错误的结论（"2025-9-7" > "2026-07-12" 为真），一个 2025 年的窗口会被判成
    侵入前瞻区，反向的漏放行同样可能。
    """
    for bad in ("2025-09-07T16:00:00", "2025-9-7", "20250907", "2025-09", "yesterday"):
        spec = copy.deepcopy(TRIAL_SPEC_OK)
        spec["backtest_window"] = {"start": "2022-03-01", "end": bad}
        errs = validate_candidate_spec(spec)
        assert any("strict YYYY-MM-DD" in e for e in errs), bad
        assert not any("forward-only zone" in e for e in errs), (
            f"{bad}: 格式非法时不该再叠一条语义结论--那个结论本身不可信"
        )

    impossible = copy.deepcopy(TRIAL_SPEC_OK)
    impossible["backtest_window"] = {"start": "2022-03-01", "end": "2025-02-30"}
    assert any(
        "not a real calendar date" in e for e in validate_candidate_spec(impossible)
    )

    reversed_window = copy.deepcopy(TRIAL_SPEC_OK)
    reversed_window["backtest_window"] = {"start": "2025-08-31", "end": "2022-03-01"}
    assert any(
        "strictly before" in e for e in validate_candidate_spec(reversed_window)
    )
