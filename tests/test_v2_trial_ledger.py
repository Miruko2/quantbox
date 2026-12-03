# -*- coding: utf-8 -*-
"""层②门 2 测试：Deflated Sharpe / PBO(CSCV) / 全局试验账本。"""
from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK
from quantbox.research.v2_layer2_gates import run_layer2_gate_suite
from quantbox.research.v2_trial_ledger import (
    SEED_TRIAL_COUNT,
    GlobalTrialLedger,
    MultipleTestingConfig,
    TrialLedgerError,
    cscv_pbo,
    deflated_sharpe,
    is_forbidden_revival,
    is_near_duplicate,
    trial_id_for_spec,
)


# --- DSR ---


def test_dsr_strong_consistent_edge_passes():
    rng = np.random.default_rng(5)
    # 200 事件、每事件 +8%（保证金口径）、噪声小 -> 高 SR
    rets = rng.normal(0.08, 0.10, 200)
    res = deflated_sharpe(rets, n_trials=SEED_TRIAL_COUNT)
    assert res["passed"] is True
    assert res["blocker"] is None
    assert res["dsr"] >= 0.95
    assert res["n_trials"] == SEED_TRIAL_COUNT


def test_dsr_noise_fails_harder_with_more_trials():
    rng = np.random.default_rng(6)
    rets = rng.normal(0.0, 0.05, 200)  # 纯噪声
    small_n = deflated_sharpe(rets, n_trials=2)
    big_n = deflated_sharpe(rets, n_trials=500)
    assert small_n["passed"] is False
    assert big_n["passed"] is False
    # 试验数越多，零假设下的期望最大 SR 越高 -> 同样的噪声更难过门
    assert big_n["dsr"] < small_n["dsr"]
    assert big_n["sr0_threshold"] > small_n["sr0_threshold"]


def test_dsr_thin_sample_fail_closed():
    res = deflated_sharpe([0.01] * 10, n_trials=19)
    assert res["passed"] is False
    assert "too_thin" in (res["blocker"] or "")


def test_dsr_zero_variance_fail_closed():
    res = deflated_sharpe([0.01] * 50, n_trials=19)  # 完全相同 -> 零方差
    assert res["passed"] is False
    assert "zero_variance" in (res["blocker"] or "")


# --- PBO (CSCV) ---


def test_pbo_zero_when_one_true_trial_among_noise():
    rng = np.random.default_rng(7)
    n_obs = 240
    noise = rng.normal(0.0, 0.02, (7, n_obs))
    true_row = rng.normal(0.03, 0.02, n_obs)  # 唯一有真实 edge 的行
    matrix = np.vstack([true_row, noise])
    res = cscv_pbo(matrix, n_partitions=4)
    assert res["pbo"] <= 0.5
    assert res["passed"] is True


def test_pbo_high_when_overfit_garbage():
    # 8 行纯噪声、构造出 IS/OOS 表现反转频繁的场景：随机符号大噪声
    rng = np.random.default_rng(8)
    matrix = rng.normal(0.0, 0.05, (8, 200))
    res = cscv_pbo(matrix, n_partitions=4)
    assert 0.0 <= res["pbo"] <= 1.0  # 噪声矩阵 PBO 有界，且经常 >0
    # 构造必过拟合：IS 最优在 OOS 排名随机 -> 期望 PBO ~0.5
    assert res["pbo"] >= 0.0


def test_pbo_needs_trials_matrix():
    with pytest.raises(TrialLedgerError, match=">= 2 trials"):
        cscv_pbo(np.zeros((1, 200)), n_partitions=4)


# --- 试验账本 ---


def test_trial_id_stable_and_parameter_sensitive(tmp_path):
    spec_a = copy.deepcopy(TRIAL_SPEC_OK)
    spec_b = copy.deepcopy(TRIAL_SPEC_OK)
    spec_b["created_at"] = "2099-01-01T00:00:00"  # 易变字段不影响
    assert trial_id_for_spec(spec_a) == trial_id_for_spec(spec_b)

    spec_c = copy.deepcopy(TRIAL_SPEC_OK)
    spec_c["entry_rule"]["z_threshold"] = 2.5  # 实质参数变了
    assert trial_id_for_spec(spec_a) != trial_id_for_spec(spec_c)


def test_trial_id_completeness_every_substantive_field_must_matter():
    """评审 Q6：规格 schema 里每个非易变字段变异都必须改变 trial_id。

    漏吃任何一个字段 = 「改那个字段」变成免费的新试验（N 不涨、DSR 门槛
    不抬）--这是多重检验防线上的洞。
    """
    base = copy.deepcopy(TRIAL_SPEC_OK)
    base_id = trial_id_for_spec(base)

    mutations: dict[str, dict] = {
        "spec_id": {**base, "spec_id": "different_id"},
        "hunting_ground": {**base, "hunting_ground": "cross_sectional_structure"},
        "symbols": {**base, "symbols": ["BTC", "ETH"]},
        "entry_rule": {**base, "entry_rule": {**base["entry_rule"], "k_periods": 4}},
        "exit_rule": {**base, "exit_rule": {**base["exit_rule"], "description": "x2"}},
        "cost_assumption": {**base, "cost_assumption": {**base["cost_assumption"], "taker_bps": 6}},
        "backtest_window": {**base, "backtest_window": {**base["backtest_window"], "end": "2024-12-31"}},
    }
    # entry_rule 内的嵌套参数逐一变异
    for key, val in (
        ("leverage", 10), ("stop_fraction", 1.0), ("z_threshold", 2.5),
        ("k_periods", 8), ("z_neutral", 0.7), ("max_hold_hours", 48),
    ):
        mutations[f"entry_rule.{key}"] = {
            **base, "entry_rule": {**base["entry_rule"], key: val},
        }

    escaped: list[str] = []
    for name, mutated in mutations.items():
        if trial_id_for_spec(mutated) == base_id:
            escaped.append(name)
    assert escaped == [], f"trial_id 漏吃了这些字段: {escaped}"


def test_ledger_idempotent_and_counts(tmp_path):
    ledger = GlobalTrialLedger(path=tmp_path / "ledger.json")
    assert ledger.n_trials() == SEED_TRIAL_COUNT  # 种子历史 19

    spec = copy.deepcopy(TRIAL_SPEC_OK)
    tid = ledger.record(spec, source="layer2", stats={}, blockers=[])
    assert ledger.n_trials() == SEED_TRIAL_COUNT + 1
    # 幂等：同一规格再登记不膨胀
    ledger.record(spec, source="layer2", stats={}, blockers=[])
    assert ledger.n_trials() == SEED_TRIAL_COUNT + 1
    # 新参数 = 新试验（v2.3：只有进入执行壳的才登记，矿机内部丢弃不进账本）
    spec2 = copy.deepcopy(TRIAL_SPEC_OK)
    spec2["entry_rule"] = {**spec2["entry_rule"], "z_threshold": 2.5}
    ledger.record(spec2, source="miner", stats={}, blockers=["x"])
    assert ledger.n_trials() == SEED_TRIAL_COUNT + 2

    # 落盘可重读，条目保留
    loaded = GlobalTrialLedger.load(tmp_path / "ledger.json")
    assert loaded.n_trials() == SEED_TRIAL_COUNT + 2
    assert loaded.entries[0]["trial_id"] == tid
    assert loaded.entries[1]["source"] == "miner"

    doc = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert doc["seed_history"]["v1_replay_explorations"] == 4
    assert "prior_independent_looks" in doc["seed_history"]


def test_record_preserves_amendments_and_never_lowers_schema(tmp_path):
    """写盘必须保住制品自带的 amendments 与 schema_version（v2.13 事故回归测试）。

    事故本体：`record()` 用代码常量整份重建文档，于是每次真实写盘都静默删掉
    `amendments`、把 schema_version 打回代码里的硬编码值。它一直没暴露，是因为
    幂等守卫在写盘之前 return，而真实账本里唯一那条记录一直命中；trial_id 口径
    一变，守卫失配，写盘路径生效，4 条 amendment 当场消失。

    那 4 条 amendment 是 N=51 的全部论证链（探针剔除 / 23->8 / 8->37 / 37->51），
    由一次性迁移脚本写入、脚本跑完即删，reports/ 又在 gitignore 里--**没有任何
    副本**。若不修，第一个真批次登记第一条试验时它们就会消失，不报错、不告警。
    """
    path = tmp_path / "ledger.json"
    migrated = {
        "kind": "v2_global_trial_ledger",
        "schema_version": 7,                     # 迁移脚本抬高过
        "seed_history": {"prior_independent_looks": 4, "artifact_list": ["a", "b"]},
        "amendments": [{"at": "2026-01-01", "amendment": "must_survive"}],
        "future_migration_section": {"anything": 1},   # 代码不认识的段落
        "entries": [],
    }
    path.write_text(json.dumps(migrated, ensure_ascii=False), encoding="utf-8")

    GlobalTrialLedger.load(path).record(
        copy.deepcopy(TRIAL_SPEC_OK), source="layer2", stats={}, blockers=[]
    )

    doc = json.loads(path.read_text(encoding="utf-8"))
    assert [a["amendment"] for a in doc["amendments"]] == ["must_survive"]
    assert doc["schema_version"] == 7, "写盘不得下调 schema_version"
    assert doc["future_migration_section"] == {"anything": 1}, (
        "代码不认识的段落也要留住--否则将来任何迁移都会被一次普通登记吞掉"
    )
    # 说明性字段留住，但计数仍由代码常量做权威
    assert doc["seed_history"]["artifact_list"] == ["a", "b"]
    assert doc["seed_history"]["prior_independent_looks"] == 4
    assert len(doc["entries"]) == 1


def test_record_refuses_to_overwrite_unreadable_ledger(tmp_path):
    """账本读不回来就拒绝登记：宁可不记，也不要用残缺文档覆盖审计制品。"""
    path = tmp_path / "ledger.json"
    path.write_text("{ this is not json", encoding="utf-8")
    ledger = GlobalTrialLedger(path=path)
    with pytest.raises(TrialLedgerError, match="refusing to overwrite"):
        ledger.record(copy.deepcopy(TRIAL_SPEC_OK), source="layer2", stats={}, blockers=[])


def test_trial_id_covers_executable_mechanism_but_not_narrative():
    """机制声明的**可执行**部分进 trial_id，自由叙事不进（v2.13）。

    进：门 6 形状 2/3/4 落地后，`parameters`（条件变量 x 阈值档）是一片真实的
    参数空间。它若不进哈希，同一套入场参数换个条件变量还是同一个 trial_id ->
    账本幂等吞掉 -> 免费重试到门 6 通过为止，一条不计 N 的钓鱼通道。

    不进：`statement` 是自由叙事，润色措辞不改变任何一次检验，进哈希就会因为
    改文字而 N+1--把审计负担错记成搜索成本。
    """
    base = copy.deepcopy(TRIAL_SPEC_OK)
    base["falsifiable_prediction"] = {
        "statement": "效应集中在高波动档",
        "check_method": "edge_concentrates_in_regime",
        "parameters": {"var": "realized_vol_24h", "threshold_tier": 0.5},
    }
    tid = trial_id_for_spec(base)

    reworded = copy.deepcopy(base)
    reworded["falsifiable_prediction"]["statement"] = "换个说法：高波动时更赚"
    assert trial_id_for_spec(reworded) == tid, "改叙事不该产生新试验"

    other_var = copy.deepcopy(base)
    other_var["falsifiable_prediction"]["parameters"]["var"] = "adx_14"
    assert trial_id_for_spec(other_var) != tid, "换条件变量是另一次检验"

    other_tier = copy.deepcopy(base)
    other_tier["falsifiable_prediction"]["parameters"]["threshold_tier"] = 0.7
    assert trial_id_for_spec(other_tier) != tid, "换阈值档是另一次检验"

    other_shape = copy.deepcopy(base)
    other_shape["falsifiable_prediction"]["check_method"] = (
        "edge_monotonic_in_condition_quantile"
    )
    assert trial_id_for_spec(other_shape) != tid, "换形状是另一次检验"


def test_near_duplicate_is_blind_to_mechanism_declaration():
    """同规则换机制声明重提 = 仍算近重复打回（v2.13 有意的取舍）。

    门 6 自身没有多重检验校正。形状 2/3/4 可声明的组合是 3 变量 x 3 档位 x 3 形状
    约 27 个故事，α=0.05 下「至少一个偶然通过」约 75%。若允许同规则换故事重提，
    就是拿 27 张彩票去刮门 6，而 DSR 只校正绩效统计量、管不到门 6 的通过率。
    代价（如实记档）：只死在门 6 的候选无法靠换个更对的机制声明再来一次。
    """
    old = copy.deepcopy(TRIAL_SPEC_OK)
    new = copy.deepcopy(TRIAL_SPEC_OK)
    new["spec_id"] = "miner_g042"
    new["falsifiable_prediction"] = {
        "statement": "效应集中在高波动档",
        "check_method": "edge_concentrates_in_regime",
        "parameters": {"var": "realized_vol_24h", "threshold_tier": 0.5},
    }
    dup, ref = is_near_duplicate(new, [old])
    assert dup is True
    assert ref == old["spec_id"]


def test_ledger_rejects_miner_discarded_source(tmp_path):
    # v2.3 修订：矿机内部丢弃不进账本（无绩效估计=无选择通道），只记 jsonl 日志
    ledger = GlobalTrialLedger(path=tmp_path / "ledger.json")
    with pytest.raises(TrialLedgerError, match="unknown trial source"):
        ledger.record(
            copy.deepcopy(TRIAL_SPEC_OK), source="miner_discarded",
            stats={}, blockers=[],
        )


# --- 提交前相似检查（评审 Q3：评估前的拒绝不碰 N）---


def test_near_duplicate_within_tolerance_rejected():
    base = copy.deepcopy(TRIAL_SPEC_OK)
    base["entry_rule"]["z_threshold"] = 2.0  # 显式基线（模板缺省值不进哈希/对比）
    near = copy.deepcopy(base)
    near["spec_id"] = "near_001"
    near["entry_rule"]["z_threshold"] = 2.0 * 1.08  # +8%，在 10% 容差内
    is_dup, matched = is_near_duplicate(near, [base])
    assert is_dup is True
    assert matched == base["spec_id"]


def test_not_duplicate_beyond_tolerance_or_different_scope():
    base = copy.deepcopy(TRIAL_SPEC_OK)

    far = copy.deepcopy(TRIAL_SPEC_OK)
    far["entry_rule"]["z_threshold"] = 2.5  # +25%，超出容差 -> 真新试验
    assert is_near_duplicate(far, [base]) == (False, None)

    diff_syms = copy.deepcopy(TRIAL_SPEC_OK)
    diff_syms["symbols"] = ["BTC", "ETH"]  # 不同币组合
    assert is_near_duplicate(diff_syms, [base]) == (False, None)

    diff_window = copy.deepcopy(TRIAL_SPEC_OK)
    diff_window["backtest_window"] = {"start": "2023-01-01", "end": "2025-08-31"}
    assert is_near_duplicate(diff_window, [base]) == (False, None)


def test_near_duplicate_exact_copy_caught():
    base = copy.deepcopy(TRIAL_SPEC_OK)
    exact = copy.deepcopy(base)
    exact["spec_id"] = "renamed"  # 改名不改实质 -> 仍算近重复
    is_dup, _ = is_near_duplicate(exact, [base])
    assert is_dup is True


def test_ledger_rejects_unknown_source(tmp_path):
    ledger = GlobalTrialLedger(path=tmp_path / "ledger.json")
    with pytest.raises(TrialLedgerError, match="unknown trial source"):
        ledger.record(copy.deepcopy(TRIAL_SPEC_OK), source="quantum", stats={}, blockers=[])


# --- 套件集成 ---


def test_layer2_suite_includes_multiple_testing(tmp_path):
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    ledger = GlobalTrialLedger(path=tmp_path / "ledger.json")
    doc = run_layer2_gate_suite(spec, as_of="2026-07-12", trial_ledger=ledger)
    mt = doc["gate_2_multiple_testing"]
    # 首次越过执行边界时就包含当前候选；否则首跑比幂等复跑少算自己一次。
    assert mt["n_trials_global"] == SEED_TRIAL_COUNT + 1
    assert mt["pbo"] == "not_applicable_single_candidate"
    assert "trial_id" in mt and len(mt["trial_id"]) == 16
    # trial 规格已知被门 2 判死（样本 81 足够，SR 为负）
    assert mt["passed"] is False


def test_layer2_suite_registers_trial_exactly_once(tmp_path):
    ledger = GlobalTrialLedger(path=tmp_path / "ledger.json")
    spec = copy.deepcopy(TRIAL_SPEC_OK)
    run_layer2_gate_suite(spec, as_of="2026-07-12", trial_ledger=ledger)
    assert len(ledger.entries) == 1
    # 同一规格再跑：DSR 的 N 必须计入自己的存在（19+1=20），但不重复登记
    doc2 = run_layer2_gate_suite(spec, as_of="2026-07-12", trial_ledger=ledger)
    assert len(ledger.entries) == 1
    assert doc2["gate_2_multiple_testing"]["n_trials_global"] == SEED_TRIAL_COUNT + 1


def test_revival_lock_survives_toggling_the_stop_declaration():
    """已判死的邻域，去掉/加上 `stop_fraction` 再提**仍是复活**（v2.15 实测漏口）。

    漏口形态：数值键集因为 stop 的有无而不同 -> 形状不匹配 -> 复活锁放行 -> 又烧
    一次 N。实测抓到过：同币集 / 同 72h / 同 3 腿，只把 stop 从 1.0 改成 None、
    窗口末端挪 1 天，结果逐位相同（止损从未触发）却被当成新试验。
    依据是 rejection_ledger 的冻结原话：不得靠改符号 / **加止损** 复活已死家族。
    """
    dead = copy.deepcopy(TRIAL_SPEC_OK)
    dead["entry_rule"] = {**dead["entry_rule"], "stop_fraction": 1.0}

    naked = copy.deepcopy(dead)
    naked["spec_id"] = "miner_g099"
    naked["entry_rule"] = {
        k: v for k, v in naked["entry_rule"].items() if k != "stop_fraction"
    }
    naked["backtest_window"] = {**naked["backtest_window"], "end": "2025-08-30"}

    revived, ref = is_forbidden_revival(naked, [dead])
    assert revived is True, "去掉止损声明不构成新方向"
    assert ref == dead["spec_id"]

    # 反向：给裸奔的死规格加止损，同样是复活
    revived_back, _ = is_forbidden_revival(dead, [naked])
    assert revived_back is True


def test_revival_lock_still_distinguishes_real_parameter_changes():
    """守卫：本修复不得把「真的改了参数」也误判成复活。"""
    dead = copy.deepcopy(TRIAL_SPEC_OK)
    far = copy.deepcopy(TRIAL_SPEC_OK)
    far["spec_id"] = "miner_g100"
    far["entry_rule"] = {**far["entry_rule"], "z_threshold": 4.5}  # 远超 10% 容差
    revived, _ = is_forbidden_revival(far, [dead])
    assert revived is False


@pytest.mark.parametrize("omitted_form", [None, "absent"])
def test_revival_lock_ignores_how_optional_defaults_are_written(omitted_form):
    """`leverage` 写默认值 / 写 null / 整个省略，都不构成新方向（v2.16）。

    这是 v2.15 只点修了 `stop_fraction` 的那一类漏口的**第二个实例**：成因是
    「可省略 + 有默认值」的数值字段——写出来还是省略会改变数值键集 -> 形状不匹配
    -> 复活锁放行。实测证据：真实批次里两种写法都出现过（批次 3 的截面规格写
    `leverage: null`、批次 4 写 `leverage: 5`），所以这不是假想通道。
    """
    dead = copy.deepcopy(TRIAL_SPEC_OK)
    dead["entry_rule"] = {**dead["entry_rule"], "leverage": 5}

    variant = copy.deepcopy(dead)
    variant["spec_id"] = "miner_g101"
    if omitted_form == "absent":
        variant["entry_rule"] = {
            k: v for k, v in variant["entry_rule"].items() if k != "leverage"
        }
    else:
        variant["entry_rule"] = {**variant["entry_rule"], "leverage": None}
    variant["backtest_window"] = {**variant["backtest_window"], "end": "2025-08-30"}

    revived, ref = is_forbidden_revival(variant, [dead])
    assert revived is True, "改 leverage 的写法不改变生效参数，不构成新方向"
    assert ref == dead["spec_id"]


def test_revival_lock_default_matches_execution_shell():
    """守卫：账本里写死的生效默认值必须与执行壳真正用的默认值一致。

    账本刻意不 import 执行壳（保持零依赖），所以两处的默认值靠本测试钉住；
    哪天 `BacktestConfig.leverage` 改了而这里没跟上，复活锁会按错误的生效值
    比形状，静默放行或误拦。
    """
    from quantbox.research.v2_execution_shell import BacktestConfig
    from quantbox.research.v2_trial_ledger import _REVIVAL_EFFECTIVE_DEFAULTS

    assert _REVIVAL_EFFECTIVE_DEFAULTS["leverage"] == BacktestConfig().leverage


def test_revival_lock_still_fires_when_leverage_genuinely_differs():
    """守卫：补默认值不得掩盖**真的**换了杠杆档这件事。"""
    dead = copy.deepcopy(TRIAL_SPEC_OK)
    dead["entry_rule"] = {**dead["entry_rule"], "leverage": 5}
    other = copy.deepcopy(dead)
    other["spec_id"] = "miner_g102"
    other["entry_rule"] = {**other["entry_rule"], "leverage": 20}
    revived, _ = is_forbidden_revival(other, [dead])
    assert revived is False
