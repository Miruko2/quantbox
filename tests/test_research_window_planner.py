# -*- coding: utf-8 -*-
"""可用研究窗口规划（方案 A 的成本量化，零 N）。

用户 2026-08-22 裁定研究语料留在 OKX。这些测试钉住那个决定的真实代价：长段永远
不会再长，洞后段不是"再等 200 天就能用"——真正卡住的是门 2，而且它随 N 往后推。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.research.prereg_feasibility import MAX_PLAUSIBLE_PER_EVENT_SR
from quantbox.research.research_window_planner import (
    DEFAULT_EVENT_DENSITY,
    OBSERVED_EVENT_DENSITY_PER_DAY,
    ResearchWindowPlannerError,
    contiguous_segments,
    days_until_viable,
    plan_research_windows,
    universe_segments,
    window_viability,
)
from quantbox.research.v2_execution_shell import BacktestConfig
from quantbox.research.v2_layer2_gates import ShuffleTestConfig


def _write_corpus(root, ccy, start, periods, gaps=None):
    d = root / "crypto_perp" / "okx" / f"{ccy}-USDT-SWAP"
    d.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range(start, periods=periods, freq="1h")
    pd.DataFrame(
        {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
        index=idx,
    ).to_parquet(d / "ohlcv_1h.parquet")
    if gaps is not None:
        (d / "funding_known_gaps.json").write_text(
            json.dumps({"gaps": gaps}), encoding="utf-8"
        )
    return idx


# --- 连续区间切分 ---


def test_registered_gap_splits_the_corpus_into_two_windows(tmp_path):
    """规格闸禁止窗口跨越已登记空洞，所以连续区间就是可注册窗口的全集。"""
    _write_corpus(
        tmp_path, "BTC", "2022-01-01", 24 * 400,
        gaps=[{"after": "2022-06-01 00:00:00", "before": "2022-09-01 00:00:00",
               "reason": "x"}],
    )
    segs = contiguous_segments("BTC", root=tmp_path)
    assert len(segs) == 2
    assert segs[0]["start"].startswith("2022-01-01")
    assert segs[0]["end"].startswith("2022-06-01")
    assert segs[1]["start"].startswith("2022-09-01")
    assert segs[0]["days"] + segs[1]["days"] < 400, "空洞天数不该被算进任何一段"


def test_no_gaps_means_one_window(tmp_path):
    _write_corpus(tmp_path, "BTC", "2022-01-01", 24 * 300)
    segs = contiguous_segments("BTC", root=tmp_path)
    assert len(segs) == 1
    assert segs[0]["days"] == pytest.approx(299.96, abs=0.1)


def test_gaps_outside_coverage_are_ignored(tmp_path):
    """语料之外的空洞不该切出空段（2022-02 那批对晚上市币就是这种情况）。"""
    _write_corpus(
        tmp_path, "BTC", "2024-01-01", 24 * 300,
        gaps=[{"after": "2022-02-22", "before": "2022-02-26", "reason": "old"}],
    )
    segs = contiguous_segments("BTC", root=tmp_path)
    assert len(segs) == 1


def test_missing_corpus_fails_closed(tmp_path):
    with pytest.raises(ResearchWindowPlannerError, match="no OKX ohlcv"):
        contiguous_segments("BTC", root=tmp_path)


# --- 三道门的可行性 ---


def test_thresholds_track_the_frozen_gates():
    """守卫：规划用的阈值必须逐个等于对应门的冻结值。"""
    v = window_viability(days=1287, n_trials=84)
    assert v["max_plausible_per_event_sr"] == MAX_PLAUSIBLE_PER_EVENT_SR
    # 门 5 / 门 7 的阈值通过行为体现
    assert window_viability(days=1, n_trials=84)["blockers"], "1 天必须不可行"
    assert BacktestConfig().min_trades == 60
    assert ShuffleTestConfig().n_permutations == 200
    assert ShuffleTestConfig().block_hours == 24


def test_long_window_is_viable_and_matches_m1_geometry():
    """长段（约 1287 天）可行，且要求的逐事件 SR 与 M1 实测几何一致。

    M1 制品：observed_sr=0.0836、dsr=0.9575（刚过 0.95）。所以"刚好通过"对应的
    要求必须落在 0.083 附近。
    """
    v = window_viability(days=1287, n_trials=84)
    assert v["viable"] is True
    assert v["expected_events"] == 2451
    assert v["required_per_event_sr"] == pytest.approx(0.083, abs=0.003)


def test_post_gap_window_is_blocked_by_dsr_not_by_shuffle():
    """**方案 A 最容易被忽略的成本**：洞后段不是"再等 200 天就能用"。

    200 天时门 7 已经勉强够（199 个平移... 实测 199<200 仍不够），而即使补到够，
    门 2 要求的逐事件 SR 是 0.213 —— 超过可行上限 0.20，注册前闸会直接拒。
    真正卡住的是 DSR，不是洗牌。
    """
    v200 = window_viability(days=200, n_trials=87)
    assert v200["viable"] is False
    assert v200["required_per_event_sr"] == pytest.approx(0.213, abs=0.003)
    assert any("DSR_INFEASIBLE" in b for b in v200["blockers"])

    # 把窗口拉到门 7 足够长之后，DSR 仍然是那个约束
    v210 = window_viability(days=210, n_trials=87)
    assert v210["gate_7_shuffle_decidable"] is True
    assert v210["gate_2_dsr_feasible"] is False


def test_viability_date_moves_later_as_n_grows():
    """N 每涨，可行日期往后推 —— 所以"再等 N 天"只在 N 不变时成立。

    这条是方案 A 的复利成本：每花一次 look，第二个窗口就更晚才能用。
    """
    d87 = days_until_viable(n_trials=87)
    d120 = days_until_viable(n_trials=120)
    d200 = days_until_viable(n_trials=200)
    assert d87 is not None and d87 == pytest.approx(226, abs=3)
    assert d120 > d87
    assert d200 > d120


def test_event_density_materially_changes_the_answer():
    """密度必须是输入而不是猜的：三个已登记 look 差了 9 倍。"""
    assert OBSERVED_EVENT_DENSITY_PER_DAY["m2_taker_flow_continuation"] > 7
    assert OBSERVED_EVENT_DENSITY_PER_DAY["m3_large_trader_tilt_baskets"] < 1
    assert DEFAULT_EVENT_DENSITY == pytest.approx(1.904, abs=0.01)

    dense = days_until_viable(
        n_trials=87,
        event_density_per_day=OBSERVED_EVENT_DENSITY_PER_DAY["m2_taker_flow_continuation"],
    )
    sparse = days_until_viable(
        n_trials=87,
        event_density_per_day=OBSERVED_EVENT_DENSITY_PER_DAY["m3_large_trader_tilt_baskets"],
    )
    assert dense < sparse, "事件越密，同样天数买到的样本越多"


def test_sparse_basket_density_is_shuffle_bound_not_dsr_bound():
    """篮子密度（0.86/天）下，门 7 的 201 天反而先于门 2 成为约束。

    两道门谁先咬取决于密度 —— 这正是"密度必须是输入"的原因。
    """
    d = OBSERVED_EVENT_DENSITY_PER_DAY["m3_large_trader_tilt_baskets"]
    v = window_viability(days=205, n_trials=87, event_density_per_day=d)
    assert v["gate_7_shuffle_decidable"] is True
    assert v["expected_events"] < 200


def test_unreachable_viability_returns_none():
    """密度极低时可能永远不可行，必须返回 None 而不是给一个假日期。"""
    assert days_until_viable(
        n_trials=87, event_density_per_day=0.01, max_days=400
    ) is None


def test_min_viable_density_is_the_dual_question(tmp_path):
    """段 0 问的是对偶问题：长度已定死 417 天，可变的是**机制密度**。

    洞后段问"再等多久"，段 0 问"哪些机制能用它" —— 两个都需要，因为方案 A 下
    这两件事都会被问到。段 0 实测门槛约 1.03 事件/天，所以 M1 那类密度
    （1.90）可行、M3 的篮子密度（0.86）不可行。
    """
    from quantbox.research.research_window_planner import min_viable_event_density

    floor = min_viable_event_density(days=417.33, n_trials=87)
    assert floor == pytest.approx(1.03, abs=0.05)
    assert window_viability(
        days=417.33, n_trials=87, event_density_per_day=floor + 0.05
    )["viable"] is True
    assert window_viability(
        days=417.33, n_trials=87, event_density_per_day=floor - 0.05
    )["viable"] is False
    # 门 7 都过不去的窗口，任何密度都救不回来
    assert min_viable_event_density(days=100, n_trials=87) is None


# --- 宇宙级 ---


def test_universe_forbidden_zone_is_the_union_of_all_symbol_gaps(tmp_path):
    """宇宙级禁区 = 所有币空洞的**并集**，与规格闸 `_overlaps_gap` 同口径。

    任一币在某段没有 funding，那一段对整个币池就是禁区（规格闸不看 symbols）。
    """
    _write_corpus(
        tmp_path, "BTC", "2022-01-01", 24 * 500,
        gaps=[{"after": "2022-04-01", "before": "2022-05-01", "reason": "b"}],
    )
    _write_corpus(
        tmp_path, "ETH", "2022-01-01", 24 * 500,
        gaps=[{"after": "2022-06-01", "before": "2022-07-01", "reason": "e"}],
    )
    segs = universe_segments(["BTC", "ETH"], root=tmp_path, n_trials=87)
    # 两个币各挖一个洞 -> 宇宙被切成 3 段
    assert len(segs) == 3
    assert segs[0]["end"].startswith("2022-04-01")
    assert segs[1]["start"].startswith("2022-05-01")
    assert segs[1]["end"].startswith("2022-06-01")
    assert segs[2]["start"].startswith("2022-07-01")


def test_universe_does_not_index_align_segments(tmp_path):
    """回归：按"第 k 段"对齐取交集是错的（本模块第一版的写法）。

    各币段数与日历位置都不同：晚上市的币第 0 段起点很晚，而老币第 0 段起点很早，
    index 对齐会算出"起点晚于终点"的空窗口。实测第一版就报出了
    `2025-03-25 .. 2022-02-22` 这种 0 天段。
    """
    _write_corpus(tmp_path, "OLD", "2022-01-01", 24 * 500)
    _write_corpus(tmp_path, "NEW", "2023-01-01", 24 * 200)  # 晚一年上市
    segs = universe_segments(["OLD", "NEW"], root=tmp_path, n_trials=87)
    for s in segs:
        assert pd.Timestamp(s["end"]) > pd.Timestamp(s["start"]), s
        assert s["days"] > 0


def test_late_listed_symbol_does_not_truncate_the_window_start(tmp_path):
    """晚上市的币在窗口早期只是没有事件，不该把窗口起点顶到它的上市日。

    执行壳按各币自己的可用性产出事件；逐币可判定性另由门 7 检查负责。
    """
    _write_corpus(tmp_path, "OLD", "2022-01-01", 24 * 500)
    _write_corpus(tmp_path, "NEW", "2023-01-01", 24 * 200)
    segs = universe_segments(["OLD", "NEW"], root=tmp_path, n_trials=87)
    assert segs[0]["start"].startswith("2022-01-01")


def test_spec_gate_gap_union_covers_registry():
    """守卫：规格闸的全局空洞清单必须 >= 逐币登记的并集，否则是 fail-open。

    实测抓到过（v2.30 修正前）：全局清单第二段右沿是 `2026-04-07T08:00`，而 9 个
    研究准入币的登记右沿晚于它（SHIB 到 `2026-05-18T08:00`）。后果是"起点取
    2026-04-08"的窗口能通过规格闸，而那些币在该段无 funding —— 声明的币池与实际
    参与的币池悄悄不一致。

    `data/` 在 gitignore 里，所以语料缺失时跳过而不是假装通过。
    """
    from quantbox.research.candidate_spec_v2 import (
        AUDIT_PASSED_SYMBOLS,
        FUNDING_GAP_INTERVALS,
    )

    base = Path("data/crypto_perp/okx")
    if not base.exists():
        pytest.skip("OKX 语料不在本机（gitignore）")
    registry: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for ccy in sorted(AUDIT_PASSED_SYMBOLS):
        path = base / f"{ccy}-USDT-SWAP" / "funding_known_gaps.json"
        if not path.exists():
            continue
        for g in json.loads(path.read_text(encoding="utf-8")).get("gaps") or []:
            registry.append((pd.Timestamp(g["after"]), pd.Timestamp(g["before"])))
    if not registry:
        pytest.skip("本机没有已登记空洞")

    frozen = [
        (pd.Timestamp(gs), pd.Timestamp(ge)) for gs, ge in FUNDING_GAP_INTERVALS
    ]
    uncovered = [
        (lo, hi) for lo, hi in registry
        if not any(fs <= lo and hi <= fe for fs, fe in frozen)
    ]
    assert uncovered == [], (
        "逐币登记的这些空洞没有被规格闸的全局清单覆盖（fail-open）: "
        f"{[(str(a), str(b)) for a, b in sorted(set(uncovered))]}"
    )


def test_other_research_lines_keep_their_own_stale_gap_constant():
    """如实记档：同一个边界在仓库里有**三份**拷贝，本轮只修了规格闸那一份。

    `swing_backtest.GAP_EXCLUDE_END` 与 `funding_carry_probe.GAP_EXCLUDE_END`
    仍是旧值 `2026-04-07T08:00`。它们属于另外两条研究线，且 swing 线当前有在途
    改动，所以本轮不动。

    它们的用法与规格闸不同（**剪掉**那段而不是拒绝窗口），所以偏窄的后果是
    "把 9 个币在 2026-04-07~2026-05-18 的缺失 funding 当成有效数据纳入"，
    而不是放过一次非法注册 —— 风险形态不同，但仍是同一个"第二个真相"。
    这条测试的作用是让下一个人看到这件事，而不是让它继续隐身。
    """
    from quantbox.research.funding_carry_probe import (
        GAP_EXCLUDE_END as probe_end,
    )
    from quantbox.research.swing_backtest import GAP_EXCLUDE_END as swing_end

    assert swing_end == pd.Timestamp("2026-04-07 08:00:00")
    assert probe_end == pd.Timestamp("2026-04-07 08:00:00")


def test_plan_reports_the_decision_and_is_read_only(tmp_path):
    _write_corpus(
        tmp_path, "BTC", "2022-01-01", 24 * 400,
        gaps=[{"after": "2022-06-01", "before": "2022-09-01", "reason": "x"}],
    )
    corpus = sorted((tmp_path / "crypto_perp").rglob("*"))
    before = {p: p.read_bytes() for p in corpus if p.is_file()}

    rep = plan_research_windows(
        ["BTC"], n_trials=87, root=tmp_path, reports_root=tmp_path / "reports"
    )
    assert "corpus_stays_on_okx" in rep["decision"]
    assert rep["n_trials"] == 87
    assert len(rep["universe_segments"]) == 2
    # 不可行的段必须带"何时可行"，否则这份报告没有行动价值
    blocked = [s for s in rep["universe_segments"] if not s["viability"]["viable"]]
    for s in blocked:
        assert "viable_from" in s
    for p, blob in before.items():
        assert p.read_bytes() == blob, "规划模块不得改语料"
    assert (tmp_path / "reports" / "research_window_plan").exists()


def test_plan_needs_symbols(tmp_path):
    with pytest.raises(ResearchWindowPlannerError, match="at least one symbol"):
        plan_research_windows([], n_trials=87, root=tmp_path, write_report=False)


def test_report_is_valid_json_without_nan(tmp_path):
    """制品必须是合法 JSON：NaN 会写成裸 NaN，下游解析时才炸。"""
    _write_corpus(tmp_path, "BTC", "2022-01-01", 24 * 300)
    rep = plan_research_windows(
        ["BTC"], n_trials=87, root=tmp_path, write_report=False
    )
    assert "NaN" not in json.dumps(rep, allow_nan=False)
    assert not any(
        isinstance(v, float) and np.isnan(v)
        for v in rep["frozen_thresholds"].values()
    )
