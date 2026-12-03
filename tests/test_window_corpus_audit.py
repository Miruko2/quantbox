# -*- coding: utf-8 -*-
"""可注册窗口的语料审计（零 N）：段 0 到底能不能用。

规划器说段 0 三道门全过，但那三道门一根 bar 都没读。这些测试钉住三件事：
① 窗口内的语料结构与结算网格是否可信（比整份语料审计**更严**：缺一次结算就红）；
② "可用"必须带机制密度才成立（篮子密度下段 0 不可行）；
③ 挡住段 0 的不是规格闸，而是矿机画像的夹取 —— 两者修法不同，不能混为一谈。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from quantbox.research.candidate_spec_v2 import (
    AUDIT_PASSED_SYMBOLS,
    FUNDING_GAP_INTERVALS,
    earliest_legal_window_start,
)
from quantbox.research.research_window_planner import (
    OBSERVED_EVENT_DENSITY_PER_DAY,
    min_viable_event_density,
    window_viability,
)
from quantbox.research.window_corpus_audit import (
    FIRST_SETTLEMENT_GRACE_HOURS,
    MAX_CORPUS_LAG_DAYS,
    METRICS_READY_FLAGS,
    WindowCorpusAuditError,
    audit_research_window,
    corpus_freshness,
    cross_section_width,
    funding_window_audit,
    metrics_input_coverage,
    spec_gate_admissibility,
    symbol_window_audit,
    window_gate_feasibility,
)

WINDOW = ("2021-01-01", "2021-07-01")
SEGMENT0 = ("2021-01-01", "2022-02-22T08:00:00")


# ----------------------------------------------------------------------
# 合成语料工具
# ----------------------------------------------------------------------


def _write_symbol(
    root: Path,
    ccy: str,
    *,
    start="2021-01-01",
    hours=24 * 200,
    drop_bars: list[int] | None = None,
    funding_start=None,
    drop_settlements: list[int] | None = None,
    off_grid=False,
    registered_gaps=None,
    cadence_hours=8,
    cadence_switch_to=None,
    jitter_seconds=0,
    irregular_step_hours=None,
):
    folder = root / "crypto_perp" / "okx" / f"{ccy}-USDT-SWAP"
    folder.mkdir(parents=True, exist_ok=True)
    idx = pd.date_range(start, periods=hours, freq="1h")
    if drop_bars:
        idx = idx.delete(drop_bars)
    frame = pd.DataFrame(
        {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10.0},
        index=idx,
    )
    frame.to_parquet(folder / "ohlcv_1h.parquet")
    frame.to_parquet(folder / "mark_1h.parquet")
    frame.to_parquet(folder / "index_1h.parquet")
    pd.DataFrame(
        {
            "contract_close": 100.5, "mark_close": 100.5, "index_close": 100.0,
            "mark_basis_bps": 50.0, "contract_basis_bps": 50.0,
        },
        index=idx,
    ).to_parquet(folder / "basis_1h.parquet")

    f_start = pd.Timestamp(funding_start) if funding_start else idx[0].floor(
        f"{cadence_hours}h"
    )
    if cadence_switch_to is None:
        f_idx = pd.date_range(f_start, idx[-1], freq=f"{cadence_hours}h")
    else:
        # 真实事件：结算周期中途切换（HYPE 实测 8h -> 4h）。切换点对齐到粗节奏
        # 的网格，否则接缝处会造出一个假的不规则间隔（那是造数据的锯齿，不是被测行为）
        mid = (f_start + (idx[-1] - f_start) / 2).floor(f"{cadence_hours}h")
        f_idx = pd.DatetimeIndex(
            list(pd.date_range(f_start, mid, freq=f"{cadence_hours}h"))
            + list(pd.date_range(mid, idx[-1], freq=f"{cadence_switch_to}h"))[1:]
        )
    if drop_settlements:
        f_idx = f_idx.delete(drop_settlements)
    if off_grid:
        # 相位错峰：整体挪 2 小时（OKX 老币真有 hour=2 的结算）
        f_idx = f_idx + pd.Timedelta("2h")
    if jitter_seconds:
        # 秒级抖动：实测 ±1s，成千上万条
        shift = pd.to_timedelta(
            [jitter_seconds * (1 if i % 2 else -1) for i in range(len(f_idx))], unit="s"
        )
        f_idx = pd.DatetimeIndex(f_idx + shift)
    if irregular_step_hours is not None:
        pos = len(f_idx) // 2
        f_idx = pd.DatetimeIndex(
            list(f_idx[:pos])
            + [f_idx[pos - 1] + pd.Timedelta(hours=irregular_step_hours)]
            + list(f_idx[pos:])
        )
    pd.DataFrame({"rate": 0.0001}, index=f_idx).to_parquet(folder / "funding.parquet")

    (folder / "specs.jsonl").write_text("{}\n", encoding="utf-8")
    (folder / "costs.json").write_text("{}", encoding="utf-8")
    if registered_gaps is not None:
        (folder / "funding_known_gaps.json").write_text(
            json.dumps({"gaps": registered_gaps}), encoding="utf-8"
        )
    return folder


# ----------------------------------------------------------------------
# ① 逐币结构审计
# ----------------------------------------------------------------------


def test_clean_window_passes(tmp_path):
    _write_symbol(tmp_path, "BTC")
    row = symbol_window_audit("BTC", window=WINDOW, root=tmp_path)
    assert row["status"] == "measured"
    assert row["passed"] is True
    assert row["contiguous"] is True
    assert row["covers_window_start"] is True
    assert row["checks"]["funding"]["missing_settlements"] == 0


def test_one_missing_settlement_is_caught_although_the_legacy_audit_lets_it_pass(tmp_path):
    """**本模块存在的主要理由**：既有 funding 检查只拦 >24h 的空洞。

    少一次结算 = 间隔 16h，整份语料审计的 `gaps_over_24h` 仍是 0，于是静默通过。
    而在缺那一次结算的 bar 上算出来的持仓成本是**错的**，不是缺失 —— carry 类
    机制会把它当成"这段没有资金费"。窗口内的结算点是可枚举的，所以这里按网格
    逐点数。
    """
    from quantbox.data.perpetual import audit_dataset

    folder = _write_symbol(tmp_path, "BTC", drop_settlements=[100])
    row = symbol_window_audit("BTC", window=WINDOW, root=tmp_path)
    assert row["passed"] is False
    assert row["checks"]["funding"]["missing_settlements"] == 1
    assert any(
        "FUNDING_MISSING_SETTLEMENTS" in b
        for b in row["checks"]["funding"]["blockers"]
    )
    # 既有口径确实放过它 —— 所以这不是重复检查，是收紧
    legacy = audit_dataset(folder, "1h")
    assert legacy["checks"]["funding"]["gaps_over_24h"] == 0
    assert legacy["checks"]["funding"]["interval_hours_max"] == 16.0


def test_phase_offset_settlements_are_not_a_defect(tmp_path):
    """相位错峰**不是**缺陷：OKX 老币真有 `hour=2` 的结算，NEAR 还有 `hour=17`。

    本模块第一版按"结算必须落在 00/08/16"判红，那会把一整批正常币判成语料坏了。
    2026-08-22 把语料刷新到当日之后当场暴露（见模块顶部常量注释）。
    """
    _write_symbol(tmp_path, "BTC", off_grid=True)
    row = symbol_window_audit("BTC", window=WINDOW, root=tmp_path)
    assert row["passed"] is True, row["checks"]["funding"]["blockers"]
    assert row["checks"]["funding"]["cadence_hours"] == 8.0


def test_second_level_jitter_is_tolerated(tmp_path):
    """±1 秒抖动在真实语料里成千上万条，整小时相等判据会直接崩。"""
    _write_symbol(tmp_path, "BTC", jitter_seconds=1)
    fund = symbol_window_audit("BTC", window=WINDOW, root=tmp_path)["checks"]["funding"]
    assert fund["passed"] is True, fund["blockers"]
    assert fund["missing_settlements"] == 0
    assert fund["irregular_steps"] == []


def test_four_hour_cadence_symbol_is_not_flagged(tmp_path):
    """4h 结算的币（HMSTR/PARTI/VIRTUAL 实测）必须照常通过。"""
    _write_symbol(tmp_path, "PARTI", cadence_hours=4)
    fund = symbol_window_audit("PARTI", window=WINDOW, root=tmp_path)["checks"]["funding"]
    assert fund["passed"] is True, fund["blockers"]
    assert fund["cadence_hours"] == 4.0
    assert fund["missing_settlements"] == 0


def test_cadence_switch_is_disclosed_not_rejected(tmp_path):
    """周期切换（HYPE 实测 8h -> 4h）是交易所行为：报出来，不判死。"""
    _write_symbol(tmp_path, "HYPE", cadence_hours=8, cadence_switch_to=4)
    fund = symbol_window_audit("HYPE", window=WINDOW, root=tmp_path)["checks"]["funding"]
    assert fund["passed"] is True, fund["blockers"]
    assert len(fund["cadence_transitions"]) == 1
    assert fund["cadence_transitions"][0]["to_hours"] == 4.0
    assert fund["missing_settlements"] == 0


def test_missing_settlement_is_still_caught_on_a_four_hour_symbol(tmp_path):
    """收紧不能被"节奏由数据推断"稀释：4h 币少一次结算（8h 间隔）仍要红。"""
    _write_symbol(tmp_path, "PARTI", cadence_hours=4, drop_settlements=[100])
    fund = symbol_window_audit("PARTI", window=WINDOW, root=tmp_path)["checks"]["funding"]
    assert fund["passed"] is False
    assert fund["missing_settlements"] == 1
    assert any("MISSING_SETTLEMENTS" in b for b in fund["blockers"])


def test_step_that_is_neither_cadence_nor_multiple_fails_closed(tmp_path):
    """既不是节奏、也不是节奏整数倍的间隔 = 真异常（口径/时区被动过）。

    真实语料里 BTC 全史有过一次 `5.1h` + 一次 `10.9h`（合起来正好 16h），
    这类东西必须拦下来让人看，不能自动放过。
    """
    _write_symbol(tmp_path, "BTC", irregular_step_hours=5.1)
    fund = symbol_window_audit("BTC", window=WINDOW, root=tmp_path)["checks"]["funding"]
    assert fund["passed"] is False
    assert any("IRREGULAR_STEPS" in b for b in fund["blockers"])
    assert fund["irregular_steps"][0]["hours"] == pytest.approx(5.1, abs=0.01)


def test_missing_hourly_bar_breaks_contiguity(tmp_path):
    _write_symbol(tmp_path, "BTC", drop_bars=[500])
    row = symbol_window_audit("BTC", window=WINDOW, root=tmp_path)
    assert row["passed"] is False
    assert row["contiguous"] is False
    assert row["checks"]["ohlcv"]["gaps"] == 1


def test_registered_gap_inside_window_is_allowlisted_not_unexpected(tmp_path):
    """已登记空洞按既有口径归入 allowlist，但必须**出现在制品里**。

    段 0 实测零个已登记空洞，所以这条走合成语料 —— 它钉住的是"登记免检"这个
    语义不会悄悄变成"没人看得见"。
    """
    _write_symbol(
        tmp_path, "BTC",
        drop_settlements=list(range(100, 112)),  # 96h 空洞
        registered_gaps=[{
            "after": "2021-02-03 00:00:00", "before": "2021-02-07 08:00:00",
            "reason": "synthetic", "source_url": "https://example.invalid/x",
        }],
    )
    fund = funding_window_audit(
        "BTC", window=WINDOW,
        presence=(pd.Timestamp("2021-01-01"), pd.Timestamp("2021-07-01")),
        root=tmp_path,
    )
    assert fund["unexpected_gaps"] == []
    assert len(fund["registered_gaps_in_window"]) == 1
    # 已登记空洞不计进 missing_settlements（登记的语义是"这段没有观测、研究侧
    # fail-closed"，不是语料坏了），但**跳过了几次结算仍要报出来**，否则登记就
    # 等于让它彻底隐身
    assert fund["missing_settlements"] == 0
    assert fund["registered_gap_settlements_skipped"] == 12
    assert fund["passed"] is True


def test_unregistered_multi_day_gap_fails_closed(tmp_path):
    _write_symbol(tmp_path, "BTC", drop_settlements=list(range(100, 112)))
    fund = funding_window_audit(
        "BTC", window=WINDOW,
        presence=(pd.Timestamp("2021-01-01"), pd.Timestamp("2021-07-01")),
        root=tmp_path,
    )
    assert fund["passed"] is False
    assert len(fund["unexpected_gaps"]) == 1
    assert any("UNREGISTERED_GAPS" in b for b in fund["blockers"])


def test_listing_inside_window_gets_a_bounded_first_settlement_grace(tmp_path):
    """新合约上市当天可能不结算资金费 —— 交易所事实，不是语料缺陷。

    段 0 实测：SHIB 滞后 19h、SOL 滞后 10h。宽限取 24h 刚好覆盖它们，同时把
    "那几根 bar 没有 funding"逐币报出来，让消耗 funding 的机制去 fail-closed。
    """
    _write_symbol(
        tmp_path, "LATE", start="2021-03-01 05:00", hours=24 * 60,
        funding_start="2021-03-02 00:00",   # 滞后 19h，与 SHIB 同形
    )
    row = symbol_window_audit("LATE", window=WINDOW, root=tmp_path)
    fund = row["checks"]["funding"]
    assert row["passed"] is True
    assert fund["listed_inside_window"] is True
    assert fund["first_settlement_lag_hours"] == 19.0
    assert fund["bars_before_first_settlement"] == 19
    assert fund["first_settlement_grace_hours"] == FIRST_SETTLEMENT_GRACE_HOURS


def test_first_settlement_lag_beyond_grace_still_fails(tmp_path):
    """宽限是有界的：超过一个 UTC 日就不再是上市边界，而是首端缺口。"""
    _write_symbol(
        tmp_path, "LATE", start="2021-03-01 05:00", hours=24 * 60,
        funding_start="2021-03-03 00:00",   # 滞后 43h
    )
    row = symbol_window_audit("LATE", window=WINDOW, root=tmp_path)
    assert row["passed"] is False
    assert any("FUNDING_STARTS_LATE" in b for b in row["checks"]["funding"]["blockers"])


def test_symbol_listed_before_the_window_gets_no_grace(tmp_path):
    """窗口开始前就已上市的币，funding 必须从窗口起点就在。

    否则"上市宽限"会变成一条通用免检：任何首端缺口都可以自称上市滞后。
    """
    _write_symbol(tmp_path, "OLD", start="2021-01-01", funding_start="2021-01-02 00:00")
    row = symbol_window_audit("OLD", window=WINDOW, root=tmp_path)
    assert row["checks"]["funding"]["listed_inside_window"] is False
    assert row["passed"] is False


def test_absent_and_not_listed_are_different_statuses(tmp_path):
    """把"晚上市"报成"数据坏了"会让人去修一个不存在的缺陷。"""
    _write_symbol(tmp_path, "NEW", start="2023-01-01", hours=24 * 30)
    assert symbol_window_audit("NEW", window=WINDOW, root=tmp_path)["status"] == (
        "not_listed_in_window"
    )
    assert symbol_window_audit("GHOST", window=WINDOW, root=tmp_path)["status"] == (
        "absent"
    )


# ----------------------------------------------------------------------
# ② 截面宽度：逐小时，不是币池大小
# ----------------------------------------------------------------------


def test_cross_section_width_is_hourly_not_pool_size(tmp_path):
    """段 0 的"19 个币"在窗口前 4 个月不成立（SHIB 上市于 2021-05-09）。

    截面宽度的下界由**最窄的那一小时**决定。数"窗口内有数据的币"会高报宽度。
    """
    for ccy in ("A", "B", "C"):
        _write_symbol(tmp_path, ccy)
    _write_symbol(tmp_path, "D", start="2021-04-01", hours=24 * 90)
    width = cross_section_width(
        ["A", "B", "C", "D"], window=WINDOW, root=tmp_path, min_width=4
    )
    assert width["n_symbols_with_data"] == 4
    assert width["min_width"] == 3          # D 上市前只有 3 个币
    assert width["max_width"] == 4
    assert width["width_ok"] is False
    assert width["first_hour_below_required"].startswith("2021-01-01")


def test_cross_section_needs_a_symbol_with_data(tmp_path):
    _write_symbol(tmp_path, "NEW", start="2023-01-01", hours=24 * 10)
    with pytest.raises(WindowCorpusAuditError, match="no symbol"):
        cross_section_width(["NEW"], window=WINDOW, root=tmp_path)


# ----------------------------------------------------------------------
# ③ 门可行性：必须带密度
# ----------------------------------------------------------------------


def test_segment0_is_viable_for_dense_mechanisms_and_infeasible_for_baskets():
    """**段 0 最容易被误读的一条**：它不是"可用"，是"对够密的机制可用"。

    下一候选登记后的前瞻 N=87（当前账本 N=86）、417 天下：M1 密度（1.90/天）
    要求逐事件 SR 0.147 可行；M3 的篮子密度
    （0.86/天）要求 0.220 > 0.20 上限，注册前闸会直接拒。门槛密度约 1.03/天。
    这三个数只依赖冻结阈值与已登记密度，不读语料。
    """
    days = 417.33
    m1 = window_viability(
        days=days, n_trials=87,
        event_density_per_day=OBSERVED_EVENT_DENSITY_PER_DAY["m1_deleveraging_reversal"],
    )
    m3 = window_viability(
        days=days, n_trials=87,
        event_density_per_day=OBSERVED_EVENT_DENSITY_PER_DAY[
            "m3_large_trader_tilt_baskets"
        ],
    )
    assert m1["viable"] is True
    assert m1["required_per_event_sr"] == pytest.approx(0.147, abs=0.003)
    assert m3["viable"] is False
    assert m3["gate_7_shuffle_decidable"] is True, "卡住篮子的是门 2 不是门 7"
    assert any("DSR_INFEASIBLE" in b for b in m3["blockers"])

    floor = min_viable_event_density(days=days, n_trials=87)
    assert floor == pytest.approx(1.03, abs=0.05)


def test_min_viable_density_is_monotone_and_can_be_unreachable():
    """二分的合法性依赖单调性（密度越高越容易过），这里把假设本身钉住。"""
    days = 417.33
    prev = None
    for dens in (0.5, 1.0, 1.5, 3.0, 8.0):
        viable = window_viability(
            days=days, n_trials=87, event_density_per_day=dens
        )["viable"]
        if prev is not None:
            assert not (prev and not viable), "可行性对密度必须单调"
        prev = viable
    # 100 天窗口连门 7 都过不了，任何密度都救不回来
    assert min_viable_event_density(days=100, n_trials=87) is None


def test_gate_feasibility_reports_per_symbol_shuffle_decidability(tmp_path):
    """门 7 逐"实际入选"币验（M3 的漏检点）。段 0 最短的是 SHIB，288>200。"""
    res = window_gate_feasibility(
        window=SEGMENT0,
        bar_counts={"BTC": 10017, "SHIB": 6940},
        n_trials=87,
    )
    per = res["shuffle_measurability"]["global_per_permutation"]
    assert per["shortest_used_symbol"] == "SHIB"
    assert per["distinct_global_shifts_available"] == 288
    assert per["blockers"] == []
    assert res["viable_for"] == [
        "m1_deleveraging_reversal", "m2_taker_flow_continuation"
    ]
    assert res["infeasible_for"] == ["m3_large_trader_tilt_baskets"]


def test_no_frozen_rebalance_tier_fits_in_segment0():
    """裁定 §3.13 的承重算术：**四个冻结调仓档在段 0 一个都进不去。**

    截面篮子的事件密度 = 24 / rebalance_hours，所以 24h 档是 1.0 事件/天 —— 低于
    下一候选登记后的前瞻 N=87 对应门槛密度 1.031。48/72/168h 更稀。这条直接决定了
    "放开矿机画像夹取"
    没有收益：三个已实现的截面模板（basis / abnormal vol / top-trader tilt）
    在段 0 连一个合法参数档都没有。

    这条测试的作用是让"改档位"或"改门槛"的人立刻看到这个结论会翻转。
    """
    from quantbox.research.candidate_spec_v2 import CROSS_SECTIONAL_TEMPLATE_TIERS

    tiers = CROSS_SECTIONAL_TEMPLATE_TIERS["rebalance_hours"]
    assert tiers == (24.0, 48.0, 72.0, 168.0)
    for reb in tiers:
        v = window_viability(
            days=417.33, n_trials=87, event_density_per_day=24.0 / reb
        )
        assert v["viable"] is False, f"rebalance={reb}h 在段 0 变可行了，§3.13 需重审"
        assert any("DSR_INFEASIBLE" in b for b in v["blockers"])


def test_segment0_decays_slowly_with_n():
    """裁定的另一半：段 0 **不是**一个快速贬值的资产，所以不必为了用掉它而硬造机制。

    下一候选的前瞻 N=87 -> 门槛密度 1.031、N=200 -> 1.178（涨 14%），而它与长段的差距一直是
    约 76%（0.147 vs 0.083）。慢贬值意味着"现在不花 look"的延迟成本很小；
    如果它是急贬值的，裁定就该反过来。
    """
    floor_87 = min_viable_event_density(days=417.33, n_trials=87)
    floor_200 = min_viable_event_density(days=417.33, n_trials=200)
    assert floor_87 == pytest.approx(1.031, abs=0.01)
    assert floor_200 == pytest.approx(1.178, abs=0.01)
    assert floor_200 / floor_87 < 1.2, "若段 0 开始急贬值，§3.13 的延迟判断要重算"

    seg0 = window_viability(days=417.33, n_trials=87, event_density_per_day=1.9044)
    long_seg = window_viability(days=1290, n_trials=87, event_density_per_day=1.9044)
    assert seg0["required_per_event_sr"] / long_seg["required_per_event_sr"] == (
        pytest.approx(1.76, abs=0.05)
    )


def test_a_too_short_symbol_would_reproduce_the_m3_failure():
    """反例：段 0 里塞一个只有 163 个平移的币，门 7 就会像 M3 那样拒绝判定。"""
    res = window_gate_feasibility(
        window=SEGMENT0, bar_counts={"BTC": 10017, "PARTI": 3948}, n_trials=87
    )
    blockers = res["shuffle_measurability"]["global_per_permutation"]["blockers"]
    assert any("DISTINCT_SHIFTS_INSUFFICIENT" in b for b in blockers)


# ----------------------------------------------------------------------
# ③b 信息输入的覆盖（段 0 真正的约束）
# ----------------------------------------------------------------------


def _write_panel(path: Path, *, ready_from: dict[str, str], symbols=("BTC", "ETH")):
    """合成点时连接层：只带 readiness 旗标，够本模块用。"""
    hours = pd.date_range("2021-01-01", "2022-02-22 08:00", freq="1h")
    idx = pd.MultiIndex.from_product([hours, sorted(symbols)],
                                     names=["decision_ts", "ccy"])
    frame = pd.DataFrame(index=idx)
    ts = idx.get_level_values("decision_ts")
    for flag in sorted(set(METRICS_READY_FLAGS.values())):
        start = ready_from.get(flag)
        frame[flag] = False if start is None else (ts >= pd.Timestamp(start))
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path)
    return path


def test_metrics_coverage_flags_a_too_short_usable_subwindow(tmp_path):
    """段 0 的真实形状：metrics 只从 2021-12-01 起，剩下的子窗口过不了门 7。

    这一条是段 0 最重要的结论，而它跟 OKX 价格语料多干净完全无关。
    """
    path = _write_panel(
        tmp_path / "panel.parquet",
        ready_from={
            "m1_join_ready": "2021-12-31",   # 53 天
            "m2_join_ready": "2021-01-01",   # 全窗口
            "m3_join_ready": None,           # 从来没就绪
        },
        symbols=[f"C{i}" for i in range(8)],
    )
    res = metrics_input_coverage(window=SEGMENT0, panel_path=path)
    assert res["status"] == "measured"
    m1 = res["per_family"]["m1_deleveraging_reversal"]
    assert m1["usable_from"].startswith("2021-12-31")
    assert m1["shuffle_decidable"] is False
    assert "TOO_SHORT" in m1["blocker"]
    assert res["per_family"]["m2_taker_flow_continuation"]["shuffle_decidable"] is True
    m3 = res["per_family"]["m3_large_trader_tilt_baskets"]
    assert m3["usable_from"] is None
    assert "NEVER_WIDE_ENOUGH" in m3["blocker"]
    assert res["families_blocked"] == [
        "m1_deleveraging_reversal", "m3_large_trader_tilt_baskets"
    ]


def test_metrics_coverage_needs_enough_ready_symbols(tmp_path):
    """就绪 1 个币不等于截面可用：宽度门槛与 `min_cross_section_width` 同源。"""
    path = _write_panel(
        tmp_path / "panel.parquet",
        ready_from={"m1_join_ready": "2021-01-01"},
        symbols=("BTC", "ETH"),        # 只有 2 个币，低于 8
    )
    res = metrics_input_coverage(window=SEGMENT0, panel_path=path)
    assert res["per_family"]["m1_deleveraging_reversal"]["usable_from"] is None


def test_metrics_coverage_is_unavailable_without_the_panel(tmp_path):
    """点时制品不在盘上时如实报 unavailable，不假装覆盖为零或为满。"""
    res = metrics_input_coverage(
        window=SEGMENT0, panel_path=tmp_path / "nope.parquet"
    )
    assert res["status"] == "unavailable"


def test_real_segment0_blocks_every_registered_metrics_family():
    """本机实测：三个已登记机制族在段 0 **全部**不可用。

    Binance Vision 的 metrics 日归档从 2021-12-01 起（源边界，非导入缺口），
    再叠上 720h warmup，M1 的可用子窗口只有 53 天、M2/M3 只有 23 天。所以
    "段 0 可用"只对 **OKX 原生输入**（价格 / basis / funding / 已实现波动）的
    机制成立。
    """
    from quantbox.research.binance_metrics_v3_join import DEFAULT_JOIN_PATH

    if not Path(DEFAULT_JOIN_PATH).exists():
        pytest.skip("点时制品不在本机（gitignore）")
    res = metrics_input_coverage(window=SEGMENT0)
    assert res["status"] == "measured"
    assert set(res["families_blocked"]) == set(METRICS_READY_FLAGS)
    m1 = res["per_family"]["m1_deleveraging_reversal"]
    assert m1["usable_from"].startswith("2021-12-31")
    assert m1["usable_days"] < 60


# ----------------------------------------------------------------------
# ④ 谁在挡段 0
# ----------------------------------------------------------------------


def test_spec_gate_actually_admits_segment0():
    """交接文档说"代码层面把段 0 排除掉了"，实测**不是规格闸**。

    `_overlaps_gap("2021-01-01","2022-02-22")` 是 False，把包内冻结示例规格的
    窗口换成段 0 也零错误通过。挡住它的是 `v2_miner` 渲染数据画像时按
    `earliest_legal_window_start()`（2022-02-27）夹的那一次 —— 矿机从来没见过
    这个窗口，不是它注册被拒。两件事的修法完全不同。
    """
    res = spec_gate_admissibility(SEGMENT0)
    assert res["spec_gate_admits_window"] is True
    assert res["spec_gate_errors_on_probe_spec"] == []
    assert res["overlaps_registered_gap"] is False
    assert res["miner_profile_hides_window"] is True
    assert res["earliest_legal_window_start"] == earliest_legal_window_start()


def test_segment2_start_has_the_mirror_off_by_one():
    """段 2 的坑在**左沿**：`2026-05-18` 读作当日 00:00，仍在空洞里，合法起点是次日。

    第一版只逐日试右沿，于是段 2 的探针窗口自带一个非法起点，把"我传错了日期"
    报成"规格闸拒绝这个窗口"。两端都要试。
    """
    res = spec_gate_admissibility(("2026-05-18T08:00:00", "2026-06-30"))
    assert res["earliest_admissible_start_date"] == "2026-05-19"
    assert res["overlaps_registered_gap"] is False


def test_window_beyond_history_end_is_a_separate_rejection_reason():
    """越前瞻区与压空洞是**两个**理由：一个改日期就行，一个要推进 `HISTORY_END`。

    刷新语料把段 2 的右沿推到了 `2026-08-22`，越过历史沙盒上界 `2026-07-12`。
    数据在盘上不等于规格闸许可 —— 这条如果和"压空洞"混在一起报，到时候会去改
    错的东西。
    """
    from quantbox.research.candidate_spec_v2 import HISTORY_END

    res = spec_gate_admissibility(("2026-05-18T08:00:00", "2026-08-22 09:00"))
    assert res["history_end"] == HISTORY_END == "2026-07-12"
    assert res["end_beyond_history_end"] is True
    assert res["spec_gate_admits_window"] is False
    assert any("forward-only" in e for e in res["spec_gate_errors_on_probe_spec"])
    # 起点已被修正到合法日期，所以剩下的拒因只有前瞻区这一条
    assert res["overlaps_registered_gap"] is False
    assert not any("funding gap" in e for e in res["spec_gate_errors_on_probe_spec"])


def test_latest_admissible_end_date_is_off_by_one_sensitive():
    """右沿 `2022-02-22` 合法而 `2022-02-23` 压空洞（空洞左沿带 T08:00:00）。

    这个 off-by-one 手算过一次就错过一次（见 `earliest_legal_window_start` 的
    docstring），所以让代码去数。
    """
    assert FUNDING_GAP_INTERVALS[0][0] == "2022-02-22T08:00:00"
    res = spec_gate_admissibility(SEGMENT0)
    assert res["latest_admissible_end_date"] == "2022-02-22"

    from quantbox.research.candidate_spec_v2 import _overlaps_gap

    assert _overlaps_gap("2021-01-01", "2022-02-22") is False
    assert _overlaps_gap("2021-01-01", "2022-02-23") is True


def test_window_bounds_fail_closed():
    with pytest.raises(WindowCorpusAuditError, match="must be after"):
        spec_gate_admissibility(("2022-01-01", "2021-01-01"))


# ----------------------------------------------------------------------
# ⑤ 聚合报告
# ----------------------------------------------------------------------


def test_stale_corpus_blocks_the_growing_window_but_not_a_historical_one(tmp_path):
    """**"定时任务"的替代闸**：忘记刷新会在"用之前"被拦下，而不是靠人记得。

    这台机器没有可靠的定时机制（Windows 计划任务已禁用、启动器只在开着面板时跑、
    服务器的 perp-refresh 刷的是服务器自己的语料），所以把"新鲜"做成审计判据。
    只对**还在长大的那一段**生效：段 0 这类右沿早已固定的历史窗口，要求它"新"
    是无意义的。
    """
    _write_symbol(tmp_path, "BTC", start="2026-01-01", hours=24 * 200)
    corpus_end = pd.Timestamp("2026-01-01") + pd.Timedelta(hours=24 * 200 - 1)

    # ① 窗口右沿 = 语料末端（长大中），而"现在"比它晚 30 天 -> 拦
    stale = audit_research_window(
        ["BTC"], window=("2026-01-01", corpus_end), n_trials=87, root=tmp_path,
        cross_check=False, write_report=False, now=corpus_end + pd.Timedelta(days=30),
    )
    assert stale["passed"] is True, "语料没坏，只是旧了"
    assert stale["window_at_growing_edge"] is True
    assert stale["corpus_freshness"]["is_stale"] is True
    assert any("CORPUS_STALE" in b for b in stale["registrability_blockers"])

    # ② 同一份语料、同一个"现在"，但审计的是历史窗口 -> 不拦
    historical = audit_research_window(
        ["BTC"], window=("2026-01-01", "2026-03-01"), n_trials=87, root=tmp_path,
        cross_check=False, write_report=False, now=corpus_end + pd.Timedelta(days=30),
    )
    assert historical["window_at_growing_edge"] is False
    assert not any(
        "CORPUS_STALE" in b for b in historical["registrability_blockers"]
    )

    # ③ 刚刷新过 -> 不拦
    fresh = audit_research_window(
        ["BTC"], window=("2026-01-01", corpus_end), n_trials=87, root=tmp_path,
        cross_check=False, write_report=False, now=corpus_end + pd.Timedelta(hours=2),
    )
    assert fresh["corpus_freshness"]["is_stale"] is False
    assert not any("CORPUS_STALE" in b for b in fresh["registrability_blockers"])


def test_freshness_reads_the_corpus_tail_not_the_window_slice(tmp_path):
    """守卫：用窗口切片算新鲜度永远是 0 —— 那就成了一个永远为真的自检。"""
    _write_symbol(tmp_path, "BTC", start="2026-01-01", hours=24 * 200)
    _write_symbol(tmp_path, "ETH", start="2026-01-01", hours=24 * 100)  # 落后 100 天
    res = corpus_freshness(["BTC", "ETH"], root=tmp_path, now="2026-07-19")
    assert res["laggard_symbol"] == "ETH"
    assert res["spread_days"] == pytest.approx(100, abs=1)
    assert res["lag_days_worst"] > res["lag_days_newest"]
    assert res["max_lag_days"] == MAX_CORPUS_LAG_DAYS
    assert res["one_pass_catchup_limit_days"] == 83


def test_report_separates_corpus_quality_from_registrability(tmp_path):
    """`passed` 只说数据可不可信。折叠成一个布尔值会让人以为"干净"="能注册"。"""
    for ccy in ("BTC", "ETH"):
        _write_symbol(tmp_path, ccy)
    rep = audit_research_window(
        ["BTC", "ETH"], window=WINDOW, n_trials=87, root=tmp_path,
        cross_check=False, write_report=False,
    )
    assert rep["passed"] is True, rep["corpus_blockers"]
    assert rep["corpus_blockers"] == []
    assert rep["n_ledger_consumed"] == 0
    assert rep["reads_performance"] is False
    # 数据干净，但 181 天的窗口 + 2 个币既过不了门 7 也不够宽 —— 不可注册
    assert rep["registrable"] is False
    assert rep["gate_feasibility"]["viable_for"] == []
    assert any("CROSS_SECTION_TOO_NARROW" in b for b in rep["registrability_blockers"])
    assert any("DISTINCT_SHIFTS" in b for b in rep["registrability_blockers"])
    assert "NaN" not in json.dumps(rep, allow_nan=False)


def test_audit_does_not_touch_the_corpus(tmp_path):
    _write_symbol(tmp_path, "BTC")
    files = sorted(p for p in (tmp_path / "crypto_perp").rglob("*") if p.is_file())
    before = {p: p.read_bytes() for p in files}
    audit_research_window(
        ["BTC"], window=WINDOW, n_trials=87, root=tmp_path,
        cross_check=False, reports_root=tmp_path / "reports",
    )
    for p, blob in before.items():
        assert p.read_bytes() == blob, "审计模块不得改语料"
    assert (tmp_path / "reports" / "research_window_audit").exists()


def test_window_defaults_to_the_planner_first_segment(tmp_path):
    """段边界的单一来源是规划器 —— 审计不自己切段。"""
    _write_symbol(
        tmp_path, "BTC", hours=24 * 400,
        registered_gaps=[{
            "after": "2021-06-01 00:00:00", "before": "2021-09-01 00:00:00",
            "reason": "synthetic", "source_url": "https://example.invalid/x",
        }],
    )
    rep = audit_research_window(
        ["BTC"], n_trials=87, root=tmp_path, cross_check=False, write_report=False,
    )
    assert rep["window"]["start"].startswith("2021-01-01")
    assert rep["window"]["end"].startswith("2021-06-01")


def test_aggregate_needs_at_least_one_symbol_with_data(tmp_path):
    _write_symbol(tmp_path, "NEW", start="2023-01-01", hours=24 * 30)
    with pytest.raises(WindowCorpusAuditError, match="no symbol has data"):
        audit_research_window(
            ["NEW"], window=WINDOW, n_trials=87, root=tmp_path,
            cross_check=False, write_report=False,
        )
    with pytest.raises(WindowCorpusAuditError, match="at least one symbol"):
        audit_research_window(
            [], window=WINDOW, n_trials=87, root=tmp_path, write_report=False
        )


# ----------------------------------------------------------------------
# ⑥ 真实语料守卫（`data/` 在 gitignore 里，缺语料时跳过）
# ----------------------------------------------------------------------


def test_real_segment0_corpus_passes_the_audit():
    """段 0 在本机实测：19 个币、零 bar 缺口、结算网格完整、截面宽度 17~19。

    这条是"段 0 可信"这个结论的物证。它会在语料被改坏时红，也会在有人往
    `AUDIT_PASSED_SYMBOLS` 里加一个 2021 年数据不干净的币时红。
    """
    if not Path("data/crypto_perp/okx/BTC-USDT-SWAP/ohlcv_1h.parquet").exists():
        pytest.skip("OKX 语料不在本机（gitignore）")

    rep = audit_research_window(
        sorted(AUDIT_PASSED_SYMBOLS), window=SEGMENT0, n_trials=87,
        cross_check=False, write_report=False,
    )
    assert rep["passed"] is True, rep["corpus_blockers"]
    assert rep["registrable"] is True, rep["registrability_blockers"]
    assert rep["n_symbols_with_data"] == 19
    assert rep["symbols_absent"] == []
    assert rep["cross_section"]["min_width"] == 17
    assert rep["cross_section"]["width_ok"] is True
    # 两个窗口内上市的币，滞后都在宽限内且逐币披露
    assert set(rep["funding_lag_at_listing"]) == {"SHIB", "SOL"}
    assert rep["funding_lag_at_listing"]["SHIB"]["lag_hours"] == 19.0
    assert rep["funding_lag_at_listing"]["SOL"]["lag_hours"] == 10.0
    assert all(
        v["lag_hours"] <= FIRST_SETTLEMENT_GRACE_HOURS
        for v in rep["funding_lag_at_listing"].values()
    )
    # 数据干净 + 门可行 ≠ 任何已登记机制族能用它：篮子族死在密度、
    # OI/流族死在 metrics 的源边界，交集是空的
    if rep["metrics_input_coverage"].get("status") == "measured":
        assert rep["families_usable_here"] == []
