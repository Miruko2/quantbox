# -*- coding: utf-8 -*-
"""v2 执行壳测试：as_of 截断 / 空洞 fail-closed / 5x 成本 / 强平门 / 审计制品。"""
from __future__ import annotations

import copy

import pandas as pd
import pytest

from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK
from quantbox.research.v2_execution_shell import (
    BacktestConfig,
    ExecutionShellError,
    backtest_funding_reversion_smoke,
    in_funding_gap,
    load_symbol,
    run_backtest,
    settle_funding,
    SignalEvent,
)


def _spec(**over):
    s = copy.deepcopy(TRIAL_SPEC_OK)
    s.update(over)
    return s


# ——— 数据装载 ———


def test_load_btc_asof_truncation_and_report():
    data, report = load_symbol("BTC", "2023-01-01", require_funding=True)
    assert report.ohlcv_rows > 0 and report.funding_rows > 0
    assert data.ohlcv.index.max() <= pd.Timestamp("2023-01-01")
    assert report.truncated_to == "2023-01-01 00:00:00"


def test_load_rejects_symbol_outside_pool():
    with pytest.raises(ExecutionShellError, match="audit-passed"):
        load_symbol("LIT", "2023-01-01", require_funding=True)


def test_load_rejects_asof_in_forward_zone():
    with pytest.raises(ExecutionShellError, match="forward-only"):
        load_symbol("BTC", "2026-08-01", require_funding=True)


def test_big_funding_gap_registered():
    _, report = load_symbol("BTC", "2026-07-12", require_funding=True)
    assert report.funding_gap_hours_in_window >= 5000  # 2025-09~2026-04 大洞在窗内


def test_in_funding_gap_semantics():
    gaps = [(pd.Timestamp("2025-09-07 16:00"), pd.Timestamp("2026-04-07 08:00"))]
    assert in_funding_gap(pd.Timestamp("2025-12-01 00:00"), gaps)
    assert not in_funding_gap(pd.Timestamp("2025-08-01 00:00"), gaps)
    # 边界开区间：空洞端点本身不算在内（after/before 语义）
    assert not in_funding_gap(pd.Timestamp("2025-09-07 16:00"), gaps)


# ——— 真实数据端到端（本地 1h/funding 语料）———


def test_run_backtest_funding_reversion_smoke():
    result, reports = backtest_funding_reversion_smoke()
    assert result.n_events > 0
    assert len(reports) == 3  # BTC/ETH/SOL
    assert all(r.ohlcv_rows > 0 for r in reports)
    # 结构字段齐全
    for p in result.per_event[:5]:
        assert {"symbol", "entry_ts", "exit_ts", "direction",
                "net_margin_ret", "exit_reason"} <= set(p)


def test_run_backtest_via_run_backtest_entry():
    spec = _spec(backtest_window={"start": "2022-03-01", "end": "2024-12-31"})
    result, reports = run_backtest(spec, as_of="2026-07-12")
    assert result.n_events >= 0  # 真实数据不预设数量，只验证不炸
    assert len(reports) == 3


def test_asof_truncation_changes_nothing_before_cutoff():
    # 同一窗口在不同 as_of（均 >= 窗口尾）下结果必须一致：未来数据不影响历史回测
    spec = _spec(backtest_window={"start": "2022-03-01", "end": "2023-06-30"})
    r1, _ = run_backtest(spec, as_of="2023-07-01")
    r2, _ = run_backtest(spec, as_of="2026-07-12")
    assert r1.n_events == r2.n_events
    assert r1.avg_net_return == r2.avg_net_return


def test_empty_window_fail_closed():
    spec = _spec(backtest_window={"start": "2024-01-01", "end": "2024-01-02"})
    with pytest.raises(ExecutionShellError, match="no signal events|forward-only|funding"):
        run_backtest(spec, as_of="2026-07-12")


def test_liquidation_and_cost_accounted():
    """往返成本按**该币的滑点档**扣（v2.27 起）。

    改动前这里断言恒为 -0.01（平档 5bps）。逐币分档后同一杠杆下成本随币不同：
    deep(2.5bps) -> 0.75%、normal(5) -> 1.0%、thin(10) -> 1.5%（保证金口径）。
    断言改为「等于该币档位算出来的值」，而不是放宽成区间——后者会让「档位表错了」
    这类缺陷从测试里溜过去。
    """
    from quantbox.research.v2_execution_shell import round_trip_cost

    cfg = BacktestConfig(leverage=5.0)
    spec = _spec()
    result, _ = run_backtest(spec, as_of="2026-07-12", config=cfg)
    assert result.per_event
    for p in result.per_event:
        expected = -round_trip_cost(cfg.leverage, cfg, p["symbol"])
        assert p["cost_margin_ret"] == pytest.approx(expected)


def test_blockers_include_liq_if_any():
    # 构造必强平场景：20x + 极小 buffer。用 monkeypatch 式极端 config
    cfg = BacktestConfig(leverage=20.0, liquidation_buffer=0.0)
    spec = _spec()
    spec["entry_rule"]["leverage"] = 20
    result, _ = run_backtest(spec, as_of="2026-07-12", config=cfg)
    if result.liquidation_events > 0:
        assert "REJECT_LIQUIDATION" in result.blockers


def test_eligible_flags_always_false_in_audit(capsys):
    from quantbox.research.v2_execution_shell import result_to_audit_json

    spec = _spec()
    result, _ = run_backtest(spec, as_of="2026-07-12")
    doc = result_to_audit_json(spec, result, [], code_commit="test0000")
    assert doc["eligible_for_promotion"] is False
    assert doc["eligible_for_validation"] is False
    assert doc["spec_id"] == spec["spec_id"]


# ——— funding 结算方向语义 ———


def test_settle_funding_direction():
    idx = pd.DatetimeIndex(
        [pd.Timestamp("2024-01-01 08:00"), pd.Timestamp("2024-01-01 16:00")]
    )
    f = pd.DataFrame({"rate": [0.001, 0.002]}, index=idx)
    data = type("D", (), {"funding": f, "ohlcv": pd.DataFrame(), "gaps": []})()

    long_pos = SignalEvent(
        symbol="X", entry_ts=pd.Timestamp("2024-01-01 00:00"), direction=1,
        entry_price=100.0, exit_ts=pd.Timestamp("2024-01-02 00:00"), exit_price=100.0,
    )
    # 做多 + 正 funding → 付费（负）
    assert settle_funding(long_pos, data) == pytest.approx(-0.003)

    short_pos = SignalEvent(
        symbol="X", entry_ts=pd.Timestamp("2024-01-01 00:00"), direction=-1,
        entry_price=100.0, exit_ts=pd.Timestamp("2024-01-02 00:00"), exit_price=100.0,
    )
    # 做空 + 正 funding → 收费（正）
    assert settle_funding(short_pos, data) == pytest.approx(+0.003)


# ——— 门 6 条件变量（形状 2/3/4 的自变量，v2.13）———


def test_condition_percentile_is_pit_safe_and_bounded():
    """条件变量必须是 expanding 分位：t 时刻的值只由 <=t 的样本决定。

    这条是本组最关键的一条。用全样本分位（不加 expanding）会把未来的分布泄回
    过去，回测每一项指标都会好看一点点，而且**任何单元测试的形状检查都发现不了**
    --只能靠「截断到更早的 as_of，同一时刻的值必须一字不变」来验。
    """
    from quantbox.research.v2_execution_shell import condition_percentile_series

    late, _ = load_symbol("BTC", "2026-07-12", require_funding=False)
    early, _ = load_symbol("BTC", "2024-01-01", require_funding=False)

    s_late = condition_percentile_series(late, "realized_vol_24h")
    s_early = condition_percentile_series(early, "realized_vol_24h")

    common = s_early.dropna().index.intersection(s_late.index)
    assert len(common) > 1000
    pd.testing.assert_series_equal(
        s_late.loc[common], s_early.loc[common], check_names=False,
    )
    vals = s_late.dropna()
    assert float(vals.min()) >= 0.0 and float(vals.max()) <= 1.0


def test_condition_warmup_stays_nan_instead_of_being_filled():
    """热身期留 NaN，不许用 0.5 之类的默认值涂绿（门 6 宁可少几行）。"""
    from quantbox.research.v2_execution_shell import condition_percentile_series

    data, _ = load_symbol("BTC", "2021-06-01", require_funding=False)
    s = condition_percentile_series(data, "adx_14")
    warmup = 24 * 30
    assert s.iloc[: warmup - 1].isna().all(), "30 天热身期内一律 NaN"
    assert not s.iloc[warmup - 1:].dropna().empty, "热身期满之后必须开始有值"


def test_basis_condition_requires_loaded_basis():
    """声明 basis 类条件变量却没装载 basis -> fail-closed，不静默跳过检验。"""
    from quantbox.research.v2_execution_shell import condition_percentile_series

    data, report = load_symbol("BTC", "2024-01-01", require_funding=False)
    assert report.basis_rows == 0 and data.basis is None
    with pytest.raises(ExecutionShellError, match="basis_1h"):
        condition_percentile_series(data, "abs_mark_basis_bps")

    with_basis, rep2 = load_symbol(
        "BTC", "2024-01-01", require_funding=False, require_basis=True
    )
    assert rep2.basis_rows > 0
    s = condition_percentile_series(with_basis, "abs_mark_basis_bps")
    assert s.dropna().between(0.0, 1.0).all()


def test_condition_variable_outside_closed_registry_is_refused():
    from quantbox.research.v2_execution_shell import condition_percentile_series

    data, _ = load_symbol("BTC", "2024-01-01", require_funding=False)
    with pytest.raises(ExecutionShellError, match="closed registry"):
        condition_percentile_series(data, "whatever_i_invented")


def test_per_event_carries_condition_and_regime_when_declared():
    """声明形状 4 后，per_event 必须真的带上 condition_var/regime_var。

    这正是形状 2/3/4 此前不可达的原因：模板只产出 entry_abs_z，那两个字段恒空，
    门 6 拿到 0 行，声明了也只会因样本太薄出局（提案 §17.6 / §20.5 观察 1）。
    """
    spec = _spec()
    spec["falsifiable_prediction"] = {
        "statement": "效应集中在高波动档（realized_vol 分位 > 0.5）",
        "check_method": "edge_concentrates_in_regime",
        "parameters": {"var": "realized_vol_24h", "threshold_tier": 0.5},
    }
    result, _ = run_backtest(spec, as_of="2026-07-12")
    with_cond = [p for p in result.per_event if p["condition_var"] is not None]
    assert len(with_cond) >= 30, "条件变量应覆盖绝大多数事件（热身期之外）"
    assert all(0.0 <= p["condition_var"] <= 1.0 for p in with_cond)
    # regime 布尔必须与档位一致，且两侧都有样本（否则门 6 会 fail-closed）
    assert all(
        p["regime_var"] == (p["condition_var"] > 0.5) for p in with_cond
    )
    assert 0 < sum(p["regime_var"] for p in with_cond) < len(with_cond)
    # 入场规则未被触碰：条件变量不参与任何一笔成交
    baseline, _ = run_backtest(_spec(), as_of="2026-07-12")
    assert [p["entry_ts"] for p in result.per_event] == [
        p["entry_ts"] for p in baseline.per_event
    ]
    assert [p["net_margin_ret"] for p in result.per_event] == [
        p["net_margin_ret"] for p in baseline.per_event
    ]


def test_shape_1_leaves_condition_fields_empty():
    """形状 1 不声明条件变量 -> 不读盘、不计算，字段留空（向后兼容）。"""
    result, reports = run_backtest(_spec(), as_of="2026-07-12")
    assert all(p["condition_var"] is None for p in result.per_event)
    assert all(p["regime_var"] is None for p in result.per_event)
    assert all(r.basis_rows == 0 for r in reports)


# ——— 猎场 2：跨币 basis 张力截面模板（v2.15）———


# 截面模板测试的固定 12 币语料。**刻意写成显式清单**而不是
# `sorted(AUDIT_PASSED_SYMBOLS)[:12]`：后者会让「白名单加一个字母序靠前的币」
# 悄悄换掉测试的输入，于是断言里的篮子数/事件数无声漂移，而 diff 里看不出原因
# （2026-08-18 扩池时踩到：加了 ATOM/CRV/DOT/DYDX 后前 12 位换掉四个）。
# 这里的 12 个恰好是扩池前 `sorted(...)[:12]` 的值，行为不变。
_SECTIONAL_TEST_SYMBOLS = [
    "AAVE", "ADA", "ARB", "AVAX", "BCH", "BNB",
    "BTC", "DOGE", "ETH", "FIL", "HMSTR", "HYPE",
]


def _sectional_spec(**over):
    spec = {
        "spec_id": "test_sectional_001",
        "created_at": "2026-08-16T00:00:00+00:00",
        "hunting_ground": "cross_sectional_structure",
        "symbols": list(_SECTIONAL_TEST_SYMBOLS),
        "entry_rule": {
            "data_inputs": ["ohlcv_1h", "basis_1h"],
            "description": "rank by own-history expanding z of mark_basis_bps",
            "rebalance_hours": 72,
            "basket_size": 2,
            "leverage": 5,
            "stop_fraction": 1.0,
        },
        "exit_rule": {"description": "exit at next rebalance"},
        "cost_assumption": {
            "taker_bps": 5, "slippage_bps": 5, "funding": "settled_per_8h",
        },
        "economic_mechanism": "相对基差张力回归：偏贱说明空头拥挤，偏贵说明多头付溢价。",
        "falsifiable_prediction": {
            "statement": "效应随篮子截面张力强度增强",
            "check_method": "edge_increases_in_entry_abs_z",
        },
        "orthogonality_claim": "排序键是各币自身 basis 的 expanding-z，非价格收益、非 funding 水平",
        "backtest_window": {"start": "2023-01-01", "end": "2025-08-31"},
    }
    spec.update(over)
    return spec


def test_sectional_template_runs_end_to_end_with_basket_samples():
    from quantbox.research.v2_execution_shell import prepare_backtest_inputs

    spec = _sectional_spec()
    prepared = prepare_backtest_inputs(spec, as_of="2026-07-12")
    assert prepared.events == [], "截面模板不产出单币事件"
    assert len(prepared.baskets) > 60, "样本单位是篮子，应远超门 5 的 60"

    ev = prepared.baskets[0]
    assert len(ev.legs) == 4, "basket_size=2 -> 每边 2 腿"
    assert sum(1 for l in ev.legs if l.direction > 0) == 2  # noqa: E741
    assert sum(1 for l in ev.legs if l.direction < 0) == 2  # noqa: E741
    assert len({l.symbol for l in ev.legs}) == 4, "同一篮子不得重复用币"  # noqa: E741

    result, _ = run_backtest(spec, as_of="2026-07-12", prepared=prepared)
    assert result.n_events == len(prepared.baskets)
    row = result.per_event[0]
    assert row["symbol"].startswith("BASKET_")
    assert len(row["legs"]) == 4
    assert row["entry_abs_z"] is not None


def test_sectional_baskets_are_non_overlapping():
    """非重叠是门 5 独立性的前提（look_003 的教训：legs/重叠事件不是独立样本）。"""
    from quantbox.research.v2_execution_shell import prepare_backtest_inputs

    prepared = prepare_backtest_inputs(_sectional_spec(), as_of="2026-07-12")
    spans = sorted((ev.entry_ts, ev.exit_ts) for ev in prepared.baskets)
    for (_, prev_exit), (next_entry, _) in zip(spans, spans[1:]):
        assert next_entry >= prev_exit, "篮子持仓期不得互相包含"


def test_sectional_funding_is_loaded_even_though_it_is_not_a_signal_input():
    """funding 是成本不是可选项：不装载会让成本静默为 0、门 1 被放水。"""
    from quantbox.research.v2_execution_shell import prepare_backtest_inputs

    spec = _sectional_spec()
    assert "funding" not in spec["entry_rule"]["data_inputs"]
    prepared = prepare_backtest_inputs(spec, as_of="2026-07-12")
    assert all(r.funding_rows > 0 for r in prepared.load_reports)
    assert all(r.basis_rows > 0 for r in prepared.load_reports)
    # 至少有些腿真的结算了 funding（否则等于没装）
    paid = [l.funding_paid for ev in prepared.baskets for l in ev.legs]  # noqa: E741
    assert any(abs(x) > 0 for x in paid)


def test_basket_cost_does_not_scale_with_leg_count():
    """篮子往返成本**不随腿数放大**：成本正比于总名义，而总名义与拆几条腿无关。

    这一条是整个篮子结算的经济学要害。若按「每腿各付一次满仓成本」实现，
    4 腿篮子的成本会被算成 4 倍，门 1 直接把整个截面族误杀。

    v2.27（逐币滑点分档）后口径细化：**不能再断言逐位相等**——换 basket_size 会
    换掉篮子里的币，币的档位不同、加权均值自然不同。但要守的东西没变，改成两条
    更贴近原意的断言：① 每篮成本恒等于其腿的档位均值（= 按名义加权）；
    ② 腿数翻倍不会让成本按比例上涨（1 腿 vs 2 腿的差异必须远小于 2 倍）。
    """
    from quantbox.research.v2_execution_shell import (
        BacktestConfig, basket_round_trip_cost, prepare_backtest_inputs,
    )

    cfg = BacktestConfig()
    avg_by_size = {}
    for size in (1, 2):
        spec = _sectional_spec()
        spec["entry_rule"]["basket_size"] = size
        prepared = prepare_backtest_inputs(spec, as_of="2026-07-12")
        result, _ = run_backtest(spec, as_of="2026-07-12", prepared=prepared)
        assert result.per_event
        by_entry = {str(ev.entry_ts): ev for ev in prepared.baskets}
        for p in result.per_event:
            ev = by_entry[p["entry_ts"]]
            expected = -basket_round_trip_cost(
                [lg.symbol for lg in ev.legs], prepared.leverage, cfg
            )
            assert abs(p["cost_margin_ret"] - expected) < 1e-9, (
                f"basket_size={size}: 篮子成本必须等于其腿的档位均值"
            )
        avg_by_size[size] = sum(
            abs(p["cost_margin_ret"]) for p in result.per_event
        ) / len(result.per_event)

    # 腿数翻倍绝不能让成本接近翻倍（那正是「每腿各付满仓成本」的签名）
    assert avg_by_size[2] < 1.25 * avg_by_size[1], (
        f"腿数 1->2 成本从 {avg_by_size[1]:.5f} 涨到 {avg_by_size[2]:.5f}，"
        "疑似按腿数放大"
    )


class TestEventDrivenEntry:
    """事件驱动入场（v2.28）：只在截面价差处于自身历史高分位时换仓。

    两个模板都是按时钟换仓的，而 funding 单币模板有 z_threshold——这个不对称
    让相当一部分篮子建在温和张力上，稀释毛利却照付整笔往返成本。
    """

    def _prep(self, pct):
        from quantbox.research.v2_execution_shell import prepare_backtest_inputs

        spec = _sectional_spec()
        spec["entry_rule"]["rebalance_hours"] = 72
        spec["entry_rule"]["basket_size"] = 2
        if pct is not None:
            spec["entry_rule"]["entry_dispersion_pct"] = pct
        return prepare_backtest_inputs(spec, as_of="2026-07-12")

    def test_zero_is_bitwise_equivalent_to_the_old_behaviour(self):
        """0.0 档必须与「没有这个参数」逐位等价——否则既有判决不再可复现。"""
        a = self._prep(None).baskets
        b = self._prep(0.0).baskets
        assert len(a) == len(b) and len(a) > 0
        for x, y in zip(a, b):
            assert x.entry_ts == y.entry_ts and x.exit_ts == y.exit_ts
            assert [(lg.symbol, lg.direction, lg.rank_z) for lg in x.legs] == \
                   [(lg.symbol, lg.direction, lg.rank_z) for lg in y.legs]

    def test_higher_threshold_keeps_fewer_and_wider_baskets(self):
        """越高的分位 -> 事件越少，且**留下的价差更宽**（否则闸没起作用）。"""
        from quantbox.research.v2_execution_shell import _traded_spread

        def spread_of(ev):
            longs = [(lg.rank_z, lg.symbol) for lg in ev.legs if lg.direction > 0]
            shorts = [(lg.rank_z, lg.symbol) for lg in ev.legs if lg.direction < 0]
            return _traded_spread(longs, shorts)

        base, half, hi = self._prep(0.0), self._prep(0.5), self._prep(0.75)
        n0, n1, n2 = len(base.baskets), len(half.baskets), len(hi.baskets)
        assert n0 > n1 > n2 > 0, f"事件数应随分位单调下降，得到 {n0}/{n1}/{n2}"
        m0 = sum(map(spread_of, base.baskets)) / n0
        m1 = sum(map(spread_of, half.baskets)) / n1
        m2 = sum(map(spread_of, hi.baskets)) / n2
        assert m0 < m1 < m2, f"留下的平均价差应更宽，得到 {m0:.3f}/{m1:.3f}/{m2:.3f}"

    def test_gate_uses_only_past_spreads(self):
        """当期价差不能参与自己的阈值（否则是前视）。"""
        from quantbox.research.v2_execution_shell import (
            ENTRY_DISPERSION_WARMUP_POINTS, _DispersionGate,
        )

        g = _DispersionGate(0.75)
        # 热身期一律不入场，且热身样本仍被记录（跳过不等于不学习）
        for i in range(ENTRY_DISPERSION_WARMUP_POINTS):
            assert g.admits(float(i)) is False
        assert g.skipped_warmup == ENTRY_DISPERSION_WARMUP_POINTS
        # 一个远高于历史的价差必须放行；一个远低的必须拦下
        assert g.admits(1e6) is True
        assert g.admits(-1e6) is False

    def test_tier_closed_set_enforced(self):
        from quantbox.research.v2_execution_shell import _DispersionGate

        with pytest.raises(ExecutionShellError, match="outside structural tiers"):
            _DispersionGate(0.9)

    def test_warmup_constant_is_shared_with_the_spec_gate(self):
        """规格闸不能 import 执行壳（循环依赖），所以两个常量靠这条守卫同源。"""
        from quantbox.research.candidate_spec_v2 import (
            CROSS_SECTIONAL_ENTRY_WARMUP_POINTS,
        )
        from quantbox.research.v2_execution_shell import (
            ENTRY_DISPERSION_WARMUP_POINTS,
        )

        assert CROSS_SECTIONAL_ENTRY_WARMUP_POINTS == ENTRY_DISPERSION_WARMUP_POINTS


def test_basket_liquidation_is_judged_at_portfolio_level():
    """强平在**组合**层判，不按单腿满杠杆判（后者会系统性高估篮子风险）。"""
    from quantbox.research.v2_execution_shell import prepare_backtest_inputs

    prepared = prepare_backtest_inputs(_sectional_spec(), as_of="2026-07-12")
    result, _ = run_backtest(_sectional_spec(), as_of="2026-07-12", prepared=prepared)
    # 市场中性 4 腿篮子在 5x 下不该出现强平；同期单腿满杠杆逐仓判定会误报
    assert result.liquidation_events == 0
    assert all(p["exit_reason"] in ("rebalance", "stop_close", "gap_liquidation")
               for p in result.per_event)
    # 最坏联合不利（全腿同时走到极值）必须如实记录，而不是拿它当成交价
    worst = [p["worst_joint_adverse"] for p in result.per_event]
    assert min(worst) < 0, "诊断字段应记录到真实的联合不利幅度"


def test_sectional_spec_gate_enforces_structural_tiers_and_universe_width():
    from quantbox.research.candidate_spec_v2 import validate_candidate_spec

    assert validate_candidate_spec(_sectional_spec()) == []

    bad_rebalance = _sectional_spec()
    bad_rebalance["entry_rule"]["rebalance_hours"] = 36
    assert any("structural tiers" in e
               for e in validate_candidate_spec(bad_rebalance))

    bad_size = _sectional_spec()
    bad_size["entry_rule"]["basket_size"] = 5
    assert any("structural tiers" in e for e in validate_candidate_spec(bad_size))

    too_narrow = _sectional_spec()
    too_narrow["symbols"] = ["BTC", "ETH", "SOL"]
    errs = validate_candidate_spec(too_narrow)
    assert any("cross-section" in e for e in errs), (
        "币集太窄就不是截面策略，而是几个币的对冲赌注"
    )


def test_basis_zscore_is_pit_safe():
    """排序键必须是 expanding-z：换更早的 as_of 重算，同一时刻的值不得变。"""
    from quantbox.research.v2_execution_shell import basis_zscore_series

    late, _ = load_symbol("BTC", "2026-07-12", require_funding=False, require_basis=True)
    early, _ = load_symbol("BTC", "2024-01-01", require_funding=False, require_basis=True)
    z_late, z_early = basis_zscore_series(late), basis_zscore_series(early)
    common = z_early.dropna().index.intersection(z_late.index)
    assert len(common) > 1000
    pd.testing.assert_series_equal(
        z_late.loc[common], z_early.loc[common], check_names=False,
    )


def test_sectional_template_is_registered_as_implemented():
    """猎场必须与执行壳分支同步：数据上允许 != 引擎能跑（否则白烧一次 N）。"""
    from quantbox.research.candidate_spec_v2 import (
        ALLOWED_HUNTING_GROUNDS,
        IMPLEMENTED_TEMPLATES,
    )

    assert "cross_sectional_structure" in IMPLEMENTED_TEMPLATES
    assert IMPLEMENTED_TEMPLATES <= ALLOWED_HUNTING_GROUNDS


def test_naked_basket_still_gets_liquidation_check_and_mae():
    """裸奔篮子（未声明止损）也必须走组合路径：否则强平与 MAE 两个门被静默关掉。

    实测过的失效形态：`apply_basket_stop_execution` 原先只在声明 stop_fraction 时
    调用，于是裸奔篮子的 `worst_joint_adverse` 恒为 0 -> 门 3 的 MAE **平凡通过**
    （0 <= 0.10），且组合层强平从未被检测（`liquidated` 恒 False）。
    一个候选可以靠"不声明止损"同时躲过两道生存检验。
    """
    from quantbox.research.v2_execution_shell import prepare_backtest_inputs

    spec = _sectional_spec()
    spec["entry_rule"].pop("stop_fraction", None)
    prepared = prepare_backtest_inputs(spec, as_of="2026-07-12")
    assert prepared.baskets
    worst = [ev.worst_joint_adverse for ev in prepared.baskets]
    assert min(worst) < 0, "裸奔篮子也必须记录组合逆向幅度"
    assert any(w <= -0.01 for w in worst), "该口径应捕捉到实质的逆向幅度而非噪声"


def test_basket_gate6_condition_var_is_mean_of_legs():
    """篮子的门 6 条件变量 = 各腿分位均值；缺一腿则整篮无效（不拿部分腿凑）。"""
    from quantbox.research.v2_execution_shell import prepare_backtest_inputs

    spec = _sectional_spec()
    spec["falsifiable_prediction"] = {
        "statement": "效应集中在高波动档",
        "check_method": "edge_concentrates_in_regime",
        "parameters": {"var": "realized_vol_24h", "threshold_tier": 0.5},
    }
    prepared = prepare_backtest_inputs(spec, as_of="2026-07-12")
    result, _ = run_backtest(spec, as_of="2026-07-12", prepared=prepared)
    with_cond = [p for p in result.per_event if p["condition_var"] is not None]
    assert len(with_cond) > 60, "补了这段之后门 6 才有行可用（此前恒为 0 行）"
    assert all(0.0 <= p["condition_var"] <= 1.0 for p in with_cond)
    assert all(p["regime_var"] == (p["condition_var"] > 0.5) for p in with_cond)


# ——— 猎场 6：跨币异常波动截面模板（v2.21）———


def _abnormal_vol_spec(**over):
    spec = {
        "spec_id": "test_abnvol_001",
        "created_at": "2026-08-16T00:00:00+00:00",
        "hunting_ground": "cross_sectional_abnormal_vol",
        "symbols": list(_SECTIONAL_TEST_SYMBOLS),
        "entry_rule": {
            "data_inputs": ["ohlcv_1h"],
            "description": "rank by own-history expanding z of 7d realized vol",
            "rebalance_hours": 72,
            "basket_size": 2,
            "leverage": 5,
            "stop_fraction": 1.0,
        },
        "exit_rule": {"description": "exit at next rebalance"},
        "cost_assumption": {
            "taker_bps": 5, "slippage_bps": 5, "funding": "settled_per_8h",
        },
        "economic_mechanism": (
            "异常安静腿的风险溢价：波动被压到自身历史低位的币被系统性低估，"
            "躁动腿被彩票需求高估。"
        ),
        "falsifiable_prediction": {
            "statement": "效应随篮子异常波动度增强",
            "check_method": "edge_increases_in_entry_abs_z",
        },
        "orthogonality_claim": (
            "排序键是各币已实现波动的自身历史 z，非价格收益、非费率水平、非基差"
        ),
        "backtest_window": {"start": "2023-01-01", "end": "2025-08-31"},
    }
    spec.update(over)
    return spec


def test_abnormal_vol_template_runs_end_to_end_with_basket_samples():
    from quantbox.research.v2_execution_shell import prepare_backtest_inputs

    prepared = prepare_backtest_inputs(_abnormal_vol_spec(), as_of="2026-07-12")
    assert prepared.events == [], "篮子模板不产出单币事件"
    assert len(prepared.baskets) > 60, "样本单位是篮子，应远超门 5 的 60"

    ev = prepared.baskets[0]
    assert len(ev.legs) == 4, "basket_size=2 -> 每边 2 腿"
    longs = [l for l in ev.legs if l.direction > 0]   # noqa: E741
    shorts = [l for l in ev.legs if l.direction < 0]  # noqa: E741
    assert len(longs) == 2 and len(shorts) == 2
    assert len({l.symbol for l in ev.legs}) == 4, "同一篮子不得重复用币"  # noqa: E741
    # 多空方向是模板冻结的：多头 = 相对自身异常安静（vol-z 低于空头）
    assert max(l.rank_z for l in longs) < min(l.rank_z for l in shorts)  # noqa: E741

    result, _ = run_backtest(_abnormal_vol_spec(), as_of="2026-07-12", prepared=prepared)
    assert result.n_events == len(prepared.baskets)
    row = result.per_event[0]
    assert row["symbol"].startswith("BASKET_")
    assert len(row["legs"]) == 4
    assert row["entry_abs_z"] is not None, "形状 1 的强度变量 = 各腿 |vol-z| 均值"


def test_abnormal_vol_baskets_are_non_overlapping():
    """非重叠是门 5 独立性的前提（与模板二同一条纪律）。"""
    from quantbox.research.v2_execution_shell import prepare_backtest_inputs

    prepared = prepare_backtest_inputs(_abnormal_vol_spec(), as_of="2026-07-12")
    spans = sorted((ev.entry_ts, ev.exit_ts) for ev in prepared.baskets)
    for (_, prev_exit), (next_entry, _) in zip(spans, spans[1:]):
        assert next_entry >= prev_exit, "篮子持仓期不得互相包含"


def test_abnormal_vol_does_not_load_basis_but_pays_funding():
    """排序键来自 OHLCV：basis 不应装载；funding 是成本必须装载并真实结算。"""
    from quantbox.research.v2_execution_shell import prepare_backtest_inputs

    spec = _abnormal_vol_spec()
    assert "basis_1h" not in spec["entry_rule"]["data_inputs"]
    prepared = prepare_backtest_inputs(spec, as_of="2026-07-12")
    assert all(r.basis_rows == 0 for r in prepared.load_reports), (
        "模板三不消耗 basis，装载它属于浪费（区别于模板二）"
    )
    assert all(r.funding_rows > 0 for r in prepared.load_reports)
    paid = [l.funding_paid for ev in prepared.baskets for l in ev.legs]  # noqa: E741
    assert any(abs(x) > 0 for x in paid), "永续持仓必须真实结算过资金费"


def test_abnormal_vol_zscore_is_pit_safe():
    """排序键必须是 expanding-z：换更早的 as_of 重算，同一时刻的值不得变。"""
    from quantbox.research.v2_execution_shell import vol_zscore_series

    late, _ = load_symbol("BTC", "2026-07-12", require_funding=False)
    early, _ = load_symbol("BTC", "2024-01-01", require_funding=False)
    z_late, z_early = vol_zscore_series(late), vol_zscore_series(early)
    common = z_early.dropna().index.intersection(z_late.index)
    assert len(common) > 1000
    pd.testing.assert_series_equal(
        z_late.loc[common], z_early.loc[common], check_names=False,
    )


def test_abnormal_vol_spec_gate_enforces_tiers_and_min_universe():
    from quantbox.research.candidate_spec_v2 import validate_candidate_spec

    assert validate_candidate_spec(_abnormal_vol_spec()) == []

    bad_rebalance = _abnormal_vol_spec()
    bad_rebalance["entry_rule"]["rebalance_hours"] = 36
    assert any("structural tiers" in e
               for e in validate_candidate_spec(bad_rebalance))

    # v2.22 新档：168h 合法（3.5 年窗口下 139 个非重叠篮子，门 5 够）
    tier_168 = _abnormal_vol_spec()
    tier_168["entry_rule"]["rebalance_hours"] = 168
    assert validate_candidate_spec(tier_168) == []

    bad_size = _abnormal_vol_spec()
    bad_size["entry_rule"]["basket_size"] = 5
    assert any("structural tiers" in e for e in validate_candidate_spec(bad_size))

    too_narrow = _abnormal_vol_spec()
    too_narrow["symbols"] = ["BTC", "ETH", "SOL"]
    assert any("cross-section" in e for e in validate_candidate_spec(too_narrow))


def test_abnormal_vol_window_overlapping_gap_is_rejected():
    """评估消耗 funding（BASKET_HUNTING_GROUNDS 闭集）：窗口压大空洞必须被拒。"""
    from quantbox.research.candidate_spec_v2 import validate_candidate_spec

    spec = _abnormal_vol_spec()
    spec["backtest_window"] = {"start": "2025-09-01", "end": "2025-12-31"}
    assert any(
        "funding gap" in e for e in validate_candidate_spec(spec)
    ), "data_inputs 没有 funding 也必须拦（永续持仓必然结算资金费）"
