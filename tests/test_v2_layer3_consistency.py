# -*- coding: utf-8 -*-
"""层③一致性/证伪判决测试。

判决的价值全在「该淘汰的淘汰、该放行的放行、测不出来的拒绝出结论」，所以这里
按三条检验各自的正反案例 + fail-closed 路径来钉：
- 路径一致性必须做 regime 匹配（剧烈两周里的真策略不许被误杀）；
- 成本/行为对账必须抓得住「跑的不是注册那个策略」；
- 窗口未到期 / 样本不足 / 匹配窗口不足 -> 一律不给判决。
"""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from quantbox.research.v2_layer3_consistency import (
    ConsistencyConfig,
    check_behaviour_reconciliation,
    check_cost_reconciliation,
    check_path_consistency,
    daily_net_path,
    judge_layer3_member,
    verdict_to_audit_dict,
)

NOW = datetime(2026, 9, 20, tzinfo=timezone.utc)
FORWARD_START = "2026-09-01"
FORWARD_END = "2026-09-15"


def _events(
    n, *, start="2025-01-01", net=0.01, hold_h=48, step_h=72,
    exit_reason="z_neutral", funding=0.001, cost=-0.005, symbol="BTC",
):
    rows = []
    t = pd.Timestamp(start)
    for _ in range(n):
        entry = t
        exit_ = t + pd.Timedelta(hours=hold_h)
        rows.append({
            "symbol": symbol,
            "entry_ts": str(entry),
            "exit_ts": str(exit_),
            "direction": 1,
            "gross_margin_ret": round(net - funding - cost, 6),
            "funding_margin_ret": funding,
            "cost_margin_ret": cost,
            "net_margin_ret": net,
            "exit_reason": exit_reason,
            "liquidated": False,
            "entry_abs_z": 2.5,
        })
        t = t + pd.Timedelta(hours=step_h)
    return rows


def _regime(vol=0.02, start="2024-12-01", days=800):
    idx = pd.date_range(start, periods=days, freq="1D")
    return pd.Series(np.full(days, vol), index=idx)


# --------------------------------------------
# 逐日路径
# --------------------------------------------


def test_daily_path_aggregates_on_exit_day():
    rows = _events(2, start="2025-01-01", hold_h=48, step_h=48, net=0.01)
    path = daily_net_path(rows)
    # 两笔分别在 01-03 与 01-05 平仓
    assert list(path.index.strftime("%Y-%m-%d")) == ["2025-01-03", "2025-01-05"]
    assert path.sum() == pytest.approx(0.02)


def test_daily_path_skips_unsettled_events():
    rows = _events(1)
    rows.append({**rows[0], "exit_ts": "None"})
    assert len(daily_net_path(rows)) == 1


# --------------------------------------------
# 判决一：路径一致性
# --------------------------------------------


def _forward_events(n=14, net=0.011):
    """与回测同频（step 24h / hold 48h）的前瞻事件--频率对不上会连带压低路径，
    那是三条检验互锁的正确行为，不该用不同频的 fixture 去测路径。"""
    return _events(n, start=FORWARD_START, net=net, hold_h=48, step_h=24)


def test_path_consistency_passes_when_forward_sits_inside_the_matched_band():
    backtest = _events(300, start="2025-01-01", net=0.01, step_h=24)
    forward = _forward_events()
    out = check_path_consistency(
        backtest, forward, regime_vol=_regime(),
        forward_start=FORWARD_START, forward_end=FORWARD_END,
        config=ConsistencyConfig(),
    )
    assert out.passed and out.blocker is None
    assert out.detail["n_matched_windows"] >= 20


def test_path_consistency_falsifies_a_forward_far_below_the_band():
    backtest = _events(300, start="2025-01-01", net=0.01, step_h=24)
    forward = _forward_events(14, -0.02)     # 每笔 -20%，远低于匹配分位
    out = check_path_consistency(
        backtest, forward, regime_vol=_regime(),
        forward_start=FORWARD_START, forward_end=FORWARD_END,
        config=ConsistencyConfig(),
    )
    assert not out.passed
    assert out.blocker == "PATH_BELOW_MATCHED_BAND"
    assert out.detail["forward_return"] < out.detail["matched_band_low"]


def test_path_consistency_matches_on_regime_and_ignores_other_weather():
    """回测里有两种天气；前瞻是高波动那种，只能与高波动窗口比。"""
    backtest = _events(300, start="2025-01-01", net=0.01, step_h=24)
    idx = pd.date_range("2024-12-01", periods=800, freq="1D")
    vol = pd.Series(
        np.where(idx < pd.Timestamp("2025-06-01"), 0.01, 0.05), index=idx
    )
    out = check_path_consistency(
        backtest, _forward_events(), regime_vol=vol,
        forward_start=FORWARD_START, forward_end=FORWARD_END,
        config=ConsistencyConfig(),
    )
    # 前瞻处于高波动段(0.05)，匹配窗口必须少于全部窗口（低波动段被排除）
    assert out.detail["n_matched_windows"] < out.detail["n_all_windows"]


def test_path_consistency_is_not_measurable_without_enough_matched_windows():
    backtest = _events(30, start="2025-01-01", net=0.01, step_h=24)
    idx = pd.date_range("2024-12-01", periods=800, freq="1D")
    vol = pd.Series(np.linspace(0.001, 1.0, 800), index=idx)  # 天气各不相同
    out = check_path_consistency(
        backtest, _forward_events(5), regime_vol=vol,
        forward_start=FORWARD_START, forward_end=FORWARD_END,
        config=ConsistencyConfig(),
    )
    assert not out.passed
    assert out.blocker.startswith("OUTCOME_NOT_MEASURABLE")


# --------------------------------------------
# 判决二：成本对账
# --------------------------------------------


def test_cost_reconciliation_passes_within_tolerance():
    out = check_cost_reconciliation(
        _events(50, funding=0.001, cost=-0.005),
        _events(10, funding=0.0011, cost=-0.0052, start=FORWARD_START),
        config=ConsistencyConfig(),
    )
    assert out.passed


def test_cost_reconciliation_catches_a_broken_cost_model():
    """前瞻 funding 是回测假设的 5 倍 -> 回测口径失真（形态 B 的信号）。"""
    out = check_cost_reconciliation(
        _events(50, funding=0.001, cost=-0.005),
        _events(10, funding=0.005, cost=-0.005, start=FORWARD_START),
        config=ConsistencyConfig(),
    )
    assert not out.passed
    assert out.blocker.startswith("COST_MODEL_MISMATCH")
    assert out.detail["funding_margin_ret"]["rel_deviation"] > 0.5


# --------------------------------------------
# 判决三：行为对账
# --------------------------------------------


def test_behaviour_reconciliation_passes_when_frequency_and_hold_match():
    out = check_behaviour_reconciliation(
        _events(100, step_h=24, hold_h=48),
        _events(4, start=FORWARD_START, step_h=24, hold_h=48),
        backtest_days=100, forward_days=4, config=ConsistencyConfig(),
    )
    assert out.passed


def test_behaviour_reconciliation_catches_frequency_drift():
    out = check_behaviour_reconciliation(
        _events(100, step_h=24, hold_h=48),
        _events(40, start=FORWARD_START, step_h=6, hold_h=48),
        backtest_days=100, forward_days=10, config=ConsistencyConfig(),
    )
    assert not out.passed
    assert "frequency" in out.blocker


def test_behaviour_reconciliation_catches_holding_time_drift():
    out = check_behaviour_reconciliation(
        _events(100, step_h=24, hold_h=48),
        _events(10, start=FORWARD_START, step_h=24, hold_h=8),
        backtest_days=100, forward_days=10, config=ConsistencyConfig(),
    )
    assert not out.passed
    assert "hold" in out.blocker


def test_behaviour_detail_reports_exit_reason_mix():
    out = check_behaviour_reconciliation(
        _events(50, exit_reason="z_neutral"),
        _events(5, start=FORWARD_START, exit_reason="stop_wick"),
        backtest_days=100, forward_days=10, config=ConsistencyConfig(),
    )
    mix = out.detail["exit_reason_mix"]
    assert mix["backtest"] == {"z_neutral": 1.0}
    assert mix["forward"] == {"stop_wick": 1.0}


# --------------------------------------------
# 判决入口与 fail-closed
# --------------------------------------------


def _judge(forward, *, now=NOW, backtest=None, regime=None, config=None):
    return judge_layer3_member(
        spec_id="m1",
        backtest_per_event=(
            backtest if backtest is not None
            else _events(300, start="2025-01-01", step_h=24)
        ),
        forward_per_event=forward,
        regime_vol=regime if regime is not None else _regime(),
        forward_start=FORWARD_START,
        forward_end=FORWARD_END,
        backtest_days=365,
        now=now,
        config=config,
    )


def test_consistent_verdict_grants_layer4_eligibility_without_claiming_edge():
    verdict = _judge(_forward_events())
    assert verdict.verdict == "consistent"
    assert verdict.eligible_for_layer4 is True
    assert "不是" in verdict.note   # 明确声明这不是「有 edge」的宣称


def test_eliminated_verdict_when_path_is_falsified():
    verdict = _judge(_forward_events(14, -0.02))
    assert verdict.verdict == "eliminated"
    assert verdict.eligible_for_layer4 is False
    assert "PATH_BELOW_MATCHED_BAND" in verdict.blockers


def test_immature_window_refuses_to_judge():
    verdict = _judge(_forward_events(), now=datetime(2026, 9, 10, tzinfo=timezone.utc))
    assert verdict.verdict == "not_measurable"
    assert verdict.blockers[0].startswith("OUTCOME_NOT_MEASURABLE(window_ends")
    assert verdict.eligible_for_layer4 is False


def test_too_few_forward_events_refuses_to_judge():
    verdict = _judge(_forward_events(2))
    assert verdict.verdict == "not_measurable"
    assert "2_forward_events" in verdict.blockers[0]


def test_not_measurable_never_grants_layer4_even_if_other_checks_pass():
    backtest = _events(30, start="2025-01-01", step_h=24)
    idx = pd.date_range("2024-12-01", periods=800, freq="1D")
    regime = pd.Series(np.linspace(0.001, 1.0, 800), index=idx)
    verdict = _judge(_forward_events(5), backtest=backtest, regime=regime)
    assert verdict.verdict == "not_measurable"
    assert verdict.eligible_for_layer4 is False


def test_frozen_thresholds_are_pinned():
    config = ConsistencyConfig()
    assert config.path_quantile == 0.05
    assert config.vol_match_rel_tolerance == 0.5
    assert config.min_matched_windows == 20
    assert config.min_forward_events == 3
    assert config.cost_rel_tolerance == 0.5
    assert config.funding_tband_sigma == 2.5
    assert config.frequency_rel_tolerance == 0.5
    assert config.hold_rel_tolerance == 0.5


def test_funding_tband_does_not_fire_on_sampling_noise():
    """回测 σ 大、前瞻窗短：相对带会开火，t 带应放行（校准的那条机理）。"""
    rng = np.random.default_rng(0)
    backtest = _events(80, funding=0.0015)
    for row, noise in zip(backtest, rng.normal(0.0, 0.005, len(backtest))):
        row["funding_margin_ret"] = float(row["funding_margin_ret"] + noise)
    forward = _events(5, funding=0.0015, start=FORWARD_START)
    for row, noise in zip(forward, rng.normal(0.0, 0.005, len(forward))):
        row["funding_margin_ret"] = float(row["funding_margin_ret"] + noise)
    out = check_cost_reconciliation(backtest, forward, config=ConsistencyConfig())
    assert out.passed
    assert out.detail["funding_margin_ret"]["band"] == "tband"


def test_audit_dict_declares_gate_semantics_and_blocks_promotion():
    doc = verdict_to_audit_dict(_judge(_forward_events()))
    assert doc["kind"] == "v2_layer3_consistency_verdict"
    assert "NOT a significance test" in doc["gate_semantics"]
    assert doc["eligible_for_holdout"] is False
    assert doc["eligible_for_promotion"] is False
    assert len(doc["checks"]) == 3
