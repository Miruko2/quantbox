"""离线单元测试：通用组合风控、逆波动率定仓、相关 Beta 限额与自适应退出引擎。"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from quantbox.risk.portfolio_overlay import (
    CandidateEntry,
    MacroBlackoutWindow,
    OverlayConfigError,
    PortfolioOverlayConfig,
    PortfolioOverlayState,
    compute_inverse_vol_margin,
    evaluate_adaptive_exit,
    select_and_size_entries,
)


def _utc(year: int, month: int, day: int, hour: int = 0) -> datetime:
    return datetime(year, month, day, hour, 0, tzinfo=timezone.utc)


def test_config_rejects_contradictory_concurrency_and_margin_cap():
    # 复现 RISK_LAYER_V1_PREREG_DRAFT §3.2 矛盾：min_margin=0.01, max_concurrent=12 -> 12% > 10%
    with pytest.raises(OverlayConfigError, match="约束自相矛盾"):
        PortfolioOverlayConfig(
            base_margin_pct=0.02,
            min_scale=0.5,
            max_concurrent_positions=12,
            max_same_direction_positions=12,
            max_cluster_positions=4,
            max_total_margin_pct=0.10,
        )


def test_inverse_vol_sizing_respects_caps():
    cfg = PortfolioOverlayConfig(base_margin_pct=0.015, min_scale=0.5, max_scale=1.5)
    m_low, s_low = compute_inverse_vol_margin(10_000.0, asset_vol=0.01, median_vol=0.04, cfg=cfg)
    assert s_low == pytest.approx(1.5)
    assert m_low == pytest.approx(225.0)

    m_high, s_high = compute_inverse_vol_margin(10_000.0, asset_vol=0.20, median_vol=0.04, cfg=cfg)
    assert s_high == pytest.approx(0.5)
    assert m_high == pytest.approx(75.0)


def test_simultaneous_fire_ranks_by_strength_and_enforces_corr_and_direction_caps():
    cfg = PortfolioOverlayConfig(
        leverage=2.0,
        base_margin_pct=0.015,
        max_concurrent_positions=6,
        max_same_direction_positions=4,
        max_cluster_positions=2,
        max_total_margin_pct=0.15,
        corr_threshold=0.80,
    )
    state = PortfolioOverlayState(equity=10_000.0)
    ts = _utc(2026, 8, 23, 12)
    # 5 个高相关山寨币同 bar 一起触发做多
    cands = [
        CandidateEntry("SOL", 1, 0.95, 0.03, ts),
        CandidateEntry("ARB", 1, 0.92, 0.03, ts),
        CandidateEntry("SUI", 1, 0.88, 0.03, ts),
        CandidateEntry("AVAX", 1, 0.80, 0.03, ts),
        CandidateEntry("BTC", 1, 0.70, 0.02, ts),  # 与山寨相关性低，不在同一簇
    ]
    corr = {
        ("SOL", "ARB"): 0.88,
        ("SOL", "SUI"): 0.85,
        ("SOL", "AVAX"): 0.84,
        ("ARB", "SUI"): 0.86,
        ("ARB", "AVAX"): 0.82,
        ("SUI", "AVAX"): 0.83,
    }
    accepted, skipped = select_and_size_entries(
        cands, state, cfg, median_vol=0.03, corr_matrix=corr
    )
    acc_syms = [a.symbol for a in accepted]
    # SOL、ARB 按强度优先入场（簇满 2 笔）；SUI、AVAX 被相关簇拦下；低相关的 BTC 仍获准入场
    assert acc_syms == ["SOL", "ARB", "BTC"]
    skip_map = {s.symbol: s.gate for s in skipped}
    assert skip_map == {"SUI": "correlation_cluster_cap", "AVAX": "correlation_cluster_cap"}


def test_macro_blackout_and_daily_weekly_loss_halts():
    cfg = PortfolioOverlayConfig(
        daily_loss_limit_pct=0.015,
        weekly_loss_limit_pct=0.04,
    )
    state = PortfolioOverlayState(equity=10_000.0)
    fomc = MacroBlackoutWindow("FOMC", _utc(2026, 9, 16, 17), _utc(2026, 9, 16, 20))

    # 1. 处于 FOMC 停手窗 -> 拦截
    acc, sk = select_and_size_entries(
        [CandidateEntry("BTC", 1, 1.0, 0.02, _utc(2026, 9, 16, 18))],
        state, cfg, median_vol=0.02, blackout_windows=[fomc],
    )
    assert not acc and sk[0].gate == "macro_blackout"

    # 2. 日亏达到 -1.5% -> 当日拦截，次日 UTC 自动恢复
    state.record_realized_pnl(-160.0, _utc(2026, 9, 17, 10), cfg)
    acc2, sk2 = select_and_size_entries(
        [CandidateEntry("BTC", 1, 1.0, 0.02, _utc(2026, 9, 17, 12))],
        state, cfg, median_vol=0.02,
    )
    assert not acc2 and sk2[0].gate == "daily_loss_halt"

    acc3, _ = select_and_size_entries(
        [CandidateEntry("BTC", 1, 1.0, 0.02, _utc(2026, 9, 18, 1))],
        state, cfg, median_vol=0.02,
    )
    assert len(acc3) == 1

    # 3. 周亏达到 -4% -> 锁死，哪怕跨周也不自动恢复，直到人工 reset_weekly_halt()
    state.open_positions.clear()
    state.record_realized_pnl(-300.0, _utc(2026, 9, 18, 5), cfg)
    assert state.weekly_halt_locked is True
    next_week = _utc(2026, 9, 18, 5) + timedelta(days=5)
    acc4, sk4 = select_and_size_entries(
        [CandidateEntry("ETH", 1, 1.0, 0.02, next_week)],
        state, cfg, median_vol=0.02,
    )
    assert not acc4 and sk4[0].gate == "weekly_loss_halt"

    state.reset_weekly_halt()
    acc5, _ = select_and_size_entries(
        [CandidateEntry("ETH", 1, 1.0, 0.02, next_week)],
        state, cfg, median_vol=0.02,
    )
    assert len(acc5) == 1


def test_adaptive_exit_catastrophe_stop_saves_liquidation_and_trailing_locks_gain():
    cfg_5x = PortfolioOverlayConfig(
        leverage=5.0,
        enable_catastrophe_stop=True,
        catastrophe_stop_liq_fraction=0.75,  # stop ~14.625% < liq 19.5%
    )
    # 场景 A：插针跌 -16%（触发硬止损，未触及 -19.5% 强平）
    bars_stop = [
        {"open": 100.0, "high": 101.0, "low": 84.0, "close": 86.0},
        {"open": 86.0, "high": 87.0, "low": 75.0, "close": 78.0},
    ]
    res_stop = evaluate_adaptive_exit(entry_price=100.0, side=1, bars=bars_stop, cfg=cfg_5x)
    assert res_stop.exit_reason == "catastrophe_stop"
    assert res_stop.liquidated is False
    assert res_stop.net_margin_ret > -0.80  # 救回强平，未归零

    # 场景 B：波动率追踪止盈，盈利突破 2*ATR 后在回撤 1*ATR 处锁盈离场
    cfg_trail = PortfolioOverlayConfig(
        leverage=2.0,
        enable_catastrophe_stop=True,
        enable_trailing_take_profit=True,
        trail_activate_atr_mult=2.0,
        trail_distance_atr_mult=1.0,
    )
    bars_trail = [
        {"open": 100.0, "high": 106.0, "low": 99.5, "close": 105.0},   # +5% >= 4% 激活，次 bar 止盈位 105*0.98=102.9
        {"open": 105.0, "high": 108.0, "low": 104.5, "close": 107.0},  # 抬高至 107*0.98=104.86
        {"open": 106.5, "high": 106.8, "low": 103.5, "close": 104.0},  # 跌破 104.86 锁盈离场
    ]
    res_trail = evaluate_adaptive_exit(
        entry_price=100.0, side=1, bars=bars_trail, cfg=cfg_trail, atr_pct=0.02
    )
    assert res_trail.exit_reason == "trailing_take_profit"
    assert res_trail.exit_bar_index == 2
    assert res_trail.gross_asset_ret > 0.04
    assert res_trail.net_margin_ret > 0.07
