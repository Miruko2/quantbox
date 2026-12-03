"""AccountRiskGuard 单元/property/故障注入测试（R2.1-B，5.15.3）。

覆盖：边界值、九道硬门、并发原子预留、commit/release 生命周期、日界切换、
连续止损冷却、进程重启重建、NaN/未知/过期状态 fail-closed、reduceOnly 放行。
"""
from __future__ import annotations

import random
from datetime import datetime, timedelta, timezone

import pytest

from quantbox.risk.account_guard import (
    AccountRiskError,
    AccountRiskGuard,
    AccountState,
)
from quantbox.risk.risk_budget import RiskBudgetConfig
from quantbox.risk.stop_plan import STOP_PLAN_VERSION, StopPlan


# 用真实"现在"，使默认时间戳新鲜（避免被状态时效 fail-closed 误伤）；
# 所有相对偏移（过期/未来/跨日）都相对它计算。
NOW = datetime.now(timezone.utc)
_TS = NOW.isoformat()


def _raw_plan(*, symbol="BTC/USDT", side=1, margin=1000.0, notional=20000.0,
              planned_loss=200.0, client_id=None, version=STOP_PLAN_VERSION) -> StopPlan:
    """直接构造 StopPlan（crafted 数值），把 guard 的门算术与 build_stop_plan 解耦测试。"""
    cid = client_id or f"qs{symbol.replace('/', '')}{'L' if side == 1 else 'S'}"
    return StopPlan(
        version=version, symbol=symbol, inst_id=f"{symbol.replace('/', '-')}-SWAP",
        side=side, entry_intent_price=30000.0, leverage=20, risk_budget_pct=0.0025,
        notional=notional, margin=margin, planned_loss=planned_loss,
        qty_base=0.1, qty_contracts=10.0, natural_stop_distance=0.015,
        natural_stop_source="sig", stop_price=29550.0, trigger_price_type="last",
        est_liq_price=28600.0, est_liq_distance=0.046, mark_liq_distance=0.046,
        liq_stop_buffer=0.031,
        basket_id="", sync_exit_members=(), max_exit_latency_ms=5000,
        config_hash="c", protocol_hash="p", data_fingerprint="fp", spec_hash="s",
        client_id=cid,
    )


def _state(equity=100_000.0, **over) -> AccountState:
    base = dict(equity=equity, available_usdt=equity, used_margin=0.0,
                gross_notional=0.0, data_ts=_TS)
    base.update(over)
    return AccountState(**base)


def _guard(cfg=None, *, state=None, now=NOW) -> AccountRiskGuard:
    g = AccountRiskGuard(cfg)
    g.rebuild_reservations([])  # 模拟启动重建完成
    g.sync_account(state or _state(), now=now)
    return g


# ---------------------------------------------------------------------------
# fail-closed 前置
# ---------------------------------------------------------------------------


def test_rebuild_required_blocks_until_rebuilt():
    g = AccountRiskGuard()
    g.sync_account(_state(), now=NOW)
    assert g.rebuild_required is True
    d = g.reserve_basket("b1", [_raw_plan()], now=NOW)
    assert not d.allow and "重建" in d.reason
    g.rebuild_reservations([])
    assert g.reserve_basket("b1", [_raw_plan()], now=NOW).allow


def test_no_state_fail_closed():
    g = AccountRiskGuard()
    g.rebuild_reservations([])
    d = g.reserve_basket("b1", [_raw_plan()], now=NOW)
    assert not d.allow and "状态未知" in d.reason


def test_stale_state_fail_closed():
    g = _guard(state=_state(data_ts=(NOW - timedelta(seconds=600)).isoformat()))
    d = g.reserve_basket("b1", [_raw_plan()], now=NOW)
    assert not d.allow and "过期" in d.reason


def test_future_timestamp_fail_closed():
    g = _guard(state=_state(data_ts=(NOW + timedelta(seconds=600)).isoformat()))
    d = g.reserve_basket("b1", [_raw_plan()], now=NOW)
    assert not d.allow and "未来" in d.reason


def test_missing_data_ts_fail_closed():
    g = _guard(state=_state(data_ts=""))
    d = g.reserve_basket("b1", [_raw_plan()], now=NOW)
    assert not d.allow and "data_ts" in d.reason


@pytest.mark.parametrize("field,val", [
    ("equity", float("nan")),
    ("equity", -1.0),
    ("equity", 0.0),
    ("used_margin", float("inf")),
    ("gross_notional", -5.0),
    ("realized_daily_loss", float("nan")),
])
def test_nan_or_bad_state_rejected(field, val):
    with pytest.raises(AccountRiskError):
        _guard(state=_state(**{field: val}))


def test_bad_direction_key_rejected():
    with pytest.raises(AccountRiskError):
        _guard(state=_state(per_direction_margin={0: 100.0}))


# ---------------------------------------------------------------------------
# 基本放行 + 入参校验
# ---------------------------------------------------------------------------


def test_basic_single_reserve_allows():
    g = _guard()
    d = g.reserve_single(_raw_plan())
    assert d.allow and d.reserved_margin == pytest.approx(1000.0)
    assert g.has_reservation(d.basket_id)


def test_empty_plans_denied():
    g = _guard()
    assert not g.reserve_basket("b1", [], now=NOW).allow


def test_duplicate_basket_denied():
    g = _guard()
    assert g.reserve_basket("b1", [_raw_plan()], now=NOW).allow
    d = g.reserve_basket("b1", [_raw_plan(symbol="ETH/USDT")], now=NOW)
    assert not d.allow and "已存在" in d.reason


def test_stale_plan_version_denied():
    g = _guard()
    d = g.reserve_basket("b1", [_raw_plan(version=1)], now=NOW)
    assert not d.allow and "stale" in d.reason.lower()


# ---------------------------------------------------------------------------
# 九道硬门
# ---------------------------------------------------------------------------


def test_gate1_single_leg_risk_budget():
    # 计划亏损 250 / 权益 50000 = 0.5% > 单腿 0.25%
    g = _guard(state=_state(equity=50_000.0))
    d = g.reserve_basket("b1", [_raw_plan(planned_loss=250.0)], now=NOW)
    assert not d.allow and "单腿" in d.reason


def test_gate2_single_basket_risk_budget():
    # 两腿各 200 (单腿 ok)，合计 400... 需超篮子 1% -> 用 6 腿 各 200 = 1200 > 1000
    g = _guard()
    plans = [_raw_plan(symbol=f"C{i}/USDT", planned_loss=200.0, margin=100.0, notional=1000.0,
                       client_id=f"c{i}") for i in range(6)]
    d = g.reserve_basket("b1", plans, now=NOW)
    assert not d.allow and "单篮" in d.reason


def test_gate3_per_symbol_margin_cap():
    # 单币保证金 11000 / 100000 = 11% > 10%
    g = _guard()
    d = g.reserve_basket("b1", [_raw_plan(margin=11000.0, notional=50000.0, planned_loss=200.0)], now=NOW)
    assert not d.allow and "单币" in d.reason


def test_gate4_same_direction_margin_cap():
    # 两个不同币同方向各 8000 -> 单币 ok，同方向 16000 > 15%
    g = _guard()
    plans = [
        _raw_plan(symbol="BTC/USDT", side=1, margin=8000.0, notional=40000.0, planned_loss=100.0, client_id="a"),
        _raw_plan(symbol="ETH/USDT", side=1, margin=8000.0, notional=40000.0, planned_loss=100.0, client_id="b"),
    ]
    d = g.reserve_basket("b1", plans, now=NOW)
    assert not d.allow and "同方向" in d.reason


def test_gate5_cluster_margin_cap():
    # 自定义簇上限 10% < 同方向 15%，同簇两币各 6000 -> 簇 12000 > 10000，同方向 12000 <= 15000
    cfg = RiskBudgetConfig(max_cluster_margin_pct=0.10)
    g = _guard(cfg)
    plans = [
        _raw_plan(symbol="SOL/USDT", side=1, margin=6000.0, notional=30000.0, planned_loss=100.0, client_id="a"),
        _raw_plan(symbol="AVAX/USDT", side=1, margin=6000.0, notional=30000.0, planned_loss=100.0, client_id="b"),
    ]
    d = g.reserve_basket("b1", plans, clusters={"SOL/USDT": "L1", "AVAX/USDT": "L1"}, now=NOW)
    assert not d.allow and "簇" in d.reason


def test_gate6_total_margin_cap():
    # 单笔 margin 21000 / 100000 = 21% > 20%（但 <10% 单币? 21%>10% 会先触发单币）
    # 用两币不同方向各 11000：单币 11%>10% 会先触发单币。为单独测总保证金，用多腿低单币。
    cfg = RiskBudgetConfig()
    g = _guard(cfg)
    # 3 币不同（solo 簇），margin 各 7000：单币 7%<10%，同方向? 都不同方向分布避免 15%
    plans = [
        _raw_plan(symbol="A/USDT", side=1, margin=7000.0, notional=10000.0, planned_loss=100.0, client_id="a"),
        _raw_plan(symbol="B/USDT", side=-1, margin=7000.0, notional=10000.0, planned_loss=100.0, client_id="b"),
        _raw_plan(symbol="C/USDT", side=1, margin=7000.0, notional=10000.0, planned_loss=100.0, client_id="c"),
    ]
    # 同方向: side1 = A+C = 14000 <=15000 ok; side-1=7000 ok; 单币各7000<=10000 ok
    # 总 = 21000 > 20000 -> 总保证金门
    d = g.reserve_basket("b1", plans, now=NOW)
    assert not d.allow and "总保证金" in d.reason


def test_gate7_gross_notional_cap():
    # gross 名义 250000 / 100000 = 2.5x > 2x（margin 小以避开保证金门）
    g = _guard()
    d = g.reserve_basket("b1", [_raw_plan(margin=1000.0, notional=250000.0, planned_loss=100.0)], now=NOW)
    assert not d.allow and "gross" in d.reason


def test_gate8_daily_loss_blocks_new_opens():
    # 当日已实现亏损 2% -> 拒绝新开仓
    g = _guard(state=_state(realized_daily_loss=2000.0))
    d = g.reserve_single(_raw_plan())
    assert not d.allow and "当日亏损" in d.reason


def test_gate8_daily_loss_includes_unrealized():
    g = _guard(state=_state(realized_daily_loss=1000.0, unrealized_loss=1100.0))
    d = g.reserve_single(_raw_plan())
    assert not d.allow and "当日亏损" in d.reason


def test_gate9_consecutive_stops_pause():
    g = _guard()
    for _ in range(3):
        g.record_protective_stop()
    assert g.paused_by_consecutive_stops
    d = g.reserve_single(_raw_plan())
    assert not d.allow and "连续" in d.reason


def test_consecutive_stops_reset_on_profit_and_manual():
    g = _guard()
    g.record_protective_stop()
    g.record_protective_stop()
    g.record_profit_exit()
    assert g.consecutive_stops == 0
    g.record_protective_stop()
    g.reset_cooldown()
    assert g.consecutive_stops == 0


def test_runtime_day_and_cooldown_state_roundtrip():
    g = _guard()
    g.record_protective_stop()
    g.record_protective_stop()
    payload = g.export_runtime_state()

    restored = AccountRiskGuard()
    restored.restore_runtime_state(payload)
    restored.rebuild_reservations([])
    restored.sync_account(_state(), now=NOW)

    assert restored.consecutive_stops == 2
    assert restored.export_runtime_state()["day"] == NOW.date().isoformat()


@pytest.mark.parametrize("payload", [
    {"day": "not-a-day", "day_start_equity": 100_000, "consecutive_stops": 0},
    {"day": NOW.date().isoformat(), "day_start_equity": float("nan"), "consecutive_stops": 0},
    {"day": NOW.date().isoformat(), "day_start_equity": 100_000, "consecutive_stops": -1},
])
def test_invalid_runtime_state_fails_closed(payload):
    with pytest.raises(AccountRiskError):
        AccountRiskGuard().restore_runtime_state(payload)


# ---------------------------------------------------------------------------
# 日界切换
# ---------------------------------------------------------------------------


def test_day_rollover_resets_consecutive_and_day_start_equity():
    g = _guard()
    for _ in range(3):
        g.record_protective_stop()
    assert g.paused_by_consecutive_stops
    # 跨到下一 UTC 日
    day2 = NOW + timedelta(days=1)
    g.sync_account(_state(data_ts=day2.isoformat()), now=day2)
    assert g.consecutive_stops == 0
    assert g.reserve_single(_raw_plan(), now=day2).allow


def test_daily_loss_uses_day_start_equity_not_current():
    # 日初 100000，当日已亏 2000 (2%) -> 拒绝，即使当前权益仍高
    g = _guard(state=_state(equity=100_000.0))
    day_state = _state(equity=100_000.0, realized_daily_loss=2000.0)
    g.sync_account(day_state, now=NOW)
    assert not g.reserve_single(_raw_plan()).allow


# ---------------------------------------------------------------------------
# 并发原子预留 + commit/release
# ---------------------------------------------------------------------------


def _two_leg_basket(prefix, side):
    # 每篮 2 币各 6000（单币<10%，同方向 12000<15%），篮子 margin 12000。
    return [
        _raw_plan(symbol=f"{prefix}1/USDT", side=side, margin=6000.0, notional=20000.0,
                  planned_loss=100.0, client_id=f"{prefix}1"),
        _raw_plan(symbol=f"{prefix}2/USDT", side=side, margin=6000.0, notional=20000.0,
                  planned_loss=100.0, client_id=f"{prefix}2"),
    ]


def test_concurrent_reservations_are_atomic():
    # 两个篮子各 margin 12000（不同方向避开同方向门），单独看都 <=20%，
    # 但合计 24000 > 20% 总上限 -> 第二个必须被拒（原子预留）。
    g = _guard()
    b1 = g.reserve_basket("b1", _two_leg_basket("A", 1), now=NOW)
    assert b1.allow
    b2 = g.reserve_basket("b2", _two_leg_basket("B", -1), now=NOW)
    assert not b2.allow and "总保证金" in b2.reason


def test_release_frees_budget_for_next_basket():
    g = _guard()
    g.reserve_basket("b1", _two_leg_basket("A", 1), now=NOW)
    assert not g.reserve_basket("b2", _two_leg_basket("B", -1), now=NOW).allow
    g.release("b1")
    assert g.reserve_basket("b2", _two_leg_basket("B", -1), now=NOW).allow


def test_commit_then_release_lifecycle():
    g = _guard()
    d = g.reserve_single(_raw_plan())
    assert d.allow
    g.commit(d.basket_id)
    assert g._reservations[d.basket_id].committed is True
    g.release(d.basket_id)
    assert not g.has_reservation(d.basket_id)


def test_commit_unknown_raises():
    g = _guard()
    with pytest.raises(AccountRiskError):
        g.commit("nope")


def test_release_unknown_is_idempotent():
    g = _guard()
    g.release("nope")  # 不抛


# ---------------------------------------------------------------------------
# 进程重启重建
# ---------------------------------------------------------------------------


def test_rebuild_none_stays_fail_closed():
    g = AccountRiskGuard()
    g.sync_account(_state(), now=NOW)
    g.mark_rebuild_required()
    g.rebuild_reservations(None)  # 重建失败
    assert g.rebuild_required is True
    assert not g.reserve_single(_raw_plan()).allow


def test_mark_rebuild_clears_reservations():
    g = _guard()
    g.reserve_single(_raw_plan())
    g.mark_rebuild_required()
    assert g.active_reservation_ids() == []
    assert g.rebuild_required is True


# ---------------------------------------------------------------------------
# reduceOnly 永远放行
# ---------------------------------------------------------------------------


def test_reduce_only_always_allowed_even_when_paused():
    g = _guard(state=_state(realized_daily_loss=5000.0))  # 已超日亏损
    for _ in range(5):
        g.record_protective_stop()
    assert AccountRiskGuard.allow_reduce_only().allow


# ---------------------------------------------------------------------------
# property / fuzz：预留合计从不超过账户上限
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(60))
def test_fuzz_accepted_reservations_never_exceed_caps(seed):
    rng = random.Random(seed)
    cfg = RiskBudgetConfig()
    eq = 100_000.0
    g = _guard(state=_state(equity=eq))
    accepted_margin = 0.0
    accepted_gross = 0.0
    for i in range(rng.randint(1, 12)):
        margin = rng.uniform(500, 6000)
        notional = rng.uniform(margin, 60000)
        planned_loss = rng.uniform(10, 240)  # 单腿 <=0.25%
        side = rng.choice([1, -1])
        plan = _raw_plan(symbol=f"S{i}/USDT", side=side, margin=margin,
                         notional=notional, planned_loss=planned_loss, client_id=f"c{i}")
        d = g.reserve_basket(f"b{i}", [plan], clusters={f"S{i}/USDT": f"cl{i}"}, now=NOW)
        if d.allow:
            accepted_margin += margin
            accepted_gross += notional
    # 所有已接受预留合计不超过账户硬上限
    assert accepted_margin <= eq * cfg.max_total_margin_pct + 1e-6
    assert accepted_gross <= eq * cfg.max_account_gross_notional_mult + 1e-6
