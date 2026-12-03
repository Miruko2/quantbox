"""StopPlan + AccountRiskGuard 真正接入 runner 开仓路径的集成测试（R2.1-B/C）。

证明账户风控闸不是"只在测试里调用的纯函数"：futures 开仓在 broker.submit 之前
必须先经 authorize_open 拿到账户级 ALLOW 预留；无预留则被 _guarded_submit 拦下，
broker.submit 根本不会被调用。reduceOnly/平仓永远放行。
"""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pandas as pd
import pytest

from quantbox.core.models import Fill, Order, OrderSide, OrderStatus
from quantbox.risk.account_guard import AccountRiskGuard, AccountState
from quantbox.risk.liquidation import parse_position_tiers
from quantbox.risk.risk_budget import RiskBudgetConfig
from quantbox.risk.stop_plan import build_stop_plan, deterministic_client_id


_TIERS = parse_position_tiers([
    {"tier": "1", "minSz": "0", "maxSz": "100000", "mmr": "0.004", "imr": "0.01", "maxLever": "125"},
])


class _Pos:
    def __init__(self, qty=0.0, entry=0.0, margin=0.0):
        self.qty = qty
        self.entry = entry
        self.margin = margin

    def upnl(self, px):
        return 0.0


class _Portfolio:
    def __init__(self):
        self.positions: dict[str, _Pos] = {}


class _Ex:
    def fetch_ohlcv(self, *a, **k):
        return []


class _NativeStopLike:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _FakeFuturesBroker:
    """最小 futures broker：记录 submit / 原生止损调用，可控是否成交并更新持仓。"""

    is_futures = True
    SL_TRIGGER_PX_TYPE_DEFAULT = "last"

    def __init__(self, *, fill=True):
        self.exchange = _Ex()
        self.portfolio = _Portfolio()
        self._cash = 100_000.0
        self.submit_calls: list[Order] = []
        self._fill = fill
        self._native_stops: dict[str, _NativeStopLike] = {}
        self.market_symbols = {"BTC/USDT": "BTC/USDT:USDT"}
        self.stop_place_calls: list[dict] = []
        self.raise_on_place = False

    def cash(self):
        return self._cash

    def equity(self, prices):
        return self._cash

    def position_qty(self, symbol):
        pos = self.portfolio.positions.get(symbol)
        return pos.qty if pos else 0.0

    def stop_plan_inputs(self, symbol):
        return {
            "inst_id": f"{symbol.replace('/', '-')}-SWAP",
            "tiers": _TIERS,
            "ct_val": 0.01,
            "tick_sz": 0.1,
            "lot_sz": 0.001,
            "mark_price": 30000.0,
            "data_ts": datetime.now(timezone.utc).isoformat(),
            "spec_hash": "test-spec",
            "fees": 0.0005,
            "stressed_slippage": 0.001,
        }

    def submit(self, order, ref_price):
        self.submit_calls.append(order)
        if not self._fill:
            return None
        # 更新持仓（buy 加多、sell reduce）
        pos = self.portfolio.positions.setdefault(order.symbol, _Pos(entry=ref_price))
        signed = order.qty if order.side == OrderSide.BUY else -order.qty
        pos.qty += signed
        pos.entry = ref_price
        pos.margin = abs(pos.qty) * ref_price / 10.0
        return Fill(order_id=order.id, symbol=order.symbol, side=order.side,
                    qty=order.qty, price=ref_price, commission=0.0,
                    dt=datetime.now(timezone.utc),
                    realized_pnl=(0.0 if order.side == OrderSide.BUY else 1.0))

    def _to_contracts(self, symbol, qty_base):
        return qty_base * 100.0

    def place_stop_loss(self, symbol, qty_base, trigger_px, side=None, *,
                        trigger_px_type=None, algo_cl_ord_id=None):
        if self.raise_on_place:
            raise RuntimeError("模拟挂止损失败")
        self.stop_place_calls.append(dict(symbol=symbol, qty_base=qty_base,
                                          trigger_px=trigger_px, trigger_px_type=trigger_px_type,
                                          algo_cl_ord_id=algo_cl_ord_id))
        pos = self.portfolio.positions.get(symbol)
        stop = _NativeStopLike(
            algo_id="algo-" + (algo_cl_ord_id or "x")[-6:],
            algo_cl_ord_id=algo_cl_ord_id or "auto",
            symbol=symbol, side="sell" if (pos and pos.qty > 0) else "buy",
            trigger_px=trigger_px, trigger_px_type=trigger_px_type or self.SL_TRIGGER_PX_TYPE_DEFAULT,
            qty_contracts=self._to_contracts(symbol, qty_base),
        )
        self._native_stops[symbol] = stop
        return stop

    def reconcile_native_stops(self, symbols):  # pragma: no cover - not exercised here
        raise NotImplementedError

    def amend_stop_loss(self, stop, *, new_trigger_px=None, new_qty_base=None):
        if new_trigger_px is not None:
            stop.trigger_px = new_trigger_px
        if new_qty_base is not None:
            stop.qty_contracts = self._to_contracts(stop.symbol, new_qty_base)

    def cancel_stop_loss(self, stop):
        self._native_stops.pop(stop.symbol, None)


class _Strategy:
    warmup_bars = 0

    def on_bar(self, ctx, bars):
        pass


def _runner(broker, tmp_path, guard, symbols=None):
    from quantbox.live.runner import LiveRunner

    symbols = list(symbols or ["BTC/USDT"])
    runner = LiveRunner(
        symbols, _Strategy(), broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=10,
        data_symbols={symbol: f"{symbol}:USDT" for symbol in symbols},
        account_guard=guard,
    )
    idx = pd.to_datetime(["2026-07-12T00:00:00Z"])
    for symbol in symbols:
        runner._history[symbol] = pd.DataFrame(
            {"open": [30000.0], "high": [30010.0], "low": [29990.0],
             "close": [30000.0], "volume": [1.0]}, index=idx)
    return runner


def _fresh_state():
    return AccountState(
        equity=100_000.0, available_usdt=100_000.0, used_margin=0.0,
        gross_notional=0.0, data_ts=datetime.now(timezone.utc).isoformat())


def _plan(*, side=1, symbol="BTC/USDT", basket_id=""):
    return build_stop_plan(
        symbol=symbol, inst_id=f"{symbol.replace('/', '-')}-SWAP", side=side,
        entry_intent_price=30000.0, leverage=10,
        natural_stop_distance=0.03, natural_stop_source="signal:test",
        tiers=_TIERS, ct_val=0.01, tick_sz=0.1, lot_sz=0.001, equity=100_000.0,
        risk_config=RiskBudgetConfig(), risk_budget_pct=0.0025,
        stressed_slippage=0.001, fees=0.0005, mark_price=30000.0,
        data_ts=datetime.now(timezone.utc).isoformat(),
        config_hash="c", protocol_hash="p", data_fingerprint="fp", spec_hash="s",
        client_id=deterministic_client_id("fam", symbol, "1m", "2026-07-12", "open"),
        basket_id=basket_id,
    )


def test_open_without_reservation_is_blocked_before_broker(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker()
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())

    # 未 authorize_open -> 开仓被账户风控闸拦下，broker.submit 不被调用
    runner.buy("BTC/USDT", 0.1, note="open")
    assert broker.submit_calls == []


def test_open_with_reservation_passes_and_commits(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())

    plan = _plan()
    assert runner.authorize_open(plan) is True
    assert guard.has_reservation(plan.client_id)

    runner.buy("BTC/USDT", plan.qty_base, note="open")
    # 通过风控闸 -> broker.submit 被调用
    assert len(broker.submit_calls) == 1
    # 成交后预留被 commit（仍在册，标 committed），authorization 映射已消费
    assert guard._reservations[plan.client_id].committed is True
    assert runner._authorized_reservations.get("BTC/USDT") is None


def test_long_authorization_cannot_be_consumed_by_sell_order(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())

    plan = _plan(side=1)
    assert runner.authorize_open(plan) is True
    runner.sell("BTC/USDT", plan.qty_base, note="opposite-open")

    assert broker.submit_calls == []
    assert runner._authorized_reservations.get("BTC/USDT") is None
    assert not guard.has_reservation(plan.client_id)
    assert "BTC/USDT" not in runner._active_plans


def test_open_with_natural_stop_builds_and_consumes_stop_plan(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())

    order = runner.open_with_natural_stop(
        "BTC/USDT",
        1,
        29100.0,
        "signal:test-natural-stop",
        note="risk-managed-open",
        cluster="majors",
    )

    assert order is not None
    assert len(broker.submit_calls) == 1
    plan = runner._active_plans["BTC/USDT"]
    assert plan.side == 1
    assert plan.natural_stop_source == "signal:test-natural-stop"
    assert plan.planned_loss <= 100_000.0 * guard.cfg.risk_per_leg_pct + 1e-9
    assert runner._state.risk_clusters["BTC/USDT"] == "majors"


def test_open_with_natural_stop_rejects_unsafe_leverage_before_submit(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)  # 10x
    runner.sync_account_guard(_fresh_state())

    order = runner.open_with_natural_stop(
        "BTC/USDT",
        1,
        28500.0,  # 5% natural stop only supports 6x, not 10x
        "signal:too-wide-for-10x",
        note="unsafe-open",
    )

    assert order is None
    assert broker.submit_calls == []
    assert runner._authorized_reservations == {}


def test_stop_plan_identity_restores_across_runner_restart(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = replace(_plan(), config_hash=runner._state.config_hash)
    assert runner.authorize_open(plan)
    runner.buy("BTC/USDT", plan.qty_base, note="open")

    restored_guard = AccountRiskGuard()
    restored = _runner(broker, tmp_path, restored_guard)

    restored_plan = restored._active_plans["BTC/USDT"]
    assert restored_plan.plan_hash() == plan.plan_hash()
    assert restored._managed_stop_ident("BTC/USDT") == (
        plan.client_id,
        plan.trigger_price_type,
        plan.plan_hash(),
    )
    assert restored._stop_target["BTC/USDT"] == pytest.approx(plan.stop_price)


def test_short_authorization_cannot_be_consumed_by_buy_order(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())

    plan = _plan(side=-1)
    assert runner.authorize_open(plan) is True
    runner.buy("BTC/USDT", plan.qty_base, note="opposite-open")

    assert broker.submit_calls == []
    assert runner._authorized_reservations.get("BTC/USDT") is None
    assert not guard.has_reservation(plan.client_id)


def test_authorize_open_trigger_mismatch_is_atomic(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = replace(_plan(), trigger_price_type="mark")

    with pytest.raises(ValueError, match="触发价类型"):
        runner.authorize_open(plan)

    assert runner._authorized_reservations == {}
    assert guard.active_reservation_ids() == []
    assert "BTC/USDT" not in runner._active_plans
    assert "BTC/USDT" not in runner._stop_target


def test_order_qty_above_authorized_plan_is_blocked_before_submit(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = _plan()
    assert runner.authorize_open(plan) is True

    runner.buy("BTC/USDT", plan.qty_base * 1.01, note="oversized-open")

    assert broker.submit_calls == []
    assert not guard.has_reservation(plan.client_id)


def test_broker_submit_error_keeps_budget_but_removes_usable_authorization(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = _plan()
    assert runner.authorize_open(plan) is True

    def unknown_submit(_order, _ref_price):
        raise RuntimeError("unknown exchange outcome")

    broker.submit = unknown_submit
    with pytest.raises(RuntimeError, match="unknown exchange outcome"):
        runner.buy("BTC/USDT", plan.qty_base, note="open")

    # 未知结果不能释放风险预算，也不能留下可重复消费的授权。
    assert guard.has_reservation(plan.client_id)
    assert runner._authorized_reservations == {}
    assert runner._native_stop_fail_closed is True


def test_fill_side_mismatch_flattens_and_fail_closed(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = _plan(side=1)
    assert runner.authorize_open(plan) is True
    original_submit = broker.submit

    def wrong_side_fill(order, ref_price):
        fill = original_submit(order, ref_price)
        if not order.reduce_only:
            fill.side = OrderSide.SELL
        return fill

    broker.submit = wrong_side_fill
    runner.buy("BTC/USDT", plan.qty_base, note="open")

    assert runner._native_stop_fail_closed is True
    assert any(order.reduce_only for order in broker.submit_calls)


def test_realized_daily_loss_cluster_and_stop_counter_are_live_and_persisted(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = _plan()
    assert runner.authorize_open(plan, cluster="majors") is True
    runner.buy("BTC/USDT", plan.qty_base, note="open")

    open_state = runner._build_account_state()
    assert open_state.per_cluster_margin == {"majors": pytest.approx(
        broker.portfolio.positions["BTC/USDT"].margin
    )}

    original_submit = broker.submit

    def losing_stop_fill(order, ref_price):
        fill = original_submit(order, ref_price)
        if order.reduce_only:
            fill.realized_pnl = -125.0
        return fill

    broker.submit = losing_stop_fill
    runner.close_position("BTC/USDT", note="保护止损@29100")

    assert guard.consecutive_stops == 1
    assert runner._state.account_risk_state["local_realized_pnl"] == pytest.approx(-125.0)
    assert runner._build_account_state().realized_daily_loss == pytest.approx(125.0)
    assert "BTC/USDT" not in runner._state.risk_clusters

    restored_guard = AccountRiskGuard()
    restored_runner = _runner(_FakeFuturesBroker(fill=True), tmp_path, restored_guard)
    assert restored_guard.consecutive_stops == 1
    assert restored_runner._state.account_risk_state["consecutive_stops"] == 1


def test_broker_daily_realized_pnl_is_authoritative(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    broker.realized_pnl_today = lambda *, now: -2100.0
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())

    state = runner._build_account_state()

    assert state.realized_daily_loss == pytest.approx(2100.0)


def test_restart_with_unresolved_intent_stays_fail_closed(tmp_path):
    from quantbox.live.state import OrderIntent, save_state

    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner._state.order_intents["pending-1"] = OrderIntent(
        cl_ord_id="pending-1",
        symbol="BTC/USDT",
        side="buy",
        qty=0.1,
        action="open",
        closed_bar_ts="2026-07-12T00:00:00",
        status="pending",
    )
    save_state(runner._state_path, runner._state)

    restarted_guard = AccountRiskGuard()
    restarted = _runner(_FakeFuturesBroker(fill=True), tmp_path, restarted_guard)
    with pytest.raises(RuntimeError, match="未决开仓意图"):
        restarted.sync_account_guard(restarted._build_account_state())
    assert restarted_guard.rebuild_required is True


def test_runtime_basket_commits_only_after_all_legs_fill(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard, symbols=["BTC/USDT", "ETH/USDT"])
    runner.sync_account_guard(_fresh_state())
    plans = [
        _plan(symbol="BTC/USDT", basket_id="pair-1"),
        _plan(symbol="ETH/USDT", side=-1, basket_id="pair-1"),
    ]
    assert runner.authorize_basket(
        plans,
        clusters={"BTC/USDT": "majors", "ETH/USDT": "majors"},
    )

    runner.buy("BTC/USDT", plans[0].qty_base, note="pair-open-a")
    assert guard._reservations["pair-1"].committed is False
    assert runner._basket_authorizations["pair-1"].pending == {"ETH/USDT"}

    runner.sell("ETH/USDT", plans[1].qty_base, note="pair-open-b")
    assert guard._reservations["pair-1"].committed is True
    assert "pair-1" not in runner._basket_authorizations
    assert runner._state.risk_clusters == {
        "BTC/USDT": "majors",
        "ETH/USDT": "majors",
    }


def test_runtime_basket_second_leg_reject_flattens_first_leg(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard, symbols=["BTC/USDT", "ETH/USDT"])
    runner.sync_account_guard(_fresh_state())
    plans = [
        _plan(symbol="BTC/USDT", basket_id="pair-reject"),
        _plan(symbol="ETH/USDT", side=-1, basket_id="pair-reject"),
    ]
    assert runner.authorize_basket(plans)
    original_submit = broker.submit

    def reject_eth(order, ref_price):
        if order.symbol == "ETH/USDT" and not order.reduce_only:
            broker.submit_calls.append(order)
            order.status = OrderStatus.REJECTED
            return None
        return original_submit(order, ref_price)

    broker.submit = reject_eth
    runner.buy("BTC/USDT", plans[0].qty_base, note="pair-open-a")
    runner.sell("ETH/USDT", plans[1].qty_base, note="pair-open-b")

    assert broker.position_qty("BTC/USDT") == pytest.approx(0.0)
    assert not guard.has_reservation("pair-reject")
    assert runner._authorized_reservations == {}
    assert runner._native_stop_fail_closed is True


def test_runtime_basket_direction_mismatch_invalidates_all_legs(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard, symbols=["BTC/USDT", "ETH/USDT"])
    runner.sync_account_guard(_fresh_state())
    plans = [
        _plan(symbol="BTC/USDT", basket_id="pair-mismatch"),
        _plan(symbol="ETH/USDT", side=-1, basket_id="pair-mismatch"),
    ]
    assert runner.authorize_basket(plans)

    runner.sell("BTC/USDT", plans[0].qty_base, note="wrong-side")

    assert broker.submit_calls == []
    assert runner._authorized_reservations == {}
    assert not guard.has_reservation("pair-mismatch")
    assert "BTC/USDT" not in runner._active_plans
    assert "ETH/USDT" not in runner._active_plans


def test_denied_reservation_blocks_open(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker()
    runner = _runner(broker, tmp_path, guard)
    # 日亏损已达上限 -> reserve 被拒
    st = _fresh_state()
    st.realized_daily_loss = 3000.0
    runner.sync_account_guard(st)

    assert runner.authorize_open(_plan()) is False
    runner.buy("BTC/USDT", 0.1, note="open")
    assert broker.submit_calls == []


def test_reduce_only_bypasses_account_guard(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    broker.portfolio.positions["BTC/USDT"] = _Pos(qty=0.1, entry=30000.0, margin=300.0)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())

    # 无预留，但 reduceOnly 平仓单必须放行
    runner.sell("BTC/USDT", 0.1, note="close", reduce_only=True)
    assert len(broker.submit_calls) == 1


def test_no_reservation_when_guard_absent_open_proceeds(tmp_path):
    # 未挂 guard 的旧路径：开仓照旧（不因账户风控被拦）
    broker = _FakeFuturesBroker(fill=True)
    from quantbox.live.runner import LiveRunner

    runner = LiveRunner(
        ["BTC/USDT"], _Strategy(), broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=10, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    idx = pd.to_datetime(["2026-07-12T00:00:00Z"])
    runner._history["BTC/USDT"] = pd.DataFrame(
        {"open": [30000.0], "high": [30010.0], "low": [29990.0],
         "close": [30000.0], "volume": [1.0]}, index=idx)
    runner.buy("BTC/USDT", 0.1, note="open")
    assert len(broker.submit_calls) == 1


# ---------------------------------------------------------------------------
# R2.1-C: 同源 StopPlan -> 开仓 -> 原生止损确认
# ---------------------------------------------------------------------------


def test_native_stop_uses_plan_client_id_and_trigger_type(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = _plan()
    assert runner.authorize_open(plan) is True
    runner.buy("BTC/USDT", plan.qty_base, note="open")
    # 收敛挂原生止损：必须用 plan 的确定性 client_id 与触发价类型（同源）
    runner._sync_native_stops()
    assert len(broker.stop_place_calls) == 1
    call = broker.stop_place_calls[0]
    assert call["algo_cl_ord_id"] == plan.client_id
    assert call["trigger_px_type"] == plan.trigger_price_type
    assert broker._native_stops["BTC/USDT"].algo_cl_ord_id == plan.client_id
    # 挂成功后不再 fail-closed（保护已确认）
    assert runner._native_stop_fail_closed is False


def test_fill_exceeding_plan_tolerance_flattens_and_fail_closed(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = _plan()
    assert runner.authorize_open(plan) is True
    # 下单数量在授权内，但 broker 异常回报超计划成交量 -> 立即平回 + fail-closed。
    original_submit = broker.submit

    def oversized_fill(order, ref_price):
        fill = original_submit(order, ref_price)
        fill.qty = plan.qty_base * 1.5
        broker.portfolio.positions[order.symbol].qty = fill.qty
        return fill

    broker.submit = oversized_fill
    runner.buy("BTC/USDT", plan.qty_base, note="open")
    assert runner._native_stop_fail_closed is True
    assert any(o.reduce_only for o in broker.submit_calls)


def test_protection_missing_beyond_latency_emergency_flattens(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    broker.raise_on_place = True  # 挂止损一直失败
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = _plan()
    runner.authorize_open(plan)
    runner.buy("BTC/USDT", plan.qty_base, note="open")
    # 收敛挂止损失败 -> _place_managed_stop fail-closed 并紧急平仓
    runner._sync_native_stops()
    assert runner._native_stop_fail_closed is True


def test_verify_fill_against_plan_unit(tmp_path):
    guard = AccountRiskGuard()
    broker = _FakeFuturesBroker(fill=True)
    runner = _runner(broker, tmp_path, guard)
    runner.sync_account_guard(_fresh_state())
    plan = _plan()
    runner.authorize_open(plan)
    # 数量/价在容差内 -> True
    assert runner.verify_fill_against_plan("BTC/USDT", plan.qty_base, plan.entry_intent_price)
    # 数量超 2% -> False
    assert not runner.verify_fill_against_plan("BTC/USDT", plan.qty_base * 1.1, plan.entry_intent_price)
    # 价格更差（多头买更贵超 0.5%）-> False
    assert not runner.verify_fill_against_plan("BTC/USDT", plan.qty_base, plan.entry_intent_price * 1.02)
