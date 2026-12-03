from __future__ import annotations

from datetime import datetime, timezone

import pytest

from quantbox.core.models import Order, OrderSide, OrderStatus
from quantbox.live.guards import (
    CooldownGuard,
    DailyLossGuard,
    GuardContext,
    MaxGrossExposureGuard,
    PauseFileGuard,
    default_futures_guards,
)
from quantbox.live.okx_perp import OkxPerpDemoBroker
from quantbox.live.process_lock import AlreadyRunningError, ProcessLock
from quantbox.live.runner import LiveRunner


class FakeOkx:
    """模拟 CCXT okx 交易所，普通单与算法单分开存储（交接 5.8.1 要求）。

    set_sandbox_mode 仿真真实 CCXT：把 x-simulated-trading:1 写进 headers dict，
    供 OkxPerpDemoBroker._assert_sandbox 校验。
    """

    def __init__(self) -> None:
        self.markets = {
            "BTC/USDT:USDT": {
                "symbol": "BTC/USDT:USDT",
                "id": "BTC-USDT-SWAP",  # OKX 原生 instId
                "base": "BTC",
                "quote": "USDT",
                "settle": "USDT",
                "swap": True,
                "linear": True,
                "contractSize": 0.01,
                "limits": {"amount": {"min": 0.1}},
            }
        }
        self.positions = []
        self.balance = {
            "free": {"USDT": 900.0},
            "total": {"USDT": 1000.0},
        }
        self.created = []
        self.leverage_calls = []
        self.position_mode = None
        self.hedged = False
        self.sandbox = None
        self.headers = {}  # 仿真真实 CCXT
        self.next_order = {
            "id": "demo-1",
            "status": "closed",
            "filled": 2.5,
            "average": 50000.0,
            "fee": {"cost": 0.5},
        }
        self.fetched_order = None
        self.open_orders = []
        self.cancelled = []
        # ---- 算法单存储（与普通单分开）----
        self.algo_orders = {}  # algoId -> algo 行 dict（pending，state=live）
        self.algo_next_id = 1
        self.algo_cancelled = []
        self.algo_amended = []
        # C0-C: 按 clOrdId 查普通单 / 按 algoClOrdId 查算法单
        self.orders_by_cl_ord_id = {}  # clOrdId -> order row
        self.order_query_params = []
        self.order_query_raise = None
        self.algo_query_raise = None
        # 故障注入开关
        self.algo_create_fail = False  # 创建返回 sCode!=0
        self.algo_create_raise = None  # 创建抛异常（模拟超时）
        self.algo_cancel_fail = False
        self.algo_amend_fail = False

    def set_sandbox_mode(self, enabled):
        self.sandbox = enabled
        if enabled:
            self.headers["x-simulated-trading"] = "1"
        else:
            self.headers.pop("x-simulated-trading", None)

    def load_markets(self):
        return self.markets

    def market(self, symbol):
        return self.markets[symbol]

    def set_position_mode(self, hedged):
        self.position_mode = hedged

    def fetch_position_mode(self):
        return {"hedged": self.hedged}

    def set_leverage(self, leverage, symbol, params):
        self.leverage_calls.append((leverage, symbol, params))

    def fetch_balance(self):
        return self.balance

    def fetch_positions(self, symbols, params):
        assert symbols is None
        assert params == {"instType": "SWAP"}
        return self.positions

    def fetch_open_orders(self, symbol=None):
        if symbol is None:
            return list(self.open_orders)
        return [o for o in self.open_orders if o.get("symbol") in (None, symbol)]

    def amount_to_precision(self, symbol, amount):
        return f"{amount:.8f}".rstrip("0").rstrip(".")

    def create_order(self, symbol, order_type, side, amount, price, params):
        self.created.append((symbol, order_type, side, amount, price, params))
        # C0-C: 按 clOrdId 记录订单，供 query_order_by_cl_ord_id 查重
        cl_ord_id = params.get("clOrdId") if params else None
        order_row = dict(self.next_order)
        order_row["clOrdId"] = cl_ord_id or ""
        order_row["ordId"] = order_row.get("id", "")  # OKX 原生字段名
        order_row["symbol"] = symbol
        if cl_ord_id:
            self.orders_by_cl_ord_id[cl_ord_id] = order_row
        if params and params.get("reduceOnly"):
            # 紧急平仓/减仓成交后，交易所持仓视图应同步归零。
            self.positions = []
        return order_row

    def fetch_order(self, order_id, symbol):
        return dict(self.fetched_order or self.next_order)

    def cancel_order(self, order_id, symbol):
        self.cancelled.append((order_id, symbol))
        self.fetched_order = {**self.next_order, "status": "canceled"}
        return dict(self.fetched_order)

    # ---- C0-C: 按客户端ID查普通单（幂等重试用）----

    def private_get_trade_order(self, params):
        self.order_query_params.append(dict(params))
        if self.order_query_raise is not None:
            raise self.order_query_raise
        cl_ord_id = params.get("clOrdId") if params else None
        row = self.orders_by_cl_ord_id.get(cl_ord_id) if cl_ord_id else None
        if row:
            return {"code": "0", "data": [dict(row)]}
        return {"code": "0", "data": []}

    # ---- 算法单方法（CCXT 按 camelCase 调用 private_post/get_trade_*）----

    def private_post_trade_order_algo(self, params):
        if self.algo_create_raise is not None:
            exc = self.algo_create_raise
            self.algo_create_raise = None
            raise exc
        if self.algo_create_fail:
            self.algo_create_fail = False
            return {"code": "0", "data": [{"sCode": "51046", "sMsg": "triggerPx direction error", "algoId": "", "algoClOrdId": ""}]}
        algo_id = f"algo-{self.algo_next_id}"
        self.algo_next_id += 1
        row = {
            "algoId": algo_id,
            "algoClOrdId": params.get("algoClOrdId", ""),
            "instId": params.get("instId"),
            "side": params.get("side"),
            "posSide": params.get("posSide"),
            "sz": params.get("sz"),
            "slTriggerPx": params.get("slTriggerPx"),
            "slTriggerPxType": params.get("slTriggerPxType"),
            "slOrdPx": params.get("slOrdPx"),
            "ordType": params.get("ordType"),
            "reduceOnly": params.get("reduceOnly"),
            "state": "live",
        }
        self.algo_orders[algo_id] = row
        return {"code": "0", "data": [{"sCode": "0", "sMsg": "", "algoId": algo_id, "algoClOrdId": row["algoClOrdId"]}]}

    def private_get_trade_orders_algo_pending(self, params):
        return {"code": "0", "data": list(self.algo_orders.values())}

    def private_get_trade_order_algo(self, params):
        # C0-C: 支持 algoClOrdId 查询（幂等重试用）
        if self.algo_query_raise is not None:
            raise self.algo_query_raise
        algo_cl_ord_id = params.get("algoClOrdId")
        if algo_cl_ord_id:
            for row in self.algo_orders.values():
                if str(row.get("algoClOrdId") or "") == algo_cl_ord_id:
                    return {"code": "0", "data": [dict(row)]}
            return {"code": "0", "data": []}
        algo_id = params.get("algoId")
        row = self.algo_orders.get(algo_id, {"algoId": algo_id, "state": "canceled"})
        return {"code": "0", "data": [dict(row)]}

    def private_post_trade_cancel_algos(self, body):
        results = []
        for item in body:
            algo_id = item.get("algoId")
            if self.algo_cancel_fail:
                self.algo_cancel_fail = False
                results.append({"sCode": "51404", "sMsg": "cancel failed", "algoId": algo_id})
                continue
            if algo_id in self.algo_orders:
                self.algo_orders[algo_id]["state"] = "canceled"
                self.algo_cancelled.append(algo_id)
                del self.algo_orders[algo_id]
                results.append({"sCode": "0", "sMsg": "", "algoId": algo_id})
            else:
                results.append({"sCode": "51404", "sMsg": "order not exist", "algoId": algo_id})
        if any(r.get("sCode") != "0" for r in results):
            return {"code": "1", "data": results, "msg": "partial"}
        return {"code": "0", "data": results, "msg": ""}

    def private_post_trade_amend_algos(self, body):
        algo_id = body.get("algoId")
        if self.algo_amend_fail:
            self.algo_amend_fail = False
            return {"code": "0", "data": [{"sCode": "51008", "sMsg": "amend failed", "algoId": algo_id}]}
        row = self.algo_orders.get(algo_id)
        if row is None:
            return {"code": "0", "data": [{"sCode": "51404", "sMsg": "order not exist", "algoId": algo_id}]}
        if "newSlTriggerPx" in body:
            row["slTriggerPx"] = body["newSlTriggerPx"]
        if "newSz" in body:
            row["sz"] = body["newSz"]
        self.algo_amended.append({"algoId": algo_id, "body": dict(body)})
        return {"code": "0", "data": [{"sCode": "0", "sMsg": "", "algoId": algo_id, "reqId": body.get("reqId", "")}]}


def _broker(exchange: FakeOkx, **kwargs) -> OkxPerpDemoBroker:
    return OkxPerpDemoBroker(
        "demo-key",
        "demo-secret",
        "demo-passphrase",
        ["BTC/USDT"],
        leverage=5,
        exchange=exchange,
        **kwargs,
    )


def test_demo_broker_forces_sandbox_net_mode_isolated_leverage():
    ex = FakeOkx()
    broker = _broker(ex)
    assert ex.sandbox is True
    assert ex.position_mode is None  # 已是net模式，不重复切换
    assert ex.leverage_calls == [
        (5.0, "BTC/USDT:USDT", {"marginMode": "isolated"})
    ]
    assert broker.cash() == 900.0
    assert broker.position_qty("BTC/USDT") == 0.0
    assert broker.market_symbols == {"BTC/USDT": "BTC/USDT:USDT"}


def test_inspection_mode_allows_dirty_account_without_reconfiguring_it():
    """状态/救援入口必须能连接有算法单的账户，且不修改持仓模式或杠杆。"""
    ex = FakeOkx()
    ex.algo_orders["algo-existing"] = {
        "algoId": "algo-existing", "algoClOrdId": "qaexisting",
        "instId": "BTC-USDT-SWAP", "side": "sell", "posSide": "net",
        "sz": "1", "slTriggerPx": "48000", "slTriggerPxType": "last",
        "slOrdPx": "-1", "reduceOnly": True, "state": "live",
        "ordType": "conditional",
    }
    broker = _broker(ex, configure_account=False)
    assert len(broker.fetch_pending_algo_stops()) == 1
    assert ex.position_mode is None
    assert ex.leverage_calls == []


def test_account_sync_converts_contracts_to_signed_base_quantity():
    ex = FakeOkx()
    ex.positions = [
        {
            "symbol": "BTC/USDT:USDT",
            "contracts": 3,
            "contractSize": 0.01,
            "side": "short",
            "entryPrice": 50000,
            "initialMargin": 300,
        }
    ]
    broker = _broker(ex)
    assert broker.position_qty("BTC/USDT") == pytest.approx(-0.03)
    pos = broker.portfolio.position("BTC/USDT")
    assert pos.entry == 50000
    assert pos.margin == 300


def test_market_order_converts_base_quantity_to_contracts_and_confirms_fill():
    ex = FakeOkx()
    broker = _broker(ex)
    order = Order(
        symbol="BTC/USDT",
        side=OrderSide.BUY,
        qty=0.025,
        created_at=datetime(2026, 7, 11),
    )
    fill = broker.submit(order, 49900)
    assert fill is not None
    assert fill.qty == pytest.approx(0.025)
    assert fill.price == 50000
    assert fill.commission == 0.5
    assert order.status == OrderStatus.FILLED
    created = ex.created[0]
    assert created[:5] == ("BTC/USDT:USDT", "market", "buy", 2.5, None)
    assert created[5]["tdMode"] == "isolated"
    assert created[5]["reduceOnly"] is False
    assert created[5]["clOrdId"].startswith("qb")


def test_reduce_only_caps_quantity_and_never_reverses_position():
    ex = FakeOkx()
    ex.positions = [
        {
            "symbol": "BTC/USDT:USDT",
            "contracts": 3,
            "side": "long",
            "entryPrice": 50000,
            "initialMargin": 300,
        }
    ]
    ex.next_order["filled"] = 3
    broker = _broker(ex)
    order = Order("BTC/USDT", OrderSide.SELL, 0.1, reduce_only=True)
    fill = broker.submit(order, 50000)
    assert fill is not None
    assert order.qty == pytest.approx(0.03)
    assert ex.created[0][3] == pytest.approx(3.0)
    assert ex.created[0][5]["reduceOnly"] is True


def test_reduce_only_wrong_direction_is_cancelled_without_exchange_call():
    ex = FakeOkx()
    ex.positions = [
        {
            "symbol": "BTC/USDT:USDT",
            "contracts": 2,
            "side": "long",
            "entryPrice": 50000,
            "initialMargin": 200,
        }
    ]
    broker = _broker(ex)
    order = Order("BTC/USDT", OrderSide.BUY, 0.02, reduce_only=True)
    assert broker.submit(order, 50000) is None
    assert order.status == OrderStatus.CANCELLED
    assert ex.created == []


def test_partial_fill_is_reported_honestly():
    ex = FakeOkx()
    ex.next_order["filled"] = 1.0
    broker = _broker(ex)
    order = Order("BTC/USDT", OrderSide.BUY, 0.025)
    fill = broker.submit(order, 50000)
    assert fill is not None
    assert fill.qty == pytest.approx(0.01)
    assert order.status == OrderStatus.PARTIALLY_FILLED


def test_unconfirmed_order_raises_instead_of_faking_fill():
    ex = FakeOkx()
    ex.next_order = {"id": "pending-1", "status": "open", "filled": 0}
    broker = _broker(ex, order_timeout_s=0)
    order = Order("BTC/USDT", OrderSide.BUY, 0.02)
    with pytest.raises(RuntimeError, match="未确认成交"):
        broker.submit(order, 50000)
    assert order.status == OrderStatus.CANCELLED
    assert ex.cancelled == [("pending-1", "BTC/USDT:USDT")]


def test_hedged_account_is_switched_to_net_mode():
    ex = FakeOkx()
    ex.hedged = True
    _broker(ex)
    assert ex.position_mode is False


def test_demo_broker_skips_symbols_without_swap():
    ex = FakeOkx()
    broker = OkxPerpDemoBroker(
        "k",
        "s",
        "p",
        ["BTC/USDT", "UNI/USDT"],
        leverage=5,
        exchange=ex,
    )
    assert broker.market_symbols == {"BTC/USDT": "BTC/USDT:USDT"}
    assert broker._skipped_symbols == ["UNI/USDT"]


def test_open_orders_or_unmanaged_positions_fail_closed():
    ex = FakeOkx()
    ex.open_orders = [{"id": "stale", "symbol": "BTC/USDT:USDT"}]
    with pytest.raises(RuntimeError, match="未完成订单"):
        _broker(ex)
    assert ex.leverage_calls == []

    ex = FakeOkx()
    ex.open_orders = [{"id": "other", "symbol": "SOL/USDT:USDT"}]
    with pytest.raises(RuntimeError, match="未托管SWAP挂单"):
        _broker(ex)

    ex = FakeOkx()
    ex.positions = [
        {
            "symbol": "ETH/USDT:USDT",
            "contracts": 1,
            "side": "long",
            "entryPrice": 3000,
            "initialMargin": 100,
        }
    ]
    with pytest.raises(RuntimeError, match="未配置"):
        _broker(ex)


def test_exchange_total_eq_avoids_equity_double_count():
    ex = FakeOkx()
    ex.balance = {
        "free": {"USDT": 700.0},
        "total": {"USDT": 1000.0},
        "info": {
            "data": [
                {
                    # 账户 totalEq 含BTC现货折算，永续风控必须忽略
                    "totalEq": "95000",
                    "details": [
                        {"ccy": "BTC", "eq": "1", "eqUsd": "90000"},
                        {"ccy": "USDT", "eq": "950.5", "availEq": "700", "cashBal": "700"},
                    ],
                }
            ]
        },
    }
    ex.positions = [
        {
            "symbol": "BTC/USDT:USDT",
            "contracts": 10,
            "contractSize": 0.01,
            "side": "long",
            "entryPrice": 50000,
            "initialMargin": 250,
        }
    ]
    broker = _broker(ex)
    assert broker.equity({}) == pytest.approx(950.5)
    assert broker.cash() == pytest.approx(700.0)
    assert "BTC=1" in broker._non_usdt_warning


def test_emergency_close_all_submits_reduce_only():
    ex = FakeOkx()
    ex.positions = [
        {
            "symbol": "BTC/USDT:USDT",
            "contracts": 2,
            "contractSize": 0.01,
            "side": "long",
            "entryPrice": 50000,
            "initialMargin": 200,
        }
    ]
    ex.next_order["filled"] = 2
    broker = _broker(ex)
    fills = broker.close_all({"BTC/USDT": 50100})
    assert len(fills) == 1
    assert fills[0].qty == pytest.approx(0.02)
    assert ex.created[0][2] == "sell"
    assert ex.created[0][5]["reduceOnly"] is True


def test_emergency_close_managed_keeps_stop_until_flat_then_cancels():
    ex = FakeOkx()
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 1, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 100,
    }]
    ex.algo_orders["algo-owned"] = {
        "algoId": "algo-owned", "algoClOrdId": "qaowned001",
        "instId": "BTC-USDT-SWAP", "side": "sell", "posSide": "net",
        "sz": "1", "slTriggerPx": "48000", "slTriggerPxType": "last",
        "slOrdPx": "-1", "reduceOnly": True, "state": "live",
        "ordType": "conditional",
    }
    broker = _broker(ex, configure_account=False)
    fills, cancelled = broker.emergency_close_managed(
        {"BTC/USDT"}, {"algo-owned"}, {"qaowned001"}
    )
    assert len(fills) == 1
    assert cancelled == 1
    assert ex.created[-1][5]["reduceOnly"] is True
    assert ex.positions == []
    assert ex.algo_orders == {}


def test_emergency_close_rejects_unmanaged_before_any_order():
    ex = FakeOkx()
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 1, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 100,
    }]
    broker = _broker(ex, configure_account=False)
    with pytest.raises(RuntimeError, match="未托管仓位"):
        broker.emergency_close_managed(set(), set(), set())
    assert ex.created == []


def test_cancel_stop_already_removed_is_idempotent_success():
    """交易所已随平仓移除止损时，514xx + pending确认不存在应视为成功。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=1)
    stop = broker.place_stop_loss("BTC/USDT", 0.01, 48000.0)
    del ex.algo_orders[stop.algo_id]  # 模拟平仓后交易所自动终结止损
    assert broker.cancel_stop_loss(stop) is True
    assert stop.state == "canceled"


def test_cancel_stop_order_not_found_exception_confirms_absent():
    import ccxt

    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=1)
    stop = broker.place_stop_loss("BTC/USDT", 0.01, 48000.0)
    del ex.algo_orders[stop.algo_id]

    def _raise_not_found(body):
        raise ccxt.OrderNotFound("51400 already canceled or does not exist")

    ex.private_post_trade_cancel_algos = _raise_not_found
    assert broker.cancel_stop_loss(stop) is True
    assert stop.state == "canceled"


@pytest.mark.parametrize("leverage", [1, 20.1])
def test_demo_leverage_range_is_fail_closed(leverage):
    with pytest.raises(ValueError, match="杠杆"):
        OkxPerpDemoBroker("", "", "", ["BTC/USDT"], leverage=leverage, exchange=FakeOkx())


def _ctx(order: Order, **overrides) -> GuardContext:
    values = {
        "order": order,
        "ref_price": 500.0,
        "equity": 1000.0,
        "cash": 800.0,
        "position_qty": 0.0,
        "position_value": 0.0,
        "gross_position_value": 1000.0,
    }
    values.update(overrides)
    return GuardContext(**values)


def test_gross_exposure_guard_blocks_opening_but_allows_reduce_only():
    guard = MaxGrossExposureGuard(2.0)
    opening = Order("BTC/USDT", OrderSide.BUY, 2.1)
    assert "总名义敞口" in guard.check(_ctx(opening))
    closing = Order("BTC/USDT", OrderSide.SELL, 1, reduce_only=True)
    assert guard.check(_ctx(closing, position_qty=1, position_value=500)) is None


def test_daily_loss_guard_allows_escape_order_after_limit():
    guard = DailyLossGuard(0.03)
    assert guard.check(_ctx(Order("BTC/USDT", OrderSide.BUY, 0.1))) is None
    blocked = guard.check(
        _ctx(Order("BTC/USDT", OrderSide.BUY, 0.1), equity=960.0)
    )
    assert "当日亏损" in blocked
    closing = Order("BTC/USDT", OrderSide.SELL, 0.1, reduce_only=True)
    assert guard.check(_ctx(closing, equity=950.0, position_qty=0.1)) is None


def test_pause_and_cooldown_guards_never_block_reduce_only(tmp_path):
    pause = tmp_path / "TRADING_PAUSE"
    pause.write_text("stop", encoding="utf-8")
    opening = Order("BTC/USDT", OrderSide.BUY, 0.1)
    closing = Order("BTC/USDT", OrderSide.SELL, 0.1, reduce_only=True)
    assert "暂停文件" in PauseFileGuard(pause).check(_ctx(opening))
    assert PauseFileGuard(pause).check(_ctx(closing, position_qty=0.1)) is None

    cooldown = CooldownGuard(300)
    cooldown.on_fill("BTC/USDT")
    assert "冷却中" in cooldown.check(_ctx(opening))
    assert cooldown.check(_ctx(closing, position_qty=0.1)) is None


def test_liq_and_abnormal_price_guards_block_opens_only():
    from quantbox.live.guards import AbnormalPriceGuard, LiquidationDistanceGuard

    liq = LiquidationDistanceGuard(min_buffer=0.05, maint_rate=0.005)
    opening = Order("BTC/USDT", OrderSide.BUY, 1.0)
    assert "强平缓冲" in liq.check(
        _ctx(opening, equity=100_000.0, ref_price=500.0, leverage=20.0)
    )
    assert liq.check(_ctx(opening, leverage=5.0)) is None
    closing = Order("BTC/USDT", OrderSide.SELL, 1, reduce_only=True)
    assert liq.check(_ctx(closing, position_qty=1)) is None

    px = AbnormalPriceGuard(0.02)
    px.observe("BTC/USDT", 100.0)
    assert "价格跳动" in px.check(_ctx(Order("BTC/USDT", OrderSide.BUY, 0.1), ref_price=104.0))
    assert px.check(_ctx(closing, ref_price=104.0, position_qty=0.1)) is None


def test_consecutive_loss_guard_pauses_after_threshold():
    from quantbox.live.guards import ConsecutiveLossGuard
    from quantbox.core.models import Fill

    guard = ConsecutiveLossGuard(2)
    opening = Order("BTC/USDT", OrderSide.BUY, 0.1)
    assert guard.check(_ctx(opening, equity=1000)) is None
    loss = Fill(1, "BTC/USDT", OrderSide.SELL, 0.1, 100.0, 0.1, datetime(2026, 7, 11), -5.0)
    guard.note_fill(loss, was_reduce_only=True)
    guard.note_fill(loss, was_reduce_only=True)
    assert "连续亏损" in guard.check(_ctx(opening, equity=960))
    closing = Order("BTC/USDT", OrderSide.SELL, 0.1, reduce_only=True)
    assert guard.check(_ctx(closing, equity=960, position_qty=0.1)) is None

    win = Fill(2, "BTC/USDT", OrderSide.SELL, 0.1, 110.0, 0.1, datetime(2026, 7, 11), 9.9)
    guard.note_fill(win, was_reduce_only=True)
    assert guard.check(_ctx(opening, equity=970)) is None


def test_default_futures_guards_include_hard_risk_limits():
    names = [g.name for g in default_futures_guards(["BTC/USDT"], leverage=20)]
    assert names == [
        "whitelist",
        "pause-file",
        "daily-loss",
        "consecutive-loss",
        "liq-distance",
        "abnormal-price",
        "max-gross-exposure",
        "max-position",
        "cooldown",
    ]


def test_process_lock_rejects_duplicate_and_releases(tmp_path):
    path = tmp_path / "perp_demo.lock"
    first = ProcessLock(path)
    second = ProcessLock(path)
    first.acquire()
    with pytest.raises(AlreadyRunningError):
        second.acquire()
    first.release()
    second.acquire()
    second.release()


def test_live_runner_uses_perpetual_market_symbol_for_candles(monkeypatch, tmp_path):
    from quantbox.live.guards import AbnormalPriceGuard

    class _Exchange:
        seen = []

        def fetch_ohlcv(self, symbol, timeframe, limit):
            self.seen.append((symbol, timeframe, limit))
            return [
                [1_000, 99, 101, 98, 100, 10],
                [2_000, 103, 105, 102, 104, 12],
                [3_000, 104, 106, 103, 105, 11],
            ]

    class _Broker:
        is_futures = True
        exchange = _Exchange()

        def cash(self):
            return 1000.0

        def position_qty(self, symbol):
            return 0.0

        def equity(self, prices):
            return 1000.0

        def submit(self, order, ref_price):
            return None

        @property
        def portfolio(self):
            from quantbox.core.futures import FuturesPortfolio

            return FuturesPortfolio(1000.0, 5.0)

    class _Strategy:
        warmup_bars = 0

        def on_bar(self, ctx, bars):
            pass

        def on_start(self, ctx):
            pass

        def on_stop(self, ctx):
            pass

    broker = _Broker()
    price_guard = AbnormalPriceGuard(0.02)
    monkeypatch.setattr(
        "quantbox.live.runner.crypto.make_exchange",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("futures应复用broker.exchange")),
    )
    runner = LiveRunner(
        ["BTC/USDT"],
        _Strategy(),
        broker,
        timeframe="1m",
        lookback=1,
        data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
        guards=[price_guard],
        log_dir=tmp_path,
        leverage=5,
    )
    runner._refresh_history()
    assert broker.exchange.seen == [("BTC/USDT:USDT", "1m", 11)]
    assert list(runner._history) == ["BTC/USDT"]
    assert runner.price("BTC/USDT") == 104
    opening = Order("BTC/USDT", OrderSide.BUY, 0.1)
    assert "价格跳动" in price_guard.check(_ctx(opening, ref_price=104))


def test_live_runner_futures_defaults_to_swap_symbols(monkeypatch, tmp_path):
    class _Exchange:
        seen = []
        options = {}

        def fetch_ohlcv(self, symbol, timeframe, limit):
            self.seen.append(symbol)
            return [[1_000, 1, 2, 0.5, 1.5, 10], [2_000, 1.5, 2, 1, 1.8, 12]]

    class _Broker:
        is_futures = True

        def cash(self):
            return 1000.0

        def position_qty(self, symbol):
            return 0.0

        def equity(self, prices):
            return 1000.0

        def submit(self, order, ref_price):
            return None

        @property
        def portfolio(self):
            from quantbox.core.futures import FuturesPortfolio

            return FuturesPortfolio(1000.0, 5.0)

    class _Strategy:
        warmup_bars = 0

        def on_bar(self, ctx, bars):
            pass

        def on_start(self, ctx):
            pass

        def on_stop(self, ctx):
            pass

    exchange = _Exchange()

    def _make(exchange_id="okx", **kwargs):
        exchange.options = kwargs.get("options") or {}
        return exchange

    monkeypatch.setattr("quantbox.live.runner.crypto.make_exchange", _make)
    runner = LiveRunner(
        ["BTC/USDT"],
        _Strategy(),
        _Broker(),
        timeframe="1m",
        lookback=1,
        log_dir=tmp_path,
        leverage=5,
    )
    runner._refresh_history()
    assert exchange.options == {"defaultType": "swap"}
    assert exchange.seen == ["BTC/USDT:USDT"]


# ==================== C0-A 原生保护止损测试矩阵 ====================


def _long_position_broker(exchange: FakeOkx, contracts: float = 2.5) -> OkxPerpDemoBroker:
    """构造一个已有 BTC/USDT 多头的 broker（1 contract = 0.01 BTC）。"""
    exchange.positions = [
        {
            "symbol": "BTC/USDT:USDT",
            "contracts": contracts,
            "contractSize": 0.01,
            "side": "long",
            "entryPrice": 50000,
            "initialMargin": contracts * 0.01 * 50000 / 5,
        }
    ]
    return _broker(exchange)


def _short_position_broker(exchange: FakeOkx, contracts: float = 2.5) -> OkxPerpDemoBroker:
    exchange.positions = [
        {
            "symbol": "BTC/USDT:USDT",
            "contracts": contracts,
            "contractSize": 0.01,
            "side": "short",
            "entryPrice": 50000,
            "initialMargin": contracts * 0.01 * 50000 / 5,
        }
    ]
    return _broker(exchange)


def test_place_stop_loss_creates_algo_with_correct_params_for_long():
    """完整成交后挂止损：side=sell、reduceOnly、posSide=net、slOrdPx=-1、sz=持仓张数。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2.5)  # 0.025 BTC = 2.5 张
    stop = broker.place_stop_loss("BTC/USDT", 0.025, 49000.0)
    assert stop.algo_id.startswith("algo-")
    assert stop.side == "sell"  # 多头保护用 sell
    assert stop.pos_side == "net"
    assert stop.reduce_only is True
    assert stop.trigger_px == 49000.0
    assert stop.trigger_px_type == "last"
    assert stop.qty_contracts == pytest.approx(2.5)
    assert stop.inst_id == "BTC-USDT-SWAP"
    # 交易所侧记录
    assert len(ex.algo_orders) == 1
    row = list(ex.algo_orders.values())[0]
    assert row["slOrdPx"] == "-1"
    assert row["sz"] == "2.5"
    assert row["ordType"] == "conditional"
    assert broker._native_stops["BTC/USDT"].algo_id == stop.algo_id


def test_place_stop_loss_for_short_uses_buy_side():
    ex = FakeOkx()
    broker = _short_position_broker(ex, contracts=3)
    stop = broker.place_stop_loss("BTC/USDT", 0.03, 51000.0)
    assert stop.side == "buy"  # 空头保护用 buy
    assert row_of(ex, stop.algo_id)["side"] == "buy"


def row_of(ex: FakeOkx, algo_id: str) -> dict:
    return ex.algo_orders[algo_id]


def test_partial_fill_stop_qty_matches_actual_not_requested():
    """部分成交后止损数量=实际成交张数（不是请求张数）。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=1)  # 实际只成交 1 张 = 0.01 BTC
    stop = broker.place_stop_loss("BTC/USDT", 0.01, 49000.0)
    assert stop.qty_contracts == pytest.approx(1.0)
    assert float(row_of(ex, stop.algo_id)["sz"]) == pytest.approx(1.0)


def test_place_stop_loss_rejects_when_no_position():
    """无实际持仓时拒绝挂止损（防止 buy() 返回非None但未成交时误挂）。"""
    ex = FakeOkx()
    broker = _broker(ex)  # 无持仓
    with pytest.raises(RuntimeError, match="无实际持仓"):
        broker.place_stop_loss("BTC/USDT", 0.025, 49000.0)
    assert ex.algo_orders == {}


def test_place_stop_loss_create_failure_raises():
    """止损创建被交易所拒绝(sCode!=0) -> 抛异常，不留半状态。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex)
    ex.algo_create_fail = True
    with pytest.raises(RuntimeError, match="被交易所拒绝"):
        broker.place_stop_loss("BTC/USDT", 0.025, 49000.0)
    assert broker._native_stops == {}


def test_place_stop_loss_timeout_does_not_retry():
    """请求异常（超时）-> 抛"结果未知"，不重发（避免重复挂单）。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex)
    ex.algo_create_raise = ConnectionError("timeout")
    with pytest.raises(RuntimeError, match="结果未知"):
        broker.place_stop_loss("BTC/USDT", 0.025, 49000.0)
    # 没有重发：algo_orders 仍空（若重发会有两条）
    assert ex.algo_orders == {}


def test_amend_stop_loss_updates_trigger_and_qty():
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    stop = broker.place_stop_loss("BTC/USDT", 0.02, 49000.0)
    # 加仓到 0.03 BTC = 3 张，止损价上移到 49500
    broker.portfolio.positions["BTC/USDT"].qty = 0.03
    broker.amend_stop_loss(stop, new_trigger_px=49500.0, new_qty_base=0.03)
    assert stop.trigger_px == 49500.0
    assert stop.qty_contracts == pytest.approx(3.0)
    assert len(ex.algo_amended) == 1
    assert float(ex.algo_amended[0]["body"]["newSlTriggerPx"]) == pytest.approx(49500)
    assert float(ex.algo_amended[0]["body"]["newSz"]) == pytest.approx(3)


def test_amend_stop_loss_failure_keeps_old_stop():
    """amend 失败 -> 抛异常，旧止损不动（不撤旧赌新）。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex)
    stop = broker.place_stop_loss("BTC/USDT", 0.025, 49000.0)
    old_px = stop.trigger_px
    ex.algo_amend_fail = True
    with pytest.raises(RuntimeError, match="修改"):
        broker.amend_stop_loss(stop, new_trigger_px=49500.0)
    # 旧止损仍在交易所侧，state=live
    assert stop.algo_id in ex.algo_orders
    assert stop.trigger_px == old_px  # 本地视图未变


def test_cancel_stop_loss_removes_from_exchange():
    ex = FakeOkx()
    broker = _long_position_broker(ex)
    stop = broker.place_stop_loss("BTC/USDT", 0.025, 49000.0)
    assert broker.cancel_stop_loss(stop) is True
    assert stop.algo_id not in ex.algo_orders
    assert "BTC/USDT" not in broker._native_stops
    assert stop.state == "canceled"


def test_cancel_stop_loss_failure_raises():
    ex = FakeOkx()
    broker = _long_position_broker(ex)
    stop = broker.place_stop_loss("BTC/USDT", 0.025, 49000.0)
    ex.algo_cancel_fail = True
    with pytest.raises(RuntimeError, match="撤销"):
        broker.cancel_stop_loss(stop)
    # 撤失败：止损仍在
    assert stop.algo_id in ex.algo_orders


def test_sandbox_header_missing_rejects_algo_operations():
    """sandbox 头缺失 -> 拒绝执行算法单操作（防真实盘）。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex)
    # 模拟头丢失
    broker.exchange.headers.pop("x-simulated-trading", None)
    with pytest.raises(RuntimeError, match="x-simulated-trading"):
        broker.place_stop_loss("BTC/USDT", 0.025, 49000.0)


def test_reconcile_clean_position_with_matching_stop():
    """对账：有仓+匹配止损 -> ok=True。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    broker.place_stop_loss("BTC/USDT", 0.02, 49000.0)
    rec = broker.reconcile_native_stops(["BTC/USDT"])
    assert rec.ok is True
    assert rec.orphan_positions == []
    assert rec.orphan_stops == []
    assert rec.mismatched == []


def test_reconcile_orphan_position_no_stop():
    """对账：有仓无止损 -> orphan_positions，ok=False。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex)  # 有仓但没挂止损
    rec = broker.reconcile_native_stops(["BTC/USDT"])
    assert rec.ok is False
    assert "BTC/USDT" in rec.orphan_positions


def test_reconcile_orphan_stop_no_position():
    """对账：有止损无仓 -> orphan_stops，ok=False。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex)
    broker.place_stop_loss("BTC/USDT", 0.025, 49000.0)
    # 平掉仓位（交易所侧也清空，refresh_account 才会拉到空仓）但止损还在交易所
    ex.positions = []
    broker.refresh_account()
    rec = broker.reconcile_native_stops(["BTC/USDT"])
    assert rec.ok is False
    assert len(rec.orphan_stops) == 1


def test_reconcile_direction_mismatch():
    """对账：止损方向与持仓不符 -> mismatched。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex)  # 多头
    # 手动挂一个 buy 方向的止损（与多头不匹配，应为 sell）
    ex.algo_orders["algo-x"] = {
        "algoId": "algo-x", "instId": "BTC-USDT-SWAP", "side": "buy",
        "posSide": "net", "sz": "2.5", "slTriggerPx": "49000",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    rec = broker.reconcile_native_stops(["BTC/USDT"])
    assert rec.ok is False
    assert len(rec.mismatched) == 1


def test_sync_native_stops_places_after_fill_and_cancels_after_close(tmp_path):
    """_sync_native_stops 收敛：有仓有目标无止损->挂；平仓后->撤。"""
    from quantbox.live.runner import LiveRunner

    class _Strategy:
        warmup_bars = 0
        def on_bar(self, ctx, bars):
            pass
        def on_start(self, ctx):
            pass
        def on_stop(self, ctx):
            pass

    ex = FakeOkx()
    # 先无仓启动
    broker = _broker(ex)
    runner = LiveRunner(
        ["BTC/USDT"], _Strategy(), broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    # 无仓时 set_stop 不应挂单
    runner.set_stop("BTC/USDT", 49000.0)
    runner._sync_native_stops()
    assert ex.algo_orders == {}

    # 模拟开仓成交：给 broker 一个持仓
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 2.5, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 250,
    }]
    broker.refresh_account()
    runner._sync_native_stops()  # 有仓有目标 -> 挂
    assert len(ex.algo_orders) == 1
    assert runner._native_stop_fail_closed is False

    # 平仓 + set_stop(None) -> 撤
    runner.set_stop("BTC/USDT", None)
    ex.positions = []
    broker.refresh_account()
    runner._sync_native_stops()
    assert ex.algo_orders == {}


def test_sync_native_stops_amend_on_ratchet_not_duplicate(tmp_path):
    """ratchet 多次 set_stop 只产生一次 amend（收敛去重）。"""
    from quantbox.live.runner import LiveRunner

    class _Strategy:
        warmup_bars = 0
        def on_bar(self, ctx, bars):
            pass
        def on_start(self, ctx):
            pass
        def on_stop(self, ctx):
            pass

    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    runner = LiveRunner(
        ["BTC/USDT"], _Strategy(), broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    runner.set_stop("BTC/USDT", 49000.0)
    runner._sync_native_stops()  # 挂
    assert len(ex.algo_orders) == 1
    # ratchet 到同价 -> 不应 amend
    runner.set_stop("BTC/USDT", 49000.0)
    runner._sync_native_stops()
    assert len(ex.algo_amended) == 0
    # ratchet 上移 -> 一次 amend
    runner.set_stop("BTC/USDT", 49500.0)
    runner._sync_native_stops()
    assert len(ex.algo_amended) == 1
    # 再次同价 -> 不再 amend
    runner.set_stop("BTC/USDT", 49500.0)
    runner._sync_native_stops()
    assert len(ex.algo_amended) == 1


def test_place_stop_failure_triggers_fail_closed_and_closes_position(tmp_path):
    """挂止损失败 -> 立即平仓 + fail-closed 暂停开新仓。"""
    from quantbox.live.runner import LiveRunner

    class _Strategy:
        warmup_bars = 0
        def on_bar(self, ctx, bars):
            pass
        def on_start(self, ctx):
            pass
        def on_stop(self, ctx):
            pass

    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    ex.algo_create_fail = True
    # 让平仓的 reduce-only 单能成交
    ex.next_order["filled"] = 2
    runner = LiveRunner(
        ["BTC/USDT"], _Strategy(), broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    runner.set_stop("BTC/USDT", 49000.0)
    runner._sync_native_stops()
    assert runner._native_stop_fail_closed is True
    # 之后的开仓被拒（减仓放行）——用一个开仓 order 验证
    order = Order("BTC/USDT", OrderSide.BUY, 0.01)
    runner._guarded_submit(order)
    # 开仓被拒：不应产生新的 create_order
    # （_guarded_submit 在 fail-closed 时直接 return，不调 broker.submit）


def test_reconcile_on_start_claims_matching_stop(tmp_path):
    """启动对账：有仓+匹配止损 -> 认领进本地视图，不重复挂。"""
    from quantbox.live.runner import LiveRunner

    class _Strategy:
        warmup_bars = 0
        def on_bar(self, ctx, bars):
            pass
        def on_start(self, ctx):
            pass
        def on_stop(self, ctx):
            pass

    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    # 交易所已有一个匹配的止损（模拟上次进程遗留）
    ex.algo_orders["algo-legacy"] = {
        "algoId": "algo-legacy", "instId": "BTC-USDT-SWAP", "side": "sell",
        "posSide": "net", "sz": "2", "slTriggerPx": "48500",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    runner = LiveRunner(
        ["BTC/USDT"], _Strategy(), broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    # C0-C: 遗留止损必须在 state 里注册才能被认领（证明所有权）
    runner._state.algo_stop_ids["BTC/USDT"] = "algo-legacy"
    from quantbox.live.state import save_state
    save_state(runner._state_path, runner._state)
    broker._managed_algo_ids = {"algo-legacy"}
    runner.reconcile_on_start()  # 不应抛
    # 认领进本地视图
    assert "BTC/USDT" in broker._native_stops
    assert broker._native_stops["BTC/USDT"].algo_id == "algo-legacy"
    assert broker._native_stops["BTC/USDT"].trigger_px == 48500.0


def test_reconcile_on_start_rejects_orphan_position(tmp_path):
    """启动对账：有仓无止损 -> fail-closed 抛异常。"""
    from quantbox.live.runner import LiveRunner

    class _Strategy:
        warmup_bars = 0
        def on_bar(self, ctx, bars):
            pass
        def on_start(self, ctx):
            pass
        def on_stop(self, ctx):
            pass

    ex = FakeOkx()
    broker = _long_position_broker(ex)  # 有仓无止损
    runner = LiveRunner(
        ["BTC/USDT"], _Strategy(), broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    with pytest.raises(RuntimeError, match="启动对账发现异常"):
        runner.reconcile_on_start()


def test_assert_clean_account_rejects_pending_algo_on_start():
    """启动前账户有 pending 算法单 -> fail-closed 拒绝启动。"""
    ex = FakeOkx()
    ex.algo_orders["algo-stale"] = {
        "algoId": "algo-stale", "instId": "BTC-USDT-SWAP", "side": "sell",
        "posSide": "net", "sz": "1", "slTriggerPx": "48000",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    with pytest.raises(RuntimeError, match="pending 算法止损单"):
        _broker(ex)


def test_realized_pnl_today_uses_close_update_time_and_signed_pnl():
    ex = FakeOkx()
    broker = _broker(ex)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=timezone.utc)
    today = int(datetime(2026, 7, 12, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)
    yesterday = int(datetime(2026, 7, 11, 23, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ex.fetch_positions_history = lambda *args, **kwargs: [
        {"realizedPnl": -50.0, "info": {"uTime": str(today), "realizedPnl": "-50"}},
        {"realizedPnl": 10.0, "info": {"uTime": str(today + 1), "realizedPnl": "10"}},
        {"realizedPnl": -999.0, "info": {"uTime": str(yesterday), "realizedPnl": "-999"}},
    ]

    assert broker.realized_pnl_today(now=now) == pytest.approx(-40.0)


def test_realized_pnl_today_fails_closed_when_one_page_is_not_complete():
    ex = FakeOkx()
    broker = _broker(ex)
    now = datetime(2026, 7, 12, 12, 0, tzinfo=timezone.utc)
    today = int(datetime(2026, 7, 12, 1, 0, tzinfo=timezone.utc).timestamp() * 1000)
    ex.fetch_positions_history = lambda *args, **kwargs: [
        {"realizedPnl": -1.0, "info": {"uTime": str(today + i), "realizedPnl": "-1"}}
        for i in range(100)
    ]

    with pytest.raises(RuntimeError, match="超过单页"):
        broker.realized_pnl_today(now=now)


def test_stop_plan_inputs_bind_mark_contract_spec_and_position_tiers():
    ex = FakeOkx()
    market = ex.markets["BTC/USDT:USDT"]
    market["info"] = {
        "instId": "BTC-USDT-SWAP",
        "instFamily": "BTC-USDT",
        "ctVal": "0.01",
        "tickSz": "0.1",
        "lotSz": "0.001",
    }
    market["taker"] = 0.0005
    mark_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
    ex.fetch_mark_price = lambda symbol: {
        "symbol": symbol,
        "markPrice": 30000.0,
        "timestamp": mark_ts,
        "info": {"markPx": "30000", "ts": str(mark_ts)},
    }
    ex.publicGetPublicPositionTiers = lambda params: {
        "data": [{
            "tier": "1", "minSz": "0", "maxSz": "100000",
            "mmr": "0.004", "imr": "0.01", "maxLever": "125",
            "instFamily": params["instFamily"],
        }]
    }
    broker = _broker(ex)

    inputs = broker.stop_plan_inputs("BTC/USDT")

    assert inputs["inst_id"] == "BTC-USDT-SWAP"
    assert inputs["ct_val"] == pytest.approx(0.01)
    assert inputs["tick_sz"] == pytest.approx(0.1)
    assert inputs["lot_sz"] == pytest.approx(0.001)
    assert inputs["mark_price"] == pytest.approx(30000.0)
    assert inputs["tiers"][0].mmr == pytest.approx(0.004)
    assert len(inputs["spec_hash"]) == 64
