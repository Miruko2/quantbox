"""C0-C 幂等下单与 pre-retry 查询测试。"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
import ccxt

from quantbox.core.models import Order, OrderSide, OrderStatus
from quantbox.live.okx_perp import OkxPerpDemoBroker
from quantbox.live.state import make_cl_ord_id, make_algo_cl_ord_id
from tests.test_okx_perp import FakeOkx, _broker, _long_position_broker


# ---------------- query_order_by_cl_ord_id ----------------


def test_query_order_by_cl_ord_id_exists():
    """下单后按 clOrdId 能查到。"""
    ex = FakeOkx()
    broker = _broker(ex)
    order = Order("BTC/USDT", OrderSide.BUY, 0.025, created_at=datetime.now(timezone.utc))
    cid = "qbtest123"
    order._cl_ord_id = cid
    broker.submit(order, 50000)
    found = broker.query_order_by_cl_ord_id(cid)
    assert found is not None
    assert found.get("clOrdId") == cid
    assert ex.order_query_params[-1] == {
        "clOrdId": cid,
        "instId": "BTC-USDT-SWAP",
    }


def test_query_order_by_cl_ord_id_not_exists():
    """不存在的 clOrdId 返回 None。"""
    ex = FakeOkx()
    broker = _broker(ex)
    assert broker.query_order_by_cl_ord_id("nonexistent") is None


def test_query_order_by_cl_ord_id_network_unknown_raises():
    """查询失败是未知态，不能伪装成“不存在”。"""
    ex = FakeOkx()
    broker = _broker(ex)
    ex.order_query_raise = ConnectionError("down")
    with pytest.raises(RuntimeError, match="结果未知，禁止重下"):
        broker.query_order_by_cl_ord_id("qbunknown")


def test_query_order_by_cl_ord_id_definite_not_found_is_none():
    ex = FakeOkx()
    broker = _broker(ex)
    ex.order_query_raise = ccxt.OrderNotFound("51603 order does not exist")
    assert broker.query_order_by_cl_ord_id("qbmissing") is None


# ---------------- submit 幂等 ----------------


def test_submit_with_cl_ord_id_first_time_places_order():
    """首次带 clOrdId 下单 -> 正常成交。"""
    ex = FakeOkx()
    broker = _broker(ex)
    order = Order("BTC/USDT", OrderSide.BUY, 0.025, created_at=datetime.now(timezone.utc))
    order._cl_ord_id = "qbfirst001"
    fill = broker.submit(order, 50000)
    assert fill is not None
    assert fill.qty == pytest.approx(0.025)
    assert len(ex.created) == 1


def test_submit_with_cl_ord_id_second_time_skips_duplicate():
    """同 clOrdId 第二次调 -> 查到已成交 -> 返回缓存 Fill，不重复下单。"""
    ex = FakeOkx()
    broker = _broker(ex)
    # 首次下单
    order1 = Order("BTC/USDT", OrderSide.BUY, 0.025, created_at=datetime.now(timezone.utc))
    order1._cl_ord_id = "qbdup001"
    fill1 = broker.submit(order1, 50000)
    assert fill1 is not None
    assert len(ex.created) == 1
    # 第二次同 clOrdId
    order2 = Order("BTC/USDT", OrderSide.BUY, 0.025, created_at=datetime.now(timezone.utc))
    order2._cl_ord_id = "qbdup001"
    fill2 = broker.submit(order2, 50000)
    # 应返回缓存 Fill（不重下）
    assert fill2 is not None
    assert fill2.qty == pytest.approx(0.025)
    assert len(ex.created) == 1  # 没有第二次 create_order


def test_submit_query_unknown_never_places_order():
    """pre-retry 查询断网时必须 fail-closed，不能继续 create_order。"""
    ex = FakeOkx()
    broker = _broker(ex)
    ex.order_query_raise = TimeoutError("lookup timeout")
    order = Order("BTC/USDT", OrderSide.BUY, 0.025, created_at=datetime.now(timezone.utc))
    order._cl_ord_id = "qbunknownsubmit"
    with pytest.raises(RuntimeError, match="禁止重下"):
        broker.submit(order, 50000)
    assert ex.created == []


# ---------------- place_stop_loss 幂等 ----------------


def test_place_stop_loss_with_algo_cl_ord_id_first_time():
    """首次带 algoClOrdId 挂止损 -> 正常创建。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    acoid = "qaslv1001"
    stop = broker.place_stop_loss("BTC/USDT", 0.02, 49000.0, algo_cl_ord_id=acoid)
    assert stop.algo_id.startswith("algo-")
    assert stop.algo_cl_ord_id == acoid
    assert len(ex.algo_orders) == 1


def test_place_stop_loss_with_algo_cl_ord_id_second_time_claims_existing():
    """同 algoClOrdId 第二次调 -> 查到已有 -> 认领，不重挂。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    acoid = "qaslv2002"
    stop1 = broker.place_stop_loss("BTC/USDT", 0.02, 49000.0, algo_cl_ord_id=acoid)
    algo_id_first = stop1.algo_id
    # 清除本地视图模拟"忘记"已挂
    broker._native_stops.clear()
    # 第二次同 algoClOrdId
    stop2 = broker.place_stop_loss("BTC/USDT", 0.02, 49000.0, algo_cl_ord_id=acoid)
    assert stop2.algo_id == algo_id_first  # 认领了同一个
    assert len(ex.algo_orders) == 1  # 没有第二个


def test_place_stop_loss_query_unknown_never_creates_algo():
    """算法单查重失败时禁止尝试创建第二个止损。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    ex.algo_query_raise = TimeoutError("lookup timeout")
    with pytest.raises(RuntimeError, match="结果未知，禁止重挂"):
        broker.place_stop_loss(
            "BTC/USDT", 0.02, 49000.0, algo_cl_ord_id="qaunknownstop"
        )
    assert ex.algo_orders == {}


# ---------------- _assert_no_unmanaged_algo_stops ----------------


def test_assert_no_unmanaged_algo_allows_managed():
    """managed_algo_ids 里的 algo 被放行。"""
    ex = FakeOkx()
    ex.algo_orders["algo-mine"] = {
        "algoId": "algo-mine", "instId": "BTC-USDT-SWAP", "side": "sell",
        "posSide": "net", "sz": "1", "slTriggerPx": "48000",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    # 传 managed_algo_ids 包含 algo-mine -> 不应抛
    broker = OkxPerpDemoBroker(
        "k", "s", "p", ["BTC/USDT"], leverage=5, exchange=ex,
        managed_algo_ids={"algo-mine"},
    )
    assert broker is not None


def test_assert_no_unmanaged_algo_rejects_unmanaged():
    """不在 managed_algo_ids 里的 algo 被拒绝。"""
    ex = FakeOkx()
    ex.algo_orders["algo-stranger"] = {
        "algoId": "algo-stranger", "instId": "BTC-USDT-SWAP", "side": "sell",
        "posSide": "net", "sz": "1", "slTriggerPx": "48000",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    with pytest.raises(RuntimeError, match="未托管"):
        OkxPerpDemoBroker(
            "k", "s", "p", ["BTC/USDT"], leverage=5, exchange=ex,
            managed_algo_ids={"algo-mine"},  # 不含 algo-stranger
        )


def test_assert_no_unmanaged_algo_allows_pre_persisted_client_id():
    """尚未拿到 algoId 时，预先落盘的 algoClOrdId 也能证明所有权。"""
    ex = FakeOkx()
    ex.algo_orders["algo-after-crash"] = {
        "algoId": "algo-after-crash", "algoClOrdId": "qapersisted001",
        "instId": "BTC-USDT-SWAP", "side": "sell", "posSide": "net",
        "sz": "1", "slTriggerPx": "48000", "slTriggerPxType": "last",
        "slOrdPx": "-1", "reduceOnly": True, "state": "live",
        "ordType": "conditional",
    }
    broker = _broker(ex, managed_algo_cl_ord_ids={"qapersisted001"})
    assert broker is not None
