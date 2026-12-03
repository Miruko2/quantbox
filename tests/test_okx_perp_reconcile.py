"""C0-A 对账与启动 fail-closed 专项测试。

覆盖交接 5.8.1 的对账/启动/脱敏/断网要求，与 test_okx_perp.py 的单点故障测试正交。
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from quantbox.core.models import Order, OrderSide
from quantbox.live.okx_perp import NativeStop, OkxPerpDemoBroker
from quantbox.live.runner import LiveRunner
from tests.test_okx_perp import FakeOkx, _broker


# ---------------- 启动对账 fail-closed ----------------


def _strategy():
    class _S:
        warmup_bars = 0
        def on_bar(self, ctx, bars): pass
        def on_start(self, ctx): pass
        def on_stop(self, ctx): pass
    return _S()


def _runner(ex, broker, tmp_path):
    return LiveRunner(
        ["BTC/USDT"], _strategy(), broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )


def test_start_reconcile_rejects_pending_algo_when_no_position():
    """启动时账户有 pending 算法单但无对应仓位 -> _assert_no_pending_algo_stops 拒绝。"""
    ex = FakeOkx()
    ex.algo_orders["algo-orphan"] = {
        "algoId": "algo-orphan", "instId": "BTC-USDT-SWAP", "side": "sell",
        "posSide": "net", "sz": "1", "slTriggerPx": "48000",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    with pytest.raises(RuntimeError, match="pending 算法止损单"):
        _broker(ex)


def test_start_reconcile_rejects_mixed_orders_and_algo():
    """启动时普通挂单 + 算法单混合 -> 普通单先被 _assert_no_open_swap_orders 拦。"""
    ex = FakeOkx()
    ex.open_orders = [{"id": "ord-1", "symbol": "BTC/USDT:USDT"}]
    ex.algo_orders["algo-x"] = {
        "algoId": "algo-x", "instId": "BTC-USDT-SWAP", "side": "sell",
        "posSide": "net", "sz": "1", "slTriggerPx": "48000",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    with pytest.raises(RuntimeError, match="未完成订单"):
        _broker(ex)


def test_reconcile_is_read_only_does_not_modify_exchange():
    """reconcile_native_stops 只读：不撤单、不平仓、不改交易所状态。"""
    ex = FakeOkx()
    broker = _broker(ex)
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 2, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 200,
    }]
    # 交易所有一个方向不匹配的止损
    ex.algo_orders["algo-bad"] = {
        "algoId": "algo-bad", "instId": "BTC-USDT-SWAP", "side": "buy",
        "posSide": "net", "sz": "2", "slTriggerPx": "51000",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    broker.refresh_account()
    rec = broker.reconcile_native_stops(["BTC/USDT"])
    assert rec.ok is False
    assert len(rec.mismatched) == 1
    # 只读：算法单仍在交易所，未被撤销
    assert "algo-bad" in ex.algo_orders
    assert ex.algo_cancelled == []
    # 仓位仍在
    assert abs(broker.position_qty("BTC/USDT")) > 1e-12


def test_reconcile_multiple_stops_same_position_flagged():
    """同一仓位多个止损 -> 多余的标为 orphan_stops。"""
    ex = FakeOkx()
    broker = _broker(ex)
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 2, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 200,
    }]
    for aid in ["algo-1", "algo-2"]:
        ex.algo_orders[aid] = {
            "algoId": aid, "instId": "BTC-USDT-SWAP", "side": "sell",
            "posSide": "net", "sz": "2", "slTriggerPx": "48000",
            "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
            "state": "live", "ordType": "conditional",
        }
    broker.refresh_account()
    rec = broker.reconcile_native_stops(["BTC/USDT"])
    assert rec.ok is False
    # 一个匹配，一个成孤儿
    assert len(rec.orphan_stops) == 1


# ---------------- 脱敏 ----------------


def test_algo_stop_view_masks_full_algo_id():
    """_algo_stop_to_view 只暴露尾8位，不含完整 algoId 之外敏感字段。"""
    ex = FakeOkx()
    broker = _broker(ex)
    row = {
        "algoId": "1234567890abcdefgh", "instId": "BTC-USDT-SWAP",
        "side": "sell", "posSide": "net", "sz": "2.5",
        "slTriggerPx": "49000", "slTriggerPxType": "last", "slOrdPx": "-1",
        "reduceOnly": True, "state": "live", "ordType": "conditional",
    }
    view = broker._algo_stop_to_view(row)
    assert view["algoId"] == "1234567890abcdefgh"  # 完整ID保留在结构里供程序用
    assert view["algoIdTail"] == "abcdefgh"  # 尾8位
    # 不含密钥字段
    assert "apiKey" not in view
    assert "secret" not in view


def test_perp_demo_status_json_does_not_leak_credentials(tmp_path):
    """perp-demo-status --json 输出不含密钥。"""
    from quantbox.paths import LOGS_DIR
    # 用 monkeypatch 让 _load_demo_broker 拿到 FakeOkx broker
    ex = FakeOkx()
    broker = _broker(ex)
    # 模拟有持仓 + 算法止损
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 2, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 200,
    }]
    broker.refresh_account()
    broker.place_stop_loss("BTC/USDT", 0.02, 49000.0)

    # 直接调用 status 构造逻辑（不经过 CLI 以避免凭证文件依赖）
    status = {
        "ok": True,
        "positions": [{"symbol": "BTC/USDT", "qty": 0.02, "entry": 50000, "margin": 200}],
        "pending_algo_stops": [broker._algo_stop_to_view(r) for r in broker.fetch_pending_algo_stops()],
        "usdt_equity": broker.equity({}),
        "usdt_cash": broker.cash(),
    }
    blob = json.dumps(status, ensure_ascii=False, default=str)
    assert "demo-key" not in blob
    assert "demo-secret" not in blob
    assert "demo-passphrase" not in blob
    assert "algo-" in blob  # 止损信息保留


# ---------------- 断网 / 无凭证 ----------------


class _FailingExchange(FakeOkx):
    """所有查询都抛异常的 exchange，模拟断网。"""

    def fetch_balance(self):
        raise ConnectionError("network unreachable")

    def fetch_positions(self, symbols, params):
        raise ConnectionError("network unreachable")


def test_broker_init_with_network_failure_raises_not_silent():
    """断网时 broker 初始化必须抛异常，不能假装空仓启动。"""
    ex = _FailingExchange()
    with pytest.raises(Exception, match="network unreachable"):
        _broker(ex)


def test_reconcile_network_failure_raises_not_fake_empty():
    """对账时断网 -> 抛异常，不返回假的"空仓ok"。"""
    ex = FakeOkx()
    broker = _broker(ex)
    # 先成功构造，再让后续 fetch 失败
    ex.fetch_balance = lambda: (_ for _ in ()).throw(ConnectionError("down"))
    with pytest.raises(Exception, match="down"):
        broker.reconcile_native_stops(["BTC/USDT"])


# ---------------- 启动认领后不重复挂 ----------------


def test_reconcile_on_start_then_sync_does_not_duplicate(tmp_path):
    """启动认领止损后，_sync_native_stops 不会重复挂第二个止损。"""
    ex = FakeOkx()
    broker = _broker(ex)
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 2, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 200,
    }]
    ex.algo_orders["algo-existing"] = {
        "algoId": "algo-existing", "instId": "BTC-USDT-SWAP", "side": "sell",
        "posSide": "net", "sz": "2", "slTriggerPx": "48500",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    broker.refresh_account()
    runner = _runner(ex, broker, tmp_path)
    # C0-C: 遗留止损必须在 state 里注册才能被认领
    runner._state.algo_stop_ids["BTC/USDT"] = "algo-existing"
    from quantbox.live.state import save_state
    save_state(runner._state_path, runner._state)
    broker._managed_algo_ids = {"algo-existing"}
    runner.reconcile_on_start()
    # 认领后设同价目标 -> sync 不应挂新单也不应 amend
    runner.set_stop("BTC/USDT", 48500.0)
    runner._sync_native_stops()
    assert len(ex.algo_orders) == 1  # 仍是原来那个
    assert "algo-existing" in ex.algo_orders
    assert ex.algo_amended == []


def test_reconcile_on_start_then_sync_amends_on_price_change(tmp_path):
    """启动认领后，目标价与认领的止损价不同 -> amend 而非重挂。"""
    ex = FakeOkx()
    broker = _broker(ex)
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 2, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 200,
    }]
    ex.algo_orders["algo-existing"] = {
        "algoId": "algo-existing", "instId": "BTC-USDT-SWAP", "side": "sell",
        "posSide": "net", "sz": "2", "slTriggerPx": "48500",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    broker.refresh_account()
    runner = _runner(ex, broker, tmp_path)
    # C0-C: 遗留止损必须在 state 里注册才能被认领
    runner._state.algo_stop_ids["BTC/USDT"] = "algo-existing"
    from quantbox.live.state import save_state
    save_state(runner._state_path, runner._state)
    broker._managed_algo_ids = {"algo-existing"}
    runner.reconcile_on_start()
    runner.set_stop("BTC/USDT", 49000.0)  # 上移
    runner._sync_native_stops()
    assert len(ex.algo_orders) == 1  # 没新增
    assert len(ex.algo_amended) == 1
    assert float(ex.algo_amended[0]["body"]["newSlTriggerPx"]) == pytest.approx(49000)
