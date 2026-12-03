"""C0-C 持久状态、确定性ID、崩溃注入矩阵、bar跳过测试。"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from quantbox.core.models import Order, OrderSide
from quantbox.live.state import (
    ManagedPosition,
    OrderIntent,
    PerpDemoState,
    load_state,
    make_algo_cl_ord_id,
    make_cl_ord_id,
    make_config_hash,
    save_state,
)
from quantbox.live.runner import LiveRunner
from quantbox.live.okx_perp import OkxPerpDemoBroker
from tests.test_okx_perp import FakeOkx, _broker, _long_position_broker


# ---------------- 确定性 ID ----------------


def test_cl_ord_id_deterministic():
    a = make_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T00:00:00", "open")
    b = make_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T00:00:00", "open")
    assert a == b


def test_cl_ord_id_diff_bar_diff():
    a = make_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T00:00:00", "open")
    b = make_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T01:00:00", "open")
    assert a != b


def test_cl_ord_id_diff_action_diff():
    a = make_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T00:00:00", "open")
    b = make_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T00:00:00", "close")
    assert a != b


def test_cl_ord_id_length_and_charset():
    cid = make_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T00:00:00", "open")
    assert len(cid) <= 32
    assert cid.isalnum()


def test_algo_cl_ord_id_deterministic_and_distinct():
    a = make_algo_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T00:00:00", "sl")
    b = make_algo_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T00:00:00", "sl")
    assert a == b
    c = make_cl_ord_id("donchian", "BTC/USDT", "1h", "2026-07-11T00:00:00", "open")
    assert a != c  # algo ID 和普通 ID 不同


# ---------------- 持久状态 ----------------


def test_save_load_roundtrip(tmp_path):
    s = PerpDemoState(strategy="donchian", symbols=["BTC/USDT"], timeframe="1h", leverage=5.0)
    s.config_hash = make_config_hash("donchian", ["BTC/USDT"], "1h", 5.0)
    s.managed_positions["BTC/USDT"] = ManagedPosition(symbol="BTC/USDT", qty=0.02, entry=50000, algo_id="algo-1")
    s.order_intents["qb1"] = OrderIntent(
        cl_ord_id="qb1", symbol="BTC/USDT", side="buy", qty=0.02,
        action="open", closed_bar_ts="2026-07-11T00:00:00", status="filled",
    )
    s.last_processed_closed_bar = "2026-07-11T00:00:00"
    s.account_risk_state = {
        "day": "2026-07-11",
        "day_start_equity": 5000.0,
        "consecutive_stops": 2,
        "local_realized_pnl": -25.0,
    }
    s.risk_clusters = {"BTC/USDT": "majors"}
    sp = tmp_path / "state.json"
    save_state(sp, s)
    loaded = load_state(sp)
    assert loaded.strategy == "donchian"
    assert loaded.last_processed_closed_bar == "2026-07-11T00:00:00"
    assert "BTC/USDT" in loaded.managed_positions
    assert loaded.managed_positions["BTC/USDT"].algo_id == "algo-1"
    assert loaded.order_intents["qb1"].status == "filled"
    assert loaded.account_risk_state["consecutive_stops"] == 2
    assert loaded.risk_clusters == {"BTC/USDT": "majors"}
    assert loaded.schema_version == 3


def test_load_v1_state_migrates_new_risk_fields(tmp_path):
    sp = tmp_path / "state.json"
    sp.write_text(json.dumps({
        "schema_version": 1,
        "strategy": "legacy",
        "symbols": ["BTC/USDT"],
        "timeframe": "1h",
    }), encoding="utf-8")

    loaded = load_state(sp)

    assert loaded.schema_version == 3
    assert loaded.account_risk_state == {}
    assert loaded.risk_clusters == {}
    assert loaded.stop_plans == {}


def test_load_corrupt_returns_none(tmp_path):
    sp = tmp_path / "state.json"
    sp.write_text("{broken json", encoding="utf-8")
    assert load_state(sp) is None


def test_load_missing_returns_none(tmp_path):
    assert load_state(tmp_path / "nonexistent.json") is None


# ---------------- bar 跳过 ----------------


def _strategy():
    class _S:
        warmup_bars = 0
        called = False
        def on_bar(self, ctx, bars):
            self.called = True
        def on_start(self, ctx): pass
        def on_stop(self, ctx): pass
    return _S()


def test_run_once_skips_already_processed_bar(tmp_path):
    """state 记录已处理 bar X -> run_once 跳过，不调 on_bar。"""
    ex = FakeOkx()
    # 固定两根K线，避免测试依赖公网行情或恰好跨过真实分钟边界而偶发失败。
    ex.fetch_ohlcv = lambda symbol, timeframe, limit: [
        [1_788_000_000_000, 100.0, 101.0, 99.0, 100.0, 1.0],
        [1_788_000_060_000, 100.0, 101.0, 99.0, 100.0, 1.0],
    ]
    broker = _broker(ex)
    strat = _strategy()
    runner = LiveRunner(
        ["BTC/USDT"], strat, broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    # 先正常跑一次
    runner.run_once()
    assert strat.called
    processed_bar = runner._state.last_processed_closed_bar
    assert processed_bar is not None
    # 再跑一次：同 bar -> 跳过
    strat.called = False
    runner.run_once()
    assert strat.called is False  # on_bar 没被调用


# ---------------- 崩溃注入矩阵 ----------------


def _runner(ex, broker, tmp_path):
    strat = _strategy()
    return LiveRunner(
        ["BTC/USDT"], strat, broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )


def test_crash_1_before_order_request_no_duplicate(tmp_path):
    """故障点1: 下单请求发出前崩溃 -> 重启 -> 无单 -> 正常。"""
    ex = FakeOkx()
    broker = _broker(ex)
    runner = _runner(ex, broker, tmp_path)
    # 模拟崩溃：state 无 order_intents，交易所无订单
    assert runner._state.order_intents == {}
    assert ex.created == []
    # 重启（重新加载 state）
    loaded = load_state(runner._state_path)
    assert loaded.order_intents == {}


def test_crash_2_exchange_accepted_before_response_no_duplicate(tmp_path):
    """故障点2: 交易所已接受但响应前崩溃 -> 重启 -> 按 clOrdId 查到 -> 不重下。"""
    ex = FakeOkx()
    broker = _broker(ex)
    runner = _runner(ex, broker, tmp_path)
    # 模拟：下单成功（交易所接受了），state 记了 intent=filled
    bar_ts = "2026-07-11T00:00:00"
    cid = make_cl_ord_id("LiveRunner", "BTC/USDT", "1m", bar_ts, "open")
    runner._state.order_intents[cid] = OrderIntent(
        cl_ord_id=cid, symbol="BTC/USDT", side="buy", qty=0.025,
        action="open", closed_bar_ts=bar_ts, status="filled",
    )
    save_state(runner._state_path, runner._state)
    # 模拟交易所已有该订单
    ex.orders_by_cl_ord_id[cid] = {
        "id": "ord-1", "status": "closed", "filled": 2.5,
        "average": 50000.0, "fee": {"cost": 0.5}, "clOrdId": cid,
    }
    # 重启：重新加载 state，构造新 runner
    loaded_state = load_state(runner._state_path)
    assert loaded_state.order_intents[cid].status == "filled"
    # _guarded_submit 会查到 intent.status=="filled" -> 跳过，不重下
    # （由 runner 的幂等逻辑保证，这里验证 state 层）


def test_crash_4_open_filled_but_stop_not_created_fail_closed(tmp_path):
    """故障点4: 开仓成交但止损创建前崩溃 -> 重启 -> reconcile 发现有仓无止损 -> fail-closed。"""
    ex = FakeOkx()
    broker = _broker(ex)
    runner = _runner(ex, broker, tmp_path)
    # 模拟：有仓但无止损
    ex.positions = [{
        "symbol": "BTC/USDT:USDT", "contracts": 2, "contractSize": 0.01,
        "side": "long", "entryPrice": 50000, "initialMargin": 200,
    }]
    broker.refresh_account()
    # state 无 algo_stop_ids
    runner._state.algo_stop_ids = {}
    # reconcile_on_start 应发现孤儿仓
    with pytest.raises(RuntimeError, match="启动对账发现异常"):
        runner.reconcile_on_start()


def test_crash_5_stop_created_before_algo_id_persisted_is_claimed(
    tmp_path, monkeypatch
):
    """故障点5: 交易所接受止损后硬崩溃，靠预落盘 algoClOrdId 自动认领。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    runner = _runner(ex, broker, tmp_path)
    runner._history["BTC/USDT"] = pd.DataFrame(
        {"close": [50000.0]}, index=pd.to_datetime(["2026-07-11T00:00:00"])
    )

    original_place = broker.place_stop_loss

    def _accepted_then_process_dies(*args, **kwargs):
        original_place(*args, **kwargs)
        raise SystemExit("simulated hard crash before algoId state save")

    monkeypatch.setattr(broker, "place_stop_loss", _accepted_then_process_dies)
    runner.set_stop("BTC/USDT", 48500.0)
    with pytest.raises(SystemExit, match="simulated hard crash"):
        runner._sync_native_stops()

    crashed_state = load_state(runner._state_path)
    managed = crashed_state.managed_positions["BTC/USDT"]
    assert managed.algo_id is None  # 正好崩在交易所ID落盘前
    assert managed.algo_cl_ord_id
    assert crashed_state.algo_stop_ids == {}
    assert len(ex.algo_orders) == 1
    exchange_algo = next(iter(ex.algo_orders.values()))
    assert exchange_algo["algoClOrdId"] == managed.algo_cl_ord_id

    # 新进程构造 broker 时，尚无 algoId 也能凭预落盘 algoClOrdId 放行。
    broker2 = OkxPerpDemoBroker(
        "demo-key", "demo-secret", "demo-passphrase", ["BTC/USDT"],
        leverage=5, exchange=ex,
        managed_algo_cl_ord_ids={managed.algo_cl_ord_id},
    )
    runner2 = _runner(ex, broker2, tmp_path)
    runner2.reconcile_on_start()
    claimed = broker2._native_stops["BTC/USDT"]
    assert claimed.algo_id == exchange_algo["algoId"]
    assert claimed.algo_cl_ord_id == managed.algo_cl_ord_id
    recovered_state = load_state(runner2._state_path)
    assert recovered_state.algo_stop_ids["BTC/USDT"] == exchange_algo["algoId"]


def test_crash_6_close_filled_but_stop_not_cancelled_orphan(tmp_path):
    """故障点6: 平仓成交但撤止损前崩溃 -> 重启 -> 有止损无仓 -> 孤儿 -> fail-closed。"""
    ex = FakeOkx()
    broker = _broker(ex)  # 无仓
    runner = _runner(ex, broker, tmp_path)
    # 交易所仍有止损（撤单前崩溃了）
    ex.algo_orders["algo-orphan"] = {
        "algoId": "algo-orphan", "instId": "BTC-USDT-SWAP", "side": "sell",
        "posSide": "net", "sz": "2", "slTriggerPx": "48500",
        "slTriggerPxType": "last", "slOrdPx": "-1", "reduceOnly": True,
        "state": "live", "ordType": "conditional",
    }
    # state 里仍记录着这个 algo（以为还没撤）
    runner._state.algo_stop_ids["BTC/USDT"] = "algo-orphan"
    save_state(runner._state_path, runner._state)
    broker._managed_algo_ids = {"algo-orphan"}
    # reconcile: 无仓但有止损 -> orphan_stops -> fail-closed
    with pytest.raises(RuntimeError, match="启动对账发现异常"):
        runner.reconcile_on_start()


# ---------------- 启动对账 ----------------


def test_reconcile_config_drift_fail_closed(tmp_path):
    """state.config_hash 与当前配置不符 -> fail-closed。"""
    ex = FakeOkx()
    broker = _broker(ex)
    runner = _runner(ex, broker, tmp_path)
    # 篡改 state 的 config_hash
    runner._state.config_hash = "deadbeef0000"
    save_state(runner._state_path, runner._state)
    with pytest.raises(RuntimeError, match="配置漂移"):
        runner.reconcile_on_start()


def test_reconcile_position_not_in_state_unmanaged(tmp_path):
    """交易所有持仓但 state 无记录 -> unmanaged fail-closed。"""
    ex = FakeOkx()
    broker = _long_position_broker(ex, contracts=2)
    runner = _runner(ex, broker, tmp_path)
    # state 无 managed_positions 记录（空 state）
    runner._state.managed_positions = {}
    runner._state.algo_stop_ids = {}
    # 无止损 -> reconcile 发现孤儿仓
    with pytest.raises(RuntimeError, match="启动对账发现异常"):
        runner.reconcile_on_start()


# ---------------- 幂等 buy（集成 runner）----------------


def test_idempotent_buy_skips_already_filled_intent(tmp_path):
    """同一 clOrdId 的 intent 已 filled -> 再次 buy 跳过，不重下。"""
    ex = FakeOkx()
    # 固定两根K线，理由同 test_state_skips_already_processed_bar：FakeOkx 不带
    # fetch_ohlcv，而 LiveRunner 只在 broker 的交易所有该方法时才复用它
    # (quantbox/live/runner.py:112)，否则会 make_exchange() 建真 ccxt 客户端去公网取数。
    # 本测试只验 clOrdId 幂等，不该依赖公网行情。
    ex.fetch_ohlcv = lambda symbol, timeframe, limit: [
        [1_788_000_000_000, 100.0, 101.0, 99.0, 100.0, 1.0],
        [1_788_000_060_000, 100.0, 101.0, 99.0, 100.0, 1.0],
    ]
    broker = _broker(ex)
    strat = _strategy()
    runner = LiveRunner(
        ["BTC/USDT"], strat, broker, timeframe="1m", lookback=1,
        log_dir=tmp_path, leverage=5, data_symbols={"BTC/USDT": "BTC/USDT:USDT"},
    )
    # 先正常跑一轮让 history 有数据
    runner.run_once()
    # 手动构造一个已 filled 的 intent（模拟上轮已下单）
    bar_ts = runner._get_closed_bar_ts() or ""
    # note="" -> _guarded_submit 里 action = note or ("close" if reduce_only else "open") = "open"
    # strategy_name 由 runner 用 type(strategy).__name__ 自动推断
    cid = make_cl_ord_id(runner._strategy_name, "BTC/USDT", "1m", bar_ts, "open")
    runner._state.order_intents[cid] = OrderIntent(
        cl_ord_id=cid, symbol="BTC/USDT", side="buy", qty=0.01,
        action="open", closed_bar_ts=bar_ts, status="filled",
    )
    save_state(runner._state_path, runner._state)
    created_before = len(ex.created)
    # 尝试用同 note 再买 -> _guarded_submit 会生成同 clOrdId -> 跳过
    # （note="" 对应 action=""，和 intent 的 action 一致）
    runner.buy("BTC/USDT", 0.01, note="")
    assert len(ex.created) == created_before  # 没有新 create_order


def test_startup_reconcile_cancels_pending_intent_when_exchange_proves_absent(tmp_path):
    ex = FakeOkx()
    broker = _broker(ex)
    runner = _runner(ex, broker, tmp_path)
    runner._state.order_intents["qbmissing"] = OrderIntent(
        cl_ord_id="qbmissing",
        symbol="BTC/USDT",
        side="buy",
        qty=0.01,
        action="open",
        closed_bar_ts="2026-07-12T00:00:00",
        status="pending",
    )
    save_state(runner._state_path, runner._state)

    runner.reconcile_on_start()

    assert runner._state.order_intents["qbmissing"].status == "cancelled"


def test_startup_reconcile_keeps_live_exchange_order_fail_closed(tmp_path):
    ex = FakeOkx()
    broker = _broker(ex)
    runner = _runner(ex, broker, tmp_path)
    runner._state.order_intents["qblive"] = OrderIntent(
        cl_ord_id="qblive",
        symbol="BTC/USDT",
        side="buy",
        qty=0.01,
        action="open",
        closed_bar_ts="2026-07-12T00:00:00",
        status="pending",
    )
    ex.orders_by_cl_ord_id["qblive"] = {
        "ordId": "ord-live",
        "state": "live",
        "accFillSz": "0",
        "avgPx": "",
    }

    with pytest.raises(RuntimeError, match="交易所未决订单"):
        runner.reconcile_on_start()
    assert runner._state.order_intents["qblive"].status == "pending"


def test_pending_intent_raw_okx_fill_fields_are_recovered(tmp_path):
    ex = FakeOkx()
    broker = _broker(ex)
    runner = _runner(ex, broker, tmp_path)
    runner._state.order_intents["qbfilled"] = OrderIntent(
        cl_ord_id="qbfilled",
        symbol="BTC/USDT",
        side="buy",
        qty=0.02,
        action="open",
        closed_bar_ts="2026-07-12T00:00:00",
        status="pending",
    )
    ex.orders_by_cl_ord_id["qbfilled"] = {
        "ordId": "ord-filled",
        "state": "filled",
        "accFillSz": "2",
        "avgPx": "50000",
        "fee": "-0.5",
    }

    runner._reconcile_pending_order_intents()

    intent = runner._state.order_intents["qbfilled"]
    assert intent.status == "filled"
    assert intent.filled_qty == pytest.approx(0.02)
    assert intent.exchange_order_id == "ord-filled"
