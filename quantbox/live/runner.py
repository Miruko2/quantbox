"""实时运行引擎: 定时拉最新K线 -> 驱动策略 -> guard风控 -> 通过Broker下单。

与回测引擎实现同一个 Context 接口, 策略代码无需修改。
借鉴 OpenAlice 的设计:
- guard pipeline: 每笔订单先过风控链(白名单/仓位上限/冷却), 再到broker
- account snapshot: 每轮记录权益快照到 logs/equity.jsonl, 供面板画权益曲线
- 结构化事件日志: 信号/成交/拒单写入 logs/events.jsonl
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantbox.core.models import Market, Order, OrderSide
from quantbox.core.portfolio import Portfolio
from quantbox.core.strategy import Strategy
from quantbox.data import crypto
from quantbox.live.broker import Broker
from quantbox.live.guards import Guard, GuardContext
from quantbox.live.heartbeat import HeartbeatWriter
from quantbox.live.state import (
    ManagedPosition,
    OrderIntent,
    PerpDemoState,
    load_state,
    make_cl_ord_id,
    make_algo_cl_ord_id,
    make_config_hash,
    record_action,
    save_state,
)
from quantbox.paths import LOGS_DIR

TIMEFRAME_SECONDS = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "4h": 14400, "1d": 86400,
}

LOG_DIR = LOGS_DIR


@dataclass(frozen=True)
class _OpenAuthorization:
    """A one-shot account-risk authorization bound to one immutable StopPlan."""

    basket_id: str
    plan_hash: str
    side: OrderSide
    max_qty_base: float
    cluster: str


@dataclass
class _BasketOpenState:
    basket_id: str
    symbols: tuple[str, ...]
    pending: set[str] = field(default_factory=set)
    filled: set[str] = field(default_factory=set)


class LiveRunner:
    """加密货币实时运行(A股自动实盘需券商接口, 暂不支持)。"""

    def __init__(
        self,
        symbols: list[str],
        strategy: Strategy,
        broker: Broker,
        timeframe: str = "1h",
        exchange_id: str = "okx",
        lookback: int = 300,
        guards: list[Guard] | None = None,
        log_dir: str | Path = LOG_DIR,
        leverage: float = 1.0,
        data_symbols: dict[str, str] | None = None,
        strategy_name: str = "",
        state_path: str | Path | None = None,
        ws_monitor=None,
        account_guard=None,
    ) -> None:
        self.symbols = symbols
        self.strategy = strategy
        self.broker = broker
        # R2.1-B: 账户运行时风控器（可选接入）。一旦挂上，futures 开仓在 broker.submit
        # 之前必须先拿到该 symbol 的 ALLOW 预留（reduceOnly/平仓永远放行）。
        self._account_guard = account_guard
        # symbol -> 一次性开仓授权。授权必须同时绑定 reservation/plan_hash/方向/最大数量，
        # 不能只按 symbol 放行，否则多头计划可被反向卖单消费。
        self._authorized_reservations: dict[str, _OpenAuthorization] = {}
        self._basket_authorizations: dict[str, _BasketOpenState] = {}
        # R2.1-C: symbol -> 已冻结的 StopPlan（同源：入场前检查 -> 开仓 -> 原生止损确认）
        self._active_plans: dict[str, object] = {}
        # symbol -> 保护缺失起始 monotonic 时间（用于 max_exit_latency 内重查/紧急减仓）
        self._protection_missing_since: dict[str, float] = {}
        # 开仓成交相对 plan 的允许偏差（不得靠扩大计划来吸收超额成交）
        self._plan_fill_qty_tol = 0.02   # 实际张数不得超过计划 2%
        self._plan_fill_px_tol = 0.005   # 成交均价相对 entry 不得差于 0.5%
        self.timeframe = timeframe
        self.lookback = max(lookback, strategy.warmup_bars + 10)
        self.futures = broker.is_futures
        # 永续必须用合约K线；优先复用broker上已配置好的swap交易所，避免现货价驱动合约策略。
        broker_ex = getattr(broker, "exchange", None)
        if self.futures and broker_ex is not None and hasattr(broker_ex, "fetch_ohlcv"):
            self.exchange = broker_ex
        elif self.futures:
            self.exchange = crypto.make_exchange(
                exchange_id, options={"defaultType": "swap"}
            )
        else:
            self.exchange = crypto.make_exchange(exchange_id)
        if data_symbols is not None:
            self.data_symbols = dict(data_symbols)
        elif self.futures:
            self.data_symbols = {
                symbol: symbol if ":" in symbol else f"{symbol}:USDT"
                for symbol in symbols
            }
        else:
            self.data_symbols = {symbol: symbol for symbol in symbols}
        self.guards = guards or []
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._history: dict[str, pd.DataFrame] = {}
        self._stops: dict[str, float] = {}  # 保护性止损价(每轮检查, 本地兜底)
        # C0-A: 策略通过 set_stop 写"目标止损价"；真正挂/改/撤交易所原生止损
        # 在 on_bar 之后的 _sync_native_stops 里收敛，避免无仓位误挂和 ratchet 重复 amend。
        self._stop_target: dict[str, float | None] = {}
        # 任一原生止损保护操作失败后置 True，_guarded_submit 拒绝开新仓（减仓放行）。
        self._native_stop_fail_closed: bool = False
        self._leverage = max(1.0, leverage) if self.futures else 1.0
        # C0-B: 独立定时心跳（daemon 线程，30s 原子写入），与 _snapshot 解耦。
        self._heartbeat = HeartbeatWriter(
            self.log_dir / "live_heartbeat.json",
            interval=30.0,
            history_path=self.log_dir / "live_heartbeat_history.jsonl",
        )
        self._heartbeat.update(
            mode="futures" if self.futures else "spot",
            symbols=self.symbols,
            timeframe=self.timeframe,
        )
        # C0-C: 持久状态文件（崩溃重启恢复用）。
        self._strategy_name = strategy_name or type(strategy).__name__
        self._state_path = Path(state_path) if state_path else self.log_dir / "perp_demo_state.json"
        self._state = load_state(self._state_path)
        expected_hash = make_config_hash(self._strategy_name, self.symbols, self.timeframe, self._leverage)
        if self._state is None:
            self._state = PerpDemoState(
                strategy=self._strategy_name,
                symbols=list(self.symbols),
                timeframe=self.timeframe,
                leverage=self._leverage,
                config_hash=expected_hash,
            )
            save_state(self._state_path, self._state)
        if self._account_guard is not None:
            # 损坏的风控持久状态不能静默按 0 恢复；构造阶段直接失败，保持 fail-closed。
            self._account_guard.restore_runtime_state(self._state.account_risk_state)
        self._restore_stop_plans_from_state()
        self._heartbeat.update(state_file_ok=True, config_hash=self._state.config_hash)
        self._ws_monitor = ws_monitor
        self._ws_reconcile_requested = threading.Event()
        if self._ws_monitor is not None:
            self._ws_monitor.set_callbacks(
                self._on_ws_event,
                self._request_ws_reconcile,
            )
        if self.futures:
            # 期货: 策略直接读broker的FuturesPortfolio(共享对象, 永远与账户一致)
            self.portfolio = broker.portfolio
        else:
            # 现货: portfolio仅作为策略可见的账户视图, 真实状态在broker
            self.portfolio = Portfolio(broker.cash())

    # ---------------- 结构化日志 ----------------

    def _append_jsonl(self, filename: str, record: dict) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(), **record}
        with (self.log_dir / filename).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _event(self, kind: str, message: str, **extra) -> None:
        self._append_jsonl("events.jsonl", {"kind": kind, "message": message, **extra})
        print(f"[{self.now:%Y-%m-%d %H:%M:%S}] [{kind}] {message}")
        # C0-B: error 事件同步到心跳，外部监测能看到最后一次错误。
        if kind == "error":
            self._heartbeat.update(last_error=message)
        elif kind in ("fill", "native_stop", "native_stop_error"):
            self._heartbeat.update(
                last_order_event_at=datetime.now(timezone.utc).isoformat()
            )

    def _snapshot(self) -> None:
        """每轮记录账户快照(现金/持仓/权益), 面板用它画权益曲线。"""
        prices = {s: self.price(s) for s in self.symbols if s in self._history}
        positions = {}
        cash = self.broker.cash()

        if self.futures:
            for symbol, pos in self.broker.portfolio.positions.items():
                if abs(pos.qty) > 1e-12:
                    px = prices.get(symbol, pos.entry)
                    positions[symbol] = {
                        "qty": pos.qty,
                        "price": px,
                        "entry": pos.entry,
                        "margin": pos.margin,
                        "upnl": pos.upnl(px),
                        "value": pos.margin + pos.upnl(px),
                    }
            equity = self.broker.equity(prices)
            market_value = equity - cash
        else:
            market_value = 0.0
            for symbol in self.symbols:
                qty = self.broker.position_qty(symbol)
                if qty > 0:
                    px = prices.get(symbol, 0.0)
                    positions[symbol] = {"qty": qty, "price": px, "value": qty * px}
                    market_value += qty * px
            equity = cash + market_value

        self._append_jsonl(
            "equity.jsonl",
            {
                "cash": cash,
                "market_value": market_value,
                "equity": equity,
                "positions": positions,
            },
        )
        # C0-B: 心跳由独立 HeartbeatWriter daemon 线程定时写，这里只更新内存状态。
        self._heartbeat.update(
            equity=equity,
            position_count=len(positions),
            last_exchange_sync_at=datetime.now(timezone.utc).isoformat(),
            managed_positions=list(positions.keys()),
            native_stop_coverage=self._compute_native_stop_coverage(),
        )

    # ---------------- Context 接口 ----------------

    @property
    def now(self) -> datetime:
        return datetime.now(timezone.utc).replace(tzinfo=None)

    @property
    def leverage(self) -> float:
        return self._leverage

    def history(self, symbol: str, n: int) -> pd.DataFrame:
        return self._history[symbol].tail(n)

    def price(self, symbol: str) -> float:
        return float(self._history[symbol]["close"].iloc[-1])

    def _guarded_submit(self, order: Order) -> None:
        # C0-A: 原生止损保护操作失败期间 fail-closed，拒绝开新仓（减仓放行）。
        if self._native_stop_fail_closed and not order.reduce_only:
            self._event(
                "guard_reject",
                f"[native-stop-fail-closed] 原生止损保护异常中，禁止开新仓 {order.symbol}",
                symbol=order.symbol,
            )
            return

        # R2.1-B: 账户运行时风控硬闸。挂了 AccountRiskGuard 后，futures 开仓在 broker.submit
        # 之前必须先拿到该 symbol 的 ALLOW 预留（authorize_open 建立）；reduceOnly/平仓放行。
        if self._account_guard is not None and self.futures and not order.reduce_only:
            rejection = self._open_authorization_rejection(order)
            if rejection is not None:
                # 一旦有人尝试用错误方向/数量/计划消费授权，该授权即失效，不能留给下一单复用。
                self._invalidate_open_authorization(order.symbol, reason=rejection)
                self._event(
                    "guard_reject",
                    f"[account-risk-guard] {order.symbol} {rejection}",
                    symbol=order.symbol,
                )
                return
        ref_price = self.price(order.symbol)
        qty = self.broker.position_qty(order.symbol)
        pos_value = abs(qty) * ref_price
        prices = {s: self.price(s) for s in self.symbols if s in self._history}
        gross_position_value = sum(
            abs(self.broker.position_qty(s)) * prices[s] for s in prices
        )
        if self.futures:
            equity = self.broker.equity(prices)
        else:
            equity = self.broker.cash() + sum(
                self.broker.position_qty(s) * prices[s] for s in prices
            )
        ctx = GuardContext(
            order=order,
            ref_price=ref_price,
            equity=equity,
            cash=self.broker.cash(),
            position_qty=qty,
            position_value=pos_value,
            gross_position_value=gross_position_value,
            leverage=self._leverage,
        )
        for guard in self.guards:
            rejection = guard.check(ctx)
            if rejection:
                if not order.reduce_only:
                    self._invalidate_open_authorization(order.symbol, reason=f"{guard.name}: {rejection}")
                self._event("guard_reject", f"[{guard.name}] {rejection}", symbol=order.symbol)
                return

        # C0-C: 确定性 clOrdId + 幂等检查（崩溃重启不重复下单）。
        bar_ts = self._get_closed_bar_ts() or ""
        action = order.note or ("close" if order.reduce_only else "open")
        cl_ord_id = make_cl_ord_id(self._strategy_name, order.symbol, self.timeframe, bar_ts, action)
        # 若 state 里已有该 intent 的终态，跳过（幂等）。
        existing_intent = self._state.order_intents.get(cl_ord_id)
        if existing_intent and existing_intent.status in ("filled", "cancelled"):
            self._event(
                "order_skip",
                f"幂等跳过已处理订单 {order.symbol} clOrdId={cl_ord_id[-8:]} status={existing_intent.status}",
                symbol=order.symbol,
                cl_ord_id=cl_ord_id,
            )
            return
        # 记录 intent 为 pending 并持久化（崩溃后能查回）。
        intent = OrderIntent(
            cl_ord_id=cl_ord_id, symbol=order.symbol, side=order.side.value,
            qty=order.qty, action=action, closed_bar_ts=bar_ts,
            status="pending",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self._state.order_intents[cl_ord_id] = intent
        save_state(self._state_path, self._state)
        # 把 clOrdId 挂到 order 上，broker.submit 会用它做 pre-retry 查询。
        order._cl_ord_id = cl_ord_id

        # R2.1-B: 记录本次开仓消费的账户风控预留 id（成交->commit，未成交->release）。
        guard_authorization = None
        if self._account_guard is not None and self.futures and not order.reduce_only:
            guard_authorization = self._authorized_reservations.pop(order.symbol, None)

        try:
            fill = self.broker.submit(order, ref_price)
        except Exception:
            # broker 抛错时无法断言交易所一定没接单。保留风险预留、移除可消费授权，
            # 让系统保守计入该风险并 fail-closed 等待订单/持仓 reconciliation。
            if guard_authorization is not None:
                self._native_stop_fail_closed = True
                self._freeze_basket_after_unknown_submit(
                    guard_authorization.basket_id,
                    unknown_symbol=order.symbol,
                )
                self._event(
                    "account_risk_error",
                    f"开仓提交结果未知 {order.symbol}；保留预留并暂停新开仓，等待对账",
                    symbol=order.symbol,
                    basket_id=guard_authorization.basket_id,
                )
            raise
        if guard_authorization is not None:
            try:
                if fill:
                    self._state.risk_clusters[order.symbol] = guard_authorization.cluster
                    basket = self._basket_authorizations.get(guard_authorization.basket_id)
                    if basket is None:
                        self._account_guard.commit(guard_authorization.basket_id)
                    else:
                        basket.pending.discard(order.symbol)
                        basket.filled.add(order.symbol)
                        if not basket.pending:
                            self._account_guard.commit(guard_authorization.basket_id)
                            self._basket_authorizations.pop(guard_authorization.basket_id, None)
                elif order.status.value in ("rejected", "cancelled"):
                    if guard_authorization.basket_id in self._basket_authorizations:
                        self._abort_authorized_basket(
                            guard_authorization.basket_id,
                            reason=f"{order.symbol} 被 broker 拒绝",
                        )
                    else:
                        self._account_guard.release(guard_authorization.basket_id)
                        self._clear_plan_registration(order.symbol, guard_authorization.plan_hash)
                # PENDING/未知不能当成拒单释放；预留继续占用，但授权已经消费，禁止重复下单。
            except Exception as exc:  # noqa: BLE001 预留状态维护失败不阻塞下单结果
                self._event("account_risk_error", f"预留提交/释放失败 {order.symbol}: {exc}",
                            symbol=order.symbol)
        if fill:
            for guard in self.guards:
                guard.on_fill(order.symbol)
                note_fill = getattr(guard, "note_fill", None)
                if callable(note_fill):
                    note_fill(fill, was_reduce_only=bool(order.reduce_only))
            self._event(
                "fill",
                f"{fill.side.value} {fill.symbol} x{fill.qty:g} @ {fill.price:.4f} {order.note}",
                symbol=fill.symbol,
                side=fill.side.value,
                qty=fill.qty,
                price=fill.price,
                commission=fill.commission,
                note=order.note,
            )
            # C0-C: 更新 intent 为已成交并持久化。
            intent.status = "filled"
            intent.filled_qty = fill.qty
            intent.exchange_order_id = str(getattr(fill, "order_id", ""))
            intent.updated_at = datetime.now(timezone.utc).isoformat()
            if order.reduce_only:
                self._record_account_exit(fill, note=order.note)
                if abs(self.broker.position_qty(order.symbol)) <= 1e-12:
                    self._state.risk_clusters.pop(order.symbol, None)
                    self._clear_plan_registration(order.symbol)
            save_state(self._state_path, self._state)
            # R2.1-C: 开仓成交后核对实际数量/均价是否在 plan 预注册偏差内。
            # 超出容差 -> 不扩大计划，立即 reduce-only 平回 + fail-closed。
            if (
                not order.reduce_only
                and self._active_plans.get(order.symbol) is not None
                and not self.verify_fill_against_plan(
                    order.symbol,
                    fill.qty,
                    fill.price,
                    order_side=order.side,
                    fill_side=fill.side,
                )
            ):
                self._native_stop_fail_closed = True
                self._drive_protection_state(
                    order.symbol, "position_qty_changed_stop_stale", has_open_position=True
                )
                self._event(
                    "plan_fill_breach",
                    f"{order.symbol} 成交量/价超出 plan 容差(qty={fill.qty:g}@{fill.price:.4f})；"
                    f"不扩大计划，立即平回并暂停开仓",
                    symbol=order.symbol, qty=fill.qty, price=fill.price,
                )
                self.close_position(order.symbol, note="成交超plan容差紧急平回")
        else:
            self._event("order_reject", f"broker拒单 {order.side.value} {order.symbol}", symbol=order.symbol)
            # C0-C: broker 返回 None（pre-retry 查到 pending 或拒单）-> intent 保持 pending，
            # 不标 cancelled（可能是交易所已接受但未成交，下轮再查）。
            intent.updated_at = datetime.now(timezone.utc).isoformat()
            save_state(self._state_path, self._state)

    def buy(self, symbol: str, qty: float, note: str = "", reduce_only: bool = False) -> Order | None:
        if qty <= 0:
            return None
        order = Order(symbol=symbol, side=OrderSide.BUY, qty=qty, created_at=self.now, note=note)
        order.reduce_only = reduce_only
        order._signal_monotonic = time.perf_counter()
        self._guarded_submit(order)
        return order

    def sell(self, symbol: str, qty: float, note: str = "", reduce_only: bool = False) -> Order | None:
        if qty <= 0:
            return None
        order = Order(symbol=symbol, side=OrderSide.SELL, qty=qty, created_at=self.now, note=note)
        order.reduce_only = reduce_only
        order._signal_monotonic = time.perf_counter()
        self._guarded_submit(order)
        return order

    def buy_value(self, symbol: str, value: float, note: str = "") -> Order | None:
        px = self.price(symbol)
        return self.buy(symbol, value / px, note=note) if px > 0 else None

    def open_with_natural_stop(
        self,
        symbol: str,
        side: int,
        natural_stop_price: float,
        natural_stop_source: str,
        note: str = "",
        cluster: str | None = None,
    ) -> Order | None:
        """Build/authorize/submit one live entry from the strategy's pre-existing natural stop."""
        if not self.futures or self._account_guard is None:
            raise RuntimeError("open_with_natural_stop 要求 futures + AccountRiskGuard")
        if side not in (1, -1):
            raise ValueError("side 必须为 +1/-1")
        if not natural_stop_source:
            raise ValueError("natural_stop_source 必须非空")
        entry = self.price(symbol)
        distance = (
            (entry - float(natural_stop_price)) / entry
            if side == 1
            else (float(natural_stop_price) - entry) / entry
        )
        if not (math.isfinite(distance) and distance > 0):
            raise ValueError("自然止损必须为有限值并位于持仓方向的亏损侧")
        provider = getattr(self.broker, "stop_plan_inputs", None)
        if not callable(provider):
            raise RuntimeError("broker 未提供 StopPlan 所需 mark/spec/MMR 输入")
        account_state = self._account_guard._state
        if account_state is None:
            raise RuntimeError("AccountRiskGuard 尚未同步账户快照")
        try:
            inputs = provider(symbol)
            from quantbox.risk.stop_plan import build_stop_plan, deterministic_client_id

            bar_ts = self._get_closed_bar_ts() or "startup"
            cfg_blob = repr(self._account_guard.cfg)
            protocol_hash = hashlib.sha256(
                f"live-natural-stop-v1|{cfg_blob}".encode("utf-8")
            ).hexdigest()
            data_fingerprint = hashlib.sha256(
                f"{symbol}|{bar_ts}|{entry:.12g}|{inputs['data_ts']}".encode("utf-8")
            ).hexdigest()
            plan = build_stop_plan(
                symbol=symbol,
                inst_id=inputs["inst_id"],
                side=side,
                entry_intent_price=entry,
                leverage=self._leverage,
                natural_stop_distance=distance,
                natural_stop_source=natural_stop_source,
                tiers=inputs["tiers"],
                ct_val=inputs["ct_val"],
                tick_sz=inputs["tick_sz"],
                lot_sz=inputs["lot_sz"],
                equity=float(account_state.equity),
                risk_config=self._account_guard.cfg,
                risk_budget_pct=self._account_guard.cfg.risk_per_leg_pct,
                stressed_slippage=inputs["stressed_slippage"],
                fees=inputs["fees"],
                mark_price=inputs["mark_price"],
                data_ts=inputs["data_ts"],
                config_hash=self._state.config_hash,
                protocol_hash=protocol_hash,
                data_fingerprint=data_fingerprint,
                spec_hash=inputs["spec_hash"],
                client_id=deterministic_client_id(
                    self._strategy_name,
                    symbol,
                    self.timeframe,
                    bar_ts,
                    "open-long" if side == 1 else "open-short",
                ),
            )
        except Exception as exc:  # noqa: BLE001 unsafe leverage/stale mark/missing spec all reject entry
            self._event(
                "guard_reject",
                f"[stop-plan] {symbol} 无法生成安全开仓计划: {exc}",
                symbol=symbol,
            )
            return None
        if not self.authorize_open(plan, cluster=cluster):
            return None
        order = (
            self.buy(symbol, plan.qty_base, note=note)
            if side == 1
            else self.sell(symbol, plan.qty_base, note=note)
        )
        actual = self.broker.position_qty(symbol)
        return order if (actual > 1e-12 if side == 1 else actual < -1e-12) else None

    def close_position(self, symbol: str, note: str = "") -> Order | None:
        qty = self.broker.position_qty(symbol)
        if qty > 1e-12:
            return self.sell(symbol, qty, note=note, reduce_only=True)
        if qty < -1e-12:
            return self.buy(symbol, -qty, note=note, reduce_only=True)
        return None

    def set_stop(self, symbol: str, price: float | None) -> None:
        # C0-A: set_stop 只写"目标止损价"，不立即下交易所单。
        # 真正挂/改/撤原生止损在 _sync_native_stops 里按实际持仓收敛，
        # 这样无仓位时 set_stop 不会误挂、ratchet 多次只产生一次 amend。
        if price is None:
            self._stop_target.pop(symbol, None)
            self._stops.pop(symbol, None)
        else:
            self._stop_target[symbol] = float(price)
            # 本地兜底轮询价也同步更新（_check_stops 仍作第二道保护）
            self._stops[symbol] = float(price)

    def set_stop_from_plan(self, plan) -> None:
        """R2-4：消费同源 StopPlan（消费点 #2）。

        取计划里量化后的止损价喂给 set_stop，并登记 plan_hash/client_id/触发价类型，
        供 reconcile/dashboard 核验"回测算的止损"与"实盘挂的止损"是同一份。
        触发价类型必须与 broker 默认一致，否则 fail-closed（不同源即拒）。
        """
        self._validate_plan_for_open(plan)
        self.set_stop(plan.symbol, plan.stop_price)
        if not hasattr(self, "_stop_plans"):
            self._stop_plans: dict[str, dict] = {}
        self._stop_plans[plan.symbol] = {
            "plan_hash": plan.plan_hash(),
            "client_id": plan.client_id,
            "trigger_price_type": plan.trigger_price_type,
            "stop_price": plan.stop_price,
            "qty_contracts": plan.qty_contracts,
        }
        # R2.1-C: 冻结完整 plan，供开仓路径同源使用（client_id/触发类型/量核对）。
        self._active_plans[plan.symbol] = plan
        self._state.stop_plans[plan.symbol] = plan.canonical()
        save_state(self._state_path, self._state)

    def _restore_stop_plans_from_state(self) -> None:
        """Restore immutable StopPlans before startup reconciliation; corrupt/stale state aborts startup."""
        from quantbox.risk.stop_plan import StopPlan, assert_plan_current

        for symbol, raw in self._state.stop_plans.items():
            payload = dict(raw)
            payload["sync_exit_members"] = tuple(payload.get("sync_exit_members") or ())
            plan = StopPlan(**payload)
            assert_plan_current(plan)
            if plan.symbol != symbol or plan.symbol not in self.symbols:
                raise RuntimeError(f"持久 StopPlan symbol 不一致/不在当前配置: {symbol}")
            if self._state.config_hash and plan.config_hash != self._state.config_hash:
                raise RuntimeError(
                    f"持久 StopPlan config_hash 漂移: {plan.config_hash} != {self._state.config_hash}"
                )
            self._active_plans[symbol] = plan
            if not hasattr(self, "_stop_plans"):
                self._stop_plans = {}
            self._stop_plans[symbol] = {
                "plan_hash": plan.plan_hash(),
                "client_id": plan.client_id,
                "trigger_price_type": plan.trigger_price_type,
                "stop_price": plan.stop_price,
                "qty_contracts": plan.qty_contracts,
            }
            self._stop_target[symbol] = float(plan.stop_price)
            self._stops[symbol] = float(plan.stop_price)

    # ---------------- R2.1-C: StopPlan 同源状态机 ----------------

    def _managed_stop_ident(self, symbol: str):
        """返回该 symbol 的原生止损同源身份：(algo_cl_ord_id, trigger_px_type, plan_hash)。

        已登记 StopPlan 时用 plan 的确定性 client_id 与触发价类型（同源，从入场前一路贯穿到
        交易所止损确认）；未登记时返回 (None, None, None)，由调用方走 legacy 生成路径。
        """
        rec = getattr(self, "_stop_plans", {}).get(symbol)
        if not rec:
            return None, None, None
        return rec.get("client_id"), rec.get("trigger_price_type"), rec.get("plan_hash")

    def verify_fill_against_plan(
        self,
        symbol: str,
        fill_qty: float,
        fill_price: float,
        *,
        order_side: OrderSide | None = None,
        fill_side: OrderSide | None = None,
    ) -> bool:
        """开仓成交后核对实际数量/均价是否在 plan 预注册偏差内（R2.1-C）。

        超出容差时**不扩大计划**——返回 False，调用方立即 reduce/flatten 并 fail-closed。
        未登记 plan 时视为通过（legacy 路径不受影响）。
        """
        plan = self._active_plans.get(symbol)
        if plan is None:
            return True
        expected_side = OrderSide.BUY if plan.side == 1 else OrderSide.SELL
        if order_side is not None and order_side != expected_side:
            return False
        if fill_side is not None and fill_side != expected_side:
            return False
        qty_ok = fill_qty <= float(plan.qty_base) * (1.0 + self._plan_fill_qty_tol) + 1e-12
        entry = float(plan.entry_intent_price)
        if plan.side == 1:
            px_ok = fill_price <= entry * (1.0 + self._plan_fill_px_tol) + 1e-9
        else:
            px_ok = fill_price >= entry * (1.0 - self._plan_fill_px_tol) - 1e-9
        return bool(qty_ok and px_ok)

    def _validate_plan_for_open(self, plan) -> None:
        """Validate immutable plan/broker compatibility without creating authorization state."""
        from quantbox.risk.stop_plan import assert_plan_current

        assert_plan_current(plan)
        if plan.symbol not in self.symbols:
            raise ValueError(f"StopPlan symbol {plan.symbol} 不在 runner.symbols")
        if plan.side not in (1, -1):
            raise ValueError(f"StopPlan side={plan.side} 非法，必须为 +1/-1")
        if not (float(plan.qty_base) > 0):
            raise ValueError(f"StopPlan qty_base={plan.qty_base} 非法")
        broker_px_type = getattr(self.broker, "SL_TRIGGER_PX_TYPE_DEFAULT", "last")
        if plan.trigger_price_type != broker_px_type:
            raise ValueError(
                f"StopPlan 触发价类型 {plan.trigger_price_type} 与 broker 默认 "
                f"{broker_px_type} 不一致；回测/协议/live 必须同源"
            )

    def _open_authorization_rejection(self, order: Order) -> str | None:
        """Return a fail-closed reason when an order does not exactly match its authorization."""
        authorization = self._authorized_reservations.get(order.symbol)
        if authorization is None:
            return "无已批准的账户风控预留，禁止开仓（须先 authorize_open）"
        plan = self._active_plans.get(order.symbol)
        if plan is None:
            return "授权缺少同源 StopPlan，禁止开仓"
        plan_hash = plan.plan_hash()
        if plan_hash != authorization.plan_hash:
            return "授权 plan_hash 与当前 StopPlan 不一致，禁止开仓"
        if order.side != authorization.side:
            return f"订单方向 {order.side.value} 与授权方向 {authorization.side.value} 不一致，禁止开仓"
        if not (0 < float(order.qty) <= authorization.max_qty_base + 1e-12):
            return (
                f"订单数量 {order.qty:g} 超出授权最大数量 "
                f"{authorization.max_qty_base:g}，禁止开仓"
            )
        ref_price = self.price(order.symbol)
        entry = float(plan.entry_intent_price)
        if plan.side == 1 and ref_price > entry * (1.0 + self._plan_fill_px_tol) + 1e-9:
            return "当前买入价已超出 StopPlan 入场价格容差，禁止开仓"
        if plan.side == -1 and ref_price < entry * (1.0 - self._plan_fill_px_tol) - 1e-9:
            return "当前卖出价已超出 StopPlan 入场价格容差，禁止开仓"
        return None

    def _clear_plan_registration(self, symbol: str, plan_hash: str | None = None) -> None:
        """Remove only the plan matching plan_hash; never erase an unrelated replacement plan."""
        active = self._active_plans.get(symbol)
        if active is not None and (plan_hash is None or active.plan_hash() == plan_hash):
            self._active_plans.pop(symbol, None)
            self._stop_plans.pop(symbol, None)
            self._stop_target.pop(symbol, None)
            self._stops.pop(symbol, None)
            self._state.stop_plans.pop(symbol, None)
            save_state(self._state_path, self._state)

    def _discard_open_authorization(
        self,
        symbol: str,
        *,
        release: bool,
        clear_plan: bool,
    ) -> None:
        authorization = self._authorized_reservations.pop(symbol, None)
        if authorization is None:
            return
        if release and self._account_guard is not None:
            self._account_guard.release(authorization.basket_id)
        if clear_plan:
            self._clear_plan_registration(symbol, authorization.plan_hash)

    def _invalidate_open_authorization(self, symbol: str, *, reason: str) -> None:
        authorization = self._authorized_reservations.get(symbol)
        if (
            authorization is not None
            and authorization.basket_id in self._basket_authorizations
        ):
            self._abort_authorized_basket(authorization.basket_id, reason=reason)
            return
        self._discard_open_authorization(symbol, release=True, clear_plan=True)

    def _freeze_basket_after_unknown_submit(self, basket_id: str, *, unknown_symbol: str) -> None:
        """Consume all remaining leg authorizations while retaining budget after unknown outcome."""
        basket = self._basket_authorizations.pop(basket_id, None)
        if basket is None:
            return
        for symbol in basket.symbols:
            self._authorized_reservations.pop(symbol, None)
            if symbol != unknown_symbol and symbol not in basket.filled:
                self._clear_plan_registration(symbol)

    def _abort_authorized_basket(self, basket_id: str, *, reason: str) -> None:
        """Abort an authorized basket; flatten already-filled legs before releasing its budget."""
        basket = self._basket_authorizations.pop(basket_id, None)
        if basket is None:
            return
        for symbol in basket.symbols:
            self._authorized_reservations.pop(symbol, None)
        flattened = True
        if basket.filled:
            self._native_stop_fail_closed = True
            for symbol in sorted(basket.filled):
                try:
                    if abs(self.broker.position_qty(symbol)) > 1e-12:
                        self.close_position(symbol, note="basket-partial-failure-emergency-close")
                    flattened = flattened and abs(self.broker.position_qty(symbol)) <= 1e-12
                except Exception as exc:  # noqa: BLE001
                    flattened = False
                    self._event(
                        "account_risk_error",
                        f"篮子 {basket_id} 部分成交后紧急平仓失败 {symbol}: {exc}",
                        symbol=symbol,
                        basket_id=basket_id,
                    )
        for symbol in basket.symbols:
            self._clear_plan_registration(symbol)
        if flattened and self._account_guard is not None:
            self._account_guard.release(basket_id)
        self._event(
            "basket_abort",
            f"篮子 {basket_id} 已中止: {reason}; filled={sorted(basket.filled)}; "
            f"flattened={flattened}",
            basket_id=basket_id,
            filled=sorted(basket.filled),
            flattened=flattened,
        )

    def _drive_protection_state(self, symbol: str, event: str, *, has_open_position: bool):
        """驱动止损保护状态机并强制不变式（仅 plan 路径调用，legacy 不受影响）。

        任何"有仓未受保护"事件 -> fail-closed（拒开新仓）。返回 Decision。
        """
        from quantbox.live.stop_state_machine import (
            Action,
            assert_protection_invariant,
            step,
        )

        decision = step(event)
        assert_protection_invariant(decision, has_open_position=has_open_position)
        if has_open_position and decision.fail_closed:
            self._native_stop_fail_closed = True
        rec = self._stop_plans.get(symbol, {})
        self._event(
            "native_stop_protection",
            f"{symbol} 保护状态 {decision.state.value} (event={event}): {decision.reason}",
            symbol=symbol,
            event=event,
            protection_state=decision.state.value,
            fail_closed=decision.fail_closed,
            plan_hash=rec.get("plan_hash"),
            client_id=rec.get("client_id"),
            emergency_reduce=decision.has_action(Action.EMERGENCY_REDUCE),
        )
        return decision

    def authorize_open(self, plan, *, cluster: str | None = None) -> bool:
        """R2.1-B：为一次 futures 开仓向 AccountRiskGuard 申请账户级风险预留。

        返回 True 表示已批准（后续同 symbol 的开仓单可过 _guarded_submit 的账户风控闸），
        False 表示被拒（记 guard_reject 事件，不建立预留）。未挂 guard 时视为放行（True），
        以兼容未接入账户风控的旧路径。同时把 plan 的止损价/hash 登记进 set_stop_from_plan。
        """
        if self._account_guard is None:
            return True
        self._validate_plan_for_open(plan)
        if plan.symbol in self._authorized_reservations:
            self._event(
                "guard_reject",
                f"[account-risk-guard] {plan.symbol} 已有待消费授权，禁止覆盖",
                symbol=plan.symbol,
            )
            return False
        decision = self._account_guard.reserve_single(plan, cluster=cluster)
        if not decision.allow:
            self._event(
                "guard_reject",
                f"[account-risk-guard] {plan.symbol} 预留被拒: {decision.reason}",
                symbol=plan.symbol,
            )
            return False
        plan_hash = plan.plan_hash()
        expected_side = OrderSide.BUY if plan.side == 1 else OrderSide.SELL
        try:
            # 先完整登记 StopPlan，最后一步才发布可消费授权；任一异常都不能留下半状态。
            self.set_stop_from_plan(plan)
            self._authorized_reservations[plan.symbol] = _OpenAuthorization(
                basket_id=decision.basket_id,
                plan_hash=plan_hash,
                side=expected_side,
                max_qty_base=float(plan.qty_base),
                cluster=cluster or f"__solo__{plan.symbol}",
            )
        except Exception:
            self._authorized_reservations.pop(plan.symbol, None)
            self._account_guard.release(decision.basket_id)
            self._clear_plan_registration(plan.symbol, plan_hash)
            raise
        return True

    def authorize_basket(
        self,
        plans,
        *,
        basket_id: str | None = None,
        clusters: dict[str, str] | None = None,
    ) -> bool:
        """Atomically reserve and publish one-shot authorizations for every leg in a basket."""
        plans = list(plans)
        if self._account_guard is None:
            return True
        if not plans:
            raise ValueError("authorize_basket 至少需要一个 StopPlan")
        symbols = [plan.symbol for plan in plans]
        if len(set(symbols)) != len(symbols):
            raise ValueError("authorize_basket 的 symbol 必须唯一")
        for plan in plans:
            self._validate_plan_for_open(plan)
        if any(symbol in self._authorized_reservations for symbol in symbols):
            self._event("guard_reject", "篮子包含已有待消费授权的 symbol，禁止覆盖")
            return False
        common_ids = {str(plan.basket_id) for plan in plans if str(plan.basket_id)}
        resolved_id = str(basket_id or (next(iter(common_ids)) if len(common_ids) == 1 else ""))
        if not resolved_id:
            raise ValueError("authorize_basket 必须显式提供 basket_id，或所有 plan 使用同一非空 basket_id")
        clusters = dict(clusters or {})
        decision = self._account_guard.reserve_basket(
            resolved_id,
            plans,
            clusters=clusters,
        )
        if not decision.allow:
            self._event(
                "guard_reject",
                f"[account-risk-guard] 篮子 {resolved_id} 预留被拒: {decision.reason}",
                basket_id=resolved_id,
            )
            return False
        registered: list[tuple[str, str]] = []
        try:
            for plan in plans:
                self.set_stop_from_plan(plan)
                plan_hash = plan.plan_hash()
                registered.append((plan.symbol, plan_hash))
                self._authorized_reservations[plan.symbol] = _OpenAuthorization(
                    basket_id=resolved_id,
                    plan_hash=plan_hash,
                    side=OrderSide.BUY if plan.side == 1 else OrderSide.SELL,
                    max_qty_base=float(plan.qty_base),
                    cluster=clusters.get(plan.symbol, f"__solo__{plan.symbol}"),
                )
            self._basket_authorizations[resolved_id] = _BasketOpenState(
                basket_id=resolved_id,
                symbols=tuple(symbols),
                pending=set(symbols),
            )
        except Exception:
            for symbol, plan_hash in registered:
                self._authorized_reservations.pop(symbol, None)
                self._clear_plan_registration(symbol, plan_hash)
            self._account_guard.release(resolved_id)
            raise
        return True

    def sync_account_guard(self, state) -> None:
        """R2.1-B：用真实账户快照刷新 AccountRiskGuard，并释放已并入实际持仓的已提交预留。"""
        if self._account_guard is None:
            return
        # 运行引擎里真实持仓已折进快照的 used_margin；启动后首轮据此完成预留重建，
        # 解除进程重启的 fail-closed（此路径能从实际持仓重建，不是"猜测为 0"）。
        if self._account_guard.rebuild_required:
            unresolved = [
                intent.cl_ord_id
                for intent in self._state.order_intents.values()
                if intent.status in ("pending", "submitted")
            ]
            if unresolved:
                self._account_guard.rebuild_reservations(None)
                raise RuntimeError(
                    f"存在 {len(unresolved)} 个未决开仓意图，无法安全重建风险预留"
                )
            self._account_guard.rebuild_reservations([])
        self._account_guard.sync_account(state)
        # 已 commit 的预留在本次 sync 后已体现在真实持仓里，释放以免重复计入。
        for bid in list(self._account_guard._reservations):
            reservation = self._account_guard._reservations[bid]
            reflected = all(
                abs(self.broker.position_qty(plan.symbol)) > 1e-12
                for plan in reservation.plans
            )
            if reservation.committed and reflected:
                self._account_guard.release(bid)
        self._persist_account_risk_state()

    def _build_account_state(self):
        """从 broker 快照构建 AccountState（futures）。相关簇未知时按单币独立簇（保守）。"""
        from quantbox.risk.account_guard import AccountState

        prices = {s: self.price(s) for s in self.symbols if s in self._history}
        equity = self.broker.equity(prices) if self.futures else self.broker.cash()
        used_margin = 0.0
        gross_notional = 0.0
        unrealized_loss = 0.0
        per_symbol: dict[str, float] = {}
        per_direction: dict[int, float] = {}
        per_cluster: dict[str, float] = {}
        for symbol, pos in self.broker.portfolio.positions.items():
            if abs(pos.qty) <= 1e-12:
                continue
            px = prices.get(symbol, pos.entry)
            margin = float(pos.margin)
            used_margin += margin
            gross_notional += abs(pos.qty) * px
            side = 1 if pos.qty > 0 else -1
            per_symbol[symbol] = per_symbol.get(symbol, 0.0) + margin
            per_direction[side] = per_direction.get(side, 0.0) + margin
            cluster = self._state.risk_clusters.get(symbol, f"__solo__{symbol}")
            per_cluster[cluster] = per_cluster.get(cluster, 0.0) + margin
            upnl = pos.upnl(px)
            if upnl < 0:
                unrealized_loss += -upnl
        now = datetime.now(timezone.utc)
        risk_payload = self._state.account_risk_state
        local_day = str(risk_payload.get("local_realized_day") or "")
        local_realized = (
            float(risk_payload.get("local_realized_pnl", 0.0))
            if local_day == now.date().isoformat()
            else 0.0
        )
        realized_provider = getattr(self.broker, "realized_pnl_today", None)
        signed_realized = (
            float(realized_provider(now=now))
            if callable(realized_provider)
            else local_realized
        )
        if not math.isfinite(signed_realized):
            raise RuntimeError("当日已实现盈亏不是有限数")
        return AccountState(
            equity=float(equity),
            available_usdt=float(self.broker.cash()),
            used_margin=used_margin,
            gross_notional=gross_notional,
            per_symbol_margin=per_symbol,
            per_direction_margin=per_direction,
            per_cluster_margin=per_cluster,
            realized_daily_loss=max(-signed_realized, 0.0),
            unrealized_loss=unrealized_loss,
            data_ts=now.isoformat(),
        )

    def _persist_account_risk_state(self) -> None:
        if self._account_guard is None:
            return
        payload = dict(self._state.account_risk_state)
        payload.update(self._account_guard.export_runtime_state())
        self._state.account_risk_state = payload
        save_state(self._state_path, self._state)

    def _record_account_exit(self, fill, *, note: str) -> None:
        """Persist signed daily PnL and drive consecutive protective-stop lifecycle gates."""
        if self._account_guard is None or fill.realized_pnl is None:
            return
        dt = fill.dt
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        day = dt.astimezone(timezone.utc).date().isoformat()
        payload = dict(self._state.account_risk_state)
        if payload.get("local_realized_day") != day:
            payload["local_realized_day"] = day
            payload["local_realized_pnl"] = 0.0
        pnl = float(fill.realized_pnl)
        payload["local_realized_pnl"] = float(payload.get("local_realized_pnl", 0.0)) + pnl
        protective = "止损" in (note or "") or "stop" in (note or "").lower()
        if protective and pnl <= 0:
            self._account_guard.record_protective_stop()
        elif pnl > 0:
            self._account_guard.record_profit_exit()
        payload.update(self._account_guard.export_runtime_state())
        self._state.account_risk_state = payload

    def _detect_external_protective_exits(self) -> None:
        """Conservatively count a disappeared managed position with a native stop once."""
        if self._account_guard is None:
            return
        payload = dict(self._state.account_risk_state)
        seen = set(payload.get("external_stop_exit_ids") or [])
        changed = False
        for symbol, managed in list(self._state.managed_positions.items()):
            if abs(self.broker.position_qty(symbol)) > 1e-12 or not managed.algo_cl_ord_id:
                continue
            exit_id = f"{symbol}|{managed.algo_cl_ord_id}"
            if exit_id in seen:
                continue
            # 无法证明是盈利手动平仓时采取保守口径：按一次保护止损计数，最多导致更早暂停。
            self._account_guard.record_protective_stop()
            seen.add(exit_id)
            changed = True
            record_action(
                self._state,
                "external_protective_exit_detected",
                symbol=symbol,
                algo_cl_ord_id=managed.algo_cl_ord_id,
            )
        if changed:
            payload["external_stop_exit_ids"] = sorted(seen)[-100:]
            payload.update(self._account_guard.export_runtime_state())
            self._state.account_risk_state = payload
            save_state(self._state_path, self._state)

    # ---------------- C0-C: 持久状态同步 ----------------

    def _get_closed_bar_ts(self) -> str | None:
        """获取当前最新已收盘K线时间戳（字符串）。"""
        if self.symbols and self._history.get(self.symbols[0]) is not None:
            hist = self._history[self.symbols[0]]
            if not hist.empty:
                return str(hist.index[-1])
        return None

    def _sync_managed_positions_to_state(self) -> None:
        """把当前实际持仓 + 原生止损同步进持久状态。"""
        managed = getattr(self.broker, "_native_stops", {})
        if not isinstance(managed, dict):
            managed = {}
        # 清理已无持仓的 managed_positions 记录
        self._state.managed_positions = {
            sym: mp for sym, mp in self._state.managed_positions.items()
            if abs(self.broker.position_qty(sym)) > 1e-12
        }
        self._state.risk_clusters = {
            sym: cluster
            for sym, cluster in self._state.risk_clusters.items()
            if abs(self.broker.position_qty(sym)) > 1e-12
        }
        # 更新/新增当前持仓
        for sym in self.symbols:
            qty = self.broker.position_qty(sym)
            if abs(qty) <= 1e-12:
                continue
            pos = self.broker.portfolio.positions.get(sym)
            stop = managed.get(sym)
            self._state.managed_positions[sym] = ManagedPosition(
                symbol=sym,
                qty=qty,
                entry=pos.entry if pos else 0.0,
                algo_id=stop.algo_id if stop else None,
                algo_cl_ord_id=stop.algo_cl_ord_id if stop else None,
                owner=self._strategy_name,
            )
            if stop:
                self._state.algo_stop_ids[sym] = stop.algo_id
        # 只保留当前仍有持仓且仍由本进程认领的止损，避免平仓后残留旧 algoId。
        self._state.algo_stop_ids = {
            sym: stop.algo_id
            for sym, stop in managed.items()
            if abs(self.broker.position_qty(sym)) > 1e-12
        }
        pending_symbols = {
            intent.symbol
            for intent in self._state.order_intents.values()
            if intent.status in ("pending", "submitted")
        }
        for sym in list(self._state.stop_plans):
            if abs(self.broker.position_qty(sym)) <= 1e-12 and sym not in pending_symbols:
                self._clear_plan_registration(sym)

    def _check_stops(self) -> None:
        """保护性止损: 多头跌破止损价平仓, 空头(期货)涨破止损价平仓。每轮检查一次。"""
        for symbol in list(self._stops):
            qty = self.broker.position_qty(symbol)
            if abs(qty) < 1e-12:
                self._stops.pop(symbol, None)
                continue
            if symbol not in self._history:
                continue
            px = self.price(symbol)
            stop = self._stops[symbol]
            hit = (qty > 0 and px <= stop) or (qty < 0 and px >= stop)
            if hit:
                self.close_position(symbol, note=f"保护止损@{stop:.4f}")
                self._stops.pop(symbol, None)

    # ---------------- 原生保护止损收敛 (C0-A) ----------------

    def _compute_native_stop_coverage(self) -> dict:
        """统计持仓的原生止损覆盖：有仓且有匹配止损=covered，否则 uncovered。"""
        covered: list[dict] = []
        uncovered: list[dict] = []
        managed = getattr(self.broker, "_native_stops", {})
        if not isinstance(managed, dict):
            managed = {}
        for symbol in self.symbols:
            qty = self.broker.position_qty(symbol)
            if abs(qty) <= 1e-12:
                continue
            if symbol in managed:
                covered.append({"symbol": symbol})
            else:
                uncovered.append({"symbol": symbol})
        return {"covered": len(covered), "uncovered": len(uncovered), "details": uncovered}

    def _broker_supports_native_stops(self) -> bool:
        """只有 OkxPerpDemoBroker（及具备同等接口的 futures broker）才走原生止损。"""
        return (
            self.futures
            and hasattr(self.broker, "place_stop_loss")
            and hasattr(self.broker, "reconcile_native_stops")
        )

    def _sync_native_stops(self) -> None:
        """策略 on_bar 之后：按实际持仓 vs 目标止损价 vs 交易所现有算法单做幂等收敛。

        约束（守交接 5.8.1）：
        - 只在开仓已确认成交后按实际成交张数挂反向 reduceOnly 止损；
        - 每个托管仓位恰好一个当前有效止损；
        - 加仓/减仓后用 amend 改数量（无保护空窗）；amend 失败保留旧止损；
        - 平仓后撤对应算法单；撤失败 -> fail-closed 暂停开新仓；
        - 任何保护操作失败 -> _native_stop_fail_closed=True，拒绝开新仓（减仓放行）。
        """
        if not self._broker_supports_native_stops():
            return
        broker = self.broker
        managed = getattr(broker, "_native_stops", {})  # symbol -> NativeStop
        for symbol in list(self.symbols):
            qty = broker.position_qty(symbol)
            target = self._stop_target.get(symbol)
            stop = managed.get(symbol)

            has_pos = abs(qty) > 1e-12
            has_target = target is not None and target > 0
            plan = self._active_plans.get(symbol)

            if not has_pos:
                # 无仓位：若有遗留算法单必须撤；目标止损价不清（由策略显式 set_stop(None) 清），
                # 这样开仓前预先设的止损价不会在无仓 sync 里被误删。
                if stop is not None:
                    self._cancel_managed_stop(symbol, stop)
                self._protection_missing_since.pop(symbol, None)
                continue

            # R2.1-C: plan 托管仓位的保护缺失闸——有仓但无已确认原生止损时 fail-closed，
            # 在 max_exit_latency_ms 内允许（本轮）重挂/重查；超时仍缺失 -> 有界紧急平仓。
            if plan is not None and stop is None:
                now_m = time.monotonic()
                since = self._protection_missing_since.setdefault(symbol, now_m)
                latency_s = float(getattr(plan, "max_exit_latency_ms", 5000)) / 1000.0
                if now_m - since > latency_s:
                    self._drive_protection_state(symbol, "reconcile_no_stop", has_open_position=True)
                    self._event(
                        "native_stop_error",
                        f"{symbol} 有仓无确认原生止损超过 {latency_s:.1f}s，紧急平仓（有界）",
                        symbol=symbol,
                    )
                    self.close_position(symbol, note="保护缺失超时紧急平仓")
                    continue
                # 未超时：本轮继续尝试挂止损（下方 place 逻辑）。保护缺失期间账户风控闸
                # 与本地兜底止损仍拒绝新开仓；确认成交前不乐观放行。

            # 有仓位但无目标价：策略可能马上平仓，不动止损（若有的话保留旧保护）。
            if not has_target:
                continue

            if stop is None:
                # 有仓有目标无止损 -> 挂原生止损（按实际成交数量）
                self._place_managed_stop(symbol, qty, target)
            else:
                # 有仓有目标有止损 -> 价或量不符则 amend
                need_px = abs(stop.trigger_px - target) > 1e-9
                # 止损张数应匹配当前持仓张数；用 _to_contracts 换算后比较
                try:
                    expected_contracts = broker._to_contracts(symbol, abs(qty))
                except Exception:  # noqa: BLE001 换算失败不阻塞，下轮重试
                    expected_contracts = stop.qty_contracts
                need_sz = abs(stop.qty_contracts - expected_contracts) > 1e-9
                if need_px or need_sz:
                    self._amend_managed_stop(
                        symbol, stop, target if need_px else None, abs(qty) if need_sz else None
                    )

    def _place_managed_stop(self, symbol: str, qty: float, trigger_px: float) -> None:
        broker = self.broker
        # 在调用交易所前先持久化确定性 algoClOrdId 和仓位所有权。这样即使
        # 交易所已接受、进程却在返回 algoId 前硬崩溃，重启也能按客户端ID
        # 证明该 pending algo 属于本策略，而不是把它误判成孤儿或重复创建。
        # R2.1-C: 已登记 StopPlan 时用 plan 的确定性 client_id + 触发价类型（同源），
        # 否则走 legacy 生成。plan_trigger 决定挂单触发价类型，保证回测/协议/live 一致。
        plan_client_id, plan_trigger, plan_hash = self._managed_stop_ident(symbol)
        if plan_client_id:
            algo_cl_ord_id = plan_client_id
        else:
            bar_ts = self._get_closed_bar_ts() or self._state.last_processed_closed_bar or "startup"
            algo_cl_ord_id = make_algo_cl_ord_id(
                self._strategy_name,
                symbol,
                self.timeframe,
                bar_ts,
                "stop",
            )
        pos = broker.portfolio.positions.get(symbol)
        self._state.managed_positions[symbol] = ManagedPosition(
            symbol=symbol,
            qty=qty,
            entry=pos.entry if pos else 0.0,
            algo_id=None,
            algo_cl_ord_id=algo_cl_ord_id,
            owner=self._strategy_name,
        )
        record_action(
            self._state,
            "native_stop_intent",
            symbol=symbol,
            algo_cl_ord_id=algo_cl_ord_id,
            trigger_px=trigger_px,
        )
        save_state(self._state_path, self._state)
        try:
            stop = broker.place_stop_loss(
                symbol,
                abs(qty),
                trigger_px,
                trigger_px_type=plan_trigger,  # R2.1-C: 同源触发价类型（plan 未登记时 None -> broker 默认）
                algo_cl_ord_id=algo_cl_ord_id,
            )
            managed_position = self._state.managed_positions[symbol]
            managed_position.algo_id = stop.algo_id
            managed_position.algo_cl_ord_id = stop.algo_cl_ord_id
            self._state.algo_stop_ids[symbol] = stop.algo_id
            # R2.1-C: 记录 plan 计划张数 vs 交易所实际止损张数差异（不静默吞掉）。
            plan_qty = None
            if plan_client_id:
                plan_qty = self._stop_plans.get(symbol, {}).get("qty_contracts")
            record_action(
                self._state,
                "native_stop_confirmed",
                symbol=symbol,
                algo_id_tail=stop.algo_id[-8:],
                algo_cl_ord_id=stop.algo_cl_ord_id,
                plan_hash=plan_hash,
                plan_qty_contracts=plan_qty,
                actual_qty_contracts=stop.qty_contracts,
            )
            save_state(self._state_path, self._state)
            self._protection_missing_since.pop(symbol, None)
            self._event(
                "native_stop",
                f"挂原生止损 {symbol} algoId=...{stop.algo_id[-8:]} "
                f"side={stop.side} sz={stop.qty_contracts:g} trig@{trigger_px:.4f} ({stop.trigger_px_type})",
                symbol=symbol,
                algo_id_tail=stop.algo_id[-8:],
                side=stop.side,
                qty_contracts=stop.qty_contracts,
                trigger_px=trigger_px,
                trigger_px_type=stop.trigger_px_type,
                plan_hash=plan_hash,
            )
            # R2.1-C: 同源状态机确认受保护（仅 plan 路径；legacy 不驱动，行为不变）。
            if plan_client_id:
                self._drive_protection_state(symbol, "stop_confirmed", has_open_position=True)
        except Exception as exc:  # noqa: BLE001 挂止损失败：立即 reduce-only 平掉该仓 + fail-closed
            self._native_stop_fail_closed = True
            if plan_client_id:
                self._drive_protection_state(symbol, "stop_rejected", has_open_position=True)
            self._event(
                "native_stop_error",
                f"挂原生止损失败 {symbol}: {exc}；立即平仓并暂停开新仓",
                symbol=symbol,
                error=str(exc),
            )
            try:
                self.close_position(symbol, note="挂止损失败紧急平仓")
            except Exception as exc2:  # noqa: BLE001 平仓也失败，只能 fail-closed 等人工
                self._event(
                    "native_stop_error",
                    f"挂止损失败后平仓也失败 {symbol}: {exc2}；账户需人工介入",
                    symbol=symbol,
                    error=str(exc2),
                )

    def _amend_managed_stop(
        self,
        symbol: str,
        stop,
        new_trigger_px: float | None,
        new_qty_base: float | None,
    ) -> None:
        broker = self.broker
        try:
            broker.amend_stop_loss(
                stop,
                new_trigger_px=new_trigger_px,
                new_qty_base=new_qty_base,
            )
            self._event(
                "native_stop",
                f"改原生止损 {symbol} algoId=...{stop.algo_id[-8:]} "
                f"-> trig@{stop.trigger_px:.4f} sz={stop.qty_contracts:g}",
                symbol=symbol,
                algo_id_tail=stop.algo_id[-8:],
                trigger_px=stop.trigger_px,
                qty_contracts=stop.qty_contracts,
            )
        except Exception as exc:  # noqa: BLE001 amend 失败：保留旧止损不动，只报警
            self._event(
                "native_stop_error",
                f"改原生止损失败 {symbol}: {exc}；旧止损仍有效，保留不动",
                symbol=symbol,
                algo_id_tail=stop.algo_id[-8:],
                error=str(exc),
            )

    def _cancel_managed_stop(self, symbol: str, stop) -> None:
        broker = self.broker
        try:
            broker.cancel_stop_loss(stop)
            self._event(
                "native_stop",
                f"撤原生止损 {symbol} algoId=...{stop.algo_id[-8:]}",
                symbol=symbol,
                algo_id_tail=stop.algo_id[-8:],
            )
        except Exception as exc:  # noqa: BLE001 撤止损失败：fail-closed 暂停开新仓
            self._native_stop_fail_closed = True
            self._event(
                "native_stop_error",
                f"撤原生止损失败 {symbol}: {exc}；暂停开新仓，需人工检查",
                symbol=symbol,
                algo_id_tail=stop.algo_id[-8:],
                error=str(exc),
            )

    def reconcile_on_start(self) -> None:
        """C0-C 启动契约：普通订单、持仓与交易所原生止损全部一致才接收信号。"""
        if not self._broker_supports_native_stops():
            return
        broker = self.broker
        self._reconcile_pending_order_intents()
        expected_hash = make_config_hash(self._strategy_name, self.symbols, self.timeframe, self._leverage)
        if self._state.config_hash and self._state.config_hash != expected_hash:
            raise RuntimeError(
                f"配置漂移：state 记录 {self._state.config_hash} != 当前 {expected_hash}；"
                "策略/币种/周期/杠杆已变，拒绝启动"
            )
        managed_algo_ids = set(self._state.algo_stop_ids.values())
        managed_algo_cl_ord_ids = {
            mp.algo_cl_ord_id
            for mp in self._state.managed_positions.values()
            if mp.algo_cl_ord_id
        }
        try:
            broker._assert_no_pending_algo_stops(managed_algo_ids, managed_algo_cl_ord_ids)
        except RuntimeError as exc:
            raise RuntimeError(f"启动对账：存在未托管算法止损，拒绝启动: {exc}") from exc
        try:
            rec = broker.reconcile_native_stops(list(self.symbols))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"启动对账失败，拒绝启动: {exc}") from exc
        if not rec.ok:
            raise RuntimeError(
                "启动对账发现异常，拒绝启动（不自动处置，请用 perp-demo-fix-stops 或人工清理）: "
                f"{rec.summary()}"
            )
        managed = getattr(broker, "_native_stops", {})
        managed.clear()
        from quantbox.live.okx_perp import NativeStop, _ALGO_STATE_LIVE
        import time as _time

        for sym in self.symbols:
            pos = broker.portfolio.positions.get(sym)
            if pos is None or abs(pos.qty) <= 1e-12:
                continue
            market_symbol = broker.market_symbols.get(sym)
            if not market_symbol:
                continue
            inst_id = broker._native_inst_id(market_symbol)
            expected_side = "sell" if pos.qty > 0 else "buy"
            for row in rec.algo_stops:
                if str(row.get("instId")) != inst_id:
                    continue
                if str(row.get("side")).lower() != expected_side or not bool(row.get("reduceOnly")):
                    continue
                try:
                    qty_contracts = float(row.get("sz") or 0)
                except (TypeError, ValueError):
                    qty_contracts = 0.0
                stop = NativeStop(
                    algo_id=str(row.get("algoId") or ""),
                    algo_cl_ord_id=(
                        str(row.get("algoClOrdId") or "")
                        or (
                            self._state.managed_positions.get(sym).algo_cl_ord_id
                            if self._state.managed_positions.get(sym)
                            else ""
                        )
                    ),
                    symbol=sym,
                    market_symbol=market_symbol,
                    inst_id=inst_id,
                    side=expected_side,
                    pos_side="net",
                    trigger_px=float(row.get("slTriggerPx") or 0.0),
                    trigger_px_type=str(row.get("slTriggerPxType") or "last"),
                    qty_contracts=qty_contracts,
                    reduce_only=True,
                    created_at=_time.monotonic(),
                    last_synced_at=_time.monotonic(),
                    state=_ALGO_STATE_LIVE,
                )
                managed[sym] = stop
                self._event(
                    "native_stop",
                    f"启动认领原生止损 {sym} algoId=...{stop.algo_id[-8:]} "
                    f"side={stop.side} sz={stop.qty_contracts:g} trig@{stop.trigger_px:.4f}",
                    symbol=sym,
                    algo_id_tail=stop.algo_id[-8:],
                )
                break
        self._sync_managed_positions_to_state()
        self._state.reconciled_at = datetime.now(timezone.utc).isoformat()
        save_state(self._state_path, self._state)
        self._event("engine", "启动对账完成，状态已持久化")

    def _reconcile_pending_order_intents(self) -> None:
        """Resolve durable pending clOrdIds read-only before rebuilding account risk reservations."""
        pending = [
            intent
            for intent in self._state.order_intents.values()
            if intent.status in ("pending", "submitted")
        ]
        if not pending:
            return
        query = getattr(self.broker, "query_order_by_cl_ord_id", None)
        normalize = getattr(self.broker, "normalize_queried_order", None)
        if not callable(query) or not callable(normalize):
            raise RuntimeError("存在未决订单，但 broker 不支持 clOrdId 启动对账")
        still_pending: list[str] = []
        for intent in pending:
            market_symbol = getattr(self.broker, "market_symbols", {}).get(intent.symbol)
            if not market_symbol:
                raise RuntimeError(f"未决订单 {intent.cl_ord_id} 的 symbol 未配置")
            row = query(intent.cl_ord_id, market_symbol)
            if row is None:
                intent.status = "cancelled"
                intent.updated_at = datetime.now(timezone.utc).isoformat()
                if abs(self.broker.position_qty(intent.symbol)) <= 1e-12:
                    self._clear_plan_registration(intent.symbol)
                continue
            snapshot = normalize(row)
            if snapshot["filled"] > 0:
                market = self.broker.exchange.market(market_symbol)
                contract_size = float(market.get("contractSize") or 1.0)
                if not (math.isfinite(contract_size) and contract_size > 0):
                    raise RuntimeError(f"未决订单 {intent.cl_ord_id} contractSize 非法")
                intent.status = "filled"
                intent.filled_qty = snapshot["filled"] * contract_size
                intent.exchange_order_id = snapshot["order_id"]
                intent.updated_at = datetime.now(timezone.utc).isoformat()
                continue
            if snapshot["status"] in {"canceled", "cancelled", "rejected", "expired", "mmp_canceled"}:
                intent.status = "cancelled"
                intent.exchange_order_id = snapshot["order_id"]
                intent.updated_at = datetime.now(timezone.utc).isoformat()
                if abs(self.broker.position_qty(intent.symbol)) <= 1e-12:
                    self._clear_plan_registration(intent.symbol)
                continue
            still_pending.append(intent.cl_ord_id)
        save_state(self._state_path, self._state)
        if still_pending:
            raise RuntimeError(
                f"仍有 {len(still_pending)} 个交易所未决订单，保持 fail-closed: {still_pending[:3]}"
            )

    def log(self, msg: str) -> None:
        self._event("signal", msg)

    # ---------------- C0-D: WebSocket -> REST reconcile bridge ----------------

    def _on_ws_event(self, kind: str, payload: dict) -> None:
        """WS线程只更新心跳；绝不直接修改broker/portfolio。"""
        now = datetime.now(timezone.utc).isoformat()
        self._heartbeat.update(
            ws_connected=kind != "disconnected",
            last_ws_event_at=now,
            last_ws_event_kind=kind,
            last_ws_error=payload.get("error") if kind == "disconnected" else None,
        )

    def _request_ws_reconcile(self, reason: str) -> None:
        self._heartbeat.update(ws_reconcile_reason=reason)
        self._ws_reconcile_requested.set()

    def _process_ws_reconcile(self) -> None:
        if not self._ws_reconcile_requested.is_set():
            return
        self._ws_reconcile_requested.clear()
        try:
            self.reconcile_on_start()
            self._heartbeat.update(
                last_exchange_sync_at=datetime.now(timezone.utc).isoformat(),
                ws_reconcile_reason=None,
                last_ws_error=None,
            )
            self._event("ws_reconcile", "WebSocket事件后REST对账完成")
        except Exception as exc:  # noqa: BLE001 reconciliation failure is fail-closed
            self._native_stop_fail_closed = True
            self._heartbeat.update(last_ws_error=str(exc))
            self._event("error", f"WebSocket事件后REST对账失败，暂停开新仓: {exc}")

    def _wait_for_next_bar_or_ws(self, next_close: float) -> None:
        """最多5秒响应一次WS对账请求，而不是1h整段阻塞sleep。"""
        while True:
            remaining = next_close - time.time()
            if remaining <= 0:
                return
            triggered = self._ws_reconcile_requested.wait(timeout=min(5.0, remaining))
            if triggered:
                self._process_ws_reconcile()

    # ---------------- 主循环 ----------------

    def _sync_portfolio(self) -> None:
        if self.futures:
            return  # 期货: portfolio就是broker的FuturesPortfolio, 天然同步
        self.portfolio.cash = self.broker.cash()
        for symbol in self.symbols:
            pos = self.portfolio.position(symbol)
            pos.qty = self.broker.position_qty(symbol)

    def _refresh_history(self) -> None:
        for symbol in self.symbols:
            market_symbol = self.data_symbols.get(symbol, symbol)
            rows = self.exchange.fetch_ohlcv(
                market_symbol, timeframe=self.timeframe, limit=self.lookback + 1
            )
            df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
            df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_localize(None)
            df = df.set_index("dt")[["open", "high", "low", "close", "volume"]].astype(float)
            self._history[symbol] = df.iloc[:-1]  # 去掉未收盘bar
            if not self._history[symbol].empty:
                history = self._history[symbol]
                # 下单价是最后一根已收盘K线；异常跳价基准必须是它的前一根。
                last_close = float(history["close"].iloc[-2] if len(history) >= 2 else history["close"].iloc[-1])
                for guard in self.guards:
                    observe = getattr(guard, "observe", None)
                    if callable(observe):
                        observe(symbol, last_close)

    def run_once(self) -> None:
        """拉一次数据、跑一次策略、记一次快照。适合配合系统定时任务使用。"""
        self._refresh_history()
        # C0-B: 记录最后一根已收盘K线时间，外部监测据此判断是否在处理新数据。
        current_bar_ts = None
        if self.symbols and self._history.get(self.symbols[0]) is not None:
            last_bar = self._history[self.symbols[0]]
            if not last_bar.empty:
                current_bar_ts = str(last_bar.index[-1])
                self._heartbeat.update(last_closed_bar_at=current_bar_ts)
        # C0-C: 跳过已处理的K线（崩溃重启后不重复处理同一根bar）。
        if current_bar_ts and self._state.last_processed_closed_bar == current_bar_ts:
            self._event("engine", f"跳过已处理K线 {current_bar_ts}")
            return
        # 期货: 先结算资金费+强平检查(用最新价), 再让策略决策
        if self.futures:
            prices = {s: self.price(s) for s in self.symbols if s in self._history}
            res = self.broker.mark(prices)
            if res["funding"] > 0.005:
                self._event("funding", f"资金费扣除 {res['funding']:.4f} USDT")
            for sym in res["liquidated"]:
                self._event("liquidation", f"{sym} 强平, 该仓保证金归零", symbol=sym)
                self._stops.pop(sym, None)
                self._stop_target.pop(sym, None)  # 强平后清目标止损
            if res["busted"]:
                self._event("error", "账户爆仓: 权益归零, 引擎仍运行但所有订单将被拒绝")
            self._detect_external_protective_exits()
        self._sync_portfolio()
        self._check_stops()
        # R2.1-B: 策略决策前用真实账户快照刷新账户风控器（futures + 已挂 guard）。
        if self._account_guard is not None and self.futures:
            try:
                self.sync_account_guard(self._build_account_state())
            except Exception as exc:  # noqa: BLE001 快照构建失败 -> guard 保持 fail-closed
                self._event("account_risk_error", f"账户风控快照构建失败，fail-closed: {exc}")
                self._account_guard.mark_rebuild_required()
        bars = {s: self._history[s].iloc[-1] for s in self.symbols if s in self._history}
        self.strategy.on_bar(self, bars)
        # C0-A: 策略 on_bar 后按实际持仓收敛原生止损（挂/改/撤）。
        # 放在 on_bar 之后：策略在此轮已 set_stop 写目标价、可能已开/平仓，
        # 收敛看到的是最新持仓和目标，避免无仓误挂和 ratchet 重复 amend。
        self._sync_native_stops()
        self._snapshot()
        # C0-C: 本轮成功完成，更新已处理K线并持久化状态。
        if current_bar_ts:
            self._state.last_processed_closed_bar = current_bar_ts
            self._sync_managed_positions_to_state()
            save_state(self._state_path, self._state)
            self._heartbeat.update(state_file_ok=True)

    def run_forever(self) -> None:
        interval = TIMEFRAME_SECONDS.get(self.timeframe, 3600)
        self._event("engine", f"实时引擎启动: {self.symbols} @ {self.timeframe}, 每{interval}s一轮")
        self._heartbeat.start()  # C0-B: 启动独立心跳 daemon 线程
        if self._ws_monitor is not None:
            self._ws_monitor.start()
        self.strategy.on_start(self)
        try:
            while True:
                try:
                    self.run_once()
                except Exception as exc:  # noqa: BLE001 网络抖动等瞬时故障不应终止长期运行的引擎
                    self._event("error", f"本轮异常(下一轮重试): {exc}")
                # 睡到下一根bar收盘后10秒
                now = time.time()
                next_close = (now // interval + 1) * interval + 10
                self._wait_for_next_bar_or_ws(max(next_close, now + 10))
        except KeyboardInterrupt:
            self.strategy.on_stop(self)
            self._event("engine", "已手动停止")
        finally:
            if self._ws_monitor is not None:
                self._ws_monitor.stop()
            self._heartbeat.stop()  # C0-B: 确保心跳线程退出
