"""OKX Demo 永续合约经纪商。

首阶段只连接 OKX 模拟交易环境：
- 统一使用 USDT 线性永续 + 逐仓 + net 持仓模式；
- 策略数量单位保持为币数量，提交交易所前换算为合约张数；
- 交易所余额和持仓是唯一事实来源，每轮及每次成交后重新同步；
- 市价单必须拿到成交回报才生成 Fill，不把“已提交”伪装成“已成交”。

真实资金入口刻意不在本模块开放。先让 Demo 影子运行稳定，再单独评审实盘开关。
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ccxt

from quantbox.core.futures import FuturesPortfolio, FuturesPosition
from quantbox.core.models import Fill, Order, OrderSide, OrderStatus
from quantbox.live.broker import Broker
from quantbox.live.execution_metrics import ExecutionMetricsRecorder


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# OKX 算法止损单的 state 取值（来自 /trade/orders-algo-pending 与 /trade/order-algo）。
# live=未触发待命; effective=已触发并下单; canceled=已撤销;
# order_failed=已触发但下单失败; partially_effective/partially_failed=部分生效。
_ALGO_STATE_LIVE = "live"
_ALGO_STATE_TERMINAL = {
    "effective",
    "canceled",
    "order_failed",
    "partially_effective",
    "partially_failed",
}


@dataclass
class NativeStop:
    """托管在 OKX 交易所的保护性止损算法单的本地视图。

    C0-A 只存内存 + 写日志；持久化与确定性 clOrdId 重建留给 C0-C。
    """

    algo_id: str
    algo_cl_ord_id: str
    symbol: str  # 策略外部符号，如 BTC/USDT
    market_symbol: str  # OKX 统一符号，如 BTC/USDT:USDT
    inst_id: str  # OKX 原生 instId，如 BTC-USDT-SWAP
    side: str  # 止损单方向: 多头保护=sell, 空头保护=buy
    pos_side: str  # net 模式下固定 net
    trigger_px: float  # 止损触发价
    trigger_px_type: str  # 触发价类型: last/mark/index
    qty_contracts: float  # 止损张数（与实际持仓张数一致）
    reduce_only: bool
    created_at: float  # 创建时的 monotonic 时间戳，用于日志
    state: str = _ALGO_STATE_LIVE
    last_synced_at: float = 0.0


@dataclass
class NativeStopReconcile:
    """reconcile_native_stops 的只读对账结果。调用方决定如何处置，本结构不修改交易所。"""

    managed_positions: dict[str, FuturesPosition] = field(default_factory=dict)
    algo_stops: list[dict] = field(default_factory=list)  # 交易所返回的 pending algo 原始行
    orphan_positions: list[str] = field(default_factory=list)  # 有仓无匹配止损
    orphan_stops: list[dict] = field(default_factory=list)  # 有止损无对应仓位
    mismatched: list[dict] = field(default_factory=list)  # 方向/数量/触发价不符
    ok: bool = True  # 无孤儿无不匹配才算 ok

    def summary(self) -> dict:
        return {
            "positions": list(self.managed_positions.keys()),
            "algo_count": len(self.algo_stops),
            "orphan_positions": self.orphan_positions,
            "orphan_stops": [s.get("algoId") for s in self.orphan_stops],
            "mismatched": [m.get("algoId") for m in self.mismatched],
            "ok": self.ok,
        }


class OkxPerpDemoBroker(Broker):
    """OKX Demo USDT 永续合约 Broker；不会连接真实交易环境。"""

    is_futures = True

    def __init__(
        self,
        api_key: str,
        secret: str,
        passphrase: str,
        symbols: list[str],
        *,
        leverage: float = 5.0,
        margin_mode: str = "isolated",
        order_timeout_s: float = 5.0,
        exchange: Any | None = None,
        managed_algo_ids: set[str] | None = None,
        managed_algo_cl_ord_ids: set[str] | None = None,
        configure_account: bool = True,
        execution_metrics_path: str | Path | None = None,
    ) -> None:
        if not 1 < float(leverage) <= 20:
            raise ValueError("Demo永续杠杆必须在 (1, 20] 范围内")
        if margin_mode != "isolated":
            raise ValueError("首阶段只允许逐仓 isolated，禁止全仓风险扩散")
        if not symbols:
            raise ValueError("至少需要一个交易标的")
        if exchange is None and not all((api_key, secret, passphrase)):
            raise ValueError("OKX Demo需要 api_key、secret、passphrase")

        self.leverage = float(leverage)
        self.margin_mode = margin_mode
        self.order_timeout_s = max(float(order_timeout_s), 0.0)
        self._external_symbols = list(dict.fromkeys(symbols))
        self._exchange_equity: float | None = None
        self._non_usdt_warning: list[str] = []
        self._realized_pnl_cache: tuple[str, float, float] | None = None
        self._position_tier_cache: dict[str, tuple[float, list, str]] = {}

        if exchange is None:
            self.exchange = ccxt.okx(
                {
                    "apiKey": api_key,
                    "secret": secret,
                    "password": passphrase,
                    "enableRateLimit": True,
                    "options": {"defaultType": "swap"},
                }
            )
            # CCXT要求 sandbox 在任何其他API调用前设置。
            self.exchange.set_sandbox_mode(True)
            from quantbox.data.crypto import _system_proxies

            proxies = _system_proxies()
            if proxies:
                self.exchange.proxies = proxies
        else:
            self.exchange = exchange
            if hasattr(self.exchange, "set_sandbox_mode"):
                self.exchange.set_sandbox_mode(True)

        self.exchange.load_markets()
        self._symbol_map: dict[str, str] = {}
        self._skipped_symbols: list[str] = []
        for symbol in self._external_symbols:
            try:
                self._symbol_map[symbol] = self._resolve_swap_symbol(symbol)
            except ValueError:
                self._skipped_symbols.append(symbol)
        if self._skipped_symbols:
            self._external_symbols = [s for s in self._external_symbols if s in self._symbol_map]
        if not self._symbol_map:
            raise ValueError("没有可用的USDT线性永续标的（请检查币种是否在OKX Demo上线）")
        self._reverse_symbol_map = {v: k for k, v in self._symbol_map.items()}
        self.portfolio = FuturesPortfolio(initial_cash=0.0, leverage=self.leverage)
        # C0-A: 原生止损只存内存 + 写 events.jsonl；持久化状态文件留给 C0-C。
        self._native_stops: dict[str, NativeStop] = {}  # 外部符号 -> 当前托管止损
        self._native_stop_failures: set[str] = set()  # 保护操作失败的符号（只读诊断用）
        # C0-C: 受管理的交易所 algoId + 预先持久化的 algoClOrdId。
        # 后者覆盖“交易所已接受止损，但进程在拿到 algoId/落盘前崩溃”的窗口。
        self._managed_algo_ids = managed_algo_ids or set()
        self._managed_algo_cl_ord_ids = managed_algo_cl_ord_ids or set()
        self._execution_metrics = (
            ExecutionMetricsRecorder(execution_metrics_path)
            if execution_metrics_path is not None
            else None
        )
        # 正常交易入口必须执行账户洁净检查并设置 net/逐仓杠杆。
        # 只读状态和紧急清理入口用 configure_account=False：允许连接“脏账户”做
        # 检查/救援，且不会以“只读”为名修改持仓模式或杠杆。
        if configure_account:
            self._configure_account()
        self.refresh_account()

    # ---------------- 市场/账户同步 ----------------

    def _resolve_swap_symbol(self, symbol: str) -> str:
        markets = getattr(self.exchange, "markets", {}) or {}
        direct = markets.get(symbol)
        if direct and direct.get("swap") and direct.get("linear", True):
            return symbol

        pair = symbol.split(":", 1)[0]
        try:
            base, quote = pair.split("/", 1)
        except ValueError as exc:
            raise ValueError(f"无效交易对: {symbol}") from exc
        candidates = []
        for key, market in markets.items():
            if not market.get("swap") or market.get("linear") is False:
                continue
            if str(market.get("base", "")).upper() != base.upper():
                continue
            if str(market.get("quote", "")).upper() != quote.upper():
                continue
            if str(market.get("settle", quote)).upper() != "USDT":
                continue
            candidates.append(key)
        if len(candidates) != 1:
            raise ValueError(f"无法唯一定位 {symbol} 的USDT线性永续合约: {candidates}")
        return candidates[0]

    def _configure_account(self) -> None:
        """幂等设置 net 持仓和逐仓杠杆；失败必须中止，不能带错账户模式下单。"""
        # 先做只读检查，再修改账户模式/杠杆。任意SWAP挂单都视为脏账户。
        self._assert_no_open_swap_orders()
        if hasattr(self.exchange, "fetch_position_mode"):
            mode = self.exchange.fetch_position_mode()
            if bool(mode.get("hedged")):
                self.exchange.set_position_mode(False)
        elif hasattr(self.exchange, "set_position_mode"):
            self.exchange.set_position_mode(False)
        for market_symbol in self._symbol_map.values():
            self.exchange.set_leverage(
                self.leverage,
                market_symbol,
                params={"marginMode": self.margin_mode},
            )

    def _assert_no_open_swap_orders(self) -> None:
        """专用账户：启动前不允许残留任何SWAP未完成订单或算法止损单。

        CCXT 的 fetch_open_orders 只查普通订单（trade/orders-pending），看不到算法单；
        算法单必须单独查 /trade/orders-algo-pending，否则会把上次崩溃留下的孤儿止损
        误判成干净账户，启动后可能触发非预期平仓。
        """
        if not hasattr(self.exchange, "fetch_open_orders"):
            return
        # 先按配置标的查普通单；再扫全账户，避免漏掉未配置合约上的挂单。
        checked: set[str] = set()
        for market_symbol in self._symbol_map.values():
            checked.add(market_symbol)
            open_orders = self.exchange.fetch_open_orders(market_symbol)
            if open_orders:
                raise RuntimeError(
                    f"{market_symbol} 存在 {len(open_orders)} 个未完成订单；请先在OKX Demo确认/撤销"
                )
        try:
            all_open = self.exchange.fetch_open_orders()
        except TypeError:
            pass
        except Exception as exc:  # noqa: BLE001 全账户扫描失败时退回已检查标的，不假装干净
            raise RuntimeError(f"无法扫描账户未完成订单: {exc}") from exc
        else:
            strangers = [
                order
                for order in (all_open or [])
                if str(order.get("symbol") or "") not in checked
            ]
            if strangers:
                sample = str(strangers[0].get("symbol") or "?")
                raise RuntimeError(
                    f"账户存在 {len(strangers)} 个未托管SWAP挂单(例: {sample})；请先清空后再启动"
                )

        # 算法单（条件止损）单独扫描：fetch_open_orders 看不到它们。
        self._assert_no_pending_algo_stops(
            self._managed_algo_ids,
            self._managed_algo_cl_ord_ids,
        )

    def _assert_no_pending_algo_stops(
        self,
        managed_algo_ids: set[str] | None = None,
        managed_algo_cl_ord_ids: set[str] | None = None,
    ) -> None:
        """启动前扫描 pending 算法止损单。

        C0-C: 已拿到交易所 algoId 的止损按 managed_algo_ids 放行；请求已发出但
        尚未来得及保存 algoId 的止损，按预先落盘的 managed_algo_cl_ord_ids 放行。
        两者都无法证明所有权时一律拒绝。
        """
        try:
            pending = self.fetch_pending_algo_stops()
        except Exception as exc:  # noqa: BLE001 查询失败不能假装干净
            raise RuntimeError(f"无法扫描账户 pending 算法单: {exc}") from exc
        if not pending:
            return
        managed = managed_algo_ids or set()
        managed_cl = managed_algo_cl_ord_ids or set()
        unmanaged = [
            row for row in pending
            if str(row.get("algoId") or "") not in managed
            and str(row.get("algoClOrdId") or "") not in managed_cl
        ]
        if unmanaged:
            sample_id = str(unmanaged[0].get("algoId") or "?")
            sample_inst = str(unmanaged[0].get("instId") or "?")
            raise RuntimeError(
                f"账户存在 {len(unmanaged)} 个未托管 pending 算法止损单"
                f"(例: {sample_inst} algoId=...{sample_id[-8:]})；"
                "请先用 perp-demo-fix-stops 或在 OKX Demo 清理后再启动"
            )

    @property
    def market_symbols(self) -> dict[str, str]:
        """策略外部符号 -> OKX永续统一符号，供行情端使用同一合约K线。"""
        return dict(self._symbol_map)

    @staticmethod
    def _balance_value(balance: dict, bucket: str, currency: str = "USDT") -> float:
        grouped = balance.get(bucket) or {}
        if isinstance(grouped, dict) and grouped.get(currency) is not None:
            return _as_float(grouped.get(currency))
        row = balance.get(currency) or {}
        return _as_float(row.get(bucket)) if isinstance(row, dict) else 0.0

    @staticmethod
    def _parse_exchange_equity(balance: dict) -> float | None:
        """USDT线性永续只用USDT权益，绝不用账户 totalEq（会把BTC/ETH现货折美元算进来）。"""
        info = balance.get("info")
        if isinstance(info, dict):
            data = info.get("data")
            rows = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
            for row in rows:
                if not isinstance(row, dict):
                    continue
                details = row.get("details")
                if not isinstance(details, list):
                    continue
                for detail in details:
                    if not isinstance(detail, dict):
                        continue
                    if str(detail.get("ccy") or "").upper() != "USDT":
                        continue
                    for key in ("eq", "availEq", "cashBal", "availBal"):
                        if detail.get(key) is not None and str(detail.get(key)) != "":
                            eq = _as_float(detail.get(key))
                            if eq >= 0:
                                return eq
        total = OkxPerpDemoBroker._balance_value(balance, "total")
        if total > 0:
            return total
        free = OkxPerpDemoBroker._balance_value(balance, "free")
        return free if free > 0 else None

    @staticmethod
    def _non_usdt_balances(balance: dict) -> list[str]:
        """列出账户里非USDT余额，供专用账户提示（Demo常自带赠币）。"""
        found: list[str] = []
        info = balance.get("info")
        if not isinstance(info, dict):
            return found
        data = info.get("data")
        rows = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
        for row in rows:
            if not isinstance(row, dict):
                continue
            for detail in row.get("details") or []:
                if not isinstance(detail, dict):
                    continue
                ccy = str(detail.get("ccy") or "").upper()
                if not ccy or ccy == "USDT":
                    continue
                eq = _as_float(detail.get("eq"), _as_float(detail.get("cashBal")))
                if eq > 0:
                    found.append(f"{ccy}={eq:g}")
        return found

    def refresh_account(self) -> None:
        """从交易所重建本地只读账户视图，绝不从旧本地状态猜持仓。"""
        balance = self.exchange.fetch_balance()
        # 拉全账户SWAP持仓；若存在不受本进程管理的仓位，直接拒绝启动，避免低估总敞口。
        rows = self.exchange.fetch_positions(None, params={"instType": "SWAP"})
        positions: dict[str, FuturesPosition] = {}
        for row in rows or []:
            market_symbol = str(row.get("symbol") or "")
            external = self._reverse_symbol_map.get(market_symbol)
            if external is None:
                contracts = abs(_as_float(row.get("contracts")))
                if contracts <= 0:
                    continue
                raise RuntimeError(
                    f"发现未配置但仍持仓的永续合约 {market_symbol}，拒绝以不完整账户视图运行"
                )
            contracts = abs(_as_float(row.get("contracts")))
            if contracts <= 0:
                continue
            market = self.exchange.market(market_symbol)
            contract_size = _as_float(row.get("contractSize"), _as_float(market.get("contractSize"), 1.0))
            if contract_size <= 0:
                raise RuntimeError(f"{market_symbol} contractSize无效")
            qty = contracts * contract_size
            side = str(row.get("side") or "").lower()
            if side == "short":
                qty = -qty
            elif side != "long":
                raise RuntimeError(f"{market_symbol} 未知持仓方向: {side}")
            entry = _as_float(row.get("entryPrice"))
            margin = _as_float(row.get("initialMargin"))
            if margin <= 0 and entry > 0:
                margin = abs(qty) * entry / self.leverage
            positions[external] = FuturesPosition(
                symbol=external,
                qty=qty,
                entry=entry,
                margin=margin,
            )

        self.portfolio.positions = positions
        free = max(self._balance_value(balance, "free"), 0.0)
        self._exchange_equity = self._parse_exchange_equity(balance)
        # cash 只保留可用USDT；权益也只认USDT，忽略Demo赠送的BTC/ETH等现货折算。
        self.portfolio.cash = free
        if self._exchange_equity is not None:
            self.portfolio.initial_cash = self._exchange_equity
        else:
            self.portfolio.initial_cash = max(self._balance_value(balance, "total"), free)
        self.portfolio.busted = self.portfolio.initial_cash <= 0 and not positions
        others = self._non_usdt_balances(balance)
        if others:
            # 不中止：OKX Demo常预置赠币；但风控不得把它们算进永续权益。
            self._non_usdt_warning = others
        else:
            self._non_usdt_warning = []

    # ---------------- Broker接口 ----------------

    def cash(self) -> float:
        return self.portfolio.cash

    def position_qty(self, symbol: str) -> float:
        pos = self.portfolio.positions.get(symbol)
        return pos.qty if pos is not None else 0.0

    def equity(self, prices: dict[str, float]) -> float:
        if self._exchange_equity is not None:
            return max(self._exchange_equity, 0.0)
        return self.portfolio.equity(prices)

    def realized_pnl_today(self, *, now: datetime | None = None) -> float:
        """Return authoritative signed UTC-day realized PnL from OKX position history.

        A full page whose oldest record is still inside today is incomplete, so it raises
        instead of understating losses. The runner treats that as fail-closed.
        """
        now = now or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        now = now.astimezone(timezone.utc)
        day = now.date().isoformat()
        if self._realized_pnl_cache is not None:
            cached_day, cached_at, cached_value = self._realized_pnl_cache
            if cached_day == day and time.monotonic() - cached_at <= 30.0:
                return cached_value
        since_ms = int(now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000)
        rows = self.exchange.fetch_positions_history(
            None,
            None,
            100,
            {"instType": "SWAP", "marginMode": self.margin_mode},
        ) or []
        daily: list[dict] = []
        update_times: list[int] = []
        for row in rows:
            info = row.get("info") or {}
            raw_ts = info.get("uTime") or row.get("lastUpdateTimestamp") or row.get("timestamp")
            try:
                update_ms = int(raw_ts)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("OKX positions history 缺少有效 uTime") from exc
            update_times.append(update_ms)
            if update_ms >= since_ms:
                daily.append(row)
        if len(rows) >= 100 and update_times and min(update_times) >= since_ms:
            raise RuntimeError("OKX 当日平仓历史超过单页 100 条，无法证明日亏损完整")
        total = 0.0
        for row in daily:
            info = row.get("info") or {}
            raw = info.get("realizedPnl", row.get("realizedPnl"))
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise RuntimeError("OKX positions history 缺少 realizedPnl") from exc
            if not (-float("inf") < value < float("inf")):
                raise RuntimeError("OKX positions history realizedPnl 非有限数")
            total += value
        self._realized_pnl_cache = (day, time.monotonic(), total)
        return total

    def stop_plan_inputs(self, symbol: str) -> dict:
        """Fetch current public mark/spec/MMR inputs required to build a fail-closed StopPlan."""
        if symbol not in self._symbol_map:
            raise ValueError(f"未配置永续合约标的: {symbol}")
        market_symbol = self._symbol_map[symbol]
        market = self.exchange.market(market_symbol)
        info = market.get("info") or {}
        inst_id = str(market.get("id") or info.get("instId") or "")
        inst_family = str(info.get("instFamily") or info.get("uly") or inst_id.removesuffix("-SWAP"))
        if not inst_id or not inst_family:
            raise RuntimeError(f"{symbol} 缺 instId/instFamily")
        try:
            ct_val = float(market.get("contractSize") or info.get("ctVal"))
            tick_sz = float(info.get("tickSz"))
            lot_sz = float(info.get("lotSz"))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{symbol} 合约规格缺 ctVal/tickSz/lotSz") from exc
        if min(ct_val, tick_sz, lot_sz) <= 0:
            raise RuntimeError(f"{symbol} 合约规格 ctVal/tickSz/lotSz 非正")

        cached = self._position_tier_cache.get(inst_family)
        if cached is None or time.monotonic() - cached[0] > 6 * 3600:
            from quantbox.data.perpetual import fetch_position_tiers
            from quantbox.risk.liquidation import parse_position_tiers, position_tiers_sha256

            tiers_raw = fetch_position_tiers(
                inst_family,
                td_mode=self.margin_mode,
                exchange=self.exchange,
            )
            tiers = parse_position_tiers(tiers_raw)
            tiers_hash = position_tiers_sha256(tiers_raw)
            self._position_tier_cache[inst_family] = (time.monotonic(), tiers, tiers_hash)
        else:
            _, tiers, tiers_hash = cached

        mark = self.exchange.fetch_mark_price(market_symbol)
        mark_info = mark.get("info") or {}
        raw_mark = mark.get("markPrice") or mark.get("price") or mark_info.get("markPx")
        try:
            mark_price = float(raw_mark)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{symbol} mark price 缺失") from exc
        raw_ts = mark.get("timestamp") or mark_info.get("ts")
        try:
            mark_ts_ms = int(raw_ts)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{symbol} mark price 缺时间戳") from exc
        data_ts = datetime.fromtimestamp(mark_ts_ms / 1000.0, tz=timezone.utc).isoformat()
        spec_payload = {
            "inst_id": inst_id,
            "inst_family": inst_family,
            "ct_val": ct_val,
            "tick_sz": tick_sz,
            "lot_sz": lot_sz,
            "tiers_hash": tiers_hash,
            "margin_mode": self.margin_mode,
        }
        spec_hash = hashlib.sha256(
            json.dumps(spec_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        taker_fee = market.get("taker")
        return {
            **spec_payload,
            "tiers": tiers,
            "mark_price": mark_price,
            "data_ts": data_ts,
            "spec_hash": spec_hash,
            "fees": max(float(taker_fee) if taker_fee is not None else 0.001, 0.0005),
            "stressed_slippage": 0.001,
        }

    def close_all(self, prices: dict[str, float] | None = None) -> list[Fill]:
        """紧急一键平仓：对当前全部持仓发 reduceOnly 市价单。"""
        self.refresh_account()
        fills: list[Fill] = []
        for symbol, pos in list(self.portfolio.positions.items()):
            if abs(pos.qty) <= 1e-12:
                continue
            side = OrderSide.SELL if pos.qty > 0 else OrderSide.BUY
            ref = 0.0
            if prices and symbol in prices:
                ref = float(prices[symbol])
            elif pos.entry > 0:
                ref = pos.entry
            order = Order(
                symbol=symbol,
                side=side,
                qty=abs(pos.qty),
                created_at=datetime.now(timezone.utc),
                note="emergency-close-all",
                reduce_only=True,
            )
            fill = self.submit(order, ref if ref > 0 else 1.0)
            if fill is not None:
                fills.append(fill)
        return fills

    def emergency_close_managed(
        self,
        managed_symbols: set[str],
        managed_algo_ids: set[str],
        managed_algo_cl_ord_ids: set[str],
    ) -> tuple[list[Fill], int]:
        """平掉已证明归属本系统的仓位，并在平仓后撤对应保护止损。

        紧急出口允许账户已有仓位/算法单，但在任何写操作前必须证明：
        - 没有普通挂单；
        - 每个仓位 symbol 都在持久状态的 managed_symbols；
        - 每个 pending algo 的 algoId 或 algoClOrdId 都在持久状态。
        无法证明所有权时 fail-closed，留给人工在 OKX Demo 处理。
        """
        self._assert_sandbox()
        self.refresh_account()
        try:
            open_orders = self.exchange.fetch_open_orders()
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"紧急平仓前无法扫描普通挂单: {exc}") from exc
        if open_orders:
            raise RuntimeError("存在普通挂单，无法证明不会与紧急平仓冲突，拒绝自动处置")

        held = {
            symbol
            for symbol, pos in self.portfolio.positions.items()
            if abs(pos.qty) > 1e-12
        }
        unmanaged_positions = sorted(held - set(managed_symbols))
        if unmanaged_positions:
            raise RuntimeError(
                f"存在未托管仓位 {unmanaged_positions}，拒绝自动平仓"
            )

        pending = self.fetch_pending_algo_stops()
        unmanaged_algos = [
            row
            for row in pending
            if str(row.get("algoId") or "") not in managed_algo_ids
            and str(row.get("algoClOrdId") or "") not in managed_algo_cl_ord_ids
        ]
        if unmanaged_algos:
            sample = unmanaged_algos[0]
            raise RuntimeError(
                "存在未托管算法单，拒绝自动撤销: "
                f"instId={sample.get('instId') or '?'} "
                f"algoId=...{str(sample.get('algoId') or '')[-8:]}"
            )

        # 先平仓，保护止损在仓位归零前一直留在交易所；确认成交后再撤止损。
        fills = self.close_all()
        cancelled = 0
        for row in pending:
            stop = NativeStop(
                algo_id=str(row.get("algoId") or ""),
                algo_cl_ord_id=str(row.get("algoClOrdId") or ""),
                symbol=self._external_symbol_for_inst_id(str(row.get("instId") or "")),
                market_symbol="",
                inst_id=str(row.get("instId") or ""),
                side=str(row.get("side") or ""),
                pos_side=str(row.get("posSide") or "net"),
                trigger_px=_as_float(row.get("slTriggerPx")),
                trigger_px_type=str(row.get("slTriggerPxType") or "last"),
                qty_contracts=_as_float(row.get("sz")),
                reduce_only=bool(row.get("reduceOnly")),
                created_at=time.monotonic(),
            )
            self.cancel_stop_loss(stop)
            cancelled += 1

        self.refresh_account()
        remaining_positions = [
            symbol
            for symbol, pos in self.portfolio.positions.items()
            if abs(pos.qty) > 1e-12
        ]
        remaining_algos = self.fetch_pending_algo_stops()
        if remaining_positions or remaining_algos:
            raise RuntimeError(
                "紧急清理后复核未全空: "
                f"positions={remaining_positions}, pending_algo={len(remaining_algos)}"
            )
        return fills, cancelled

    def _external_symbol_for_inst_id(self, inst_id: str) -> str:
        """OKX instId -> 策略外部 symbol；未知时保留 instId 供错误输出。"""
        for external, market_symbol in self._symbol_map.items():
            if self._native_inst_id(market_symbol) == inst_id:
                return external
        return inst_id or "?"

    def mark(self, prices: dict[str, float]) -> dict:
        # 资金费和强平由交易所结算；这里只同步，不在本地重复扣款或伪造强平事件。
        self.refresh_account()
        return {
            "funding": 0.0,
            "liquidated": [],
            "busted": self.portfolio.busted,
        }

    def _to_contracts(self, external_symbol: str, qty: float) -> float:
        market_symbol = self._symbol_map[external_symbol]
        market = self.exchange.market(market_symbol)
        contract_size = _as_float(market.get("contractSize"), 1.0)
        if contract_size <= 0:
            raise RuntimeError(f"{market_symbol} contractSize无效")
        raw = qty / contract_size
        precise = _as_float(self.exchange.amount_to_precision(market_symbol, raw))
        minimum = _as_float((market.get("limits") or {}).get("amount", {}).get("min"))
        if precise <= 0 or (minimum > 0 and precise < minimum):
            raise ValueError(f"{external_symbol} 下单数量小于最小合约张数")
        return precise

    def _confirmed_order(self, result: dict, market_symbol: str) -> dict:
        final = result
        order_id = result.get("id")
        deadline = time.monotonic() + self.order_timeout_s
        terminal = {"closed", "canceled", "cancelled", "rejected", "expired"}
        while order_id and str(final.get("status") or "").lower() not in terminal and time.monotonic() < deadline:
            status = str(final.get("status") or "").lower()
            time.sleep(min(0.1, max(deadline - time.monotonic(), 0.0)))
            final = self.exchange.fetch_order(order_id, market_symbol)
        status = str(final.get("status") or "").lower()
        if order_id and status not in terminal:
            # 超时后主动撤掉残余，随后再取最终成交量；不留下失控的活动订单。
            self.exchange.cancel_order(order_id, market_symbol)
            final = self.exchange.fetch_order(order_id, market_symbol)
        return final

    def submit(self, order: Order, ref_price: float) -> Fill | None:
        if order.symbol not in self._symbol_map:
            raise ValueError(f"未配置永续合约标的: {order.symbol}")

        current = self.position_qty(order.symbol)
        current_pos = self.portfolio.positions.get(order.symbol)
        current_entry = current_pos.entry if current_pos is not None else 0.0
        if order.reduce_only:
            reduces = (current > 0 and order.side == OrderSide.SELL) or (
                current < 0 and order.side == OrderSide.BUY
            )
            if not reduces:
                order.status = OrderStatus.CANCELLED
                return None
            order.qty = min(order.qty, abs(current))

        requested_contracts = self._to_contracts(order.symbol, order.qty)
        market_symbol = self._symbol_map[order.symbol]
        # C0-C: 若调用方提供确定性 cl_ord_id，先查是否已存在（崩溃重启幂等）。
        cl_ord_id = getattr(order, "_cl_ord_id", None)
        if cl_ord_id:
            existing = self.query_order_by_cl_ord_id(cl_ord_id, market_symbol)
            if existing:
                # 已有同 clOrdId 的订单：按其状态返回，不重下。
                snapshot = self.normalize_queried_order(existing)
                ex_status = snapshot["status"]
                ex_filled = snapshot["filled"]
                if ex_filled > 0:
                    order.status = (
                        OrderStatus.FILLED
                        if ex_filled + 1e-12 >= requested_contracts
                        else OrderStatus.PARTIALLY_FILLED
                    )
                    market = self.exchange.market(market_symbol)
                    contract_size = _as_float(market.get("contractSize"), 1.0)
                    filled_qty = ex_filled * contract_size
                    price = snapshot["average"] or ref_price
                    commission = snapshot["fee"]
                    self.refresh_account()
                    return Fill(
                        order_id=order.id, symbol=order.symbol, side=order.side,
                        qty=filled_qty, price=price, commission=commission,
                        dt=datetime.now(timezone.utc), realized_pnl=None,
                    )
                if ex_status in {"canceled", "cancelled", "rejected", "expired", "mmp_canceled"}:
                    order.status = (
                        OrderStatus.REJECTED if ex_status == "rejected" else OrderStatus.CANCELLED
                    )
                else:
                    order.status = OrderStatus.PENDING
                return None
            params_cl_ord_id = cl_ord_id
        else:
            params_cl_ord_id = f"qb{order.id}{int(time.time() * 1000)}"[-32:]
        params = {
            "tdMode": self.margin_mode,
            "reduceOnly": bool(order.reduce_only),
            "clOrdId": params_cl_ord_id,
        }
        signal_at = float(getattr(order, "_signal_monotonic", time.perf_counter()))
        submit_at = time.perf_counter()
        try:
            result = self.exchange.create_order(
                market_symbol,
                "market",
                order.side.value,
                requested_contracts,
                None,
                params,
            )
        except Exception:
            self._record_execution(
                order, ref_price, signal_at, submit_at, None, None,
                outcome="submit_error",
            )
            raise
        ack_at = time.perf_counter()
        try:
            final = self._confirmed_order(result, market_symbol)
        except Exception:
            self._record_execution(
                order, ref_price, signal_at, submit_at, ack_at, None,
                outcome="confirm_error",
                order_id=str(result.get("id") or "") if isinstance(result, dict) else "",
            )
            raise
        fill_at = time.perf_counter()
        status = str(final.get("status") or "").lower()
        filled_contracts = _as_float(final.get("filled"))
        if filled_contracts <= 0:
            if status in {"canceled", "cancelled", "expired"}:
                order.status = OrderStatus.CANCELLED
            elif status == "rejected":
                order.status = OrderStatus.REJECTED
            else:
                order.status = OrderStatus.PENDING
            self._record_execution(
                order, ref_price, signal_at, submit_at, ack_at, fill_at,
                outcome="confirm_error",
                order_id=str(final.get("id") or result.get("id") or ""),
            )
            raise RuntimeError(
                f"OKX Demo订单未确认成交: id={final.get('id') or result.get('id')}, status={status or 'unknown'}"
            )

        market = self.exchange.market(market_symbol)
        contract_size = _as_float(market.get("contractSize"), 1.0)
        filled_qty = filled_contracts * contract_size
        order.status = (
            OrderStatus.FILLED
            if filled_contracts + 1e-12 >= requested_contracts
            else OrderStatus.PARTIALLY_FILLED
        )
        price = _as_float(final.get("average"), _as_float(final.get("price"), ref_price))
        fee_info = final.get("fee") or {}
        commission = _as_float(fee_info.get("cost"))
        side_sign = 1.0 if order.side == OrderSide.BUY else -1.0
        closed_qty = (
            min(filled_qty, abs(current))
            if current * side_sign < 0 and current_entry > 0
            else 0.0
        )
        realized_pnl = None
        if closed_qty > 1e-12:
            direction = 1.0 if current > 0 else -1.0
            realized_pnl = (price - current_entry) * closed_qty * direction - commission
        fill = Fill(
            order_id=order.id,
            symbol=order.symbol,
            side=order.side,
            qty=filled_qty,
            price=price,
            commission=commission,
            dt=datetime.now(timezone.utc),
            realized_pnl=realized_pnl,
        )
        self._record_execution(
            order, ref_price, signal_at, submit_at, ack_at, fill_at,
            outcome="filled",
            fill_price=price,
            order_id=str(final.get("id") or result.get("id") or ""),
        )
        self.refresh_account()
        return fill

    def _record_execution(
        self,
        order: Order,
        ref_price: float,
        signal_at: float,
        submit_at: float,
        ack_at: float | None,
        fill_at: float | None,
        *,
        outcome: str,
        fill_price: float | None = None,
        order_id: str = "",
    ) -> None:
        recorder = self._execution_metrics
        if recorder is None:
            return
        try:
            end_at = fill_at or ack_at or time.perf_counter()
            side_sign = 1.0 if order.side == OrderSide.BUY else -1.0
            slippage_bps = None
            if fill_price is not None and ref_price > 0:
                slippage_bps = (fill_price - ref_price) / ref_price * side_sign * 10000.0
            recorder.record(
                symbol=order.symbol,
                side=order.side.value,
                reduce_only=bool(order.reduce_only),
                outcome=outcome,
                order_id_tail=order_id[-8:],
                signal_to_submit_ms=max((submit_at - signal_at) * 1000.0, 0.0),
                submit_to_ack_ms=(
                    max((ack_at - submit_at) * 1000.0, 0.0) if ack_at is not None else None
                ),
                ack_to_fill_ms=(
                    max((fill_at - ack_at) * 1000.0, 0.0)
                    if fill_at is not None and ack_at is not None else None
                ),
                total_ms=max((end_at - signal_at) * 1000.0, 0.0),
                slippage_bps=slippage_bps,
            )
        except Exception:  # noqa: BLE001 metrics failure must never change order outcome
            pass

    # ---------------- C0-C: 按客户端ID查询（幂等重试用）----------------

    def query_order_by_cl_ord_id(self, cl_ord_id: str, market_symbol: str = "") -> dict | None:
        """按 clOrdId 查普通订单。存在返回交易所行，不存在返回 None。

        用于崩溃重启后：重试前先查同 clOrdId 的订单是否已存在，避免重复下单。
        """
        self._assert_sandbox()
        # OKX GET /trade/order 即使按 clOrdId 查询也要求 instId。单标的 broker
        # 可安全补全；多标的调用方必须传入明确 market_symbol，禁止猜错合约。
        if not market_symbol:
            if len(self._symbol_map) == 1:
                market_symbol = next(iter(self._symbol_map.values()))
            else:
                raise ValueError("按 clOrdId 查询普通订单必须提供 market_symbol")
        params = {
            "clOrdId": cl_ord_id,
            "instId": self._native_inst_id(market_symbol),
        }
        try:
            result = self.exchange.private_get_trade_order(params)
        except ccxt.OrderNotFound:
            # OKX code 51603 是确定的“不存在”，只有这一类可安全进入首次下单。
            return None
        except Exception as exc:  # noqa: BLE001 结果未知绝不能当成“不存在”后重下
            raise RuntimeError(
                f"按 clOrdId 查询普通订单失败（结果未知，禁止重下）: {exc}"
            ) from exc
        data = result.get("data") if isinstance(result, dict) else None
        if isinstance(data, list) and data and isinstance(data[0], dict):
            row = data[0]
            # OKX 返回 code=0 但无实际订单时 data 可能为空字符串或无 ordId
            if str(row.get("ordId") or ""):
                return row
        return None

    @staticmethod
    def normalize_queried_order(row: dict) -> dict:
        """Normalize both raw OKX /trade/order rows and CCXT order structures."""
        fee_raw = row.get("fee")
        fee = (
            _as_float(fee_raw.get("cost"))
            if isinstance(fee_raw, dict)
            else abs(_as_float(fee_raw))
        )
        return {
            "order_id": str(row.get("id") or row.get("ordId") or ""),
            "status": str(row.get("status") or row.get("state") or "").lower(),
            "filled": _as_float(row.get("filled"), _as_float(row.get("accFillSz"))),
            "average": _as_float(
                row.get("average"),
                _as_float(row.get("avgPx"), _as_float(row.get("price"), _as_float(row.get("px")))),
            ),
            "fee": fee,
        }

    def query_algo_by_cl_ord_id(self, algo_cl_ord_id: str) -> dict | None:
        """按 algoClOrdId 查算法止损单。存在返回交易所行，不存在返回 None。"""
        self._assert_sandbox()
        try:
            result = self.exchange.private_get_trade_order_algo({"algoClOrdId": algo_cl_ord_id})
        except ccxt.OrderNotFound:
            return None
        except Exception as exc:  # noqa: BLE001 结果未知绝不能当成“不存在”后重挂
            raise RuntimeError(
                f"按 algoClOrdId 查询算法单失败（结果未知，禁止重挂）: {exc}"
            ) from exc
        data = result.get("data") if isinstance(result, dict) else None
        if isinstance(data, list) and data and isinstance(data[0], dict):
            row = data[0]
            if str(row.get("algoId") or ""):
                return row
        return None

    # ---------------- 原生保护止损 (C0-A) ----------------
    #
    # 设计要点：
    # - 触发价类型固定 last（用户选定；与文档"优先mark"不同，last 更直观但在高杠杆下
    #   可能被插针误触发，由用户接受）。可通过 trigger_px_type 参数覆盖。
    # - 止损单 ordType=conditional、slOrdPx=-1（市价平仓），reduceOnly=true，posSide=net。
    # - 所有方法硬校验 sandbox 已开启；任何 API 超时按"结果未知"处理：先查询确认，不重发。
    # - C0-A 的 algoClOrdId 非确定性（含时间戳）；崩溃后无法按 clOrdId 重建，靠启动
    #   reconcile 发现孤儿算法单 fail-closed 兜底。确定性 clOrdId 留给 C0-C。

    SL_TRIGGER_PX_TYPE_DEFAULT = "last"

    def _assert_sandbox(self) -> None:
        """所有原生止损操作前硬校验 Demo 模式；绝不允许打到真实盘。"""
        headers = getattr(self.exchange, "headers", {}) or {}
        if str(headers.get("x-simulated-trading")) != "1":
            raise RuntimeError(
                "原生止损拒绝执行：x-simulated-trading 头缺失，疑似真实盘环境"
            )

    def _native_inst_id(self, market_symbol: str) -> str:
        """CCXT market['id'] 即 OKX 原生 instId（BTC/USDT:USDT -> BTC-USDT-SWAP）。"""
        market = self.exchange.market(market_symbol)
        inst_id = str(market.get("id") or "")
        if not inst_id:
            raise RuntimeError(f"{market_symbol} 无法解析 OKX instId")
        return inst_id

    def _make_algo_cl_ord_id(self, symbol: str, action: str) -> str:
        """生成 ≤32 字符的 algoClOrdId。

        C0-A 非确定性（含毫秒时间戳）；C0-C 将改为 strategy+symbol+timeframe+closed_bar+action
        的确定性重建。OKX 规则：大小写字母数字，≤32 字符。
        """
        base = symbol.replace("/", "").replace(":", "")
        raw = f"qb{action}{base}{int(time.time() * 1000)}"
        alnum = "".join(c for c in raw if c.isalnum())
        return alnum[-32:] if len(alnum) > 32 else alnum

    def _algo_data0(self, result: dict, action: str) -> dict:
        """提取并校验算法单响应的 data[0]；sCode!=0 即失败。"""
        data = result.get("data") if isinstance(result, dict) else None
        if not isinstance(data, list) or not data:
            raise RuntimeError(
                f"原生止损{action}响应缺少 data: code={result.get('code') if isinstance(result, dict) else '?'} "
                f"msg={result.get('msg') if isinstance(result, dict) else '?'}"
            )
        row = data[0] if isinstance(data[0], dict) else {}
        s_code = str(row.get("sCode") or "")
        s_msg = str(row.get("sMsg") or "")
        if s_code != "0":
            raise RuntimeError(f"原生止损{action}被交易所拒绝: sCode={s_code} sMsg={s_msg}")
        return row

    def place_stop_loss(
        self,
        symbol: str,
        qty_base: float,
        trigger_px: float,
        side: str | None = None,
        *,
        trigger_px_type: str | None = None,
        algo_cl_ord_id: str | None = None,
    ) -> NativeStop:
        """开仓成交后挂反向 reduceOnly 市价止损算法单。

        symbol: 策略外部符号；qty_base: 实际成交的币数量（不是请求量）；
        side: 止损单方向，None 时按持仓方向自动推断（多头->sell, 空头->buy）。
        algo_cl_ord_id: C0-C 确定性客户端ID；若提供，先查是否已存在（崩溃重启幂等）。
        """
        self._assert_sandbox()
        if qty_base <= 1e-12:
            raise ValueError(f"{symbol} 止损数量必须为正，得到 {qty_base}")
        if trigger_px <= 0:
            raise ValueError(f"{symbol} 止损触发价必须为正，得到 {trigger_px}")
        if symbol not in self._symbol_map:
            raise ValueError(f"未配置永续合约标的: {symbol}")

        market_symbol = self._symbol_map[symbol]
        inst_id = self._native_inst_id(market_symbol)
        if side is None:
            pos = self.portfolio.positions.get(symbol)
            if pos is None or abs(pos.qty) <= 1e-12:
                raise RuntimeError(
                    f"{symbol} 无实际持仓，拒绝挂原生止损（防止无仓误挂）"
                )
            side = "sell" if pos.qty > 0 else "buy"
        if side not in ("buy", "sell"):
            raise ValueError(f"止损方向必须是 buy/sell，得到 {side}")

        # 换算成合约张数（与下单同一逻辑，保证止损数量=实际持仓张数）。
        qty_contracts = self._to_contracts(symbol, qty_base)
        px_type = trigger_px_type or self.SL_TRIGGER_PX_TYPE_DEFAULT
        if px_type not in ("last", "mark", "index"):
            raise ValueError(f"触发价类型必须是 last/mark/index，得到 {px_type}")

        # C0-C: 若提供确定性 algoClOrdId，先查是否已存在（崩溃重启幂等）。
        final_algo_cl_ord_id = algo_cl_ord_id or self._make_algo_cl_ord_id(symbol, "sl")
        if algo_cl_ord_id:
            existing_algo = self.query_algo_by_cl_ord_id(algo_cl_ord_id)
            if existing_algo:
                # 已有同 algoClOrdId 的止损：认领进内存，不重挂。
                stop = NativeStop(
                    algo_id=str(existing_algo.get("algoId") or ""),
                    algo_cl_ord_id=algo_cl_ord_id,
                    symbol=symbol,
                    market_symbol=market_symbol,
                    inst_id=inst_id,
                    side=side,
                    pos_side="net",
                    trigger_px=float(existing_algo.get("slTriggerPx") or trigger_px),
                    trigger_px_type=str(existing_algo.get("slTriggerPxType") or px_type),
                    qty_contracts=float(existing_algo.get("sz") or qty_contracts),
                    reduce_only=True,
                    created_at=time.monotonic(),
                    last_synced_at=time.monotonic(),
                    state=str(existing_algo.get("state") or _ALGO_STATE_LIVE),
                )
                self._native_stops[symbol] = stop
                return stop

        params = {
            "instId": inst_id,
            "tdMode": self.margin_mode,
            "side": side,
            "posSide": "net",
            "ordType": "conditional",
            "sz": str(qty_contracts),
            "ccy": "USDT",
            "slTriggerPx": str(trigger_px),
            "slTriggerPxType": px_type,
            "slOrdPx": "-1",  # 触发后市价平仓，不留窄限价残余
            "reduceOnly": True,
            "algoClOrdId": final_algo_cl_ord_id,
        }
        # 超时按"结果未知"处理：不重发，先查 pending 确认是否已接受。
        try:
            result = self.exchange.private_post_trade_order_algo(params)
        except Exception as exc:  # noqa: BLE001 网络超时/连接错误都视为结果未知
            raise RuntimeError(
                f"{symbol} 原生止损创建请求异常（结果未知，不重发）: {exc}"
            ) from exc
        row = self._algo_data0(result, "创建")
        algo_id = str(row.get("algoId") or "")
        returned_cl_ord_id = str(row.get("algoClOrdId") or final_algo_cl_ord_id)
        if not algo_id:
            raise RuntimeError(f"{symbol} 原生止损创建成功但未返回 algoId: {row}")

        stop = NativeStop(
            algo_id=algo_id,
            algo_cl_ord_id=returned_cl_ord_id,
            symbol=symbol,
            market_symbol=market_symbol,
            inst_id=inst_id,
            side=side,
            pos_side="net",
            trigger_px=float(trigger_px),
            trigger_px_type=px_type,
            qty_contracts=float(qty_contracts),
            reduce_only=True,
            created_at=time.monotonic(),
            last_synced_at=time.monotonic(),
            state=_ALGO_STATE_LIVE,
        )
        self._native_stops[symbol] = stop
        return stop

    def amend_stop_loss(
        self,
        stop: NativeStop,
        *,
        new_trigger_px: float | None = None,
        new_qty_base: float | None = None,
    ) -> NativeStop:
        """修改止损触发价和/或数量（加仓/减仓/ratchet 后安全同步）。

        amend-algos body 是单对象（非数组）。若交易所不支持原子修改或修改失败，
        调用方应保留旧止损不动（不撤旧赌新），本方法失败即抛异常，不修改 stop 状态。
        """
        self._assert_sandbox()
        body: dict[str, Any] = {
            "algoId": stop.algo_id,
            "instId": stop.inst_id,
        }
        if new_trigger_px is not None and new_trigger_px > 0:
            body["newSlTriggerPx"] = str(new_trigger_px)
            body["newSlTriggerPxType"] = stop.trigger_px_type
            body["newSlOrdPx"] = "-1"
        if new_qty_base is not None and new_qty_base > 0:
            body["newSz"] = str(self._to_contracts(stop.symbol, new_qty_base))
        if len(body) <= 2:
            raise ValueError("amend_stop_loss 需要至少一个要修改的字段")

        body["reqId"] = self._make_algo_cl_ord_id(stop.symbol, "am")
        try:
            result = self.exchange.private_post_trade_amend_algos(body)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"{stop.symbol} 原生止损修改请求异常（旧止损仍有效，不撤）: {exc}"
            ) from exc
        self._algo_data0(result, "修改")
        if new_trigger_px is not None and new_trigger_px > 0:
            stop.trigger_px = float(new_trigger_px)
        if new_qty_base is not None and new_qty_base > 0:
            stop.qty_contracts = float(
                self._to_contracts(stop.symbol, new_qty_base)
            )
        stop.last_synced_at = time.monotonic()
        return stop

    def cancel_stop_loss(self, stop: NativeStop) -> bool:
        """撤销托管止损算法单。cancel-algos body 是数组。"""
        self._assert_sandbox()
        body = [{"algoId": stop.algo_id, "instId": stop.inst_id}]
        try:
            result = self.exchange.private_post_trade_cancel_algos(body)
        except ccxt.OrderNotFound as exc:
            # ccxt会把OKX 51400直接转换成异常；平仓后交易所常已自动终结
            # reduceOnly止损。仍须二次查询确认不存在，不能只凭异常文案猜。
            if not self._confirm_stop_absent(stop):
                raise RuntimeError(
                    f"{stop.symbol} 撤止损返回不存在，但pending仍可见（结果冲突）: {exc}"
                ) from exc
            result = {"code": "0", "data": [{"sCode": "0", "sMsg": "confirmed absent"}]}
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"{stop.symbol} 原生止损撤销请求异常（结果未知，不假设已撤）: {exc}"
            ) from exc
        data = result.get("data") if isinstance(result, dict) else None
        row = data[0] if isinstance(data, list) and data and isinstance(data[0], dict) else {}
        s_code = str(row.get("sCode") or "")
        if s_code in {"51400", "51401", "51404"}:
            # 平仓后 OKX 可能自动终结对应 reduceOnly 止损；随后 cancel 会返回
            # “已成交/已撤/不存在”。只有再次查询 pending 确认该 algoClOrdId/algoId
            # 确实消失，才能把这次撤销视为幂等成功。
            if not self._confirm_stop_absent(stop):
                self._algo_data0(result, "撤销")
        else:
            self._algo_data0(result, "撤销")
        stop.state = "canceled"
        stop.last_synced_at = time.monotonic()
        self._native_stops.pop(stop.symbol, None)
        return True

    def _confirm_stop_absent(self, stop: NativeStop) -> bool:
        """只读二次确认目标算法单已不在pending列表。查询失败会向上抛。"""
        pending = self.fetch_pending_algo_stops()
        return not any(
            str(item.get("algoId") or "") == stop.algo_id
            or (
                bool(stop.algo_cl_ord_id)
                and str(item.get("algoClOrdId") or "") == stop.algo_cl_ord_id
            )
            for item in pending
        )

    def fetch_pending_algo_stops(self, inst_type: str = "SWAP") -> list[dict]:
        """查询账户所有 pending 条件止损算法单（state=live）。只读。"""
        self._assert_sandbox()
        result = self.exchange.private_get_trade_orders_algo_pending({
            "ordType": "conditional",
            "instType": inst_type,
        })
        data = result.get("data") if isinstance(result, dict) else None
        if not isinstance(data, list):
            return []
        return [row for row in data if isinstance(row, dict)]

    def get_algo_order(self, algo_id: str) -> dict:
        """查询单个算法单详情（含 state）。只读。"""
        self._assert_sandbox()
        result = self.exchange.private_get_trade_order_algo({"algoId": algo_id})
        data = result.get("data") if isinstance(result, dict) else None
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return data[0]
        return {}

    def _algo_stop_to_view(self, row: dict) -> dict:
        """把交易所返回的 algo 行转成脱敏视图（供状态/对账输出）。"""
        return {
            "algoId": str(row.get("algoId") or ""),
            "algoIdTail": str(row.get("algoId") or "")[-8:],
            "algoClOrdId": str(row.get("algoClOrdId") or ""),
            "symbol": self._external_symbol_for_inst_id(str(row.get("instId") or "")),
            "instId": str(row.get("instId") or ""),
            "side": str(row.get("side") or ""),
            "posSide": str(row.get("posSide") or ""),
            "sz": str(row.get("sz") or ""),
            "slTriggerPx": str(row.get("slTriggerPx") or ""),
            "slTriggerPxType": str(row.get("slTriggerPxType") or ""),
            "slOrdPx": str(row.get("slOrdPx") or ""),
            "state": str(row.get("state") or ""),
            "reduceOnly": bool(row.get("reduceOnly")),
            "ordType": str(row.get("ordType") or ""),
        }

    def reconcile_native_stops(self, managed_symbols: list[str] | None = None) -> NativeStopReconcile:
        """只读对账：比对实际持仓 vs 交易所 pending 算法止损单。

        不平仓、不撤单、不修改交易所状态。调用方（runner.reconcile_on_start /
        perp-demo-status）根据结果决定处置。发现孤儿/不匹配即 fail-closed。
        """
        self._assert_sandbox()
        self.refresh_account()
        symbols = managed_symbols if managed_symbols is not None else list(self._symbol_map.keys())
        rec = NativeStopReconcile()
        for sym in symbols:
            pos = self.portfolio.positions.get(sym)
            if pos is not None and abs(pos.qty) > 1e-12:
                rec.managed_positions[sym] = pos

        pending = self.fetch_pending_algo_stops()
        # 按 instId 归类算法单
        algo_by_inst: dict[str, list[dict]] = {}
        for row in pending:
            inst = str(row.get("instId") or "")
            algo_by_inst.setdefault(inst, []).append(row)
            rec.algo_stops.append(self._algo_stop_to_view(row))

        # 反查：每个托管仓位是否恰好有一个匹配的止损
        managed_inst_ids = {
            self._native_inst_id(self._symbol_map[sym]): sym
            for sym in rec.managed_positions
        }
        for inst_id, sym in managed_inst_ids.items():
            algos = algo_by_inst.get(inst_id, [])
            if not algos:
                rec.orphan_positions.append(sym)
                rec.ok = False
                continue
            # 仓位方向 vs 止损方向：多头(pos.qty>0)保护单应是 sell；空头应是 buy
            pos = rec.managed_positions[sym]
            expected_side = "sell" if pos.qty > 0 else "buy"
            matched = None
            for row in algos:
                if str(row.get("side") or "").lower() == expected_side and bool(row.get("reduceOnly")):
                    matched = row
                    break
            if matched is None:
                rec.mismatched.append({"symbol": sym, "instId": inst_id, "reason": "方向不符或非reduceOnly"})
                rec.ok = False

        # 有止损无对应仓位 -> 孤儿止损
        for inst_id, algos in algo_by_inst.items():
            if inst_id not in managed_inst_ids:
                for row in algos:
                    rec.orphan_stops.append(self._algo_stop_to_view(row))
                    rec.ok = False
            elif inst_id in managed_inst_ids and len(algos) > 1:
                # 同一仓位多个止损也算异常
                for row in algos[1:]:
                    rec.orphan_stops.append(self._algo_stop_to_view(row))
                    rec.ok = False
        return rec
