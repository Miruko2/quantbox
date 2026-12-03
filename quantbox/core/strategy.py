"""策略基类与上下文。

策略只依赖 Context 提供的接口, 同一份策略代码可运行于回测/模拟盘/实盘
(借鉴 NautilusTrader 的 research-to-live parity 思想)。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING, Protocol

import pandas as pd

from quantbox.core.models import Order, OrderSide

if TYPE_CHECKING:
    from quantbox.core.portfolio import Portfolio


class Context(Protocol):
    """策略可见的执行环境接口, 由回测引擎/实盘引擎分别实现。"""

    @property
    def now(self) -> datetime: ...

    @property
    def portfolio(self) -> Portfolio: ...

    @property
    def leverage(self) -> float:
        """当前杠杆倍数(现货/A股/模拟盘为1.0, 期货回测为设定值)"""
        ...

    def history(self, symbol: str, n: int) -> pd.DataFrame:
        """返回截至当前bar(含)的最近n根K线, columns=[open,high,low,close,volume]"""
        ...

    def price(self, symbol: str) -> float:
        """当前最新收盘价"""
        ...

    def buy(self, symbol: str, qty: float, note: str = "") -> Order | None: ...

    def sell(self, symbol: str, qty: float, note: str = "") -> Order | None: ...

    def buy_value(self, symbol: str, value: float, note: str = "") -> Order | None:
        """按金额买入(自动换算数量, A股自动取整到100股)"""
        ...

    def close_position(self, symbol: str, note: str = "") -> Order | None: ...

    def open_with_natural_stop(
        self,
        symbol: str,
        side: int,
        natural_stop_price: float,
        natural_stop_source: str,
        note: str = "",
        cluster: str | None = None,
    ) -> Order | None:
        """Risk-size and open from a strategy-defined natural stop (+1 long / -1 short)."""
        ...

    def set_stop(self, symbol: str, price: float | None) -> None:
        """注册/更新保护性止损价(None=撤销)。

        回测引擎在bar内触发(low/high穿越即按止损价成交, 抢在强平前);
        实盘引擎在每轮检查时触发。多头止损=跌破卖出, 空头止损=涨破买回。
        """
        ...

    def log(self, msg: str) -> None: ...


class Strategy(ABC):
    """逐bar驱动的策略基类。

    params: 策略参数字典, 便于CLI覆盖与参数扫描。
    """

    #: 策略需要的最少历史bar数, 引擎会保证 history() 可用后才调用 on_bar
    warmup_bars: int = 0

    def __init__(self, params: dict | None = None) -> None:
        self.params = params or {}

    def on_start(self, ctx: Context) -> None:  # noqa: B027
        """回测/实盘启动时调用一次"""

    @abstractmethod
    def on_bar(self, ctx: Context, bars: dict[str, "pd.Series"]) -> None:
        """每根bar收盘后调用。bars: symbol -> 该bar的OHLCV Series"""

    def on_stop(self, ctx: Context) -> None:  # noqa: B027
        """结束时调用一次"""


__all__ = ["Context", "Strategy", "Order", "OrderSide"]
