"""回测绩效统计与报告"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantbox.core.models import Fill, Market, OrderSide
from quantbox.core.portfolio import Portfolio


@dataclass
class BacktestResult:
    equity: pd.Series  # 权益曲线(index=时间)
    metrics: dict[str, float]
    fills: list[Fill]
    trades: pd.DataFrame  # 配对后的完整交易(买入->卖出)
    logs: list[str] = field(default_factory=list)

    def summary(self) -> str:
        m = self.metrics
        lines = [
            f"初始资金        {m['initial_cash']:>14,.2f}",
            f"期末权益        {m['final_equity']:>14,.2f}",
            f"总收益率        {m['total_return']:>13.2%}",
            f"年化收益率      {m['cagr']:>13.2%}",
            f"最大回撤        {m['max_drawdown']:>13.2%}",
            f"夏普比率        {m['sharpe']:>14.2f}",
            f"交易次数        {m['num_trades']:>14.0f}",
            f"胜率            {m['win_rate']:>13.2%}",
            f"总手续费        {m['total_commission']:>14,.2f}",
        ]
        return "\n".join(lines)


def _pair_trades(fills: list[Fill]) -> pd.DataFrame:
    """按symbol用平均成本法把fill配对成完整交易, 统计每笔卖出的盈亏。"""
    rows = []
    book: dict[str, list[Fill]] = {}
    avg_cost: dict[str, tuple[float, float]] = {}  # symbol -> (qty, avg_price)

    for f in fills:
        if f.side == OrderSide.BUY:
            qty, avg = avg_cost.get(f.symbol, (0.0, 0.0))
            new_qty = qty + f.qty
            new_avg = (qty * avg + f.qty * f.price) / new_qty if new_qty > 0 else 0.0
            avg_cost[f.symbol] = (new_qty, new_avg)
            book.setdefault(f.symbol, []).append(f)
        else:
            qty, avg = avg_cost.get(f.symbol, (0.0, 0.0))
            pnl = (f.price - avg) * f.qty - f.commission
            rows.append(
                {
                    "symbol": f.symbol,
                    "exit_dt": f.dt,
                    "qty": f.qty,
                    "avg_cost": avg,
                    "exit_price": f.price,
                    "pnl": pnl,
                    "pnl_pct": (f.price / avg - 1) if avg > 0 else 0.0,
                }
            )
            avg_cost[f.symbol] = (max(qty - f.qty, 0.0), avg)

    return pd.DataFrame(rows)


def compute_metrics(
    portfolio: Portfolio,
    market: Market,
    logs: list[str] | None = None,
    trades: pd.DataFrame | None = None,
) -> BacktestResult:
    curve = pd.Series(
        [e for _, e in portfolio.equity_curve],
        index=pd.DatetimeIndex([t for t, _ in portfolio.equity_curve]),
        name="equity",
    )
    if curve.empty:
        raise ValueError("权益曲线为空, 回测未运行?")

    returns = curve.pct_change().dropna()
    total_return = curve.iloc[-1] / portfolio.initial_cash - 1

    days = max((curve.index[-1] - curve.index[0]).days, 1)
    years = days / 365.25
    cagr = (curve.iloc[-1] / portfolio.initial_cash) ** (1 / years) - 1 if years > 0 else 0.0

    # 年化因子: 加密货币365天连续交易, A股约244个交易日
    periods_per_year = _periods_per_year(curve.index, market)
    if len(returns) > 1 and returns.std() > 0:
        sharpe = float(returns.mean() / returns.std() * np.sqrt(periods_per_year))
    else:
        sharpe = 0.0

    running_max = curve.cummax()
    drawdown = curve / running_max - 1
    max_dd = float(drawdown.min())

    if trades is None:
        trades = _pair_trades(portfolio.fills)
    num_trades = len(trades)
    win_rate = float((trades["pnl"] > 0).mean()) if num_trades > 0 else 0.0
    total_commission = sum(f.commission for f in portfolio.fills)

    metrics = {
        "initial_cash": portfolio.initial_cash,
        "final_equity": float(curve.iloc[-1]),
        "total_return": float(total_return),
        "cagr": float(cagr),
        "max_drawdown": max_dd,
        "sharpe": sharpe,
        "num_trades": float(num_trades),
        "win_rate": win_rate,
        "total_commission": float(total_commission),
    }
    return BacktestResult(
        equity=curve,
        metrics=metrics,
        fills=portfolio.fills,
        trades=trades,
        logs=logs or [],
    )


def _periods_per_year(index: pd.DatetimeIndex, market: Market) -> float:
    if len(index) < 2:
        return 252.0
    median_gap = (index[1:] - index[:-1]).median()
    gap_days = median_gap.total_seconds() / 86400
    if gap_days <= 0:
        return 252.0
    if market == Market.ASHARE:
        return min(244.0, 365.25 / gap_days) if gap_days >= 0.9 else 244.0 * (1 / gap_days)
    return 365.25 / gap_days
