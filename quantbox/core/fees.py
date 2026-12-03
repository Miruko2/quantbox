"""手续费与滑点模型"""

from __future__ import annotations

from dataclasses import dataclass

from quantbox.core.models import Market, OrderSide


@dataclass(frozen=True)
class FeeModel:
    commission_rate: float = 0.0  # 双边佣金费率
    min_commission: float = 0.0  # 单笔最低佣金(A股常见5元)
    stamp_tax_sell: float = 0.0  # 卖出印花税
    slippage_bps: float = 0.0  # 滑点(基点), 买入抬价、卖出压价

    def slipped_price(self, price: float, side: OrderSide) -> float:
        slip = self.slippage_bps / 10000.0
        return price * (1 + slip) if side == OrderSide.BUY else price * (1 - slip)

    def commission(self, qty: float, price: float, side: OrderSide) -> float:
        notional = qty * price
        fee = max(notional * self.commission_rate, self.min_commission)
        if side == OrderSide.SELL:
            fee += notional * self.stamp_tax_sell
        return fee


# 加密货币: 币安现货taker约0.1%, 无最低佣金
CRYPTO_FEES = FeeModel(commission_rate=0.001, slippage_bps=5)

# A股: 佣金万2.5(最低5元) + 卖出印花税0.05% + 滑点
ASHARE_FEES = FeeModel(
    commission_rate=0.00025,
    min_commission=5.0,
    stamp_tax_sell=0.0005,
    slippage_bps=10,
)

# A股场内 ETF: 免印花税, 佣金万2.5(最低5元) + 5 bps 保守单边滑点
ASHARE_ETF_FEES = FeeModel(
    commission_rate=0.00025,
    min_commission=5.0,
    stamp_tax_sell=0.0,
    slippage_bps=5,
)


def default_fees(market: Market) -> FeeModel:
    return ASHARE_FEES if market == Market.ASHARE else CRYPTO_FEES
