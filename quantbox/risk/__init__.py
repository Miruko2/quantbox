"""统一风险层（R2-1 起）：账户风险预算、风险反推定仓、杠杆资格。

单一权威：所有研究/回测/未来 live 的风险预算与定仓口径都从这里取，禁止散落复制。
运行时下单闸（日亏损/连亏/强平缓冲等）见 quantbox/live/guards.py，二者互补：
本包定义"计划层"预算与定仓，guards 定义"运行时"拦截。
"""
from quantbox.risk.risk_budget import (  # noqa: F401
    RiskBudgetConfig,
    PositionSizing,
    LegRiskSpec,
    BasketRiskAllocation,
    UnsafeLeverageError,
    STOP_CAP_COEF,
    max_leverage_for_stop,
    assert_leverage_supported_by_stop,
    size_position,
    allocate_basket_risk,
)
from quantbox.risk.account_guard import (  # noqa: F401
    AccountRiskGuard,
    AccountRiskError,
    AccountState,
    RiskDecision,
)
