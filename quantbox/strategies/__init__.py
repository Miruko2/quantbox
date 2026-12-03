from quantbox.strategies.boll_breakout import BollBreakoutStrategy
from quantbox.strategies.donchian import DonchianStrategy
from quantbox.strategies.dual_ma import DualMAStrategy
from quantbox.strategies.momentum_rotation import MomentumRotationStrategy
from quantbox.strategies.regime_adaptive import RegimeAdaptiveStrategy
from quantbox.strategies.rsi_reversion import RsiReversionStrategy
from quantbox.strategies.supertrend_strategy import SuperTrendStrategy
from quantbox.strategies.trend_follow import TrendFollowStrategy

STRATEGIES = {
    "dual_ma": DualMAStrategy,
    "momentum_rotation": MomentumRotationStrategy,
    "trend_follow": TrendFollowStrategy,
    "donchian": DonchianStrategy,
    "supertrend": SuperTrendStrategy,
    "rsi_reversion": RsiReversionStrategy,
    "boll_breakout": BollBreakoutStrategy,
    "regime_adaptive": RegimeAdaptiveStrategy,
}

__all__ = ["STRATEGIES"]
