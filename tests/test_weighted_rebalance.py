"""目标权重成交引擎：已有仓位也必须再平衡，不能只给新股等额买入。"""

import numpy as np
import pandas as pd

from quantbox.core.fees import FeeModel
from quantbox.research.screen_backtest import ScreenBacktest


def _bars(index):
    return pd.DataFrame(
        {
            "open": np.full(len(index), 10.0),
            "high": np.full(len(index), 10.1),
            "low": np.full(len(index), 9.9),
            "close": np.full(len(index), 10.0),
            "volume": np.full(len(index), 1_000_000),
        },
        index=index,
    )


def test_simulate_resizes_existing_positions_to_new_target_weights(monkeypatch):
    calendar = pd.bdate_range("2025-01-02", periods=5)
    universe = {"600000": _bars(calendar), "600001": _bars(calendar)}
    first = pd.DataFrame(index=["600000", "600001"])
    first.attrs["target"] = {"600000": 0.70, "600001": 0.30}
    second = pd.DataFrame(index=["600000", "600001"])
    second.attrs["target"] = {"600000": 0.20, "600001": 0.80}
    signal_days = [calendar[0], calendar[2]]

    def _fake_target(scored, config, top_n, index_close_upto=None):
        return scored.attrs["target"]

    monkeypatch.setattr(ScreenBacktest, "_target_weights", staticmethod(_fake_target))
    bt = ScreenBacktest(cash=100_000.0, top_n=2, max_stale_days=0, verbose=False)
    result = bt._simulate(
        universe,
        calendar,
        signal_days,
        {signal_days[0]: first, signal_days[1]: second},
        config="smart",
        fees=FeeModel(),
    )

    # 第一次建仓 A=7000股/B=3000股；第二次目标变为20%/80%，必须部分卖 A 5000股。
    # 旧引擎只保留仍在目标中的 A，不会产生这笔再平衡成交。
    rebalance_sells = [
        tr for tr in result["trades"]
        if tr.get("exit_reason") == "target_rebalance" and tr["symbol"] == "600000"
    ]
    assert len(rebalance_sells) == 1
    assert rebalance_sells[0]["qty"] == 5000
    assert rebalance_sells[0]["partial"] is True
