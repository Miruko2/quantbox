"""停牌被源写成 close=0 的历史段不得让回测崩掉。

本地缓存实测有 2 只票共 206 行 close<=0(000408 在 2019-06 一段 146 行、002432 在
2018-10 一段 60 行)。旧代码两处直接除以历史 close：

  * `_score_date` 的 60 日追高门 `close / win["close"].iloc[-61]`
  * `_fwd_ret` 的 `close[i1] / close[i0]`

窗口一旦回溯到那几段就 ZeroDivisionError, 整个回测退出。此前非 as_of 路径的指数
bar 数被硬编码成 600(≈2.4 年), 使这种窗口根本不可达 —— 缺陷是被短窗口掩盖的,
不是不存在。把窗口修长之后它立刻真实触发过一次。

口径：
  * 追高门基准价不可用 → 保守排除该股当日(不可放进一只没过门的票);
  * 前向收益任一端不可用 → 返回 None, 由既有 forward-returns 数据门按
    "该股当日无前向收益"处理, 绝不静默变成 0% 或 inf 混进 Rank IC。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantbox.data.store import DataStore
from quantbox.research.screen_backtest import ScreenBacktest
from quantbox.screener.ashare_screener import MIN_TECHNICAL_HISTORY_BARS


def _bt(**kw) -> ScreenBacktest:
    defaults = dict(verbose=False, pit_aware=False, with_events=False)
    defaults.update(kw)
    return ScreenBacktest(**defaults)


def _frame(closes: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": 2_000_000.0,
            "amount": np.where(closes > 0, closes * 2_000_000.0 * 100, 0.0),
        },
        index=index,
    )


class TestForwardReturnZeroCloseGuard:
    def _pair(self, c0: float, c1: float):
        idx = pd.bdate_range("2025-01-01", periods=30)
        closes = np.full(len(idx), 10.0)
        closes[0] = c0
        closes[10] = c1
        return {"600000": _frame(closes, idx)}, idx

    def test_normal_pair_returns_ratio(self):
        universe, idx = self._pair(10.0, 11.0)
        got = _bt()._fwd_ret(universe, "600000", idx[0], idx[10])
        assert got is not None
        assert abs(got - 0.1) < 1e-12

    def test_zero_entry_close_returns_none_not_raise(self):
        universe, idx = self._pair(0.0, 11.0)
        assert _bt()._fwd_ret(universe, "600000", idx[0], idx[10]) is None

    def test_zero_exit_close_returns_none_not_raise(self):
        universe, idx = self._pair(10.0, 0.0)
        assert _bt()._fwd_ret(universe, "600000", idx[0], idx[10]) is None

    def test_negative_close_returns_none(self):
        universe, idx = self._pair(-1.0, 11.0)
        assert _bt()._fwd_ret(universe, "600000", idx[0], idx[10]) is None

    def test_nan_close_returns_none(self):
        universe, idx = self._pair(float("nan"), 11.0)
        assert _bt()._fwd_ret(universe, "600000", idx[0], idx[10]) is None

    def test_none_is_distinguishable_from_zero_return(self):
        """关键: 不可用必须是 None, 不能退化成 0.0 —— 否则会当成"持平"混进 IC。"""
        universe, idx = self._pair(0.0, 11.0)
        assert _bt()._fwd_ret(universe, "600000", idx[0], idx[10]) is None
        # 对照: 真正的 0% 收益仍必须返回 0.0, 而不是 None。
        flat, fidx = self._pair(10.0, 10.0)
        assert _bt()._fwd_ret(flat, "600000", fidx[0], fidx[10]) == 0.0


class TestScoreDateZeroBaseGuard:
    def _universe(self, base60_zero: bool):
        n = MIN_TECHNICAL_HISTORY_BARS + 80
        idx = pd.bdate_range("2024-01-01", periods=n)
        closes = np.linspace(10.0, 12.0, n)
        if base60_zero:
            closes[-61] = 0.0
        return {"600000": _frame(closes, idx)}, idx

    def test_zero_base_price_excludes_symbol_without_raising(self):
        universe, idx = self._universe(base60_zero=True)
        bt = _bt(store=DataStore())
        idx_close = pd.Series(
            np.linspace(3000.0, 3500.0, len(idx)), index=idx, dtype=float
        )
        scored = bt._score_date(
            universe, idx[-1], idx_close, pd.Series(dtype=float),
        )
        assert "600000" not in scored.index

    def test_valid_base_price_keeps_symbol_scorable(self):
        """对照组: 同样的数据、基准价正常时该股必须被打分。

        否则上一条用例可能因为别的原因排除, 证明不了 guard 起作用。
        """
        universe, idx = self._universe(base60_zero=False)
        bt = _bt(store=DataStore())
        idx_close = pd.Series(
            np.linspace(3000.0, 3500.0, len(idx)), index=idx, dtype=float
        )
        scored = bt._score_date(
            universe, idx[-1], idx_close, pd.Series(dtype=float),
        )
        assert "600000" in scored.index
