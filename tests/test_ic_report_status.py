"""IC 报告必须区分"不适用"与"未计算"。

## 背景：一个 n=0 让我误判成工程缺口

`_factor_analytics` 为全部 5 个 CONFIGS 建 `ic_series`，但只对三个原始因子列算 IC，
其余落到 `_ic_stats([])` → `{"n": 0}`。于是报告里 `smart_regime: {"n": 0}` 读起来
完全像"忘了实现"——本轮我确实据此把它当成缺口记进了冻结协议。

从源码核实后才清楚：`smart` / `smart_regime` 的排序键就是**原始 event 分**
（`_pick` 里 `SmartCandidate(event_score=float(r["event"]))`）；它们额外加的是入场过滤
（`SMART_MIN_EVENT` + MA60）、B2 单类上限、B3 每行业上限与 risk_off 闸门。
那些改变的是**持有哪个子集**，不改变打分对前向收益的横截面秩相关。
所以它们没有独立 IC 是**按构造不适用**，不是缺口。

这份测试把"必须说清为什么空"钉住，避免同一个误判再发生一次。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbox.research.screen_backtest import CONFIGS, ScreenBacktest


def _analytics(monkeypatch, n_symbols: int = 40, n_days: int = 8) -> dict:
    """用合成数据直接驱动 _factor_analytics，不碰真实池子也不联网。"""
    idx = pd.bdate_range("2026-01-01", periods=n_days + 10)
    syms = [f"{600000 + k:06d}" for k in range(n_symbols)]
    rng = np.random.default_rng(7)

    universe = {
        s: pd.DataFrame(
            {"close": 10 + np.cumsum(rng.normal(0.02, 0.3, len(idx)))},
            index=idx,
        )
        for s in syms
    }
    calendar = list(idx)
    signal_days = calendar[:n_days]
    scored_by_day = {
        t: pd.DataFrame(
            {
                "tech": rng.normal(0, 1, n_symbols),
                "event": rng.normal(0, 1, n_symbols),
                "combined": rng.normal(0, 1, n_symbols),
            },
            index=syms,
        )
        for t in signal_days
    }

    bt = ScreenBacktest.__new__(ScreenBacktest)
    bt.rebalance_days = 5
    return bt._factor_analytics(universe, calendar, signal_days, scored_by_day)


class TestICReportExplainsEmptySeries:
    def test_raw_factors_get_real_ic(self, monkeypatch):
        ic = _analytics(monkeypatch)["ic"]
        for c in ("combined", "tech", "event"):
            assert ic[c]["n"] > 0, f"{c} 应当算出 IC"
            assert "ic_mean" in ic[c]

    @pytest.mark.parametrize("config", ["smart", "smart_regime"])
    def test_shared_ranking_configs_say_not_applicable(self, monkeypatch, config):
        """裸 n=0 不够：必须写明"不适用"及共用的排序键。"""
        entry = _analytics(monkeypatch)["ic"][config]
        assert entry["n"] == 0, "向后兼容：n 仍为 0"
        assert entry["status"] == "not_applicable_shares_ranking_key"
        assert entry["shares_ranking_key_with"] == "event"
        assert entry.get("why"), "必须说明为什么不适用，否则又变成一个看不懂的 n=0"

    def test_every_config_is_present_and_self_describing(self, monkeypatch):
        ic = _analytics(monkeypatch)["ic"]
        assert set(ic) == set(CONFIGS)
        for c, entry in ic.items():
            if entry["n"] == 0:
                assert entry.get("status"), f"{c} 的空 IC 没有 status 说明"

    def test_ranking_key_claim_matches_the_source(self):
        """断言的依据是源码而非注释：`_pick` 里 smart 分支确实用 event 列作排序键。

        若哪天 smart 改用别的打分列，本条会红，提醒把 IC"不适用"的结论重新评估。
        """
        import inspect

        from quantbox.research import screen_backtest as sb

        src = inspect.getsource(sb.ScreenBacktest._pick)
        assert 'config in ("smart", "smart_regime")' in src
        assert 'event_score=float(r["event"])' in src, (
            "smart 分支不再以 event 列为排序键——IC 不适用的理由需要重新核实"
        )
