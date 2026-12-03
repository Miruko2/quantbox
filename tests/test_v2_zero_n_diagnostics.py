"""离线单元测试：Crypto v2 零 N 结构性前置体检模块。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.v2_zero_n_diagnostics import (
    audit_signal_structural_profile,
    run_zero_n_feature_diagnostics,
)


def _synthetic_pit_panel() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    ts = pd.date_range("2024-01-01 00:00:00", periods=24 * 60, freq="1h")
    rows = []
    for sym in ("BTC", "ETH", "SOL", "ARB"):
        n = len(ts)
        close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.012, size=n))
        # 构造币本位张数独立于价格变化，用于测试名义 OI 与币本位 OI 的分离
        oi_coin = 1e6 * np.cumprod(1.0 + rng.normal(0.0, 0.015, size=n))
        oi_usd = oi_coin * close
        top_ls = np.exp(rng.normal(0.0, 0.25, size=n))
        retail_ls = np.exp(rng.normal(0.0, 0.25, size=n))
        funding = rng.normal(0.0001, 0.0004, size=n)
        rows.append(
            pd.DataFrame(
                {
                    "decision_ts": ts,
                    "ccy": sym,
                    "closed_close": close,
                    "sum_open_interest": oi_coin,
                    "sum_open_interest_value": oi_usd,
                    "count_toptrader_long_short_ratio": top_ls,
                    "sum_toptrader_long_short_ratio": top_ls * 1.05,
                    "count_long_short_ratio": retail_ls,
                    "sum_taker_long_short_vol_ratio": np.ones(n),
                    "funding_rate": funding,
                    "m1_join_ready": True,
                    "research_ready": True,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_audit_signal_profile_enforces_history_end_and_computes_funding_tailwind():
    df = pd.DataFrame(
        {
            "decision_ts": [
                "2025-01-01 00:00:00",
                "2025-01-01 01:00:00",
                "2025-01-02 00:00:00",
                # 故意塞一条越过 HISTORY_END 的记录，必须被静默过滤掉
                "2026-09-01 00:00:00",
            ],
            "ccy": ["BTC", "ETH", "SOL", "BTC"],
            "side": [1, -1, 1, 1],
            "funding_rate": [-0.0005, 0.0003, 0.0002, -0.0010],
        }
    )
    prof = audit_signal_structural_profile(df, name="unit_test", total_days=10, universe_size=4)
    # 越界行被拦截，只剩 3 条
    assert prof.n_events == 3
    assert prof.long_count == 2
    assert prof.short_count == 1
    # 第 1 条多+负费率(顺风)，第 2 条空+正费率(顺风)，第 3 条多+正费率(逆风)
    assert prof.funding_tailwind_rate == pytest.approx(2.0 / 3.0)
    assert prof.funding_headwind_rate == pytest.approx(1.0 / 3.0)
    assert prof.max_events_same_day == 2


def test_zero_n_diagnostics_never_computes_returns_and_checks_all_four_profiles():
    panel = _synthetic_pit_panel()
    res = run_zero_n_feature_diagnostics(panel, cooldown_hours=24)
    assert res["zero_n_guarantee"] is True
    assert res["returns_computed"] is False
    assert res["history_end_cutoff"] == HISTORY_END

    for key in (
        "m1_usd_notional_oi",
        "contract_oi_deleveraging",
        "contract_oi_plus_funding_tailwind",
        "whale_vs_retail_plus_funding_tailwind",
    ):
        assert key in res["profiles"]

    # 资金费顺风过滤后的候选必须 100% 满足顺风率（当存在事件时）
    for key in ("contract_oi_plus_funding_tailwind", "whale_vs_retail_plus_funding_tailwind"):
        p = res["profiles"][key]
        if p["n_events"] > 0:
            assert p["funding_tailwind_rate"] == pytest.approx(1.0)
            assert p["funding_headwind_rate"] == pytest.approx(0.0)


def test_zero_n_module_does_not_import_execution_shell_or_ledger():
    import ast
    import quantbox.research.v2_zero_n_diagnostics as mod

    tree = ast.parse(open(mod.__file__, encoding="utf-8").read())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module)
            for alias in node.names:
                imported.add(alias.name)
    forbidden = ("v2_execution_shell", "v2_trial_ledger", "v2_look_log", "settle_event")
    for name in imported:
        for bad in forbidden:
            assert bad not in name, f"零 N 模块禁止导入 {name}"
