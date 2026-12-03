"""B3 行业限额单测: 同行业高分股最多入榜3只。"""

import numpy as np
import pandas as pd

from quantbox.screener.ashare_screener import AShareScreener, ScreenConfig


def _make_screener():
    cfg = ScreenConfig(top_n=10, smart_min_score=2.0, smart_pool=120, smart_fetch_budget=0)
    sc = AShareScreener.__new__(AShareScreener)
    sc.cfg = cfg
    sc.store = None
    return sc


def _fake_event_feat(forecast_syms):
    rows = []
    for sym in forecast_syms:
        rows.append({
            "symbol": sym, "event_score": 5.0,
            "event_tags": "业绩预增+100%",
            "event_keys": "forecast_up_big",
        })
    return pd.DataFrame(rows).set_index("symbol")


def _fake_risk_pool(syms):
    return pd.DataFrame([
        {"symbol": s, "name": f"股票{s}", "close": 10.0 + i}
        for i, s in enumerate(syms)
    ])


def _fake_history(syms):
    out = {}
    idx = pd.bdate_range("2024-01-02", periods=80)
    closes = np.linspace(10, 12, 80)
    for s in syms:
        out[s] = pd.DataFrame({
            "open": closes, "high": closes * 1.01, "low": closes * 0.99,
            "close": closes, "volume": np.full(80, 1e6),
        }, index=idx)
    return out


def test_industry_limit_constraint(monkeypatch):
    """10 只同行业高分股 → 榜单(10)中该行业 ≤3。"""
    # 10 只股票, 前7只属于"电子行业", 后3只属于"化工行业"
    syms = [f"00000{i}" for i in range(1, 11)]
    industry_map = {s: "电子" for s in syms[:7]}
    industry_map.update({s: "化工" for s in syms[7:]})

    sc = _make_screener()
    event_feat = _fake_event_feat(syms)
    risk_pool = _fake_risk_pool(syms)
    histories = _fake_history(syms)

    class _FakeStore:
        def load(self, market, symbol, timeframe="1d"):
            return histories.get(symbol)
    sc.store = _FakeStore()
    monkeypatch.setattr(sc, "_stale", lambda hist, idx: False)
    monkeypatch.setattr(sc, "light_feats", lambda hist, idx: {
        "above_ma60": True, "pos_250d": 0.5, "rs20": 0.0, "mom5": 0.01,
    })

    result = sc._build_smart_track(risk_pool, event_feat, None, False, industry_map)
    rows = result["rows"]
    assert len(rows) <= 10

    # 统计各行业入榜数
    from collections import Counter
    ind_counts = Counter(r.get("industry", "-") for r in rows)
    print("行业分布:", dict(ind_counts))
    # 电子行业 ≤3
    assert ind_counts.get("电子", 0) <= 3, f"电子行业入榜 {ind_counts.get('电子', 0)} 只, 应 ≤3"
    # 化工行业 3 只全入(候选充足)
    assert ind_counts.get("化工", 0) == 3, f"化工行业入榜 {ind_counts.get('化工', 0)} 只, 应 3"
    # 所有入榜行都有 industry 字段
    assert all("industry" in r for r in rows), "入榜行缺 industry 字段"
