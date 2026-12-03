"""B2 聪明钱榜信号多样性约束的单测(不联网)。

构造 12 只预增(同类别 forecast) + 3 只增持(类别 holder)的假 event_feat,
断言榜单(top10)中预增 ≤ ceil(10*0.6)=6, 且增持股能入榜。
"""

import numpy as np
import pandas as pd

from quantbox.screener.ashare_screener import AShareScreener, ScreenConfig


def _make_screener():
    """构造一个绕过 store 依赖的 screener(只测 _build_smart_track)。"""
    cfg = ScreenConfig(top_n=10, smart_min_score=2.0, smart_pool=120, smart_fetch_budget=0)
    sc = AShareScreener.__new__(AShareScreener)  # 跳过 __init__
    sc.cfg = cfg
    sc.store = None  # _build_smart_track 里 store.load 会返回 None → 跳过, 但我们要让它走通
    return sc


def _fake_event_feat(forecast_syms, holder_syms):
    """构造 event_feat DataFrame: forecast 股 event_score=5(顶格), holder 股 event_score=3。"""
    rows = []
    for sym in forecast_syms:
        rows.append({
            "symbol": sym, "event_score": 5.0,
            "event_tags": "业绩预增+100%",
            "event_keys": "forecast_up_big",
        })
    for sym in holder_syms:
        rows.append({
            "symbol": sym, "event_score": 3.0,
            "event_tags": "增持0.6%流通",
            "event_keys": "holder_inc_big",
        })
    df = pd.DataFrame(rows).set_index("symbol")
    return df


def _fake_risk_pool(syms):
    """构造 risk_pool: 每股 name/close, 都在 spot_idx 里。"""
    return pd.DataFrame([
        {"symbol": s, "name": f"股票{s}", "close": 10.0 + i}
        for i, s in enumerate(syms)
    ])


def _fake_history(syms):
    """构造日线 DataFrame: 80 根 bar, 平稳上升(满足 above_ma60 + pos_250d<0.88 + mom5<0.18)。
    返回 {symbol: DataFrame} 给 mock 的 store.load 用。
    """
    out = {}
    idx = pd.bdate_range("2024-01-02", periods=80)
    closes = np.linspace(10, 12, 80)  # 平稳上升, 位置约 50%
    for s in syms:
        out[s] = pd.DataFrame({
            "open": closes, "high": closes * 1.01, "low": closes * 0.99,
            "close": closes, "volume": np.full(80, 1e6),
        }, index=idx)
    return out


def test_smart_track_signal_diversity_constraint(monkeypatch):
    """12 预增 + 3 增持 → 榜单(10)中预增 ≤6 且增持股入榜。"""
    forecast_syms = [f"00000{i}" for i in range(1, 13)]  # 12 只预增
    holder_syms = [f"60000{i}" for i in range(1, 4)]      # 3 只增持
    all_syms = forecast_syms + holder_syms

    sc = _make_screener()
    event_feat = _fake_event_feat(forecast_syms, holder_syms)
    risk_pool = _fake_risk_pool(all_syms)
    histories = _fake_history(all_syms)

    # mock store.load 返回我们构造的日线
    class _FakeStore:
        def load(self, market, symbol, timeframe="1d"):
            return histories.get(symbol)
    sc.store = _FakeStore()
    # mock _stale 返回 False(不触发补拉)
    monkeypatch.setattr(sc, "_stale", lambda hist, idx: False)
    # mock light_feats 返回能通过否决的特征(位置 0.5, above_ma60=True, mom5 低)
    monkeypatch.setattr(sc, "light_feats", lambda hist, idx: {
        "above_ma60": True, "pos_250d": 0.5, "rs20": 0.0, "mom5": 0.01,
    })

    result = sc._build_smart_track(risk_pool, event_feat, None, refresh_history=False)
    rows = result["rows"]
    assert len(rows) <= 10, f"榜单应 ≤10, 实际 {len(rows)}"

    # 统计入榜股票的类别
    forecast_in = sum(1 for r in rows if r["symbol"].startswith("00000"))
    holder_in = sum(1 for r in rows if r["symbol"].startswith("60000"))

    # 核心断言: 预增 ≤ ceil(10*0.6)=6
    assert forecast_in <= 6, f"预增股入榜 {forecast_in} 只, 应 ≤6(单类上限)"
    # 增持股必须入榜(候选不足时回填, 但 3 只都该进)
    assert holder_in == 3, f"增持股入榜 {holder_in} 只, 应 3 只"

    # 多信号共振加成: 这次构造的都是单信号, 不该有"多信号共振"tag
    assert not any("多信号共振" in r["detail"] for r in rows), "单信号股不该有多信号共振tag"


def test_smart_track_multi_signal_resonance_tag_no_bonus(monkeypatch):
    """命中 ≥2 类信号的股票保留'多信号共振'展示 tag, 但**不再加分**。

    点2 同源(轮37): 共振加成(+1.0)在轮1回测已被 REJECT, 低位/RS 加成未验证,
    统一到回测已验证的纯 event_score 排序后, 这些加成全部移除。tag 仅作展示。
    """
    sym = "000001"
    sc = _make_screener()
    # 构造一只同时有 forecast + holder 的股票
    event_feat = pd.DataFrame([{
        "symbol": sym, "event_score": 8.0,
        "event_tags": "业绩预增+100% | 增持0.6%流通",
        "event_keys": "forecast_up_big,holder_inc_big",
    }]).set_index("symbol")
    risk_pool = _fake_risk_pool([sym])
    histories = _fake_history([sym])

    class _FakeStore:
        def load(self, market, symbol, timeframe="1d"):
            return histories.get(symbol)
    sc.store = _FakeStore()
    monkeypatch.setattr(sc, "_stale", lambda hist, idx: False)
    monkeypatch.setattr(sc, "light_feats", lambda hist, idx: {
        "above_ma60": True, "pos_250d": 0.5, "rs20": 0.0, "mom5": 0.01,
    })

    result = sc._build_smart_track(risk_pool, event_feat, None, refresh_history=False)
    rows = result["rows"]
    assert len(rows) == 1
    # 排序键=原始事件分, 不再有 低位/共振 加成 → score 应=event_score=8.0
    assert rows[0]["score"] == 8.0, f"同源后 score 应=8.0(纯事件分, 无加成), 实际 {rows[0]['score']}"
    # 共振 tag 仍保留(仅展示, 不影响排序)
    assert "多信号共振" in rows[0]["detail"]
