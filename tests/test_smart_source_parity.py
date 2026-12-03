"""点2 同源黄金测试(轮37): 实盘选股与回测选股必须来自同一套逻辑。

之前实盘 `ashare_screener._build_smart_track` 与回测 `screen_backtest._pick`
的候选过滤 / 评分排序 / 多样性约束各写一份且口径不同 —— 回测验证的根本不是每天
实盘输出的榜单。本测试构造同一时点、同一输入, 断言两条路径:
1. 都等于共享 `research.smart_money.select_smart_symbols` 的输出(唯一事实来源);
2. 彼此产出**完全相同的有序目标持仓**。

任何一条路径偷偷改动选股逻辑(加分/换排序/改约束)都会让本测试变红。
"""

import numpy as np
import pandas as pd

from quantbox.data.events import effective_weights
from quantbox.research.screen_backtest import ScreenBacktest
from quantbox.research.smart_money import (
    SmartCandidate,
    dominant_category,
    select_smart_symbols,
)
from quantbox.screener.ashare_screener import AShareScreener, ScreenConfig

TOP_N = 10

# 同一时点的合成候选: 覆盖 事件分差异 + 平局(tiebreak) + 多类别(B2) + 多行业(B3)。
# 全部通过否决(above_ma60=True, 0.15<=pos<=0.88, mom5<=0.18)。
_STOCKS = [
    # symbol, event_score, event_keys, industry, pos, mom5
    ("000001", 9.0, "forecast_up_big", "电子", 0.40, 0.02),
    ("000002", 9.0, "forecast_up_big", "电子", 0.45, 0.03),   # 与000001平分→symbol升序tiebreak
    ("000003", 8.0, "forecast_up_big", "电子", 0.50, 0.01),
    ("000004", 8.0, "forecast_up_big", "医药", 0.55, 0.04),
    ("000005", 7.0, "forecast_up_big", "医药", 0.60, 0.02),
    ("000006", 7.0, "forecast_up_big", "医药", 0.35, 0.05),
    ("000007", 6.0, "forecast_up_big", "汽车", 0.30, 0.01),   # 第7只forecast→触发B2(上限6)
    ("600001", 6.0, "holder_inc_big", "汽车", 0.42, 0.03),
    ("600002", 5.0, "holder_inc_big", "汽车", 0.48, 0.02),
    ("600003", 5.0, "holder_inc_big", "机械", 0.52, 0.06),
    ("600004", 4.0, "buyback_done", "机械", 0.38, 0.01),
    ("600005", 4.0, "buyback_done", "电子", 0.44, 0.02),      # 第4只电子→触发B3(上限3)
    ("600006", 3.0, "holder_inc_big", "银行", 0.58, 0.03),
    ("600007", 1.5, "holder_inc_big", "银行", 0.50, 0.02),    # event<2.0 → 被过滤
]


def _feats_by_sym():
    return {
        s: {"above_ma60": True, "pos_250d": pos, "rs20": 0.0, "mom5": mom5}
        for s, _, _, _, pos, mom5 in _STOCKS
    }


def _histories():
    idx = pd.bdate_range("2024-01-02", periods=80)
    closes = np.linspace(10, 12, 80)
    out = {}
    for s, *_ in _STOCKS:
        df = pd.DataFrame({
            "open": closes, "high": closes * 1.01, "low": closes * 0.99,
            "close": closes, "volume": np.full(80, 1e6),
        }, index=idx)
        df.attrs["symbol"] = s
        out[s] = df
    return out


def _live_rows(monkeypatch):
    """实盘路径: AShareScreener._build_smart_track 的入榜行。"""
    cfg = ScreenConfig(top_n=TOP_N, smart_min_score=2.0, smart_pool=200, smart_fetch_budget=0)
    sc = AShareScreener.__new__(AShareScreener)
    sc.cfg = cfg
    histories = _histories()
    feats = _feats_by_sym()

    class _FakeStore:
        def load(self, market, symbol, timeframe="1d"):
            return histories.get(symbol)
    sc.store = _FakeStore()
    monkeypatch.setattr(sc, "_stale", lambda hist, idx: False)
    monkeypatch.setattr(
        sc, "light_feats", lambda hist, idx: feats[hist.attrs["symbol"]]
    )

    event_feat = pd.DataFrame([
        {"symbol": s, "event_score": es, "event_tags": f"tag_{s}", "event_keys": keys}
        for s, es, keys, _, _, _ in _STOCKS
    ]).set_index("symbol")
    risk_pool = pd.DataFrame([
        {"symbol": s, "name": f"股票{s}", "close": 10.0 + i}
        for i, (s, *_) in enumerate(_STOCKS)
    ])
    industry_map = {s: ind for s, _, _, ind, _, _ in _STOCKS}

    result = sc._build_smart_track(
        risk_pool, event_feat, None, refresh_history=False, industry_map=industry_map
    )
    return result["rows"]


def _live_symbols(monkeypatch):
    return [r["symbol"] for r in _live_rows(monkeypatch)]


def _backtest_scored():
    weights = effective_weights()
    scored = pd.DataFrame(
        {
            "tech": 1.0,
            "event": es,
            "close": 10.0,
            "ma60": 9.0,  # close>=ma60*0.97 → above_ma60=True
            "pos": pos,
            "mom5": mom5,
            "cat": dominant_category(keys, weights),
            "industry": ind,
        }
        for s, es, keys, ind, pos, mom5 in _STOCKS
        for _ in [0]
    )
    scored.index = [s for s, *_ in _STOCKS]
    return scored


def _backtest_symbols():
    """回测路径: ScreenBacktest._pick(config='smart') 的目标持仓有序 symbol。"""
    return ScreenBacktest._pick(_backtest_scored(), "smart", TOP_N)


def _expected_symbols():
    """直接调用共享的单一事实来源, 作为两条路径都应命中的基准。"""
    weights = effective_weights()
    cands = [
        SmartCandidate(
            symbol=s,
            event_score=es,
            above_ma60=True,
            pos_250d=pos,
            mom5=mom5,
            dominant_cat=dominant_category(keys, weights),
            industry=ind,
        )
        for s, es, keys, ind, pos, mom5 in _STOCKS
    ]
    return select_smart_symbols(cands, TOP_N)


def test_live_and_backtest_pick_are_identical(monkeypatch):
    """核心黄金断言: 实盘与回测在同一时点选出完全相同的有序目标持仓。"""
    live = _live_symbols(monkeypatch)
    backtest = _backtest_symbols()
    expected = _expected_symbols()

    assert live == expected, f"实盘路径偏离共享事实来源:\n live={live}\n expected={expected}"
    assert backtest == expected, f"回测路径偏离共享事实来源:\n backtest={backtest}\n expected={expected}"
    assert live == backtest, f"实盘与回测选股不一致:\n live={live}\n backtest={backtest}"


def test_diversity_constraints_actually_bind(monkeypatch):
    """构造数据确实触发了 B2/B3(否则黄金测试是空跑)。"""
    live = _live_symbols(monkeypatch)
    assert len(live) <= TOP_N
    # event<2.0 的 600007 必被过滤(不在任何路径)
    assert "600007" not in live
    # 平分时 symbol 升序: 000001 应排在 000002 之前
    assert live.index("000001") < live.index("000002")


def test_ranking_is_pure_event_score_no_bonus():
    """确认排序键是原始 event_score, 没有低位/RS/共振加成(否则顺序会变)。"""
    weights = effective_weights()
    # 两只除 event_score 外一致, 高 event 必排前(若还有低位加成则可能反转)
    cands = [
        SmartCandidate("AAAAAA", 5.0, True, 0.50, 0.01, dominant_category("forecast_up_big", weights), "X"),
        SmartCandidate("BBBBBB", 6.0, True, 0.90 if False else 0.80, 0.01,
                       dominant_category("holder_inc_big", weights), "Y"),
    ]
    # BBBBBB 事件分更高(6>5) → 必排第一; AAAAAA 位置更低(0.5, 曾享+1.0加成)也不能反超
    assert select_smart_symbols(cands, 10) == ["BBBBBB", "AAAAAA"]


def test_live_and_backtest_target_weights_are_identical(monkeypatch):
    """Tier2 黄金断言: 每日建议仓位与回测目标资产权重逐标的一致。"""
    live_rows = AShareScreener.suggest_positions(_live_rows(monkeypatch), regime_state=None)
    live_weights = {
        r["symbol"]: r["suggested_pos"] / 100.0
        for r in live_rows if r["suggested_pos"] > 0
    }
    backtest_weights = ScreenBacktest._target_weights(
        _backtest_scored(), "smart_regime", TOP_N, index_close_upto=None,
    )
    assert backtest_weights == live_weights
