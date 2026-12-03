"""选股器打分/否决/分类逻辑的离线单测(不联网)。"""

import numpy as np
import pandas as pd

from quantbox.screener.ashare_screener import (
    AShareScreener,
    MIN_TECHNICAL_HISTORY_BARS,
)


def make_df(closes, vol=None, start="2024-01-02"):
    idx = pd.bdate_range(start, periods=len(closes))
    close = pd.Series(np.asarray(closes, dtype=float), index=idx)
    volume = pd.Series(
        np.asarray(vol, dtype=float) if vol is not None else np.full(len(closes), 1e6),
        index=idx,
    )
    return pd.DataFrame(
        {
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": volume,
        }
    )


def test_score_requires_min_history():
    df = make_df(np.linspace(10, 12, 50))
    score, reasons, feats = AShareScreener.score_technical(df)
    assert score == -1e9 and feats == {}


def test_score_history_contract_accepts_120_and_rejects_119_bars():
    enough = make_df(np.linspace(10, 13, MIN_TECHNICAL_HISTORY_BARS))
    short = make_df(np.linspace(10, 13, MIN_TECHNICAL_HISTORY_BARS - 1))

    enough_score, _reasons, _features = AShareScreener.score_technical(enough)
    short_score, short_reasons, short_features = AShareScreener.score_technical(short)

    assert enough_score > -1e8
    assert short_score == -1e9
    assert short_reasons == []
    assert short_features == {}


def test_starter_pattern_beats_overheated():
    # 低位温和启动: 长期回落后20日温和回升+温和放量
    starter_close = np.concatenate([np.linspace(20, 12, 200), np.linspace(12, 13.2, 60)])
    starter_vol = np.concatenate([np.full(240, 1e6), np.full(20, 1.8e6)])
    starter = make_df(starter_close, starter_vol)
    # 高位过热: 一路上涨且近5日暴涨
    heated = make_df(np.concatenate([np.linspace(10, 25, 250), np.linspace(25, 31, 10)]))

    s1, _, f1 = AShareScreener.score_technical(starter)
    s2, _, f2 = AShareScreener.score_technical(heated)
    assert f1["pos_250d"] < 0.6
    assert f2["pos_250d"] > 0.9
    assert s1 > s2


def test_classify_action_vetoes_negative_event():
    feats = {
        "px": 10.0, "ma10": 9.8, "ma20": 9.5, "ma60": 9.0,
        "pos_250d": 0.5, "mom5": 0.02, "mom20": 0.08, "rsi14": 55.0,
        "vol_ratio": 1.5, "ma60_slope": 0.01, "high20_prev": 9.9,
    }
    action, note = AShareScreener.classify_action(feats, -4.0, "解禁12.0%")
    assert action == "回避"


def test_classify_action_overheated_waits():
    feats = {
        "px": 12.0, "ma10": 10.5, "ma20": 10.0, "ma60": 9.0,
        "pos_250d": 0.6, "mom5": 0.20, "mom20": 0.30, "rsi14": 80.0,
        "vol_ratio": 2.0, "ma60_slope": 0.02, "high20_prev": 11.0,
    }
    action, _ = AShareScreener.classify_action(feats, 0.0, "")
    assert action == "观望"


def test_light_feats_keys():
    df = make_df(np.linspace(10, 15, 120))
    feats = AShareScreener.light_feats(df)
    assert set(feats) >= {"pos_250d", "mom5", "rs20", "above_ma60"}
    assert 0.0 <= feats["pos_250d"] <= 1.0


def test_score_includes_atr_trail():
    """score_technical 应在 features 里返回 atr14 和 atr_trail(ATR2.5跟踪止损位)。"""
    df = make_df(np.linspace(10, 13, 160))
    _, _, feats = AShareScreener.score_technical(df)
    assert "atr14" in feats and feats["atr14"] is not None and feats["atr14"] > 0
    assert "atr_trail" in feats and feats["atr_trail"] is not None
    # 跟踪止损位应低于最新价(2.5*ATR 下移)
    assert feats["atr_trail"] < feats["px"]


def test_atr_higher_for_volatile_stock():
    """高波动股的 ATR14 应明显大于平稳股。"""
    calm = make_df(np.linspace(10, 11, 160))  # 几乎一条直线
    # 高波动: 上下大幅震荡
    base = np.linspace(10, 10.5, 160)
    noise = np.sin(np.arange(160) * 0.5) * 1.5  # ±1.5 震幅
    volatile = make_df(base + noise)
    _, _, fc = AShareScreener.score_technical(calm)
    _, _, fv = AShareScreener.score_technical(volatile)
    assert fv["atr14"] > fc["atr14"] * 2  # 高波动ATR至少2倍以上


def test_classify_action_short_uses_atr_trail():
    """短线关注文案应在 atr_trail 可用时引用 ATR2.5 跟踪止损。"""
    feats = {
        "px": 11.0, "ma10": 10.2, "ma20": 10.0, "ma60": 9.5,
        "pos_250d": 0.5, "mom5": 0.04, "mom20": 0.10, "rsi14": 60.0,
        "vol_ratio": 1.5, "ma60_slope": 0.01, "high20_prev": 10.8,
        "atr14": 0.35, "atr_trail": 10.12,
    }
    action, note = AShareScreener.classify_action(feats, 0.0, "")
    assert action == "短线关注"
    assert "ATR2.5" in note and "10.12" in note


def test_classify_action_midterm_uses_atr_trail():
    """中线跟踪文案应在 atr_trail 可用时引用 ATR2.5 跟踪止损。"""
    feats = {
        "px": 10.5, "ma10": 10.3, "ma20": 10.2, "ma60": 9.8,
        "pos_250d": 0.4, "mom5": 0.03, "mom20": 0.08, "rsi14": 58.0,
        "vol_ratio": 1.4, "ma60_slope": 0.02, "high20_prev": 10.6,
        "atr14": 0.30, "atr_trail": 9.75,
    }
    action, note = AShareScreener.classify_action(feats, 0.0, "")
    assert action == "中线跟踪"
    assert "ATR2.5" in note and "9.75" in note


def test_classify_action_falls_back_to_ma_when_no_atr():
    """atr_trail 缺失时应回退到均线参考位(向后兼容)。"""
    feats = {
        "px": 10.5, "ma10": 10.3, "ma20": 10.2, "ma60": 9.8,
        "pos_250d": 0.4, "mom5": 0.03, "mom20": 0.08, "rsi14": 58.0,
        "vol_ratio": 1.4, "ma60_slope": 0.02, "high20_prev": 10.6,
        "atr14": None, "atr_trail": None,
    }
    action, note = AShareScreener.classify_action(feats, 0.0, "")
    assert action == "中线跟踪"
    assert "60日线" in note  # 回退到 ma60 文案


# ---------------- 智能仓位建议 ----------------

def test_suggest_positions_basic():
    """risk_on 时仓位最大, risk_off 时仓位最小。"""
    rows = [
        {"symbol": "A", "score": 90, "volatility": 0.02, "industry": "半导体"},
        {"symbol": "B", "score": 80, "volatility": 0.04, "industry": "半导体"},
        {"symbol": "C", "score": 70, "volatility": 0.03, "industry": "医药"},
    ]
    on = AShareScreener.suggest_positions(rows, "risk_on")
    off = AShareScreener.suggest_positions(rows, "risk_off")
    assert all("suggested_pos" in r for r in on)
    # risk_on 整体仓位应大于 risk_off
    assert sum(r["suggested_pos"] for r in on) > sum(r["suggested_pos"] for r in off)
    # 单股不超 15%(risk_on) / 10%(risk_off)
    assert all(r["suggested_pos"] <= 15.0 for r in on)
    assert all(r["suggested_pos"] <= 10.0 for r in off)


def test_suggest_positions_low_vol_gets_more():
    """分数相同时, 低波动股应拿到更大仓位。"""
    rows = [
        {"symbol": "LOW", "score": 80, "volatility": 0.015, "industry": "A"},
        {"symbol": "HIGH", "score": 80, "volatility": 0.05, "industry": "B"},
    ]
    out = AShareScreener.suggest_positions(rows, "risk_on")
    low_pos = next(r["suggested_pos"] for r in out if r["symbol"] == "LOW")
    high_pos = next(r["suggested_pos"] for r in out if r["symbol"] == "HIGH")
    assert low_pos > high_pos


def test_suggest_positions_high_score_gets_more():
    """波动率相同时, 高分股应拿到更大仓位。"""
    rows = [
        {"symbol": "TOP", "score": 95, "volatility": 0.03, "industry": "A"},
        {"symbol": "MID", "score": 60, "volatility": 0.03, "industry": "B"},
    ]
    out = AShareScreener.suggest_positions(rows, "risk_on")
    top_pos = next(r["suggested_pos"] for r in out if r["symbol"] == "TOP")
    mid_pos = next(r["suggested_pos"] for r in out if r["symbol"] == "MID")
    assert top_pos > mid_pos


def test_suggest_positions_industry_cap():
    """同行业合计不超过上限(risk_on=30%), 超限等比缩放。"""
    rows = [
        {"symbol": "A", "score": 90, "volatility": 0.01, "industry": "半导体"},
        {"symbol": "B", "score": 88, "volatility": 0.01, "industry": "半导体"},
        {"symbol": "C", "score": 86, "volatility": 0.01, "industry": "半导体"},
    ]
    out = AShareScreener.suggest_positions(rows, "risk_on")
    semi_total = sum(r["suggested_pos"] for r in out)
    assert semi_total <= 30.0 + 0.1  # 允许浮点误差


def test_suggest_positions_no_volatility_uses_median():
    """缺波动率数据时用中位值, 不报错。"""
    rows = [
        {"symbol": "A", "score": 80, "volatility": None, "industry": "X"},
        {"symbol": "B", "score": 70, "volatility": None, "industry": "Y"},
    ]
    out = AShareScreener.suggest_positions(rows, "neutral")
    assert all("suggested_pos" in r for r in out)
    assert all(r["suggested_pos"] >= 0 for r in out)


def test_suggest_positions_does_not_mutate_input():
    """不应修改传入的原始 rows。"""
    rows = [{"symbol": "A", "score": 80, "volatility": 0.03, "industry": "X"}]
    AShareScreener.suggest_positions(rows, "risk_on")
    assert "suggested_pos" not in rows[0]


def test_stale_detection():
    idx_dates = pd.bdate_range("2024-01-01", periods=100)
    idx_close = pd.Series(np.linspace(3000, 3100, 100), index=idx_dates)

    fresh_df = make_df(np.linspace(10, 12, 90))
    fresh_df.index = idx_dates[-90:]
    assert not AShareScreener._stale(fresh_df, idx_close)

    stale_df = fresh_df.copy()
    stale_df.index = idx_dates[-90:] - pd.Timedelta(days=30)
    assert AShareScreener._stale(stale_df, idx_close)

    assert AShareScreener._stale(None, idx_close)
    # 数据太短(无法算轻量特征)也视为不可用
    short_df = make_df(np.linspace(10, 12, 30))
    assert AShareScreener._stale(short_df, idx_close)


def test_picks_frame_from_smart_rows_patches_event_tags_for_cold_surge():
    # 血泪(2026-07-21 服务器): smart 行缺 event_tags, 消息面 cold_surge 分支
    # picks.loc[..., "event_tags"] 赋值 KeyError 致整日观察 fail-closed。
    from quantbox.screener.ashare_screener import _picks_frame_from_smart_rows

    smart_rows = [
        {
            "symbol": "000001", "name": "平安银行", "close": 12.3,
            "score": 6.5, "event_score": 6.5, "pos_250d": 0.4, "rs20": 0.03,
            "volatility": 0.02, "action": "观望", "action_note": "",
            "detail": "预增 | 多信号共振", "industry": "银行",
        }
    ]
    picks = _picks_frame_from_smart_rows(smart_rows)
    assert "reasons" in picks.columns
    assert picks.loc[0, "reasons"] == "预增 | 多信号共振"
    for col in ["tech_score", "vol_ratio", "float_cap", "board", "event_tags"]:
        assert col in picks.columns

    # 复现消息面 cold_surge 追加分支(崩溃点)
    picks["cold_surge"] = [True]
    picks.loc[picks["cold_surge"], "event_tags"] = picks.loc[
        picks["cold_surge"], "event_tags"].map(lambda t: (t + " | " if t else "") + "冷门股突发关注")
    assert picks.loc[0, "event_tags"] == "冷门股突发关注"
