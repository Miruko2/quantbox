"""事件时间衰减单测: 不同事件类型按半衰期衰减, 旧事件权重打折。"""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from quantbox.data.events import EventSnapshot, EVENT_HALF_LIFE, _decay_factor


def test_decay_factor_no_half_life():
    """半衰期为 None 的事件(解禁/资金流)不衰减。"""
    assert _decay_factor("release_big", datetime.now() - timedelta(days=100)) == 1.0
    assert _decay_factor("fund_in", datetime.now() - timedelta(days=100)) == 1.0


def test_decay_factor_no_date():
    """无日期时(数据缺失)不衰减, 安全降级。"""
    assert _decay_factor("forecast_up", None) == 1.0
    assert _decay_factor("lhb_inst_buy", None) == 1.0


def test_decay_factor_recent_event():
    """今天的事件衰减系数为 1.0。"""
    assert _decay_factor("forecast_up", datetime.now()) == 1.0


def test_decay_factor_half_life_point():
    """正好过半衰期天数时衰减为 0.5。"""
    hl = EVENT_HALF_LIFE["forecast_up"]  # 45
    d = datetime.now() - timedelta(days=hl)
    factor = _decay_factor("forecast_up", d)
    assert abs(factor - 0.5) < 0.05


def test_decay_factor_different_types():
    """同样 30 天前, 短半衰期事件(lhb=7)比长半衰期(forecast=45)衰减更多。"""
    d = datetime.now() - timedelta(days=30)
    lhb_factor = _decay_factor("lhb_inst_buy", d)
    fc_factor = _decay_factor("forecast_up", d)
    assert lhb_factor < fc_factor


def test_features_for_applies_decay():
    """features_for 应对旧事件降权: 同一事件 1 天前 vs 40 天前, 分数应更低。"""
    sym = "000001"
    recent_date = datetime.now() - timedelta(days=1)
    old_date = datetime.now() - timedelta(days=40)

    def _build_ef(date):
        ef = EventSnapshot()
        ef.forecast = pd.DataFrame([{
            "symbol": sym, "name": "test", "ftype": "预增",
            "change_pct": 150.0, "notice_date": pd.Timestamp(date),
        }])
        return ef

    ef_recent = _build_ef(recent_date)
    ef_old = _build_ef(old_date)

    feat_recent = ef_recent.features_for([sym])
    feat_old = ef_old.features_for([sym])
    score_recent = float(feat_recent.loc[sym, "event_score"])
    score_old = float(feat_old.loc[sym, "event_score"])
    assert score_old < score_recent
    assert score_old > 0


def test_features_for_skips_fully_decayed():
    """衰减后权重过小(<0.05)的事件不计入 event_score。"""
    sym = "000002"
    very_old = datetime.now() - timedelta(days=50)
    ef = EventSnapshot()
    ef.lhb = pd.DataFrame([{
        "symbol": sym, "name": "test", "inst_net": 1e8,
        "days_on": 1, "last_date": pd.Timestamp(very_old),
    }])
    feat = ef.features_for([sym])
    assert float(feat.loc[sym, "event_score"]) == 0.0
    assert len(feat.loc[sym, "event_tags"]) == 0


# ---------------------------------------------------------------- 可复现性
#
# 原缺陷: `_decay_factor` 用 `datetime.now()` 算距今天数, 于是**同一份事件快照**在不同
# 时刻重算会得到不同的 event_score。已披露为
# ashare_event_known_at_semantics_v1.production_decay_uses_wall_clock, 于 2026-07-27 修复:
# `_decay_factor` 接受显式 `as_of`, `features_for` 默认取快照自身的 `collected_at`。
#
# 实测旧行为的影响: 一份采集于 40 天前、事件距采集 3 天的快照, 旧语义重算得 2.268829,
# 应得 4.201303 —— 凭空多衰减掉约 46% 的权重。


def _forecast_snapshot(collected: datetime, event_offset_days: int = 3) -> EventSnapshot:
    ef = EventSnapshot()
    ef.collected_at = collected
    ef.forecast = pd.DataFrame([{
        "symbol": "000001", "name": "t", "ftype": "预增", "change_pct": 150.0,
        "notice_date": pd.Timestamp(collected - timedelta(days=event_offset_days)),
    }])
    return ef


def _score(ef: EventSnapshot, **kw) -> float:
    return float(ef.features_for(["000001"], **kw).loc["000001", "event_score"])


def test_same_snapshot_scores_identically_regardless_of_when_it_is_replayed():
    """核心不变量: 同一份快照 -> 同一组分数, 永远。

    这是整个修复的意义所在。快照采集于 40 天前, 今天重算必须得到与当时实时相同的分数。
    """
    now = datetime.now()
    live = _score(_forecast_snapshot(now))
    replayed = _score(_forecast_snapshot(now - timedelta(days=40)))
    assert replayed == pytest.approx(live, abs=1e-12), (
        "同一份快照在不同时刻重算得到不同分数——衰减参照又变回墙上时钟了"
    )


def test_old_wall_clock_behaviour_really_did_lose_weight():
    """反向验证: 若不这么修, 差异确实存在且很大——否则上面那条是永真。"""
    now = datetime.now()
    stale = _forecast_snapshot(now - timedelta(days=40))
    correct = _score(stale)
    wall_clock = _score(stale, as_of=now)
    assert wall_clock < correct
    assert wall_clock / correct < 0.7, (
        f"旧行为的权重损失应当显著(实测约 46%), 实得 {1 - wall_clock / correct:.1%}"
    )


def test_explicit_as_of_wins_over_collected_at():
    """显式传 as_of 必须覆盖默认值——回测/重演需要按被评估的信号日衰减。"""
    now = datetime.now()
    ef = _forecast_snapshot(now)
    assert _score(ef, as_of=now + timedelta(days=30)) < _score(ef)


def test_decay_factor_falls_back_to_now_when_as_of_absent():
    """`_decay_factor` 自身保留 now() 兜底: 不改变任何第三方调用者的行为。"""
    from quantbox.data.events import _decay_factor

    key = "forecast_up"
    old = pd.Timestamp(datetime.now() - timedelta(days=30))
    assert _decay_factor(key, old) == pytest.approx(
        _decay_factor(key, old, datetime.now()), abs=1e-9
    )


def test_production_path_numbers_are_unchanged_by_the_fix():
    """生产路径上 collected_at 与 now() 同日, 因此数值不变。

    这条钉住"这次修复对生产是数值中性的"这一主张; 若哪天 features_for 改成别的默认参照
    （例如某个固定日期）, 它会红。
    """
    now = datetime.now()
    ef = _forecast_snapshot(now)
    assert _score(ef) == pytest.approx(_score(ef, as_of=now), abs=1e-12)



def test_release_not_decayed():
    """解禁事件(未来事件)不衰减, 不论日期。"""
    sym = "000003"
    ef = EventSnapshot()
    ef.release = pd.DataFrame([{
        "symbol": sym, "name": "test", "ratio_float": 10.0,
        "release_date": (datetime.now() + timedelta(days=30)).strftime("%Y-%m-%d"),
    }])
    feat = ef.features_for([sym])
    # release_big 命中, 权重来自 effective_weights(校准后可能非 -4.0), 关键是不衰减
    from quantbox.data.events import effective_weights
    expected = effective_weights().get("release_big", -4.0)
    assert abs(float(feat.loc[sym, "event_score"]) - expected) < 0.1


# ---------------- ML 事件特征分列 ----------------

def test_features_for_outputs_category_columns():
    """features_for 应输出 ev_forecast/ev_holder/.../ev_lhb 类别分列。"""
    sym = "600001"
    ef = EventSnapshot()
    # 同时有预增 + 股东增持 + 龙虎榜(三类不同事件)
    ef.forecast = pd.DataFrame([{
        "symbol": sym, "name": "t", "ftype": "预增",
        "change_pct": 150.0, "notice_date": pd.Timestamp(datetime.now() - timedelta(days=1)),
    }])
    ef.holder = pd.DataFrame([{
        "symbol": sym, "name": "t", "direction": "增持", "ratio_float": 0.8,
        "notice_date": pd.Timestamp(datetime.now() - timedelta(days=1)),
    }])
    ef.lhb = pd.DataFrame([{
        "symbol": sym, "name": "t", "inst_net": 1e8, "days_on": 1,
        "last_date": pd.Timestamp(datetime.now() - timedelta(days=1)),
    }])
    feat = ef.features_for([sym])
    # 6 个类别列都应存在
    for cat in ("forecast", "holder", "buyback", "research", "block", "lhb"):
        assert f"ev_{cat}" in feat.columns
    # 预增 -> ev_forecast > 0, 增持 -> ev_holder > 0, 龙虎榜 -> ev_lhb > 0
    assert float(feat.loc[sym, "ev_forecast"]) > 0
    assert float(feat.loc[sym, "ev_holder"]) > 0
    assert float(feat.loc[sym, "ev_lhb"]) > 0
    # 未触发的事件类别应为 0
    assert float(feat.loc[sym, "ev_buyback"]) == 0.0
    assert float(feat.loc[sym, "ev_research"]) == 0.0
    assert float(feat.loc[sym, "ev_block"]) == 0.0
    # 聚合 event_score 应约等于各类别之和(忽略解禁, 此处无解禁)
    cat_sum = sum(float(feat.loc[sym, f"ev_{c}"]) for c in ("forecast", "holder", "buyback", "research", "block", "lhb"))
    assert abs(float(feat.loc[sym, "event_score"]) - cat_sum) < 0.1


def test_ml_features_list_includes_category_columns():
    """ml_ranker.FEATURES 应包含 6 个 ev_* 类别分列。"""
    from quantbox.research.ml_ranker import FEATURES
    for cat in ("forecast", "holder", "buyback", "research", "block", "lhb"):
        assert f"ev_{cat}" in FEATURES, f"FEATURES 缺少 ev_{cat}"
