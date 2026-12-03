"""B6 事件权重校准稳健化单测: 分段一致性 + 权重收缩 + 顶格警示。"""

import pandas as pd

from quantbox.research.event_study import EventStudy, RawEvent
from quantbox.data.events import DEFAULT_WEIGHTS


def _summary_row(key, mean10, n=100, t=2.0, agree=None):
    """构造一行 summary DataFrame 数据。agree: True/False/None(无分段数据)。"""
    row = {"key": key, "n": n, "adj10_mean": mean10, "adj10_t": t}
    if agree is not None:
        row["adj10_split_agree"] = agree
        row["adj10_mean_split1"] = mean10 if agree else mean10
        row["adj10_mean_split2"] = mean10 if agree else -mean10
    return row


def _summary_df(*rows):
    """构造 summary DataFrame, key 列设为 index(与 derive_weights 的 iterrows 一致)。"""
    return pd.DataFrame(list(rows)).set_index("key")


def test_derive_weights_shrinkage():
    """权重收缩: final = 0.5*DEFAULT + 0.5*calibrated。"""
    df = _summary_df(_summary_row("forecast_up", 0.002, n=100, t=2.0))
    w, meta = EventStudy.derive_weights(df)
    prior = DEFAULT_WEIGHTS["forecast_up"]
    calibrated = 0.002 / 0.004  # 0.5
    expected = round(0.5 * prior + 0.5 * calibrated, 1)
    assert abs(w["forecast_up"] - expected) < 0.01, f"收缩后应={expected}, 实际={w['forecast_up']}"


def test_derive_weights_split_disagree_halves():
    """分段不一致 -> 校准值减半后再收缩。"""
    df_ok = _summary_df(_summary_row("forecast_up", 0.004, n=100, t=2.0, agree=True))
    df_bad = _summary_df(_summary_row("forecast_up", 0.004, n=100, t=2.0, agree=False))
    w_ok, _ = EventStudy.derive_weights(df_ok)
    w_bad, _ = EventStudy.derive_weights(df_bad)
    assert abs(w_bad["forecast_up"]) < abs(w_ok["forecast_up"]), \
        f"分段不一致应权重更低: ok={w_ok['forecast_up']} bad={w_bad['forecast_up']}"


def test_derive_weights_direction_conflict_zeroes():
    """方向与先验矛盾 -> 最终权重真正归零，不残留半个先验。"""
    df = _summary_df(_summary_row("holder_inc_big", -0.004, n=100, t=2.0))
    w, meta = EventStudy.derive_weights(df)
    assert w["holder_inc_big"] == 0.0
    assert meta["direction_conflicts"] == ["holder_inc_big"]


def test_derive_weights_capped_signals_recorded():
    """顶格信号(校准值|w|==WEIGHT_CAP)记录在 meta。"""
    df = _summary_df(_summary_row("forecast_up_big", 0.02, n=100, t=3.0))
    _, meta = EventStudy.derive_weights(df)
    assert "forecast_up_big" in meta["capped_signals"], f"顶格信号应被记录: {meta['capped_signals']}"


def test_derive_weights_split_agreement_in_meta():
    """meta 含 split_agreement 字段。"""
    df = _summary_df(_summary_row("forecast_up", 0.004, n=100, t=2.0, agree=False))
    _, meta = EventStudy.derive_weights(df)
    assert "split_agreement" in meta
    assert meta["split_agreement"]["forecast_up"] is False


def test_event_study_as_of_locks_calibration_window():
    study = EventStudy(months=6, as_of="2025-12-31", verbose=False)
    start, cutoff = study._window()
    assert cutoff == pd.Timestamp("2025-12-01")
    assert start < cutoff
    assert (cutoff - start).days == 183


def test_event_study_can_read_stale_cache_without_refresh(monkeypatch):
    dates = pd.bdate_range("2025-10-01", periods=70)
    prices = pd.DataFrame({"close": range(100, 170)}, index=dates)

    class ReadOnlyStore:
        root = "."

        def load(self, market, symbol):
            return prices

        def update(self, *args, **kwargs):
            raise AssertionError("refresh_cached=False 时不应刷新已有缓存")

    monkeypatch.setattr(
        "quantbox.research.event_study.ashare.fetch_index_daily",
        lambda *args, **kwargs: prices,
    )
    study = EventStudy(
        as_of="2025-12-25",
        store=ReadOnlyStore(),
        refresh_cached=False,
        verbose=False,
    )
    detail = study.compute([RawEvent("forecast_up", "600000", pd.Timestamp("2025-11-03"))])
    assert not detail.empty
