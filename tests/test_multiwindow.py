"""多窗口(多 regime)稳健性审计的纯日期计算 + 护栏测试。

轮次16 P0-D: 单一 validation 窗口 = 单一 regime 裁判(系统性过拟合风险)。
本审计把 validation 窗口向历史回滚出 K 个不重叠窗口。本套只测纯日期计算(确定性无联网):
窗口数正确、互不重叠、全部落在 holdout 起点之前(绝不触碰神圣 holdout)。
"""

import pandas as pd
import pytest

from quantbox.research import harness
from quantbox.research.harness import (
    DEFAULT_EMBARGO_DAYS,
    DEFAULT_HOLDOUT_MONTHS,
    DEFAULT_VAL_MONTHS,
    multiwindow_windows,
)


def test_multiwindow_count_and_order():
    base = pd.Timestamp("2026-07-05")
    wins = multiwindow_windows(base, n_windows=4)
    assert len(wins) == 4
    # 按时间从新到旧: anchor 递减, 窗口起点递减
    anchors = [a for a, _ in wins]
    assert anchors == sorted(anchors, reverse=True)
    starts = [w[0] for _, w in wins]
    assert starts == sorted(starts, reverse=True)


def test_multiwindow_non_overlapping():
    base = pd.Timestamp("2026-07-05")
    wins = multiwindow_windows(base, n_windows=5)
    # 相邻窗口不重叠: 较新窗口的 start >= 较旧窗口的 end(留了 embargo)
    for (_, (s_new, e_new)), (_, (s_old, e_old)) in zip(wins, wins[1:]):
        assert s_new >= e_old, f"窗口重叠: {s_new} < {e_old}"


def test_multiwindow_never_touches_holdout():
    base = pd.Timestamp("2026-07-05")
    holdout_start = base - pd.Timedelta(days=int(DEFAULT_HOLDOUT_MONTHS * 30.5))
    wins = multiwindow_windows(base, n_windows=4)
    for _, (_, val_end) in wins:
        assert val_end <= holdout_start, f"审计窗口 {val_end} 侵入了 holdout 区(起点 {holdout_start})"


def test_multiwindow_i0_is_real_validation():
    """i=0 锚点=数据末端, 其窗口应等于标准 compute_splits 的 validation 窗口。"""
    base = pd.Timestamp("2026-07-05")
    wins = multiwindow_windows(base, n_windows=3)
    std = harness.compute_splits(end=base)["validation"]
    assert wins[0][1] == std


def test_holdout_rejects_end_and_light():
    """护栏: holdout 评估绝不接受 end 锚点或 light 模式(神圣 holdout 只走全套)。"""
    cfg = {"kind": "screener", "config": "smart_regime"}
    with pytest.raises(ValueError):
        harness.evaluate(cfg, split="holdout", end=pd.Timestamp("2026-01-01"))
    with pytest.raises(ValueError):
        harness.evaluate(cfg, split="holdout", light=True)


def test_holdout_requires_preregistered_family():
    with pytest.raises(ValueError, match="hypothesis_family_id"):
        harness.evaluate({"kind": "screener"}, split="holdout")
