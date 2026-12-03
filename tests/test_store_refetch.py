"""DataStore A股全量重拉语义测试: 复权基准变化后缓存不得出现拼接跳空。"""

import numpy as np
import pandas as pd

from quantbox.core.models import Market
from quantbox.data.store import DataStore


def _frame(start, n, base):
    idx = pd.bdate_range(start, periods=n)
    close = pd.Series(base + np.arange(n) * 0.01, index=idx)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1000.0}
    )


def test_ashare_update_replaces_on_rebase(tmp_path, monkeypatch):
    store = DataStore(tmp_path)
    frame_old = _frame("2024-01-01", 300, 10.0)
    queue = [frame_old.copy()]
    monkeypatch.setattr(
        "quantbox.data.store.ashare.fetch_daily",
        lambda symbol, start=None, **k: queue.pop(0),
    )

    df1 = store.update(Market.ASHARE, "600000")
    assert len(df1) == 300

    # 模拟除权除息: 前复权基准重设, 整段历史下移3%, 且多了5根新bar
    frame_new = frame_old * 0.97
    extra = _frame(
        frame_old.index[-1] + pd.Timedelta(days=1), 5,
        float(frame_old["close"].iloc[-1]) * 0.97,
    )
    queue.append(pd.concat([frame_new, extra]))

    df2 = store.update(Market.ASHARE, "600000")
    assert len(df2) == 305
    # 全量替换: 首日价格已是新基准, 而不是旧缓存的旧基准
    assert abs(float(df2["close"].iloc[0]) - float(frame_old["close"].iloc[0]) * 0.97) < 1e-9
    # 整段序列平滑, 无新旧基准拼接产生的假跳空
    assert float(df2["close"].pct_change().abs().max()) < 0.05


def test_ashare_update_keeps_cache_on_truncated_source(tmp_path, monkeypatch):
    store = DataStore(tmp_path)
    frame_old = _frame("2023-01-01", 500, 10.0)
    short = _frame("2024-11-01", 30, 9.0)  # 数据源异常只返回30根
    queue = [frame_old.copy(), short]
    monkeypatch.setattr(
        "quantbox.data.store.ashare.fetch_daily",
        lambda symbol, start=None, **k: queue.pop(0),
    )
    store.update(Market.ASHARE, "600001")
    df = store.update(Market.ASHARE, "600001")
    # 退回增量合并, 不能拿30根覆盖掉500根历史
    assert len(df) >= 500


def test_ashare_update_empty_fetch_returns_cache(tmp_path, monkeypatch):
    store = DataStore(tmp_path)
    frame_old = _frame("2024-01-01", 300, 10.0)
    queue = [frame_old.copy(), pd.DataFrame()]
    monkeypatch.setattr(
        "quantbox.data.store.ashare.fetch_daily",
        lambda symbol, start=None, **k: queue.pop(0),
    )
    store.update(Market.ASHARE, "600002")
    df = store.update(Market.ASHARE, "600002")
    assert len(df) == 300
