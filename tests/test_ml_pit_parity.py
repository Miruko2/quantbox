"""点3: ML 数据集与 screener 共用同一 PIT 股票池/陈旧规则。确定性、无联网。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantbox.data.store import DataStore
from quantbox.research.ml_ranker import MLRanker
from quantbox.research.screen_backtest import ScreenBacktest


def _bars(index: pd.DatetimeIndex, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 20.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.01, len(index)))
    return pd.DataFrame({
        "open": close,
        "high": close * 1.01,
        "low": close * 0.99,
        "close": close,
        "volume": 2_000_000.0,
        "amount": close * 2_000_000.0 * 100,
    }, index=index)


def test_ml_build_dataset_uses_same_pit_pool_as_screener(tmp_path, monkeypatch):
    cal = pd.bdate_range("2025-01-02", periods=180)
    ashare_dir = tmp_path / "ashare"
    pit_dir = tmp_path / "pit"
    ashare_dir.mkdir()
    pit_dir.mkdir()
    _bars(cal, 1).to_parquet(ashare_dir / "600000_1d.parquet")
    _bars(cal, 2).to_parquet(ashare_dir / "600001_1d.parquet")

    signal_days = list(cal[::5])
    for day in signal_days:
        # 每个信号日 PIT 只允许 600000；600001 虽在今天缓存池中也不能进入历史 ML 样本。
        pd.DataFrame({
            "symbol": ["600000", "600001"],
            "passed_risk_filter": [True, False],
        }).to_parquet(pit_dir / f"spot_{day:%Y%m%d}.parquet")

    idx = pd.DataFrame({"close": np.linspace(3000, 3300, len(cal))}, index=cal)
    monkeypatch.setattr("quantbox.research.ml_ranker.ashare.fetch_index_daily", lambda *a, **k: idx)
    monkeypatch.setattr(ScreenBacktest, "_load_events", lambda self: pd.DataFrame())
    monkeypatch.setattr("quantbox.data.fundamentals._load", lambda: pd.DataFrame())

    ranker = MLRanker(
        months=12,
        store=DataStore(root=tmp_path),
        verbose=False,
        end_date=cal[-1],
        pit_aware=True,
        pit_max_age_days=10,
    )
    data, _, _, _, _ = ranker.build_dataset()
    assert not data.empty
    assert set(data["symbol"]) == {"600000"}
    assert ranker._pit_coverage == 1.0
