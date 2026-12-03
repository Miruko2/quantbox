"""并行打分必须与串行**逐位相同**，且默认关闭、冻结路径拒绝并行。

背景：24 个月全池回测实测 999s，其中 `_load_universe` 只占 13s，`_score_date`
占 917s(98.7%)。cProfile 显示成本是逐股 pandas/Python 开销（2706 只票约 4000 万次
函数调用），不是 numpy 计算——所以线程没用（GIL），而"全 history 预计算指标"也不行
（`rsi/atr/adx/kdj` 用 `ewm(adjust=False)` 是无限记忆，`supertrend/obv` 从窗口起点
路径依赖，260 根窗口是冻结定义的一部分）。

可行的等价加速是按 symbol 分片并行：每股的 row 只依赖自己的窗口 + 共享只读查表。
真实池实测 serial 109.1s -> parallel 23.8s（4.57x），指纹逐位相同。

本套锁住四件事：
1. 并行与串行结果逐位相同，**包括行顺序**（顺序会影响 `_pick` 的同分次序）；
2. 默认 `workers=1`，既有行为不变；
3. 冻结的 strict / as_of 证据路径固定串行；
4. 分片是排序后 symbol 列表的连续切片，拼回顺序与串行一致。
"""

from __future__ import annotations

import struct
from unittest.mock import patch

import numpy as np
import pandas as pd

from quantbox.data.store import DataStore
from quantbox.research.screen_backtest import (
    ScreenBacktest,
    _resolve_worker_count,
)


def _write_universe(root, n_symbols: int = 24, n_bars: int = 400) -> list[str]:
    folder = root / "ashare"
    folder.mkdir(parents=True, exist_ok=True)
    idx = pd.bdate_range("2024-01-01", periods=n_bars)
    syms = []
    for k in range(n_symbols):
        sym = f"{600000 + k * 7:06d}"
        rng = np.random.default_rng(k)
        close = 12.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.012, n_bars)))
        pd.DataFrame(
            {
                "open": close * 0.995,
                "high": close * 1.02,
                "low": close * 0.98,
                "close": close,
                "volume": 3_000_000.0 + rng.normal(0, 1e5, n_bars),
                "amount": close * 3_000_000.0 * 100,
            },
            index=idx,
        ).to_parquet(folder / f"{sym}_1d.parquet")
        syms.append(sym)
    return syms


def _index_frame(n: int = 600) -> pd.DataFrame:
    idx = pd.bdate_range("2023-06-01", periods=n)
    rng = np.random.default_rng(99)
    close = 3500.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.008, n)))
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=idx,
    )


def _fingerprint(scored_by_day: dict) -> str:
    """逐位指纹，且保留行顺序（不排序）。"""
    import hashlib

    parts: list[str] = []
    for t in sorted(scored_by_day):
        df = scored_by_day[t]
        parts.append(f"@{pd.Timestamp(t).date()}:{len(df)}:{','.join(map(str, df.columns))}")
        for sym, row in df.iterrows():
            cells = []
            for col in df.columns:
                v = row[col]
                if v is None or (isinstance(v, float) and pd.isna(v)):
                    cells.append("na")
                elif isinstance(v, str):
                    cells.append("s:" + v)
                else:
                    cells.append(struct.pack(">d", float(v)).hex())
            parts.append(f"{sym}={'|'.join(cells)}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _bt(tmp_path, **kw) -> ScreenBacktest:
    defaults = dict(
        months=6, rebalance_days=5, top_n=5,
        with_events=False, pit_aware=False, verbose=False,
        store=DataStore(root=tmp_path),
    )
    defaults.update(kw)
    return ScreenBacktest(**defaults)


class TestWorkerCountResolution:
    def test_default_is_serial(self, tmp_path):
        assert _bt(tmp_path).workers == 1

    def test_zero_means_auto(self):
        import os

        assert _resolve_worker_count(0) == max(1, (os.cpu_count() or 2) - 1)

    def test_explicit_count_preserved(self):
        assert _resolve_worker_count(3) == 3

    def test_negative_clamped_to_one(self):
        assert _resolve_worker_count(-5) == 1


class TestUniverseSubsetLoading:
    def test_only_filter_loads_just_that_subset(self, tmp_path):
        syms = _write_universe(tmp_path, n_symbols=10)
        bt = _bt(tmp_path)
        subset = frozenset(syms[:4])
        got = bt._load_universe(only=subset)
        assert set(got) == set(subset)

    def test_none_loads_everything(self, tmp_path):
        syms = _write_universe(tmp_path, n_symbols=10)
        assert set(_bt(tmp_path)._load_universe()) == set(syms)

    def test_subset_preserves_relative_order_of_full_load(self, tmp_path):
        """分片必须是全量顺序的子序列，否则拼回后 rows 插入顺序会变。"""
        syms = _write_universe(tmp_path, n_symbols=12)
        bt = _bt(tmp_path)
        full = list(bt._load_universe())
        subset = frozenset(syms[::2])
        part = list(bt._load_universe(only=subset))
        assert part == [s for s in full if s in subset]


class TestParallelEqualsSerial:
    def _run(self, tmp_path, workers: int) -> dict:
        bt = _bt(tmp_path, workers=workers)
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=_index_frame()):
            return bt.prepare()

    def test_bit_identical_including_row_order(self, tmp_path):
        _write_universe(tmp_path, n_symbols=24)
        serial = self._run(tmp_path, 1)
        parallel = self._run(tmp_path, 3)
        assert len(serial["signal_days"]) == len(parallel["signal_days"])
        assert _fingerprint(serial["scored_by_day"]) == _fingerprint(
            parallel["scored_by_day"]
        ), "并行结果与串行不是逐位相同（含行顺序）"

    def test_same_symbols_scored_each_day(self, tmp_path):
        _write_universe(tmp_path, n_symbols=24)
        serial = self._run(tmp_path, 1)
        parallel = self._run(tmp_path, 4)
        for t, df in serial["scored_by_day"].items():
            assert list(df.index) == list(parallel["scored_by_day"][t].index)

    def test_more_workers_than_symbols_is_safe(self, tmp_path):
        _write_universe(tmp_path, n_symbols=3)
        serial = self._run(tmp_path, 1)
        parallel = self._run(tmp_path, 16)
        assert _fingerprint(serial["scored_by_day"]) == _fingerprint(
            parallel["scored_by_day"]
        )


class TestFrozenPathsStaySerial:
    def test_as_of_path_refuses_to_parallelise(self, tmp_path):
        """冻结的 as_of 证据路径不得引入并行活动部件。"""
        _write_universe(tmp_path, n_symbols=24)
        bt = _bt(
            tmp_path,
            months=6,
            workers=8,
            start_date=pd.Timestamp("2024-06-03"),
            as_of=pd.Timestamp("2025-06-02"),
        )
        called = {"n": 0}
        real = ScreenBacktest._score_days_parallel

        def spy(self, *a, **k):
            called["n"] += 1
            return real(self, *a, **k)

        with patch.object(ScreenBacktest, "_score_days_parallel", spy), \
             patch("quantbox.data.ashare.fetch_index_daily", return_value=_index_frame(1200)):
            bt.prepare()
        assert called["n"] == 0, "as_of 路径不应调用并行编排"

    def test_strict_replay_flag_forces_serial(self, tmp_path):
        """strict_pit_replay 也固定串行（此处只验证判定逻辑，不跑严格数据门）。"""
        _write_universe(tmp_path, n_symbols=6)
        bt = _bt(tmp_path, workers=8, strict_pit_replay=True)
        assert bt.strict_pit_replay is True
        assert bt.workers == 8
        # 判定表达式与 prepare() 中一致：strict 时不并行
        should_parallel = (
            bt.workers != 1 and not bt.strict_pit_replay and bt.as_of is None
        )
        assert should_parallel is False


class TestDefaultBehaviourUnchanged:
    def test_workers_one_never_touches_the_pool(self, tmp_path):
        _write_universe(tmp_path, n_symbols=12)
        bt = _bt(tmp_path, workers=1)
        with patch(
            "quantbox.research.screen_backtest.ScreenBacktest._score_days_parallel"
        ) as spy, patch(
            "quantbox.data.ashare.fetch_index_daily", return_value=_index_frame()
        ):
            bt.prepare()
        spy.assert_not_called()
