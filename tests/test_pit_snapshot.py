"""PIT 快照落盘的数据质量守卫测试。

数据源(新浪)偶发返回 close/amount 全 0 的降级快照; 若盲目落盘, 那天的 PIT
可交易池为空, 回测选不出票 —— 比没有快照更糟(污染历史)。守卫: 仅在数据健康
时落盘(过半 close>0 且风控通过数>0)。本套确定性、无联网。
"""

from __future__ import annotations

import json
from datetime import datetime

import pandas as pd

from quantbox.data.sync_manifest import sidecar_path
from quantbox.data.store import DataStore
from quantbox.screener.ashare_screener import AShareScreener

# 固定时钟: 15:42 > 15:10 收盘快照截止, 文件名也因此确定(不随实际跑测试的时刻漂移)。
AFTER_CLOSE = datetime(2026, 7, 14, 15, 42, 0)
INTRADAY = datetime(2026, 7, 14, 14, 54, 57)


def _spot(symbols, closes, amounts, names=None):
    names = names or [f"公司{s}" for s in symbols]
    return pd.DataFrame(
        {"symbol": list(symbols), "name": names, "close": list(closes), "amount": list(amounts)}
    )


def _pit_files(tmp_path):
    pit = tmp_path / "pit"
    return list(pit.glob("spot_*.parquet")) if pit.exists() else []


def test_snapshot_saved_when_healthy(tmp_path):
    sc = AShareScreener(DataStore(root=tmp_path))
    spot = _spot(["600000", "600001", "600002"], [20.0, 30.0, 15.0], [3e8, 3e8, 3e8])
    risk = sc.risk_filter(spot)
    assert len(risk) > 0  # sanity: 健康数据应通过风控

    saved = sc._save_pit_snapshot(spot, risk, now=AFTER_CLOSE)
    assert saved is True
    files = _pit_files(tmp_path)
    assert len(files) == 1
    assert files[0].name == "spot_20260714.parquet"
    d = pd.read_parquet(files[0])
    assert int(d["passed_risk_filter"].sum()) == len(risk)
    sidecar = json.loads(sidecar_path(files[0]).read_text(encoding="utf-8"))
    assert sidecar["dataset"] == "ashare_pit"
    assert sidecar["audit_passed"] is True
    assert sidecar["row_count"] == len(spot)
    assert sidecar["metadata"]["capture_mode"] == "same_day_close"


def test_snapshot_refused_while_the_session_is_still_open(tmp_path):
    """盘中采集一律拒写: 把它当收盘价就是 2026-11-26 那次事故。

    数据本身是健康的(close>0、风控也通过), 唯一的问题是"什么时候看的"。
    """
    sc = AShareScreener(DataStore(root=tmp_path))
    spot = _spot(["600000", "600001", "600002"], [20.0, 30.0, 15.0], [3e8, 3e8, 3e8])
    risk = sc.risk_filter(spot)
    assert len(risk) > 0

    saved = sc._save_pit_snapshot(spot, risk, now=INTRADAY)
    assert saved is False
    assert _pit_files(tmp_path) == []


def test_snapshot_explicit_market_date_never_uses_capture_day_for_filename(tmp_path):
    """次日开盘前补采必须写目标交易日，并保留真实抓取时间供审计。"""
    sc = AShareScreener(DataStore(root=tmp_path))
    spot = _spot(["600000", "600001", "600002"], [20.0, 30.0, 15.0], [3e8, 3e8, 3e8])
    risk = sc.risk_filter(spot)

    saved = sc._save_pit_snapshot(
        spot,
        risk,
        snapshot_date=datetime(2026, 7, 15),
        now=datetime(2026, 7, 16, 6, 12),
    )

    assert saved is True
    path = tmp_path / "pit" / "spot_20260715.parquet"
    assert path.is_file()
    sidecar = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    assert sidecar["date"] == "20260715"
    assert sidecar["metadata"]["market_date"] == "2026-07-15"
    assert sidecar["metadata"]["captured_at"]
    assert sidecar["metadata"]["capture_mode"] == "preopen_recovery"


def test_snapshot_skipped_when_close_all_zero(tmp_path):
    """降级源返回 close 全 0(新浪偶发) → 不落盘。"""
    sc = AShareScreener(DataStore(root=tmp_path))
    spot = _spot(["600000", "600001", "600002"], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    risk = sc.risk_filter(spot)

    saved = sc._save_pit_snapshot(spot, risk, now=AFTER_CLOSE)
    assert saved is False
    assert _pit_files(tmp_path) == []  # 垃圾快照未污染 PIT 历史


def test_snapshot_skipped_when_pool_empty(tmp_path):
    """close 健康但风控通过 0 只(数据异常) → 不落盘。"""
    sc = AShareScreener(DataStore(root=tmp_path))
    # close>0 但成交额远低于 min_amount(1e8) → risk_pool 为空
    spot = _spot(["600000", "600001"], [20.0, 30.0], [1e6, 1e6])
    risk = sc.risk_filter(spot)
    assert len(risk) == 0

    saved = sc._save_pit_snapshot(spot, risk, now=AFTER_CLOSE)
    assert saved is False
    assert _pit_files(tmp_path) == []
