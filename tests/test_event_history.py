"""事件深史回填 / 日归档: 确定性、无联网。全部路径强制在 data_root 下。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quantbox.data import event_history as eh
from quantbox.data.sync_manifest import sidecar_path


def test_event_decay_reduces_old_signal_weight():
    """CHK-1: decay=True 时较旧事件权重应按半衰期缩小。"""
    from quantbox.research.screen_backtest import ScreenBacktest

    t = pd.Timestamp("2026-07-10")
    ev = pd.DataFrame({
        "key": ["lhb_inst_buy", "lhb_inst_buy"],  # half_life=7
        "symbol": ["600000", "600000"],
        "date": pd.to_datetime(["2026-07-09", "2026-07-01"]),  # 1天前 vs 9天前
        "weight": [2.0, 2.0],
    })
    raw = ScreenBacktest._event_scores_at(ev, t, decay=False)
    dec = ScreenBacktest._event_scores_at(ev, t, decay=True)
    assert float(raw["600000"]) == 4.0
    # 1天前 ≈ 0.5**(1/7)*2 ≈ 1.82; 9天前 ≈ 0.5**(9/7)*2 ≈ 0.82; 合计 < 4
    assert float(dec["600000"]) < 4.0
    assert float(dec["600000"]) > 2.0  # 至少保留较新那笔的大部分


def test_release_requires_known_at_and_never_appears_before_first_snapshot():
    """解禁生效日不能反推公告日；只有 known_at<=信号日才允许进入未来45日窗口。"""
    from quantbox.research.screen_backtest import ScreenBacktest

    ev = pd.DataFrame({
        "key": ["release_big", "release_big"],
        "symbol": ["600000", "000001"],
        "date": pd.to_datetime(["2026-07-30", "2026-07-30"]),
        "known_at": pd.to_datetime([None, "2026-07-12"]),
        "weight": [-4.0, -4.0],
    })
    before = ScreenBacktest._event_scores_at(ev, pd.Timestamp("2026-07-11"))
    after = ScreenBacktest._event_scores_at(ev, pd.Timestamp("2026-07-12"))
    assert before.empty
    assert "600000" not in after.index  # 历史回填没有 known_at，永远不可用
    assert float(after["000001"]) == -4.0


def test_ml_release_feature_also_respects_known_at():
    from quantbox.research.ml_ranker import _event_series

    dates = pd.date_range("2026-07-10", "2026-07-15", freq="D")
    ev = pd.DataFrame({
        "key": ["release_big"],
        "symbol": ["600000"],
        "date": pd.to_datetime(["2026-07-30"]),
        "known_at": pd.to_datetime(["2026-07-13"]),
        "weight": [-4.0],
    })
    _, release, _ = _event_series(ev, dates)
    assert (release.loc[:"2026-07-12"] == 0).all()
    assert (release.loc["2026-07-13":] == -4.0).all()


def test_legacy_release_is_migrated_as_unverified_but_regular_event_is_safe():
    legacy = pd.DataFrame({
        "key": ["release_big", "holder_inc"],
        "symbol": ["600000", "000001"],
        "date": pd.to_datetime(["2025-01-20", "2025-01-10"]),
    })
    clean = eh._normalize_events(legacy)
    release = clean[clean["key"] == "release_big"].iloc[0]
    holder = clean[clean["key"] == "holder_inc"].iloc[0]
    assert pd.isna(release["known_at"])
    assert release["lineage"] == "unverified_release_backfill"
    assert holder["known_at"] == pd.Timestamp("2025-01-10")
    assert holder["source"] == "holder"
    assert len(holder["record_hash"]) == 16


def test_assert_under_data_root_accepts_inside(tmp_path):
    p = tmp_path / "events" / "hist_events.parquet"
    p.parent.mkdir(parents=True)
    assert eh.assert_under_data_root(p, tmp_path) == p.resolve()


def test_pin_temp_to_data(tmp_path, monkeypatch):
    tmp = eh.pin_temp_to_data(tmp_path)
    assert tmp == (tmp_path / "_tmp").resolve() or tmp == tmp_path / "_tmp"
    assert Path(tmp).is_dir()
    import os
    assert Path(os.environ["TEMP"]).resolve() == Path(tmp).resolve()
    assert Path(os.environ["TMP"]).resolve() == Path(tmp).resolve()


def test_merge_and_coverage(tmp_path):
    a = pd.DataFrame({
        "key": ["holder_inc", "lhb_inst_buy"],
        "symbol": ["600000", "000001"],
        "date": pd.to_datetime(["2024-01-10", "2024-06-01"]),
    })
    b = pd.DataFrame({
        "key": ["holder_inc", "forecast_up"],
        "symbol": ["600000", "600519"],
        "date": pd.to_datetime(["2024-01-10", "2025-03-01"]),  # 重复应去重
    })
    path, added = eh.merge_into_hist(a, tmp_path)
    assert path.exists()
    assert path.resolve().is_relative_to(tmp_path.resolve())
    assert added == 2
    path2, added2 = eh.merge_into_hist(b, tmp_path)
    assert path2 == path
    # 600000/holder_inc/2024-01-10 重复, 只新增 forecast_up
    assert added2 == 1
    cov = eh.hist_coverage(tmp_path)
    assert cov["rows"] == 3
    assert cov["min_date"] == "2024-01-10"
    assert cov["max_date"] == "2025-03-01"


def test_covers_months(tmp_path):
    deep_start = (datetime.now() - pd.Timedelta(days=int(36 * 30.5))).strftime("%Y-%m-%d")
    df = pd.DataFrame({
        "key": ["holder_inc", "block_premium"],
        "symbol": ["600000", "600001"],
        "date": pd.to_datetime([deep_start, datetime.now().strftime("%Y-%m-%d")]),
    })
    eh.save_hist_events(df, tmp_path)
    assert eh.covers_months(15, tmp_path) is True
    assert eh.covers_months(48, tmp_path) is False


def test_load_events_for_backtest_as_of_crops_to_anchor(tmp_path):
    """多窗回滚时 as_of=历史锚点, 必须能取到该锚点之前的事件(不被『今天』裁掉)。"""
    df = pd.DataFrame({
        "key": ["holder_inc", "holder_inc", "holder_inc"],
        "symbol": ["600000", "600001", "600002"],
        "date": pd.to_datetime(["2024-01-15", "2024-06-01", "2025-12-01"]),
    })
    eh.save_hist_events(df, tmp_path)
    # 锚在 2024-09: 需要看到 2024-01/06, 不应因『今天』窗口丢掉
    out, path = eh.load_events_for_backtest(
        15, data_root=tmp_path, as_of="2024-09-01", allow_collect=False,
    )
    assert path == eh.hist_events_path(tmp_path)
    syms = set(out["symbol"])
    assert "600000" in syms and "600001" in syms
    assert "600002" not in syms  # 2025-12 在锚点之后


def test_load_events_for_backtest_prefers_deep(tmp_path):
    deep_start = (datetime.now() - pd.Timedelta(days=int(20 * 30.5))).strftime("%Y-%m-%d")
    in_window = (datetime.now() - pd.Timedelta(days=100)).strftime("%Y-%m-%d")
    df = pd.DataFrame({
        "key": ["holder_inc"] * 3,
        "symbol": ["600000", "600001", "600002"],
        "date": pd.to_datetime([deep_start, in_window, datetime.now().strftime("%Y-%m-%d")]),
    })
    eh.save_hist_events(df, tmp_path)
    shallow = tmp_path / f"_events_hist_15m_{datetime.now():%Y%m%d}.parquet"
    pd.DataFrame({
        "key": ["lhb_inst_buy"], "symbol": ["999999"],
        "date": pd.to_datetime(["2026-01-01"]),
    }).to_parquet(shallow)

    out, path = eh.load_events_for_backtest(15, data_root=tmp_path, allow_collect=False)
    assert path == eh.hist_events_path(tmp_path)
    assert "999999" not in set(out["symbol"])
    assert len(out) == 2
    assert set(out["symbol"]) == {"600001", "600002"}


def test_load_events_for_backtest_strict_coverage_rejects_late_source(tmp_path):
    df = pd.DataFrame({
        "key": ["holder_inc", "holder_inc", "research_hot"],
        "symbol": ["600000", "600001", "000001"],
        "date": pd.to_datetime(["2025-01-05", "2026-01-01", "2025-12-01"]),
    })
    eh.save_hist_events(df, tmp_path)
    with pytest.raises(RuntimeError, match="research"):
        eh.load_events_for_backtest(
            12,
            data_root=tmp_path,
            as_of="2026-01-10",
            allow_collect=False,
            sources=("holder", "research"),
            strict_coverage=True,
        )


def test_strict_event_coverage_requires_pinned_sources(tmp_path):
    eh.save_hist_events(pd.DataFrame({
        "key": ["holder_inc"], "symbol": ["600000"],
        "date": pd.to_datetime(["2025-01-05"]),
    }), tmp_path)
    with pytest.raises(RuntimeError, match="event_sources"):
        eh.load_events_for_backtest(
            12,
            data_root=tmp_path,
            as_of="2026-01-10",
            allow_collect=False,
            strict_coverage=True,
        )


def test_load_events_for_backtest_drops_unverified_release(tmp_path):
    eh.save_hist_events(pd.DataFrame({
        "key": ["release_big", "holder_inc"],
        "symbol": ["600000", "000001"],
        "date": pd.to_datetime(["2026-02-01", "2026-01-01"]),
    }), tmp_path)
    out, _ = eh.load_events_for_backtest(
        12, data_root=tmp_path, as_of="2026-01-10", allow_collect=False,
    )
    assert set(out["key"]) == {"holder_inc"}
    assert out.attrs["lineage_report"]["unverified_rows_dropped"] == 1


def test_snapshot_events_daily_empty_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(eh, "collect_holder_chunk", lambda *a, **k: eh._empty_events())
    monkeypatch.setattr(eh, "collect_buyback_chunk", lambda *a, **k: eh._empty_events())
    monkeypatch.setattr(eh, "collect_forecast_chunk", lambda *a, **k: eh._empty_events())
    monkeypatch.setattr(eh, "collect_research_chunk", lambda *a, **k: eh._empty_events())
    monkeypatch.setattr(eh, "collect_lhb_chunk", lambda *a, **k: eh._empty_events())
    monkeypatch.setattr(eh, "collect_block_chunk", lambda *a, **k: eh._empty_events())
    monkeypatch.setattr(eh, "collect_release_chunk", lambda *a, **k: eh._empty_events())
    # 需同步 _COLLECTORS 里的引用
    for k in eh.BACKFILL_SOURCES:
        monkeypatch.setitem(eh._COLLECTORS, k, lambda *a, **kw: eh._empty_events())

    res = eh.snapshot_events_daily(data_root=tmp_path)
    assert res["ok"] is False
    assert list(eh.daily_events_dir(tmp_path).glob("*.parquet")) == []


def test_snapshot_events_daily_writes_under_data(tmp_path, monkeypatch):
    sample = pd.DataFrame({
        "key": ["holder_inc", "lhb_inst_buy"],
        "symbol": ["600000", "000001"],
        "date": pd.to_datetime(["2026-07-01", "2026-07-02"]),
    })

    def _mk(df):
        return lambda *a, **kw: df.copy()

    for k in eh.BACKFILL_SOURCES:
        monkeypatch.setitem(eh._COLLECTORS, k, _mk(eh._empty_events()))
    monkeypatch.setitem(eh._COLLECTORS, "holder", _mk(sample))

    res = eh.snapshot_events_daily(data_root=tmp_path, as_of=datetime(2026, 7, 10))
    assert res["ok"] is True
    path = Path(res["path"])
    assert path.resolve().is_relative_to(tmp_path.resolve())
    assert path.name == "20260710.parquet"
    sidecar = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    assert sidecar["closed"] is True and sidecar["audit_passed"] is True
    assert sidecar["row_count"] == 2
    assert eh.hist_coverage(tmp_path)["rows"] == 2


def test_snapshot_release_uses_future_window_and_records_known_at(tmp_path, monkeypatch):
    calls = []

    def _release(start, end):
        calls.append((start, end))
        return pd.DataFrame({
            "key": ["release_big"],
            "symbol": ["600000"],
            "date": pd.to_datetime(["2026-07-30"]),
        })

    for source in eh.BACKFILL_SOURCES:
        monkeypatch.setitem(eh._COLLECTORS, source, lambda *a, **kw: eh._empty_events())
    monkeypatch.setitem(eh._COLLECTORS, "release", _release)
    res = eh.snapshot_events_daily(
        data_root=tmp_path,
        as_of=datetime(2026, 7, 10, tzinfo=ZoneInfo("Asia/Shanghai")),
    )
    assert res["ok"] is True
    assert calls[0][0] == datetime(2026, 7, 10)
    assert calls[0][1] > calls[0][0]
    snap = pd.read_parquet(res["path"])
    assert snap.loc[0, "known_at"] == pd.Timestamp("2026-07-10")
    assert snap.loc[0, "lineage"] == "daily_snapshot"


def test_snapshot_partial_source_failure_is_written_but_not_success(tmp_path, monkeypatch):
    sample = pd.DataFrame({
        "key": ["holder_inc"], "symbol": ["600000"],
        "date": pd.to_datetime(["2026-07-01"]),
    })
    for source in eh.BACKFILL_SOURCES:
        monkeypatch.setitem(eh._COLLECTORS, source, lambda *a, **kw: eh._empty_events())
    monkeypatch.setitem(eh._COLLECTORS, "holder", lambda *a, **kw: sample.copy())

    def _boom(*args, **kwargs):
        raise eh.EventCollectionError("source down")

    monkeypatch.setitem(eh._COLLECTORS, "block", _boom)
    res = eh.snapshot_events_daily(data_root=tmp_path, as_of=datetime(2026, 7, 10))
    assert res["ok"] is False
    assert res["written"] is True
    assert res["complete"] is False
    assert res["source_status"]["block"] == "failed"
    path = Path(res["path"])
    assert path.exists()
    sidecar = json.loads(sidecar_path(path).read_text(encoding="utf-8"))
    assert sidecar["closed"] is False and sidecar["audit_passed"] is False
    assert sidecar["metadata"]["quality_claim"] == "partial_sources"


def test_backfill_manifest_does_not_mark_failure_or_unverified_empty_done(tmp_path, monkeypatch):
    monkeypatch.setitem(eh._COLLECTORS, "research", lambda *a, **kw: eh._empty_events())
    res = eh.backfill_events(
        years=0.01,
        data_root=tmp_path,
        sources=("research",),
        verbose=False,
    )
    assert res.incomplete_chunks == 1
    manifest = json.loads(eh.manifest_path(tmp_path).read_text(encoding="utf-8"))
    assert {row["status"] for row in manifest.values()} == {"incomplete"}

    def _boom(*args, **kwargs):
        raise eh.EventCollectionError("offline")

    monkeypatch.setitem(eh._COLLECTORS, "block", _boom)
    failed = eh.backfill_events(
        years=0.01,
        data_root=tmp_path,
        sources=("block",),
        verbose=False,
    )
    assert failed.failed_chunks == 1
    manifest = json.loads(eh.manifest_path(tmp_path).read_text(encoding="utf-8"))
    statuses = {key.split(":", 1)[0]: row["status"] for key, row in manifest.items()}
    assert statuses["research"] == "incomplete"
    assert statuses["block"] == "failed"


def test_data_fingerprint_prefers_deep_events(tmp_path):
    from quantbox.research.harness import data_fingerprint

    ashare = tmp_path / "ashare"
    ashare.mkdir()
    pd.DataFrame({"close": range(10)}).to_parquet(ashare / "600000_1d.parquet")
    shallow = tmp_path / "_events_hist_15m_20260101.parquet"
    pd.DataFrame({"x": [1]}).to_parquet(shallow)
    eh.save_hist_events(pd.DataFrame({
        "key": ["holder_inc"], "symbol": ["600000"],
        "date": pd.to_datetime(["2024-01-01"]),
    }), tmp_path)

    fp1 = data_fingerprint("screener", {"months": 12}, root=tmp_path)
    # 改浅缓存不应影响指纹(深史优先)
    pd.DataFrame({"x": [1, 2, 3, 4, 5]}).to_parquet(shallow)
    fp2 = data_fingerprint("screener", {"months": 12}, root=tmp_path)
    assert fp1["components"]["events"]["data_hash"] == fp2["components"]["events"]["data_hash"]
    # 改深史必须推动指纹
    eh.save_hist_events(pd.DataFrame({
        "key": ["holder_inc", "lhb_inst_buy"],
        "symbol": ["600000", "000001"],
        "date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
    }), tmp_path)
    fp3 = data_fingerprint("screener", {"months": 12}, root=tmp_path)
    assert fp1["components"]["events"]["data_hash"] != fp3["components"]["events"]["data_hash"]
    assert fp1["data_hash"] != fp3["data_hash"]
