"""A 股交易日历不可变快照的回归。

这把"尺子"决定 `formal_gate_two_complete_months` 里"该月所有交易日"是哪些日子。
它错得太松会把不完整月假判为完整（危险方向），错得太严只会白等。因此两个方向都钉。
"""

from __future__ import annotations

import json

import pytest

from quantbox.data import trading_calendar as tc
from quantbox.data.trading_calendar import (
    CALENDAR_KIND,
    TradingCalendarError,
    cross_check_index_calendar,
    list_calendar_snapshots,
    load_trading_days,
    refresh_calendar_snapshot,
    sidecar_path_for,
    verify_calendar_snapshot,
)

AUG = [
    "2026-08-03", "2026-08-04", "2026-08-05", "2026-08-06", "2026-08-07",
    "2026-08-10", "2026-08-11", "2026-08-12", "2026-08-13", "2026-08-14",
]


def _fetcher(days):
    def fetch(start, end):
        return [d for d in days if start <= d <= end]
    return fetch


def _write(tmp_path, days, *, stamp="20260801T010203Z"):
    from datetime import datetime, timezone

    return refresh_calendar_snapshot(
        days[0], days[-1],
        calendar_dir=tmp_path,
        fetcher=_fetcher(days),
        now=datetime(
            int(stamp[0:4]), int(stamp[4:6]), int(stamp[6:8]),
            int(stamp[9:11]), int(stamp[11:13]), int(stamp[13:15]),
            tzinfo=timezone.utc,
        ),
    )


class TestOfflineByConstruction:
    """只读路径不得联网：baostock 只能在刷新函数体内 import。"""

    def test_module_does_not_import_baostock_at_module_level(self):
        import ast
        from pathlib import Path

        tree = ast.parse(Path(tc.__file__).read_text(encoding="utf-8"))
        top_level = [
            n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
        ]
        names = []
        for node in top_level:
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            else:
                names.append(node.module or "")
        assert not any("baostock" in n for n in names), names
        assert not any("quantbox.data.ashare" == n for n in names), names

    def test_load_and_cross_check_never_touch_the_network(self, tmp_path, monkeypatch):
        _write(tmp_path, AUG)

        def boom(*_a, **_k):  # pragma: no cover - 被调用即失败
            raise AssertionError("read-only calendar path must not fetch")

        monkeypatch.setattr(tc, "fetch_baostock_trading_days", boom)
        out = load_trading_days("2026-08-03", "2026-08-14", calendar_dir=tmp_path)
        assert out["trade_dates"] == AUG
        assert cross_check_index_calendar(AUG, AUG)["agree"] is True


class TestRefreshAndSeal:
    def test_writes_snapshot_with_verified_sidecar(self, tmp_path):
        out = _write(tmp_path, AUG)
        assert out["created"] is True
        assert out["sidecar"]["kind"] == CALENDAR_KIND
        assert out["sidecar"]["coverage_start"] == AUG[0]
        assert out["sidecar"]["coverage_end"] == AUG[-1]
        assert out["sidecar"]["trade_day_count"] == len(AUG)
        assert out["sidecar"]["queried_at"].startswith("2026-08-01T01:02:03")
        assert verify_calendar_snapshot(out["path"])["valid"] is True

    def test_append_only_never_overwrites(self, tmp_path):
        _write(tmp_path, AUG)
        with pytest.raises(TradingCalendarError, match="refusing to overwrite"):
            _write(tmp_path, AUG)

    def test_new_version_is_appended_and_wins(self, tmp_path):
        _write(tmp_path, AUG[:5], stamp="20260801T010203Z")
        _write(tmp_path, AUG, stamp="20260815T010203Z")
        assert len(list_calendar_snapshots(tmp_path)) == 2
        out = load_trading_days(AUG[0], AUG[-1], calendar_dir=tmp_path)
        assert out["snapshot_name"].endswith("20260815T010203Z.parquet")

    def test_empty_fetch_fails_closed(self, tmp_path):
        with pytest.raises(TradingCalendarError):
            refresh_calendar_snapshot(
                "2026-08-03", "2026-08-14",
                calendar_dir=tmp_path, fetcher=lambda s, e: [],
            )
        assert list_calendar_snapshots(tmp_path) == []

    def test_out_of_range_fetch_rejected(self, tmp_path):
        with pytest.raises(TradingCalendarError, match="exceeds the requested range"):
            refresh_calendar_snapshot(
                "2026-08-03", "2026-08-05",
                calendar_dir=tmp_path, fetcher=lambda s, e: AUG,
            )


class TestSidecarChecks:
    @pytest.mark.parametrize("bad", [
        ["2026-08-03", "2026-08-03"],            # 重复
        ["2026-08-04", "2026-08-03"],            # 乱序
        ["2026-8-3", "2026-08-04"],              # 格式
        ["2026-02-30", "2026-03-02"],            # 不存在的日期
    ])
    def test_bad_sequences_rejected_at_refresh(self, tmp_path, bad):
        with pytest.raises(TradingCalendarError):
            refresh_calendar_snapshot(
                "2026-01-01", "2026-12-31",
                calendar_dir=tmp_path, fetcher=lambda s, e: bad,
            )

    def test_tampered_content_is_detected(self, tmp_path):
        out = _write(tmp_path, AUG)
        side_path = sidecar_path_for(out["path"])
        side = json.loads(side_path.read_text(encoding="utf-8"))
        side["coverage_end"] = "2026-08-31"
        side_path.write_text(json.dumps(side), encoding="utf-8")
        check = verify_calendar_snapshot(out["path"])
        assert check["valid"] is False
        assert any("coverage_end mismatch" in e for e in check["errors"])

    def test_rewritten_bytes_are_detected(self, tmp_path):
        import pandas as pd

        out = _write(tmp_path, AUG)
        pd.DataFrame({"trade_date": AUG[:-1]}).to_parquet(out["path"], index=False)
        check = verify_calendar_snapshot(out["path"])
        assert check["valid"] is False
        assert any("data_sha256 mismatch" in e for e in check["errors"])

    def test_missing_sidecar_is_not_usable(self, tmp_path):
        out = _write(tmp_path, AUG)
        sidecar_path_for(out["path"]).unlink()
        assert verify_calendar_snapshot(out["path"])["valid"] is False
        with pytest.raises(TradingCalendarError):
            load_trading_days(AUG[0], AUG[-1], calendar_dir=tmp_path)


class TestFailClosedNoFallback:
    def test_no_snapshot_at_all_fails_closed(self, tmp_path):
        with pytest.raises(TradingCalendarError, match="no verified calendar snapshot"):
            load_trading_days("2026-08-03", "2026-08-31", calendar_dir=tmp_path)

    def test_uncovered_range_fails_closed_not_extrapolated(self, tmp_path):
        _write(tmp_path, AUG)
        with pytest.raises(TradingCalendarError, match="no verified calendar snapshot"):
            load_trading_days("2026-08-03", "2026-09-30", calendar_dir=tmp_path)

    def test_coverage_is_the_queried_range_not_the_trading_day_extremes(self, tmp_path):
        """月初休市不得让整月的分母无故 fail-closed。

        真实快照 requested 2026-01-01..12-31 而首个交易日是 01-05；用交易日极值判覆盖
        会让"冻结 2026-01"报没覆盖，而那一段其实是问过并得到完整答案的。
        """
        from datetime import datetime, timezone

        from quantbox.data.trading_calendar import refresh_calendar_snapshot

        days = ["2026-01-05", "2026-01-06", "2026-01-30"]
        refresh_calendar_snapshot(
            "2026-01-01", "2026-01-31",
            calendar_dir=tmp_path,
            fetcher=lambda s, e: [d for d in days if s <= d <= e],
            now=datetime(2026, 1, 31, 1, 2, 3, tzinfo=timezone.utc),
        )
        out = load_trading_days("2026-01-01", "2026-01-31", calendar_dir=tmp_path)
        assert out["trade_dates"] == days
        assert out["sidecar"]["coverage_start"] == "2026-01-05"
        assert out["sidecar"]["requested_start"] == "2026-01-01"

    def test_older_covering_snapshot_still_usable_after_a_bad_newer_one(self, tmp_path):
        """刷新失败/新快照损坏时，上一份已验证快照仍可用（不 fail-closed）。"""
        good = _write(tmp_path, AUG, stamp="20260801T010203Z")
        bad = _write(tmp_path, AUG, stamp="20260815T010203Z")
        sidecar_path_for(bad["path"]).unlink()  # 让新的一份不可用
        out = load_trading_days(AUG[0], AUG[-1], calendar_dir=tmp_path)
        assert out["snapshot"] == good["path"]
        assert out["rejected_snapshots"], "被拒的新快照必须被如实报出"

    def test_no_business_day_fallback_in_source(self):
        """禁止工作日推算 / 从 PIT 反推作为静默 fallback。"""
        from pathlib import Path

        text = Path(tc.__file__).read_text(encoding="utf-8")
        code = "\n".join(
            line for line in text.splitlines()
            if not line.strip().startswith("#")
        )
        body = code.split('"""', 2)[-1]  # 去掉模块 docstring（里面提到了这些词）
        for banned in ("bdate_range", "weekday()", "data/pit", "passed_risk_filter"):
            assert banned not in body, f"forbidden fallback in production path: {banned}"


class TestCrossCheck:
    def test_agreement(self):
        out = cross_check_index_calendar(AUG, AUG)
        assert out["agree"] is True
        assert out["blocked_dates"] == []

    def test_calendar_day_missing_from_index_is_flagged(self):
        """危险方向：指数源静默漏一天，会让不完整月假判为完整。"""
        index_days = [d for d in AUG if d != "2026-08-06"]
        out = cross_check_index_calendar(AUG, index_days)
        assert out["agree"] is False
        assert out["blocked_dates"] == ["2026-08-06"]
        assert out["conflicts"][0]["kind"] == "calendar_day_missing_from_index"

    def test_index_day_missing_from_calendar_is_flagged(self):
        out = cross_check_index_calendar(AUG, [*AUG, "2026-08-08"])
        # 2026-08-08 在共同窗口内（<= index 末日），因此算冲突
        assert out["blocked_dates"] == ["2026-08-08"]
        assert out["conflicts"][0]["kind"] == "index_day_missing_from_calendar"

    def test_index_lag_is_not_a_conflict(self):
        """指数还没更新到最新一天不算冲突，否则真冲突会被噪音埋掉。"""
        out = cross_check_index_calendar(AUG, AUG[:6])
        assert out["agree"] is True
        assert out["comparison_window"] == [AUG[0], AUG[5]]

    def test_conflicts_are_never_auto_resolved(self):
        out = cross_check_index_calendar(AUG, [d for d in AUG if d != AUG[3]])
        # 返回值里没有任何"采纳哪一方"的字段
        assert "chosen" not in out and "resolved" not in out
        assert out["blocked_dates"] == [AUG[3]]

    def test_empty_authoritative_calendar_raises(self):
        with pytest.raises(TradingCalendarError):
            cross_check_index_calendar([], AUG)


class TestNotDiscoveredBySyncPipeline:
    def test_calendar_dir_is_not_picked_up_as_a_sync_dataset(self, tmp_path):
        """日历快照不得被 sync 发现逻辑当成可发布数据集（它有自己的 schema）。"""
        from quantbox.data.sync_manifest import discover_closed_public_files

        _write(tmp_path / "calendar", AUG)
        specs = discover_closed_public_files(tmp_path)
        assert all("calendar" not in s["path"] for s in specs)
