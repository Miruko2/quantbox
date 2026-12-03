"""S3 read-only track-outcome status: fail-closed, never 500.

Mirrors test_observer_status.py style: hand-craft fixtures, assert schema +
fail-closed semantics. Uses compute_outcome_artifact to produce real artifacts
(with valid self-referential hash) so the status layer's tamper check passes.
"""
from __future__ import annotations

import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from quantbox.core.cost_model import fee_model_from_config
from quantbox.research.track_record import TrackRecord, compute_outcome_artifact
from quantbox.web.track_outcomes import ashare_track_outcomes_status

NOW = datetime(2026, 7, 14, 8, 0, tzinfo=timezone.utc)

V1_COST = {
    "commission_bps": 2.5, "stamp_duty_sell_bps": 5.0, "slippage_bps": 5.0,
    "fill_rule": "next_trading_day_open", "eval_rule": "close",
}


def _report_sha(report: dict) -> str:
    return hashlib.sha256(
        json.dumps(report, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _screen_report(date: str, picks: list[dict]) -> dict:
    return {
        "date": date, "universe_size": 100, "after_risk_filter": 50,
        "picks": picks, "tracks": {}, "data_warnings": [],
    }


def _df(bars: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(bars)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def _automation(reports: Path) -> Path:
    p = reports / "automation" / "outcomes"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _make_tracker_with_stock(symbol: str, bars: list[dict]) -> TrackRecord:
    from unittest.mock import MagicMock
    store = MagicMock()
    df = _df(bars)
    store.load.side_effect = lambda market, sym, timeframe="1d": df if sym == symbol else None
    return TrackRecord(store=store, verbose=False, fees=fee_model_from_config(V1_COST))


# --------------------------------------------------------------------------- #
# absent / 空目录
# --------------------------------------------------------------------------- #

def test_absent_when_no_files(tmp_path):
    res = ashare_track_outcomes_status(tmp_path / "reports", now=NOW)
    assert res["outcomes"]["total"] == 0
    assert res["outcomes"]["matured"] == 0
    assert res["by_track"] == {}
    assert res["latest_outcomes"] == []
    assert res["errors"] == []
    assert res["account_access"] is False
    assert res["order_entry"] is False
    assert res["inconclusive_small_sample"] is True


def test_tracking_run_status_is_exposed(tmp_path):
    reports = tmp_path / "reports"
    status_path = reports / "automation" / "ashare_tracking_status.json"
    status_path.parent.mkdir(parents=True)
    status_path.write_text(json.dumps({
        "kind": "ashare-tracking-status",
        "status": "partial_failure",
        "stage": "materialize_outcomes",
        "ended_at": "2026-07-16T09:01:00+00:00",
        "reason": "one report failed",
    }), encoding="utf-8")

    res = ashare_track_outcomes_status(reports, now=NOW)

    assert res["run"]["status"] == "partial_failure"
    assert res["run"]["stage"] == "materialize_outcomes"


# --------------------------------------------------------------------------- #
# present: 真实 artifact
# --------------------------------------------------------------------------- #

def test_present_outcome_with_matured_horizon(tmp_path):
    """有 matured horizon 的 outcome -> matured 计数 +1。"""
    reports = tmp_path / "reports"
    # 指数 30 根工作日, 足够 T+20 到期(as_of 在范围内)
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0 + i * 0.1, "close": 10.0 + i * 0.1 + 0.3}
            for i, d in enumerate(idx.index)]
    tr = _make_tracker_with_stock("002008", bars)
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    sha = _report_sha(report)
    # as_of 取 idx 最后交易日(确保不触发 beyond index)
    as_of = str(idx.index[-1].date())
    compute_outcome_artifact(tr, report, sha, as_of, idx, reports)

    res = ashare_track_outcomes_status(reports, now=NOW)
    assert res["outcomes"]["total"] == 1
    assert res["outcomes"]["matured"] == 1
    assert res["errors"] == []
    assert len(res["latest_outcomes"]) == 1
    assert res["latest_outcomes"][0]["signal_date"] == "2026-07-08"


def test_status_prefers_versioned_schema_without_double_counting(tmp_path):
    """A preserved v1 plus migrated v2 remains one dashboard outcome."""
    reports = tmp_path / "reports"
    idx = pd.Series(
        [4000.0 + i for i in range(30)],
        index=pd.bdate_range("2026-07-08", periods=30),
    )
    bars = [
        {"date": str(d.date()), "open": 10.0, "close": 10.2}
        for d in idx.index
    ]
    tr = _make_tracker_with_stock("002008", bars)
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    sha = _report_sha(report)
    as_of = str(idx.index[-1].date())
    current = compute_outcome_artifact(tr, report, sha, as_of, idx, reports)

    from quantbox.research.track_record import _outcome_sha, outcome_artifact_path

    legacy_path = outcome_artifact_path(reports, sha, as_of)
    legacy = dict(current)
    legacy.pop("status", None)
    legacy["schema_version"] = 1
    legacy.pop("diagnostic_policy", None)
    legacy["outcome_sha256"] = _outcome_sha(legacy)
    legacy_path.write_text(json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
    migrated = compute_outcome_artifact(tr, report, sha, as_of, idx, reports)

    res = ashare_track_outcomes_status(reports, now=NOW)

    assert res["outcomes"]["total"] == 1
    assert res["latest_outcomes"][0]["outcome_sha256"] == migrated["outcome_sha256"]
    assert res["errors"] == []


def test_by_track_summary_has_coverage(tmp_path):
    """by_track 含 n_filled/n_targeted/fill_coverage。"""
    reports = tmp_path / "reports"
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0 + i * 0.1, "close": 10.0 + i * 0.1 + 0.3}
            for i, d in enumerate(idx.index)]
    tr = _make_tracker_with_stock("002008", bars)
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    sha = _report_sha(report)
    as_of = str(idx.index[-1].date())
    compute_outcome_artifact(tr, report, sha, as_of, idx, reports)

    res = ashare_track_outcomes_status(reports, now=NOW)
    assert "smart" in res["by_track"]
    bt = res["by_track"]["smart"]
    assert bt["n_dates"] == 1
    assert bt["n_targeted"] >= 1
    assert bt["n_filled"] >= 1
    assert 0.0 <= bt["fill_coverage"] <= 1.0


def test_latest_outcome_exposes_diagnostic_mark_without_counting_new_sample(tmp_path):
    reports = tmp_path / "reports"
    idx_dates = pd.bdate_range("2026-07-08", periods=30)
    as_of = str(idx_dates[4].date())
    idx = pd.Series(
        [4000.0 + i for i in range(5)], index=idx_dates[:5],
    )
    bars = [
        {"date": str(d.date()), "open": 10.0 + i * 0.1, "close": 10.2 + i * 0.1}
        for i, d in enumerate(idx_dates[:5])
    ]
    tr = _make_tracker_with_stock("002008", bars)
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    compute_outcome_artifact(
        tr, report, _report_sha(report), as_of, idx, reports,
        trading_calendar=idx_dates,
    )

    res = ashare_track_outcomes_status(reports, now=NOW)

    assert res["outcomes"]["total"] == 1
    assert res["outcomes"]["pending_only"] == 1
    mark = res["latest_outcomes"][0]["per_track_summary"]["smart"]["mark_to_market"]
    assert mark["diagnostic_only"] is True
    assert mark["status"] == "available"
    assert mark["net_return"] is not None
    assert res["mark_to_market_policy"]["counts_as_independent_sample"] is False
    assert res["mark_to_market_policy"]["eligible_for_promotion"] is False


def test_status_counts_only_latest_as_of_per_report(tmp_path):
    """Daily immutable versions of one report remain one statistical date."""
    reports = tmp_path / "reports"
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0 + i * 0.1, "close": 10.2 + i * 0.1}
            for i, d in enumerate(idx.index)]
    tr = _make_tracker_with_stock("002008", bars)
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    sha = _report_sha(report)
    compute_outcome_artifact(tr, report, sha, str(idx.index[-2].date()), idx, reports)
    compute_outcome_artifact(tr, report, sha, str(idx.index[-1].date()), idx, reports)

    res = ashare_track_outcomes_status(reports, now=NOW)
    assert res["outcomes"]["total"] == 1
    assert res["by_track"]["smart"]["n_dates"] == 1
    assert res["latest_outcomes"][0]["evaluation_as_of"] == str(idx.index[-1].date())


# --------------------------------------------------------------------------- #
# fail-closed: 篡改 artifact / 损坏文件
# --------------------------------------------------------------------------- #

def test_tampered_artifact_collected_as_error(tmp_path):
    """artifact 的 outcome_sha256 被篡改 -> 收集错误, 不纳入统计。"""
    reports = tmp_path / "reports"
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.0} for d in idx.index]
    tr = _make_tracker_with_stock("002008", bars)
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    sha = _report_sha(report)
    as_of = str(idx.index[-1].date())
    compute_outcome_artifact(tr, report, sha, as_of, idx, reports)
    # 篡改 artifact: 改一个字段但保留旧 hash
    from quantbox.research.track_record import outcome_artifact_path
    p = outcome_artifact_path(reports, sha, as_of)
    art = json.loads(p.read_text(encoding="utf-8"))
    art["signal_date"] = "2026-01-01"  # 篡改
    p.write_text(json.dumps(art, ensure_ascii=False, indent=2), encoding="utf-8")

    res = ashare_track_outcomes_status(reports, now=NOW)
    assert res["outcomes"]["total"] == 0  # 篡改的不纳入
    assert any("mismatch" in e or "tampered" in e for e in res["errors"])


def test_corrupt_json_collected_as_error(tmp_path):
    """损坏的 JSON -> 收集错误, 其余正常 artifact 仍展示。"""
    reports = tmp_path / "reports"
    # 写一个损坏的 outcome.json
    bad = reports / "automation" / "outcomes" / "badsha000000" / "2026-07-14" / "outcome.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{broken", encoding="utf-8")

    res = ashare_track_outcomes_status(reports, now=NOW)
    assert res["outcomes"]["total"] == 0
    assert any("cannot read" in e for e in res["errors"])


# --------------------------------------------------------------------------- #
# 少样本不输出"有效"
# --------------------------------------------------------------------------- #

def test_small_sample_marks_inconclusive(tmp_path):
    """n_outcomes < 5 -> inconclusive_small_sample=True, 胜率字段为 null。"""
    reports = tmp_path / "reports"
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.0} for d in idx.index]
    tr = _make_tracker_with_stock("002008", bars)
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    sha = _report_sha(report)
    as_of = str(idx.index[-1].date())
    compute_outcome_artifact(tr, report, sha, as_of, idx, reports)

    res = ashare_track_outcomes_status(reports, now=NOW)
    assert res["inconclusive_small_sample"] is True
    # 胜率/平均超额为 null(少样本)
    if "smart" in res["by_track"]:
        assert res["by_track"]["smart"]["win_rate_5"] is None
        assert res["by_track"]["smart"]["avg_exc_5"] is None


# --------------------------------------------------------------------------- #
# 契约: 不读账户/不下单
# --------------------------------------------------------------------------- #

def test_never_accesses_account_or_orders(tmp_path):
    """状态层绝不读账户、不下单(契约字段恒为 False)。"""
    res = ashare_track_outcomes_status(tmp_path / "reports", now=NOW)
    assert res["account_access"] is False
    assert res["order_entry"] is False
    assert res["public_market_data_only"] is True
