from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd

from quantbox.core.cost_model import fee_model_from_config
from quantbox.research.track_record import TrackRecord
from quantbox.production.ashare_tracking import _refresh_due_histories, run_ashare_tracking


COST = {
    "commission_bps": 2.5,
    "stamp_duty_sell_bps": 5.0,
    "slippage_bps": 5.0,
    "fill_rule": "next_trading_day_open",
    "eval_rule": "close",
}


def _config(path):
    path.write_text(json.dumps({"cost_model": COST}), encoding="utf-8")
    return path


def _report(path, date="2026-07-16"):
    payload = {
        "date": date,
        "universe_size": 100,
        "after_risk_filter": 50,
        "picks": [{"symbol": "600000", "score": 5.0}],
        "tracks": {},
        "data_warnings": [],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _index():
    return pd.DataFrame(
        {"close": [4000.0, 4010.0]},
        index=pd.to_datetime(["2026-07-15", "2026-07-16"]),
    )


def _tracker():
    from unittest.mock import MagicMock

    return TrackRecord(
        store=MagicMock(), verbose=False, fees=fee_model_from_config(COST),
    )


def test_cycle_creates_pending_and_status(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    _report(reports / "screen_20260716.json")
    status = run_ashare_tracking(
        evaluation_as_of="2026-07-16",
        config_path=_config(tmp_path / "cfg.json"),
        reports_root=reports,
        data_root=tmp_path / "data",
        now=datetime(2026, 7, 16, 9, 0, tzinfo=timezone.utc),
        fetch_index_fn=lambda *_args, **_kwargs: _index(),
        fetch_calendar_fn=lambda: pd.bdate_range("2026-07-15", periods=30),
        tracker=_tracker(),
    )

    assert status["status"] == "ok"
    assert status["counts"] == {"reports": 1, "created": 1, "reused": 0, "failed": 0}
    assert status["aggregate"]["n_outcomes"] == 1
    status_path = reports / "automation" / "ashare_tracking_status.json"
    assert json.loads(status_path.read_text(encoding="utf-8"))["status"] == "ok"
    artifacts = list((reports / "automation" / "outcomes").glob("*/*/outcome.json"))
    assert len(artifacts) == 1
    outcome = json.loads(artifacts[0].read_text(encoding="utf-8"))
    assert outcome["per_track"]["smart"]["horizons"]["5"]["status"] == "pending"


def test_cycle_is_idempotent_for_same_as_of(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    _report(reports / "screen_20260716.json")
    kwargs = dict(
        evaluation_as_of="2026-07-16",
        config_path=_config(tmp_path / "cfg.json"),
        reports_root=reports,
        data_root=tmp_path / "data",
        fetch_index_fn=lambda *_args, **_kwargs: _index(),
        fetch_calendar_fn=lambda: pd.bdate_range("2026-07-15", periods=30),
        tracker=_tracker(),
    )
    first = run_ashare_tracking(**kwargs)
    second = run_ashare_tracking(**kwargs)

    assert first["counts"]["created"] == 1
    assert second["status"] == "ok"
    assert second["counts"]["reused"] == 1


def test_cycle_failure_preserves_last_good_aggregate(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    _report(reports / "screen_20260716.json")
    aggregate = reports / "track_record.json"
    aggregate.write_text('{"last_good": true}', encoding="utf-8")

    status = run_ashare_tracking(
        evaluation_as_of="2026-07-16",
        config_path=_config(tmp_path / "cfg.json"),
        reports_root=reports,
        data_root=tmp_path / "data",
        fetch_index_fn=lambda *_args, **_kwargs: pd.DataFrame(),
        fetch_calendar_fn=lambda: pd.bdate_range("2026-07-15", periods=30),
        tracker=_tracker(),
    )

    assert status["status"] == "failed"
    assert status["stage"] == "fetch_index"
    assert json.loads(aggregate.read_text(encoding="utf-8")) == {"last_good": True}


def test_cycle_refuses_calendar_without_future_sessions(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    _report(reports / "screen_20260716.json")
    status = run_ashare_tracking(
        evaluation_as_of="2026-07-16",
        config_path=_config(tmp_path / "cfg.json"),
        reports_root=reports,
        data_root=tmp_path / "data",
        fetch_index_fn=lambda *_args, **_kwargs: _index(),
        fetch_calendar_fn=lambda: pd.to_datetime(["2026-07-15", "2026-07-16"]),
        tracker=_tracker(),
    )
    assert status["status"] == "failed"
    assert status["stage"] == "fetch_calendar"


def test_due_entry_refreshes_stale_selected_stock_once():
    from unittest.mock import MagicMock

    store = MagicMock()
    stale = pd.DataFrame(
        {"open": [10.0], "close": [10.0]},
        index=pd.to_datetime(["2026-07-16"]),
    )
    store.load.return_value = stale
    store.update.return_value = stale
    tracker = TrackRecord(
        store=store, fetch_budget=1, verbose=False,
        fees=fee_model_from_config(COST),
    )
    report = {
        "date": "2026-07-16",
        "picks": [{"symbol": "600000"}],
        "tracks": {},
    }

    used = _refresh_due_histories(
        tracker, report, pd.bdate_range("2026-07-16", periods=30),
        "2026-07-17", 0,
    )

    assert used == 1
    store.update.assert_called_once()
