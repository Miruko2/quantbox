from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quantbox.market.crypto_radar import report_sha256
from quantbox.web.crypto_radar import crypto_radar_status


NOW = datetime(2026, 7, 16, 13, 0, tzinfo=timezone.utc)


def _write_report(reports_root: Path, *, generated_at: datetime = NOW) -> dict:
    report = {
        "schema_version": 1,
        "radar_version": "crypto_radar_v1",
        "status": "degraded",
        "generated_at": generated_at.isoformat().replace("+00:00", "Z"),
        "signal_bar_close": "2026-07-16T13:00:00Z",
        "config_sha256": "a" * 64,
        "universe_sha256": "b" * 64,
        "universe": {"selected_count": 1, "candidate_count": 2, "liquid_count": 1},
        "coverage": {
            "selected_symbols": 1,
            "ohlcv_usable": 1,
            "ohlcv_failed_or_insufficient": 0,
            "funding_available": 0,
            "open_interest_available": 0,
            "complete_ratio": 1.0,
        },
        "request_budget": {"limit": 48, "used": 3, "remaining": 45, "failed_calls": 0},
        "rows": [{"rank": 1, "symbol": "<img src=x onerror=alert(1)>", "state": "watch"}],
        "warnings": ["funding_unavailable"],
        "errors": [],
        "semantics": {"label": "只读行情观察，不构成交易建议"},
        "public_market_data_only": True,
        "account_access": False,
        "order_entry": False,
        "automatic_parameter_search": False,
    }
    report["report_sha256"] = report_sha256(report)
    relative = Path("automation/crypto_radar/20260716T1300Z/aaaaaaaaaaaaaaaa/report.json")
    path = reports_root / relative
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(report), encoding="utf-8")
    pointer = {
        "schema_version": 1,
        "report_path": str(relative).replace("\\", "/"),
        "report_sha256": report["report_sha256"],
        "config_sha256": report["config_sha256"],
        "universe_sha256": report["universe_sha256"],
        "signal_bar_close": report["signal_bar_close"],
        "updated_at": report["generated_at"],
    }
    latest = reports_root / "automation" / "crypto_radar" / "latest.json"
    latest.write_text(json.dumps(pointer), encoding="utf-8")
    return report


def test_absent_status_is_read_only_and_honest(tmp_path):
    before = list(tmp_path.rglob("*"))
    status = crypto_radar_status(reports_root=tmp_path, now=NOW)
    assert list(tmp_path.rglob("*")) == before == []
    assert status["status"] == "absent"
    assert status["rows"] == []
    assert status["public_market_data_only"] is True
    assert status["account_access"] is False
    assert status["order_entry"] is False


def test_verified_report_is_projected_without_network(tmp_path):
    report = _write_report(tmp_path)
    status = crypto_radar_status(reports_root=tmp_path, now=NOW + timedelta(minutes=30))
    assert status["status"] == "degraded"
    assert status["run_status"] == "degraded"
    assert status["age_minutes"] == 30.0
    assert status["report_sha256"] == report["report_sha256"]
    assert status["rows"][0]["symbol"].startswith("<img")


def test_stale_and_tampered_reports_fail_closed(tmp_path):
    _write_report(tmp_path, generated_at=NOW - timedelta(hours=3))
    stale = crypto_radar_status(reports_root=tmp_path, now=NOW)
    assert stale["status"] == "stale"
    assert stale["run_status"] == "degraded"
    assert "latest_report_stale" in stale["warnings"]

    pointer_path = tmp_path / "automation" / "crypto_radar" / "latest.json"
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    report_path = tmp_path / pointer["report_path"]
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["status"] = "ok"
    report_path.write_text(json.dumps(payload), encoding="utf-8")
    invalid = crypto_radar_status(reports_root=tmp_path, now=NOW)
    assert invalid["status"] == "invalid"
    assert "hash mismatch" in invalid["errors"][0]


def test_frontend_escapes_exchange_strings_and_has_no_inline_symbol_javascript():
    js = (Path(__file__).parents[1] / "quantbox/web/static/js/crypto_radar.js").read_text(
        encoding="utf-8"
    )
    assert "data-radar-symbol=\"${esc(r.symbol)}\"" in js
    assert ".map(esc).join" in js
    assert "javascript:gotoChart" not in js
    assert "crSignalTime(d.signal_bar_close)" in js
    assert "toLocaleString" not in js
