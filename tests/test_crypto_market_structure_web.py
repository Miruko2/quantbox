"""市场结构简报的只读 web 投影：不写盘、不重算、过期标红。"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from quantbox.core.hashing import sha256_payload
from quantbox.market.crypto_market_structure_brief import DOCUMENT_ONLY_FIELDS
from quantbox.web.crypto_market_structure import crypto_market_structure_status

NOW = datetime(2026, 8, 19, 12, tzinfo=timezone.utc)


def _write_brief(reports_root: Path, *, generated_at: datetime = NOW) -> dict:
    payload = {
        "schema_version": "1.0.0",
        "disclaimer": "本简报不构成交易信号。这里只有状态分位数，没有方向建议。",
        "as_of": "2026-08-18 16:00:00",
        "basis_dispersion": {
            "n_symbols_with_z": 9,
            "n_symbols_in_cross_section": 8,
            "n_symbols_lagging_cross_section": 1,
            "cross_section_ts": "2026-08-18 16:00:00",
            "cross_z_std": 0.7,
            "cross_z_std_pctile": 72.0,
        },
        "funding_extremes_abs_z_ge_2": [],
        "oi_quadrants_display_only": [],
        "per_symbol": {},
    }
    # 真哈希：web 侧会校验 payload_sha256，写死的假哈希会（正确地）被判 invalid。
    brief = {
        **payload,
        "payload_sha256": sha256_payload(payload),
        "generated_at": generated_at.isoformat().replace("+00:00", "Z"),
    }
    path = reports_root / "crypto_market_structure" / "brief_20260818.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(brief), encoding="utf-8")
    return brief


def _rewrite(path: Path, **changes) -> dict:
    """改制品字段并**重算**哈希（除非显式测试篡改）。"""
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc.update(changes)
    payload = {k: v for k, v in doc.items() if k not in DOCUMENT_ONLY_FIELDS}
    doc["payload_sha256"] = sha256_payload(payload)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def test_absent_brief_is_read_only(tmp_path):
    before = list(tmp_path.rglob("*"))
    status = crypto_market_structure_status(reports_root=tmp_path, now=NOW)
    assert list(tmp_path.rglob("*")) == before == []
    assert status["status"] == "absent"
    assert status["brief"] is None
    assert "不构成交易建议" in status["semantics"]["label"]


def test_latest_brief_is_projected_without_rewrite(tmp_path):
    brief = _write_brief(tmp_path)
    before = {p: p.stat().st_mtime for p in tmp_path.rglob("*")}
    status = crypto_market_structure_status(
        reports_root=tmp_path, now=NOW + timedelta(hours=2),
    )
    after = {p: p.stat().st_mtime for p in tmp_path.rglob("*")}
    assert before == after
    assert status["status"] == "ok"
    assert status["brief"]["payload_sha256"] == brief["payload_sha256"]
    assert status["brief"]["basis_dispersion"]["cross_z_std_pctile"] == 72.0
    assert status["age_hours"] == 2.0
    assert status["as_of_age_hours"] == 22.0


def test_fresh_artifact_with_old_as_of_is_stale_inputs(tmp_path):
    _write_brief(tmp_path)
    _rewrite(tmp_path / "crypto_market_structure" / "brief_20260818.json",
             as_of="2026-07-12 16:00:00")
    status = crypto_market_structure_status(reports_root=tmp_path, now=NOW)
    assert status["status"] == "stale"
    assert "stale_inputs" in status["warnings"]
    assert status["as_of_age_hours"] > 36


def test_collector_not_ready_makes_the_page_stale(tmp_path):
    """采集器当次失败 = 页面立刻说出来，不等语料变旧。"""
    _write_brief(tmp_path)
    _rewrite(tmp_path / "crypto_market_structure" / "brief_20260818.json",
             collector_status={"source": "existing_collector_artifacts",
                              "n_not_ready": 2, "ccys_not_ready": ["ETH", "SOL"],
                              "per_ccy": {}})
    status = crypto_market_structure_status(reports_root=tmp_path, now=NOW)
    assert status["status"] == "stale"
    assert any(w.startswith("collector_not_ready:2") for w in status["warnings"])
    assert "ETH" in next(w for w in status["warnings"] if w.startswith("collector_not_ready"))


def test_tampered_payload_or_wrong_schema_is_invalid(tmp_path):
    """制品被改过（哈希不符）或 schema 版本不认识，都不许以 ok 投影出去。"""
    _write_brief(tmp_path)
    path = tmp_path / "crypto_market_structure" / "brief_20260818.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["basis_dispersion"]["cross_z_std"] = 9.99  # 改内容不改哈希
    path.write_text(json.dumps(doc), encoding="utf-8")
    tampered = crypto_market_structure_status(reports_root=tmp_path, now=NOW)
    assert tampered["status"] == "invalid"
    assert "payload_sha256_mismatch" in tampered["warnings"]
    assert tampered["brief"] is not None  # 仍可见，便于排查

    _write_brief(tmp_path)
    _rewrite(path, schema_version="9.9.9")
    bad_schema = crypto_market_structure_status(reports_root=tmp_path, now=NOW)
    assert bad_schema["status"] == "invalid"
    assert "schema_version_mismatch" in bad_schema["warnings"]


def test_stale_and_invalid_briefs_fail_closed(tmp_path):
    _write_brief(tmp_path, generated_at=NOW - timedelta(hours=40))
    stale = crypto_market_structure_status(reports_root=tmp_path, now=NOW)
    assert stale["status"] == "stale"
    assert "brief_stale" in stale["warnings"]
    path = tmp_path / "crypto_market_structure" / "brief_20260818.json"
    path.write_text("{not-json", encoding="utf-8")
    invalid = crypto_market_structure_status(reports_root=tmp_path, now=NOW)
    assert invalid["status"] == "invalid"
    assert invalid["brief"] is None


def test_frontend_binds_the_read_only_endpoint():
    js = (Path(__file__).parents[1] / "quantbox/web/static/js/crypto_market_structure.js").read_text(
        encoding="utf-8",
    )
    html = (Path(__file__).parents[1] / "quantbox/web/static/index.html").read_text(encoding="utf-8")
    assert "/api/crypto-market-structure" in js
    assert "不构成交易" in js
    assert "stale_inputs" in js
    assert "as_of_age_hours" in js
    # 截面时点与入选/落后币数必须露在页面上：离散度是参差截面还是同时点截面，
    # 只看一个数字是分辨不出来的。
    assert "cross_section_ts" in js
    assert "n_symbols_in_cross_section" in js
    assert "n_symbols_lagging_cross_section" in js
    assert "streams_tracked" in js
    # 声明宇宙与采集器自述也要露在页面上
    assert "expected_universe" in js
    assert "absent_ccys" in js
    assert "collector_status" in js
    assert "ccys_not_ready" in js
    assert 'id="page-crypto-market-structure"' in html
    assert "crypto_market_structure.js" in html
