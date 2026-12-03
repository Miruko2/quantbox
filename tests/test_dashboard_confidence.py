"""驾驶舱交集必须区分缺模型、未验证模型和有效冠军。"""

from __future__ import annotations

import json

from quantbox.research import registry
from quantbox.web import app as web


def _write_screen(folder, *, ml_track=None):
    tracks = {
        "smart": {
            "rows": [
                {
                    "symbol": "000001",
                    "name": "测试股票",
                    "close": 10.0,
                    "score": 5.0,
                    "event_score": 4.0,
                    "action": "中线跟踪",
                }
            ]
        },
        "forecast": {"rows": []},
        "tech": {"rows": []},
    }
    if ml_track is not None:
        tracks["ml"] = ml_track
    payload = {"date": "2026-07-13", "tracks": tracks, "regime": {"state": "neutral"}}
    (folder / "screen_20260713.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )


def _patch_environment(monkeypatch, tmp_path, *, model_present, champion):
    from quantbox import paths

    monkeypatch.setattr(web, "REPORT_DIR", tmp_path)
    model = tmp_path / "ml_model.txt"
    if model_present:
        model.write_text("fake-model", encoding="utf-8")
    monkeypatch.setattr(paths, "ML_MODEL_PATH", model)
    monkeypatch.setattr(registry, "get_champion", lambda kind: champion)
    monkeypatch.setattr(
        registry, "has_valid_champion", lambda kind: bool(champion and champion.get("id"))
    )


def _ml_track(*, unvalidated):
    return {
        "title": "ML排序榜",
        "unvalidated": unvalidated,
        "rows": [{"symbol": "000001", "name": "测试股票", "score": 0.61}],
    }


def test_missing_model_is_not_reported_as_empty_validated_intersection(monkeypatch, tmp_path):
    _write_screen(tmp_path, ml_track=None)
    _patch_environment(monkeypatch, tmp_path, model_present=False, champion=None)

    result = web.dashboard_summary()

    assert result["ml_status"]["state"] == "missing_model"
    assert result["intersection"] == []
    assert result["research_intersection"] == []
    assert result["intersection_status"] == {
        "state": "missing_model",
        "validated": False,
        "reason": "当前环境未部署ML模型，无法计算聪明钱榜与ML榜交集",
    }


def test_unvalidated_model_overlap_is_research_only(monkeypatch, tmp_path):
    _write_screen(tmp_path, ml_track=_ml_track(unvalidated=True))
    _patch_environment(monkeypatch, tmp_path, model_present=True, champion=None)

    result = web.dashboard_summary()

    assert result["ml_status"]["state"] == "unvalidated"
    assert result["intersection"] == []
    assert [row["symbol"] for row in result["research_intersection"]] == ["000001"]
    assert result["intersection_status"]["state"] == "unvalidated"
    assert result["intersection_status"]["validated"] is False


def test_only_valid_champion_overlap_is_high_confidence(monkeypatch, tmp_path):
    _write_screen(tmp_path, ml_track=_ml_track(unvalidated=False))
    champion = {"id": "exp_validated_ml", "config_hash": "abc123"}
    _patch_environment(monkeypatch, tmp_path, model_present=True, champion=champion)

    result = web.dashboard_summary()

    assert result["ml_status"]["state"] == "champion"
    assert result["ml_status"]["champion_id"] == "exp_validated_ml"
    assert [row["symbol"] for row in result["intersection"]] == ["000001"]
    assert result["research_intersection"] == []
    assert result["intersection_status"] == {
        "state": "validated_overlap",
        "validated": True,
        "reason": "有效ML冠军与聪明钱榜存在交集",
    }


def test_dashboard_confidence_script_uses_new_cache_key():
    index = (web.STATIC_DIR / "index.html").read_text(encoding="utf-8")

    # 只钉 cache key 本身，不钉整段标签字面量：属性集合会随无关改动变化
    # (例如给全部 script 加 defer 以免 1MB echarts 阻塞首屏)，
    # 那类改动不应该让"缓存键有没有升"这条断言误报。
    assert "/static/js/cockpit.js?v=10" in index
