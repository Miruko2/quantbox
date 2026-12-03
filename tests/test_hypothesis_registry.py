"""通用假设注册表 + 族层面多重比较控制测试。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest

from quantbox.research.hypothesis import (
    FAMILY_PATH,
    HYPOTHESIS_DIR,
    HypothesisError,
    family_status,
    list_hypotheses,
    load_family,
    load_hypothesis,
    validate_hypothesis,
    write_hypothesis_evidence,
)
from quantbox.research.multiple_testing import holm_adjust, holm_decisions


def _spec(**overrides) -> dict:
    spec = {
        "hypothesis_id": "demo_v1",
        "schema_version": 1,
        "status": "frozen",
        "market": "crypto",
        "registered_at": "2026-07-01",
        "forward_start": "2026-07-02",
        "population": "starting episodes",
        "endpoint": "relative_btc_return",
        "horizon": "T+24h",
        "decision_protocol": "some_protocol_v1",
        "semantics": {
            "observation_only": True,
            "automatic_parameter_search": False,
            "champion_promotion": False,
            "order_entry": False,
        },
    }
    spec.update(overrides)
    return spec


class TestValidation:
    def test_valid_spec_passes(self):
        assert validate_hypothesis(_spec())["hypothesis_id"] == "demo_v1"

    def test_missing_field_fails(self):
        spec = _spec()
        del spec["endpoint"]
        with pytest.raises(HypothesisError, match="missing fields"):
            validate_hypothesis(spec)

    def test_unfrozen_status_fails(self):
        with pytest.raises(HypothesisError, match="only frozen"):
            validate_hypothesis(_spec(status="draft"))

    def test_retro_registration_fails(self):
        """事后补注册不是预注册。"""
        with pytest.raises(HypothesisError, match="retro-registration"):
            validate_hypothesis(
                _spec(registered_at="2026-08-01", forward_start="2026-07-02")
            )

    def test_unknown_market_fails(self):
        with pytest.raises(HypothesisError, match="unknown market"):
            validate_hypothesis(_spec(market="forex"))

    def test_promotion_flag_must_be_false(self):
        spec = _spec()
        spec["semantics"]["champion_promotion"] = True
        with pytest.raises(HypothesisError, match="champion_promotion"):
            validate_hypothesis(spec)

    def test_window_before_forward_start_requires_disclosure(self):
        with pytest.raises(HypothesisError, match="pre_registration_disclosure"):
            validate_hypothesis(_spec(window_start="2026-06-01"))
        ok = validate_hypothesis(
            _spec(window_start="2026-06-01", pre_registration_disclosure="declared")
        )
        assert ok["window_start"] == "2026-06-01"


class TestRegistry:
    def test_shipped_registry_is_valid(self):
        specs = list_hypotheses()
        ids = [s["hypothesis_id"] for s in specs]
        assert "ashare_smart_regime_v1" in ids
        assert "crypto_radar_startup_v1" in ids
        for spec in specs:
            assert len(spec["descriptor_sha256"]) == 64

    def test_ashare_descriptor_discloses_window_overlap(self):
        spec = load_hypothesis("ashare_smart_regime_v1")
        assert spec["window_start"] == "2026-07-13"
        assert spec["forward_start"] == "2026-07-22"
        assert "0713" in spec["pre_registration_disclosure"]

    def test_unknown_id_fails(self):
        with pytest.raises(HypothesisError, match="unknown hypothesis_id"):
            load_hypothesis("nope_v1")

    def test_filename_must_match_id(self, tmp_path):
        (tmp_path / "wrong_name.json").write_text(
            json.dumps(_spec()), encoding="utf-8",
        )
        with pytest.raises(HypothesisError, match="filename must equal"):
            list_hypotheses(tmp_path)

    def test_descriptor_sha_is_content_addressed(self, tmp_path):
        (tmp_path / "demo_v1.json").write_text(json.dumps(_spec()), encoding="utf-8")
        first = list_hypotheses(tmp_path)[0]["descriptor_sha256"]
        (tmp_path / "demo_v1.json").write_text(
            json.dumps(_spec(horizon="T+72h")), encoding="utf-8",
        )
        assert list_hypotheses(tmp_path)[0]["descriptor_sha256"] != first


class TestFamily:
    def test_shipped_family_is_frozen_and_holm(self):
        family = load_family()
        assert family["multiple_testing_correction"] == "holm_bonferroni"
        assert family["status"] == "frozen"
        assert 0 < family["family_alpha"] <= 0.2
        assert set(family["members"]) == {
            "ashare_smart_regime_v1", "crypto_radar_startup_v1",
        }

    def test_status_without_p_values_is_collecting(self):
        status = family_status(today=date(2026, 7, 26))
        assert status["status"] == "collecting"
        assert status["member_count"] == 2
        assert status["eligible_for_promotion"] is False
        elapsed = {m["hypothesis_id"]: m["forward_days_elapsed"] for m in status["members"]}
        assert elapsed["crypto_radar_startup_v1"] == 10

    def test_missing_descriptor_is_reported_not_ignored(self, tmp_path):
        family = load_family()
        family["members"] = family["members"] + ["ghost_v1"]
        path = tmp_path / "family.json"
        path.write_text(json.dumps(family), encoding="utf-8")
        status = family_status(family_path=path)
        assert status["status"] == "incomplete_registry"
        assert status["descriptors_missing"] == ["ghost_v1"]

    def test_members_without_p_value_still_count_toward_family_size(self):
        status = family_status(p_values={"ashare_smart_regime_v1": 0.03})
        decisions = status["decisions"]
        # 两个成员 -> Holm 最小秩乘 2：0.03 * 2 = 0.06 > 0.05，不能宣称显著
        assert decisions["ashare_smart_regime_v1"]["holm_adjusted_p_value"] == 0.06
        assert decisions["ashare_smart_regime_v1"]["reject_null_after_correction"] is False
        assert decisions["crypto_radar_startup_v1"]["raw_p_value"] == 1.0

    def test_p_value_for_non_member_fails_closed(self):
        with pytest.raises(HypothesisError, match="non-members"):
            family_status(p_values={"unregistered_v1": 0.01})

    def test_adding_a_member_tightens_everyone(self, tmp_path):
        """再加一个假设会自动收紧门槛——这是并行验证的代价。"""
        two = family_status(p_values={"ashare_smart_regime_v1": 0.02})
        family = load_family()
        family["members"] = family["members"] + ["demo_v1"]
        family_path = tmp_path / "family.json"
        family_path.write_text(json.dumps(family), encoding="utf-8")
        hypo_dir = tmp_path / "hypotheses"
        hypo_dir.mkdir()
        for existing in list_hypotheses():
            (hypo_dir / f"{existing['hypothesis_id']}.json").write_text(
                (HYPOTHESIS_DIR / f"{existing['hypothesis_id']}.json").read_text(
                    encoding="utf-8"
                ),
                encoding="utf-8",
            )
        (hypo_dir / "demo_v1.json").write_text(json.dumps(_spec()), encoding="utf-8")
        three = family_status(
            p_values={"ashare_smart_regime_v1": 0.02},
            hypothesis_dir=hypo_dir, family_path=family_path,
        )
        p2 = two["decisions"]["ashare_smart_regime_v1"]["holm_adjusted_p_value"]
        p3 = three["decisions"]["ashare_smart_regime_v1"]["holm_adjusted_p_value"]
        assert p3 > p2


class TestMultipleTesting:
    def test_holm_is_monotone_and_capped(self):
        adjusted = holm_adjust({"a": 0.01, "b": 0.02, "c": 0.6})
        assert adjusted["a"] <= adjusted["b"] <= adjusted["c"] <= 1.0

    def test_matches_the_previous_crypto_implementation(self):
        from quantbox.market.crypto_radar_forward_analysis import _holm_adjust

        p_values = {"1": 0.004, "4": 0.02, "72": 0.3}
        assert _holm_adjust(p_values) == holm_adjust(p_values)

    def test_decisions_expose_raw_and_adjusted(self):
        decisions = holm_decisions({"a": 0.001, "b": 0.4}, 0.05)
        assert decisions["a"]["reject_null_after_correction"] is True
        assert decisions["b"]["reject_null_after_correction"] is False


class TestHypothesisEvidence:
    def test_write_requires_registered_hypothesis(self, tmp_path):
        with pytest.raises(HypothesisError, match="unknown hypothesis_id"):
            write_hypothesis_evidence(
                "ghost_v1", {"run_id": "r1"}, report_root=tmp_path,
            )

    def test_write_and_idempotent(self, tmp_path):
        with patch(
            "quantbox.research.hypothesis.get_code_commit", return_value="c0ffee",
        ):
            first = write_hypothesis_evidence(
                "crypto_radar_startup_v1", {"run_id": "r1", "metrics": {"mean": 0.01}},
                report_root=tmp_path,
            )
            second = write_hypothesis_evidence(
                "crypto_radar_startup_v1", {"run_id": "r1", "metrics": {"mean": 0.01}},
                report_root=tmp_path,
            )
        assert first == second
        body = json.loads(Path(first).read_text(encoding="utf-8"))
        assert body["hypothesis_id"] == "crypto_radar_startup_v1"
        assert body["eligible_for_promotion"] is False
        assert len(body["descriptor_sha256"]) == 64

    def test_same_run_id_different_content_fails_closed(self, tmp_path):
        with patch(
            "quantbox.research.hypothesis.get_code_commit", return_value="c0ffee",
        ):
            write_hypothesis_evidence(
                "crypto_radar_startup_v1", {"run_id": "r1", "metrics": {"mean": 0.01}},
                report_root=tmp_path,
            )
            with pytest.raises(HypothesisError, match="already exists"):
                write_hypothesis_evidence(
                    "crypto_radar_startup_v1",
                    {"run_id": "r1", "metrics": {"mean": 0.99}},
                    report_root=tmp_path,
                )

    def test_unknown_commit_fails_closed(self, tmp_path):
        with patch(
            "quantbox.research.hypothesis.get_code_commit", return_value="unknown",
        ):
            with pytest.raises(HypothesisError, match="code_commit"):
                write_hypothesis_evidence(
                    "crypto_radar_startup_v1", {"run_id": "r2"}, report_root=tmp_path,
                )

    def test_family_path_constant_points_at_shipped_file(self):
        assert FAMILY_PATH.is_file()
