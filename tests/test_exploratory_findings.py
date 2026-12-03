"""探索性发现披露的护栏测试。

## 这份记录存在的意义，以及为什么要用测试钉住它

会话中修掉指数窗口缺陷后跑出的历史回测显示：被冻结为主配置的 `smart_regime` 在两个窗口
都跑输基准 38–41pp。这份结果**不可**用来退役它（`strategy_retirement_v1` 要求生产前向
outcome，实测 `production_outcome_direction` 为 `null`、独立信号日只有 1 个）。

一份"看起来很强但不可采信"的负面结果，放着不管有两种腐烂方式：被误当结论用，
或者被当噪声忽略。所以协议同时冻结了「测到什么」和「为什么还不能据此行动」，
并预注册了一个尚未运行的确认性预测。

这里的测试保证三件事不会被悄悄侵蚀：
1. 数字必须**能从制品复算**——不接受会话记忆转抄（本项目的失败模式就是静默错数据）；
2. 可采信性裁定与预注册预测不许在看到未来结果后被放宽；
3. 不许顺手改动任何已冻结的既有协议。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from quantbox.research import exploratory_findings as ef

PROTOCOL_DIR = Path("quantbox/research/protocols")


class TestProtocolIsFrozenAndComplete:
    def test_loads(self):
        doc = ef.load_protocol()
        assert doc["protocol_id"] == "ashare_exploratory_findings_v1"
        assert doc["status"] == "frozen"

    def test_fail_closed_on_missing_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ef, "PROTOCOL_PATH", tmp_path / "nope.json")
        with pytest.raises(ef.ExploratoryFindingsError):
            ef.load_protocol()

    def test_fail_closed_on_unfrozen_status(self, monkeypatch, tmp_path):
        doc = json.loads(ef.PROTOCOL_PATH.read_text("utf-8"))
        doc["status"] = "draft"
        p = tmp_path / "draft.json"
        p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setattr(ef, "PROTOCOL_PATH", p)
        with pytest.raises(ef.ExploratoryFindingsError, match="未冻结"):
            ef.load_protocol()

    @pytest.mark.parametrize("field", ef.REQUIRED_TOP_LEVEL)
    def test_fail_closed_on_missing_field(self, monkeypatch, tmp_path, field):
        doc = json.loads(ef.PROTOCOL_PATH.read_text("utf-8"))
        doc.pop(field)
        p = tmp_path / "trimmed.json"
        p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setattr(ef, "PROTOCOL_PATH", p)
        with pytest.raises(ef.ExploratoryFindingsError):
            ef.load_protocol()


class TestNumbersComeFromArtifactsNotMemory:
    """协议里的每个数字都必须能从被引用制品复算。"""

    def test_artifacts_exist_and_hash_matches(self):
        rows = ef.verify_artifacts()
        assert rows, "协议没有引用任何制品"
        bad = [r for r in rows if r["status"] != "match"]
        assert not bad, f"制品缺失或 SHA 不匹配: {bad}"

    def test_measured_facts_match_artifacts(self):
        res = ef.verify_measured_facts()
        assert res["verdict"] == "matches", f"数字与制品不一致: {res['drift']}"
        assert res["checked"] >= 40, f"复核项太少({res['checked']})，护栏可能形同虚设"

    def test_verification_actually_detects_drift(self, monkeypatch, tmp_path):
        """反向验证：改一个数字必须被抓到，否则上面两条是永真。"""
        doc = json.loads(ef.PROTOCOL_PATH.read_text("utf-8"))
        doc["measured_facts"]["total_return"]["run_A"]["smart_regime"] = 0.99
        p = tmp_path / "tampered.json"
        p.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
        monkeypatch.setattr(ef, "PROTOCOL_PATH", p)
        res = ef.verify_measured_facts()
        assert res["verdict"] == "drift_detected"
        assert any("smart_regime" in d for d in res["drift"])

    def test_missing_artifact_is_reported_not_skipped(self, monkeypatch, tmp_path):
        """制品读不到时必须明确报 missing，绝不静默跳过。"""
        monkeypatch.setattr(ef, "REPORTS_DIR", tmp_path)
        monkeypatch.setattr(ef, "_artifact_path", lambda rel: tmp_path / "gone.json")
        rows = ef.verify_artifacts()
        assert all(r["status"] == "missing" for r in rows)
        res = ef.verify_measured_facts()
        assert res["verdict"] == "drift_detected"
        assert any("制品缺失" in d for d in res["drift"])


class TestAdmissibilityRulingIsNotWeakened:
    def test_verdict_is_inadmissible(self):
        adm = ef.load_protocol()["admissibility"]
        assert adm["verdict"] == "inadmissible_as_retirement_trigger"
        assert adm["under_protocol"] == "strategy_retirement_v1"
        assert len(adm["reasons"]) >= 4, "裁定理由被删减了"

    def test_reasons_cite_the_actual_blocking_facts(self):
        """裁定必须引用真实阻塞事实，而不是笼统的'样本不足'。"""
        blob = " ".join(ef.load_protocol()["admissibility"]["reasons"])
        for token in ("two_way_negative_direction", "production_outcome_direction",
                      "formal_gate_reject", "2026-12-31"):
            assert token in blob, f"裁定理由未引用 {token}"

    def test_prediction_is_registered_and_unrun(self):
        pred = ef.load_protocol()["pre_registered_confirmatory_prediction"]
        assert pred["not_yet_run"] is True, (
            "预测被标记为已运行——若真跑过，应新开 protocol_id 记录结果，"
            "不得就地改写预注册内容"
        )
        assert set(pred["decision_mapping"]) >= {
            "production_negative_both_horizons",
            "production_positive_or_mixed",
            "sample_never_reaches_20_by_deadline",
        }, "决策映射缺分支：三种结局都必须事前写明，否则事后可挑着解释"

    def test_promoting_the_event_factor_is_explicitly_prohibited(self):
        """event 单因子是唯一两窗皆正的配置，正是最容易被顺手提为主配置的那个。"""
        blob = " ".join(
            ef.load_protocol()["pre_registered_confirmatory_prediction"]["prohibited"]
        )
        assert "event" in blob and "protocol_id" in blob


class TestFindingsRecordTheGapNotJustTheNegative:
    def test_records_that_frozen_primary_has_no_ic_evidence(self):
        """smart/smart_regime 的 Rank IC 在两份制品里 n 都是 0。

        这是**证据空白**而不是负面证据。协议必须把这一点写清楚，否则很容易被读成
        "它的 IC 是负的"。
        """
        ids = {f["id"] for f in ef.load_protocol()["findings"]}
        assert "frozen_primary_has_no_ic_evidence_at_all" in ids

    def test_ic_n_is_actually_zero_in_both_artifacts(self):
        """直接从制品验证上面那条陈述，不信协议的自述。"""
        doc = ef.load_protocol()
        for art in doc["evidence_artifacts"]:
            p = ef._artifact_path(art["path"])
            data = json.loads(p.read_text("utf-8"))
            ic = data["analytics"]["ic"]
            for cfg in ("smart", "smart_regime"):
                assert ic[cfg]["n"] == 0, (
                    f"{art['label']}.{cfg} 的 IC n 不再是 0——协议里那条"
                    "'证据空白'的陈述需要更新"
                )

    def test_records_sign_instability(self):
        """符号在两窗之间翻转，削弱的是所有配置的历史结论，包括不利那条。"""
        ids = {f["id"] for f in ef.load_protocol()["findings"]}
        assert "several_metrics_flip_sign_across_windows" in ids

    def test_records_that_run_b_did_not_get_the_requested_window(self):
        art = next(
            a for a in ef.load_protocol()["evidence_artifacts"] if a["label"] == "run_B"
        )
        assert art["requested_months"] == 48
        assert art["actual_months_approx"] < 36
        assert "window_shortfall_note" in art


class TestFrozenProtocolsUntouched:
    """本协议独立成文，不得改动任何既有冻结协议——改它们的 SHA 会让已绑定证据失效。"""

    @pytest.mark.parametrize(
        "name",
        ["strategy_retirement_v1", "ashare_strict_pit_decision_v1",
         "hypothesis_family_v1"],
    )
    def test_no_reference_to_this_protocol_was_injected(self, name):
        doc = json.loads((PROTOCOL_DIR / f"{name}.json").read_text("utf-8"))
        blob = json.dumps(doc, ensure_ascii=False)
        assert "ashare_exploratory_findings_v1" not in blob, (
            f"{name} 被塞进了对本协议的引用；本协议必须保持单向依赖"
        )

    def test_declares_what_it_does_not_modify(self):
        listed = set(ef.load_protocol()["binding"]["does_not_modify"])
        assert listed >= {"strategy_retirement_v1", "ashare_strict_pit_decision_v1",
                          "hypothesis_family_v1"}

    def test_not_a_hypothesis_family_member(self):
        """族规则要求 registered_at 不晚于 forward_start；事后探索塞进去会污染 Holm 校正。"""
        fam = json.loads((PROTOCOL_DIR / "hypothesis_family_v1.json").read_text("utf-8"))
        assert "ashare_exploratory_findings_v1" not in fam["members"]
        assert len(fam["members"]) == 2, "族成员数变了；Holm 校正门槛会随之改变"


class TestAmendmentDisciplineIsEnforced:
    """协议允许**追加**证据，但不许借"修订"之名放宽结论。

    v2 追加了 run_C（修复后真正 48 个月的制品）。这类修订之所以合法，是因为本协议当日
    创建、尚无任何证据包或测试绑定其 SHA，且它本身就把"缺少修复后的长窗口制品"列为
    未决问题。但这个口子必须钉死，否则"修订"会变成事后修饰结论的通道。
    """

    def test_every_amendment_is_logged(self):
        doc = ef.load_protocol()
        version = doc.get("protocol_version", 1)
        if version == 1:
            pytest.skip("尚无修订")
        amendments = doc.get("amendments", [])
        assert amendments, "protocol_version > 1 却没有 amendments 日志"
        assert {a["version"] for a in amendments} == set(range(2, version + 1)), (
            "amendments 日志与 protocol_version 不连续——有修订没留痕"
        )
        for a in amendments:
            for key in ("at", "what", "why_legitimate", "discipline_preserved"):
                assert a.get(key), f"修订 v{a['version']} 缺 {key}"

    def test_verdict_was_never_weakened(self):
        assert (
            ef.load_protocol()["admissibility"]["verdict"]
            == "inadmissible_as_retirement_trigger"
        ), "裁定被改动了；追加证据不得改变可采信性结论"

    def test_prediction_still_unrun_after_amendments(self):
        pred = ef.load_protocol()["pre_registered_confirmatory_prediction"]
        assert pred["not_yet_run"] is True
        assert pred["registered_at"] == "2026-07-27", (
            "预注册日期被改了——那等于伪造预注册时点"
        )

    def test_corrections_append_rather_than_rewrite(self):
        """更正必须以新结论追加，并用 `corrects` 指回被更正的那条。

        直接改写原文会销毁"当时相信什么"的审计痕迹。本轮真发生过一次：
        run_A 的 `event +66.7%` 看着像强边际，48 个月窗口下超额只有 +0.70pp。
        """
        findings = ef.load_protocol()["findings"]
        ids = {f["id"] for f in findings}
        for f in findings:
            target = f.get("corrects")
            if target:
                assert target in ids, (
                    f"{f['id']} 声称更正 {target}，但后者已不在协议里——"
                    "说明它被删掉而不是被保留"
                )

    def test_original_event_finding_is_still_present_verbatim(self):
        """被更正的那条必须原样保留。"""
        findings = {f["id"]: f for f in ef.load_protocol()["findings"]}
        original = findings.get("event_factor_is_the_only_positive_and_the_most_stable")
        assert original is not None, "原始 event 结论被删除了"
        assert "66.7%" in original["statement"] or "0.6672" in str(original), (
            "原始 event 结论的文字被改写了"
        )


class TestLongWindowRunClosedTheGap:
    def test_run_c_is_a_genuine_48_month_window(self):
        """窗口修复的端到端验证：同样的 --months 48，修复前只得到约 30 个月。"""
        arts = {a["label"]: a for a in ef.load_protocol()["evidence_artifacts"]}
        if "run_C" not in arts:
            pytest.skip("尚未产生长窗口制品")
        c = arts["run_C"]
        assert c["requested_months"] == 48
        assert c["actual_months_approx"] >= 47, (
            f"run_C 只有 {c['actual_months_approx']} 个月；窗口修复没有生效"
        )
        b = arts["run_B"]
        assert b["actual_months_approx"] < 36 < c["actual_months_approx"], (
            "run_B/run_C 的对比关系没了，就失去了'修复前 vs 修复后'的证据"
        )

    def test_open_question_marked_resolved(self):
        qs = {q["id"]: q for q in ef.load_protocol()["open_questions"]}
        q = qs["no_verified_long_window_run_after_the_fix"]
        assert q["status"].startswith("resolved"), (
            "长窗口制品已存在却仍标 unresolved——未决问题清单会腐烂"
        )
        assert q.get("resolution"), "标了 resolved 却没写怎么关的"

    def test_ic_gap_was_a_misdiagnosis_and_says_so(self):
        """v3 更正：`frozen_primary_lacks_rank_ic` 不是代码缺口，是我的误诊。

        smart/smart_regime 的排序键就是原始 event 分，它们额外加的是入场过滤、
        B2/B3 多样性约束与 risk_off 闸门——那些改变持有子集，不改变横截面秩相关。
        所以独立 IC 按构造与 event 相同，不是缺失。

        这条测试要求**更正必须写明是误诊**，而不是悄悄标成 resolved：
        把"我搞错了"和"我修好了"混为一谈，会让下一个人以为代码真的曾经缺一块。
        """
        qs = {q["id"]: q for q in ef.load_protocol()["open_questions"]}
        q = qs["frozen_primary_lacks_rank_ic"]
        assert "misdiagnosed" in q["status"], (
            "更正被标成普通 resolved——分不清'我搞错了'与'我修好了'"
        )
        assert q.get("correction"), "没写清误诊在哪"
        assert q.get("what_was_actually_fixed"), (
            "没写清实际改了什么（输出表达方式，而不是补一个缺失的计算）"
        )
        assert q.get("detail"), "原始 detail 被删了——审计痕迹丢失"

    def test_ic_n_is_still_zero_but_now_self_describing(self):
        """制品里 n 仍为 0（历史制品不会被改写），而**新的**报告要能自解释。"""
        facts = ef.load_protocol()["measured_facts"]["rank_ic_n"]
        for label in facts:
            for cfg in ("smart", "smart_regime"):
                assert facts[label][cfg] == 0

        from quantbox.research import screen_backtest as sb
        import inspect

        src = inspect.getsource(sb.ScreenBacktest._factor_analytics)
        assert "not_applicable_shares_ranking_key" in src, (
            "报告又变回裸 n=0 了——同一个误判会再发生一次"
        )

    def test_selection_layer_effect_is_recorded_and_recomputable(self):
        """v3 新增的 selection_layer_effect 必须能从制品现成字段复算。"""
        import json as _json

        doc = ef.load_protocol()
        eff = doc["measured_facts"]["selection_layer_effect"]
        arts = {a["label"]: a for a in doc["evidence_artifacts"]}
        for label, row in eff.items():
            if label == "note":
                continue
            data = _json.loads(ef._artifact_path(arts[label]["path"]).read_text("utf-8"))
            c = data["configs"]
            want = round((c["smart"]["total_return"] - c["event"]["total_return"]) * 100, 2)
            assert row["smart_minus_event_pp"] == pytest.approx(want, abs=0.011), (
                f"{label} 的 smart-event 差值与制品不一致"
            )



class TestSemanticsAreObservationOnly:
    @pytest.mark.parametrize(
        "key,expected",
        [("automatic_action", False), ("requires_user_authorization", True),
         ("champion_promotion", False), ("order_entry", False)],
    )
    def test_no_authority_granted(self, key, expected):
        assert ef.load_protocol()["semantics"][key] is expected

    def test_protocol_sha_is_stable_and_real(self):
        expected = hashlib.sha256(ef.PROTOCOL_PATH.read_bytes()).hexdigest()
        assert ef.protocol_sha256() == expected

    def test_payload_exposes_everything_needed_to_act(self):
        p = ef.findings_payload()
        for key in ("protocol_id", "protocol_sha256", "findings", "admissibility",
                    "prediction", "open_questions", "artifact_verification",
                    "measured_facts_verification"):
            assert key in p, f"载荷缺 {key}"
