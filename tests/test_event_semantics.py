"""事件 known_at 口径披露（用户 2026-07-27 选定方案 b）。

选项 (a) 是把盘后披露类事件的 `known_at` 顺延到 T+1、与生产触发时点对齐；
选项 (b) 是保留现状口径、把回测比生产多拿到的那段信息显式写下来。用户选 (b)。

(b) 只有在**结果自带披露**时才成立——一份躺在磁盘上没人读的 JSON 不算披露。
所以本套锁三件事：
1. 协议本身自洽：frozen、不声称改变计算、四个资格位全 false、未核实项必须显式列出；
2. 开了事件分的回测结果必须携带 `event_known_at_disclosure`；
3. 冻结协议 `ashare_strict_pit_decision_v1` 一个字节都没被动过
   （改它的 SHA 会让已绑定的证据制品全部 binding mismatch）。
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from quantbox.data.store import DataStore
from quantbox.research import event_semantics as es
from quantbox.research.screen_backtest import ScreenBacktest

REPO = Path(__file__).resolve().parents[1]
PROTOCOLS = REPO / "quantbox" / "research" / "protocols"


# ==================== 1. 协议自洽 ====================


class TestProtocolSelfConsistency:
    def test_loads_and_is_frozen(self):
        doc = es.load_protocol()
        assert doc["protocol_id"] == es.PROTOCOL_ID
        assert doc["status"] == "frozen"

    def test_records_the_user_decision(self):
        rec = es.load_protocol()["decision_record"]
        assert rec["chosen"] == "b"
        assert rec["chosen_by"] == "user"
        assert len(rec["options_presented"]) == 2

    def test_declares_it_changes_nothing(self):
        sem = es.load_protocol()["semantics"]
        assert sem["changes_known_at_computation"] is False
        assert sem["changes_event_weights"] is False
        assert sem["changes_any_historical_number"] is False

    def test_disclosure_is_not_a_promotion_licence(self):
        sem = es.load_protocol()["semantics"]
        for key in (
            "eligible_for_parameter_selection",
            "eligible_for_validation",
            "eligible_for_holdout",
            "eligible_for_promotion",
        ):
            assert sem[key] is False, f"{key} 必须为 false：披露不是许可"

    def test_all_three_known_differentials_are_disclosed(self):
        """三条已知差异必须全部有记录——披露的或已解决的，不许消失。

        v2 起 `production_decay_uses_wall_clock` 被修复并移入 `resolved_differentials`
        （`_decay_factor` 改用显式 `as_of`，`features_for` 默认取快照 `collected_at`）。
        差异是**移动**而非删除：这里断言并集不变，防止"修完顺手删掉记录"。
        """
        doc = es.load_protocol()
        disclosed = {d["id"] for d in doc["disclosed_differentials"]}
        resolved = {d["id"] for d in doc.get("resolved_differentials", [])}
        assert disclosed & resolved == set(), "同一条差异不能同时在两边"
        assert disclosed | resolved == {
            "post_close_disclosure_vs_production_trigger",
            "event_decay_backtest_default_off_production_on",
            "production_decay_uses_wall_clock",
        }

    def test_resolved_differentials_carry_the_fix_and_its_effect(self):
        """已解决的差异必须写清楚改了什么、为什么生产数值没变、旧行为的实测影响。

        只写"已修复"等于没留证据；下一个人无法判断历史制品是否需要重算。
        """
        for d in es.load_protocol().get("resolved_differentials", []):
            for key in ("resolved_in_version", "resolved_at", "fix",
                        "why_production_numbers_did_not_change",
                        "measured_effect_of_the_old_behaviour",
                        "still_true_after_the_fix"):
                assert d.get(key), f"{d['id']} 缺 {key}"

    def test_decay_reference_is_no_longer_the_wall_clock(self):
        """把冻结披露与**代码实际状态**绑在一起的漂移守卫。

        原先没有任何测试钉住"生产用 datetime.now()"这个事实，所以修了代码之后，
        那份冻结文档会静默变成错的——正是本项目最怕的形态。这条测试双向生效：
        代码改回墙上时钟会红，文档没同步移入 resolved 也会红。
        """
        import inspect

        from quantbox.data import events as ev

        src = inspect.getsource(ev._decay_factor)
        assert "as_of" in src, "_decay_factor 不再接受显式参照时点"
        assert "collected_at" in inspect.getsource(ev.EventSnapshot.features_for), (
            "features_for 不再以快照 collected_at 为默认参照"
        )
        resolved = {d["id"] for d in es.load_protocol().get("resolved_differentials", [])}
        assert "production_decay_uses_wall_clock" in resolved, (
            "代码已修复但协议仍把它列为未解决差异"
        )

    def test_amendment_is_logged_with_justification(self):
        doc = es.load_protocol()
        version = doc.get("protocol_version", 1)
        if version == 1:
            pytest.skip("尚无修订")
        ams = doc.get("amendments", [])
        assert {a["version"] for a in ams} == set(range(2, version + 1))
        for a in ams:
            for key in ("at", "what", "why_legitimate", "discipline_preserved"):
                assert a.get(key), f"修订 v{a['version']} 缺 {key}"

    def test_superseded_notes_keep_the_original_text(self):
        """被 v2 更正的 note 必须原样保留，只允许追加 superseded_note_v2。"""
        for d in es.load_protocol()["disclosed_differentials"]:
            if "superseded_note_v2" in d:
                assert d.get("note"), f"{d['id']} 的原 note 被删了"
                assert "datetime.now()" in d["note"], (
                    f"{d['id']} 的原 note 被改写了——审计痕迹丢失"
                )

    def test_publication_times_are_not_asserted_as_fact(self):
        """仓库里没有任何一处记录过各源真实发布时刻，不许凭印象写进冻结协议。"""
        raw = (PROTOCOLS / "ashare_event_known_at_semantics_v1.json").read_text("utf-8")
        q = es.load_protocol()["open_questions_must_close_before_formal_use"]
        assert any(x["id"] == "per_source_publication_time_unverified" for x in q)
        # 协议里只允许出现生产触发时点（有 unit 文件与测试作证），不得出现臆测的发布时刻
        for guessed in ("18:00", "18:30", "19:00", "20:00"):
            assert guessed not in raw, f"协议不应断言未核实的发布时刻 {guessed}"
        for verified in ("15:40", "17:10"):
            assert verified in raw

    def test_sha_is_stable_and_content_addressed(self):
        assert es.protocol_sha256() == es.protocol_sha256()
        assert len(es.protocol_sha256()) == 64


class TestProtocolFailClosed:
    def _write(self, tmp_path, mutate) -> Path:
        doc = json.loads(
            (PROTOCOLS / "ashare_event_known_at_semantics_v1.json").read_text("utf-8")
        )
        mutate(doc)
        p = tmp_path / "p.json"
        p.write_text(json.dumps(doc, ensure_ascii=False), "utf-8")
        return p

    def test_missing_file_fails_closed(self, tmp_path):
        with pytest.raises(es.EventSemanticsError, match="缺失"):
            es.load_protocol(tmp_path / "nope.json")

    def test_unparseable_fails_closed(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{not json", "utf-8")
        with pytest.raises(es.EventSemanticsError, match="不可解析"):
            es.load_protocol(p)

    def test_non_frozen_fails_closed(self, tmp_path):
        p = self._write(tmp_path, lambda d: d.__setitem__("status", "draft"))
        with pytest.raises(es.EventSemanticsError, match="frozen"):
            es.load_protocol(p)

    def test_claiming_to_change_computation_fails_closed(self, tmp_path):
        p = self._write(
            tmp_path,
            lambda d: d["semantics"].__setitem__("changes_known_at_computation", True),
        )
        with pytest.raises(es.EventSemanticsError, match="不得声称"):
            es.load_protocol(p)

    def test_claiming_promotion_eligibility_fails_closed(self, tmp_path):
        p = self._write(
            tmp_path, lambda d: d["semantics"].__setitem__("eligible_for_promotion", True)
        )
        with pytest.raises(es.EventSemanticsError, match="不是晋级许可"):
            es.load_protocol(p)

    def test_empty_differentials_fails_closed(self, tmp_path):
        p = self._write(tmp_path, lambda d: d.__setitem__("disclosed_differentials", []))
        with pytest.raises(es.EventSemanticsError, match="没有内容"):
            es.load_protocol(p)

    def test_silently_marking_open_question_verified_fails_closed(self, tmp_path):
        """核实完成应发新协议版本，不许就地把 unverified 改成 verified。"""
        def mutate(d):
            d["open_questions_must_close_before_formal_use"][0]["status"] = "verified"

        p = self._write(tmp_path, mutate)
        with pytest.raises(es.EventSemanticsError, match="unverified"):
            es.load_protocol(p)

    def test_missing_required_key_fails_closed(self, tmp_path):
        p = self._write(tmp_path, lambda d: d.pop("decision_record"))
        with pytest.raises(es.EventSemanticsError, match="缺字段"):
            es.load_protocol(p)


# ==================== 2. 结果必须自带披露 ====================


def _mini_universe(root, n: int = 8, bars: int = 300):
    folder = root / "ashare"
    folder.mkdir(parents=True, exist_ok=True)
    idx = pd.bdate_range("2024-06-03", periods=bars)
    for k in range(n):
        rng = np.random.default_rng(k)
        close = 11.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.011, bars)))
        pd.DataFrame(
            {
                "open": close, "high": close * 1.01, "low": close * 0.99,
                "close": close, "volume": 3e6, "amount": close * 3e6 * 100,
            },
            index=idx,
        ).to_parquet(folder / f"{600000 + k:06d}_1d.parquet")


def _index_frame(n: int = 600):
    idx = pd.bdate_range("2023-09-01", periods=n)
    close = np.linspace(3300.0, 3900.0, n)
    return pd.DataFrame(
        {"open": close, "high": close, "low": close, "close": close, "volume": 1.0},
        index=idx,
    )


class TestResultsCarryTheDisclosure:
    def _prep(self, tmp_path, with_events: bool):
        _mini_universe(tmp_path)
        bt = ScreenBacktest(
            months=6, rebalance_days=5, top_n=3,
            with_events=with_events, pit_aware=False, verbose=False,
            store=DataStore(root=tmp_path),
        )
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=_index_frame()), \
             patch.object(ScreenBacktest, "_load_events", return_value=pd.DataFrame(
                 columns=["key", "symbol", "date", "known_at", "weight"])):
            return bt.prepare()

    def test_events_on_attaches_disclosure(self, tmp_path):
        prep = self._prep(tmp_path, with_events=True)
        d = prep["event_known_at_disclosure"]
        assert d is not None
        assert d["disclosure_protocol_id"] == es.PROTOCOL_ID
        assert d["disclosure_protocol_sha256"] == es.protocol_sha256()
        assert d["decision"] == "b"

    def test_disclosure_states_it_grants_nothing(self, tmp_path):
        d = self._prep(tmp_path, with_events=True)["event_known_at_disclosure"]
        assert d["eligible_for_promotion"] is False
        assert d["changes_any_historical_number"] is False

    def test_disclosure_lists_every_differential_id(self, tmp_path):
        """载荷必须同时暴露"仍存在"与"已修复"两类差异，并集恒为 3。

        已修复的那条也要暴露：它说明**更早的制品**是在不同语义下产生的，
        消费者据此才能判断历史数字能否与今天的直接比较。
        """
        d = self._prep(tmp_path, with_events=True)["event_known_at_disclosure"]
        open_ids = set(d["differential_ids"])
        done_ids = set(d["resolved_differential_ids"])
        assert open_ids & done_ids == set()
        assert len(open_ids | done_ids) == 3
        assert "production_decay_uses_wall_clock" in done_ids
        assert d["open_question_ids"] == ["per_source_publication_time_unverified"]

    def test_events_off_carries_none_not_a_fake_disclosure(self, tmp_path):
        """不用事件分时不该假装披露了事件口径。"""
        assert self._prep(tmp_path, with_events=False)["event_known_at_disclosure"] is None


# ==================== 3. 冻结协议未被触碰 ====================


class TestFrozenDecisionProtocolUntouched:
    def test_strict_protocol_has_no_disclosure_fields(self):
        """方案 b 必须靠独立协议实现，不得往冻结协议里加字段。"""
        doc = json.loads(
            (PROTOCOLS / "ashare_strict_pit_decision_v1.json").read_text("utf-8")
        )
        for forbidden in (
            "event_known_at_disclosure",
            "disclosed_differentials",
            "decision_record",
        ):
            assert forbidden not in doc, f"冻结协议被加了 {forbidden}，会改变其 SHA"

    def test_disclosure_protocol_forbids_touching_the_frozen_one(self):
        prohibitions = " ".join(es.load_protocol()["prohibitions"])
        assert "ashare_strict_pit_decision_v1" in prohibitions

    def test_two_protocols_are_separate_files(self):
        assert (PROTOCOLS / "ashare_strict_pit_decision_v1.json").is_file()
        assert (PROTOCOLS / "ashare_event_known_at_semantics_v1.json").is_file()


# ==================== 4. measured_facts 漂移复核 ====================


class TestMeasuredFactsVerification:
    def test_reports_match_on_the_recorded_frame(self):
        facts = es.load_protocol()["measured_facts"]
        frame = pd.DataFrame(
            {"lineage": sum(
                ([k] * v for k, v in facts["lineage_counts"].items()), []
            )}
        )
        assert es.verify_measured_facts(events_frame=frame)["status"] == "matches"

    def test_reports_drift_without_rewriting_the_protocol(self):
        frame = pd.DataFrame({"lineage": ["legacy_date_proxy"] * 3})
        got = es.verify_measured_facts(events_frame=frame)
        assert got["status"] == "drifted"
        assert "rows" in got["drift"]
        # 协议原文不得被改写
        assert es.load_protocol()["measured_facts"]["rows"] == 81444

    def test_new_lineage_class_is_surfaced(self):
        frame = pd.DataFrame({"lineage": ["brand_new_lineage"] * 5})
        got = es.verify_measured_facts(events_frame=frame)
        assert "brand_new_lineage" in got["drift"]["new_lineage_classes"]

    def test_missing_table_is_unavailable_not_a_silent_pass(self, tmp_path):
        got = es.verify_measured_facts(data_root=tmp_path)
        assert got["status"] == "unavailable"
