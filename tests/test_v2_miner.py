# -*- coding: utf-8 -*-
"""v2 矿机（层①）离线测试：FakeMinerClient 注入，全程不联网、不触真实账本。

关键不变量：
- 无状态生成 = 每次调用独立装配提示词（宪章恒定注入）；摘要确定性截断；
- 格式非法 / 规格闸拒绝 / 换皮打回 / no_idea 都不进账本（v2.3 口径）；
- dry-run 绝不写 config 指向的真实账本与 log_root（校准探针污染教训）；
- 预算闸（生成次数/墙钟/评估上限/连续失败熔断）全部可观测停因。
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import urllib.error
from pathlib import Path
from unittest import mock

import pandas as pd
import pytest

from quantbox.research import v2_miner as m
from quantbox.research.v2_trial_ledger import GlobalTrialLedger


def _cfg(tmp_path: Path, **over) -> m.MinerConfig:
    base = dict(
        max_prompt_tokens=2000,
        max_output_tokens=500,
        max_context_tokens=3000,
        max_generations_per_batch=6,
        max_wall_hours=0.001,  # 3.6s，测试不会触到（生成次数先停）
        max_evaluations_per_batch=3,
        max_consecutive_failures=3,
        digest_tail_entries=4,
        log_root=str(tmp_path / "miner_log"),
        ledger_path=str(tmp_path / "ledger.json"),
        data_root=str(tmp_path / "perp"),
        constitution_path=str(tmp_path / "constitution.md"),
    )
    base.update(over)
    cfg = m.MinerConfig(**base)
    cfg.check()
    return cfg


def _write_constitution(tmp_path: Path) -> None:
    (tmp_path / "constitution.md").write_text("# 宪章\n角色与输出契约", encoding="utf-8")


def _write_funding(tmp_path: Path, symbol: str) -> None:
    d = tmp_path / "perp" / f"{symbol}-USDT-SWAP"
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "ts": pd.date_range("2026-07-01", periods=6, freq="8h", tz="UTC"),
            "rate": [0.0001, -0.0002, 0.0003, -0.0001, 0.0002, 0.0001],
        }
    )
    df.to_parquet(d / "funding.parquet")


def _write_funding_real_schema(tmp_path: Path, symbol: str) -> None:
    """真实语料形状：rate/source 两列 + datetime 索引（2026-08-15 实测）。"""
    d = tmp_path / "perp" / f"{symbol}-USDT-SWAP"
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {"rate": [0.0001, -0.0002, 0.0003],
         "source": ["archive:okx_official_cdn_swaprate"] * 3},
        index=pd.date_range("2026-07-01", periods=3, freq="8h"),
    )
    df.index.name = "ts"
    df.to_parquet(d / "funding.parquet")


def _valid_spec_text(**er_over) -> str:
    er = {
        "description": "t", "data_inputs": ["ohlcv_1h", "funding"],
        "leverage": 5, "stop_fraction": 0.5, "k_periods": 6,
        "z_threshold": 2.0, "z_neutral": 0.5, "max_hold_hours": 72,
    }
    er.update(er_over)
    return json.dumps(
        {
            "hunting_ground": "funding_extreme_reversion",
            "symbols": ["BTC", "ETH"],
            "entry_rule": er,
            "exit_rule": {"description": "x"},
            "cost_assumption": {"taker_bps": 5, "slippage_bps": 5,
                                "funding": "settled_per_8h"},
            "economic_mechanism": "m",
            "falsifiable_prediction": {
                "statement": "s", "check_method": "edge_increases_in_entry_abs_z",
            },
            "orthogonality_claim": "o",
            "backtest_window": {"start": "2022-03-01", "end": "2025-08-31"},
        },
        ensure_ascii=False,
    )


def _fake_evaluate(blockers: list[str] | None = None):
    calls: list[dict] = []

    def fn(spec, *, as_of, ledger, code_commit):
        calls.append(spec)
        ledger.record(
            spec, source="miner",
            stats={"n_events": 1}, blockers=blockers or ["SOME_GATE"],
        )
        return {"blockers": blockers or ["SOME_GATE"]}

    fn.calls = calls
    return fn


# --------------------------------------------
# token 估算与提示词装配
# --------------------------------------------


class TestTokenBudget:
    def test_cjk_counts_more_than_ascii(self):
        assert m.estimate_tokens("汉字" * 100) > m.estimate_tokens("ab" * 100)

    def test_estimate_is_monotonic_and_conservative(self):
        assert m.estimate_tokens("") == 0
        assert m.estimate_tokens("abcd") >= 1
        # 纯 ASCII 4000 字符应估出 >= 1000 token（1/4 比率 + 安全系数）
        assert m.estimate_tokens("a" * 4000) >= 1000

    def test_digest_truncation_is_oldest_first_and_deterministic(self):
        entries = [
            m.DigestEntry(
                seq=i, spec_id=f"s{i}",
                params_gist=f"k={i} " + "参数描述" * 20,  # 每条 ~80+ token
                blockers=["SOME_LONG_BLOCKER_NAME(xxx)"],
            )
            for i in range(1, 11)
        ]
        kwargs = dict(
            constitution="宪章" * 10,
            profile_text="画像" * 10,
            digest_entries=entries,
            digest_aggregate={"evaluated": 10},
            near_dup_notes=[],
            task_text="任务",
            max_prompt_tokens=500,
        )
        s1, u1, p1 = m.assemble_prompt(**kwargs)
        s2, u2, p2 = m.assemble_prompt(**kwargs)
        assert (s1, u1) == (s2, u2)  # 确定性
        assert p1["digest_entries_dropped"] > 0
        # 丢最老：最新的 #10 必须在
        assert "#10" in u1 and "#1 " not in u1

    def test_constitution_too_large_fails_closed(self):
        with pytest.raises(m.MinerConfigError):
            m.assemble_prompt(
                constitution="宪" * 5000, profile_text="p",
                digest_entries=[], digest_aggregate={}, near_dup_notes=[],
                task_text="t", max_prompt_tokens=100,
            )

    def test_profile_dropped_when_over_budget_but_aggregate_kept(self):
        _s, user, packing = m.assemble_prompt(
            constitution="宪章", profile_text="画像" * 500,
            digest_entries=[], digest_aggregate={"evaluated": 3},
            near_dup_notes=[], task_text="任务", max_prompt_tokens=300,
        )
        assert packing["profile_included"] is False
        assert "evaluated" in user  # 聚合计数永远保留


# --------------------------------------------
# JSON 提取
# --------------------------------------------


class TestExtractJson:
    def test_plain(self):
        assert m.extract_json_object('{"a": 1}') == {"a": 1}

    def test_fenced(self):
        assert m.extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}

    def test_prose_wrapped(self):
        out = m.extract_json_object('好的，这是规格：{"a": "含}括号"} 以上。')
        assert out == {"a": "含}括号"}

    def test_broken_returns_none(self):
        assert m.extract_json_object("没有 json") is None
        assert m.extract_json_object('{"a": ') is None
        assert m.extract_json_object("[1,2,3]") is None  # 必须是对象


# --------------------------------------------
# 数据画像
# --------------------------------------------


class TestProfile:
    def test_stats_and_as_of_cut(self, tmp_path):
        _write_funding(tmp_path, "BTC")
        cfg = _cfg(tmp_path, as_of="2026-07-01")  # 截至第一天 -> 只剩 1 期
        profile = m.build_data_profile(cfg, root=tmp_path)
        btc = profile["symbols"]["BTC"]
        assert btc["funding_available"] is True
        assert btc["n_periods"] == 1  # as_of 截断生效
        missing = profile["symbols"]["ETH"]
        assert missing["funding_available"] is False
        assert profile["funding_gap_intervals"]  # 空洞边界在画像里

    def test_real_schema_rate_source_columns_with_datetime_index(self, tmp_path):
        _write_funding_real_schema(tmp_path, "BTC")
        cfg = _cfg(tmp_path, as_of="2026-07-01")
        profile = m.build_data_profile(cfg, root=tmp_path)
        btc = profile["symbols"]["BTC"]
        assert btc["funding_available"] is True
        assert btc["n_periods"] == 1
        assert abs(btc["rate_abs_max"] - 0.0001) < 1e-9

    def test_prompt_text_contains_boundaries_not_performance(self, tmp_path):
        _write_funding(tmp_path, "BTC")
        cfg = _cfg(tmp_path)
        text = m.profile_to_prompt_text(m.build_data_profile(cfg, root=tmp_path))
        assert "funding 空洞" in text and "BTC" in text
        assert "收益" not in text and "edge" not in text.lower()

    def test_profile_reports_ohlcv_and_basis_coverage(self, tmp_path):
        """截面模板选币集与窗口起点耦合，画像必须给覆盖度（v2.16 补的缺口）。

        原先画像**只有 funding 统计**，矿机没有任何办法知道 24 个白名单币里哪些
        有足够历史——五批实测里它一直在 8 个币附近打转，24 个币的池子从没用超过
        8 个。那不是保守，是在盲选。
        """
        import pandas as pd

        _write_funding(tmp_path, "BTC")
        d = tmp_path / "perp" / "BTC-USDT-SWAP"
        idx = pd.date_range("2024-03-01", periods=500, freq="1h", tz="UTC")
        for fname in ("ohlcv_1h.parquet", "basis_1h.parquet"):
            pd.DataFrame({"x": range(len(idx))}, index=idx).to_parquet(d / fname)

        profile = m.build_data_profile(_cfg(tmp_path), root=tmp_path)
        btc = profile["symbols"]["BTC"]
        assert btc["ohlcv_bars"] == 500
        assert btc["basis_first"] == "2024-03-01"
        # 缺文件的币如实报 0/None，不猜
        assert profile["symbols"]["ETH"]["basis_bars"] == 0
        assert profile["symbols"]["ETH"]["basis_first"] is None

    def test_prompt_text_groups_coverage_by_listing_date_with_cumulative_count(
        self, tmp_path
    ):
        """渲染要直接给出决策量「窗口从哪天起才有 N 个币可用」，而不是逐币罗列。"""
        import pandas as pd

        _write_funding(tmp_path, "BTC")
        for sym, start in (("BTC", "2021-01-01"), ("ETH", "2021-01-01"),
                           ("SOL", "2023-05-01")):
            d = tmp_path / "perp" / f"{sym}-USDT-SWAP"
            d.mkdir(parents=True, exist_ok=True)
            idx = pd.date_range(start, periods=100, freq="1h", tz="UTC")
            pd.DataFrame({"x": range(100)}, index=idx).to_parquet(d / "basis_1h.parquet")

        text = m.profile_to_prompt_text(m.build_data_profile(_cfg(tmp_path),
                                                            root=tmp_path))
        assert "basis 覆盖度" in text
        # **按最早合法起点夹过**：2021-01-01 的币归到 2022-02-27（funding 空洞
        # 次日）。v2.17 实测：不夹的话模型照着「自 2021-01-01 起可用」去选 2021 年
        # 起点，一轮里 7/10 的拒因都是「压空洞」——画像说的是真话，却是不可用的
        # 真话，且与宪章的窗口规则直接冲突。
        from quantbox.research.candidate_spec_v2 import earliest_legal_window_start

        floor = earliest_legal_window_start()
        assert floor == "2022-02-27"
        assert f"自 {floor} 起可用 +2（累计 2）" in text
        assert "2021-01-01 起可用" not in text, "不得再宣传不可用的起点"
        assert "自 2023-05-01 起可用 +1（累计 3）" in text
        # 仍然不许出现任何绩效字样
        assert "收益" not in text and "edge" not in text.lower()


# --------------------------------------------
# 批次循环（FakeClient + 假评估 + 隔离账本）
# --------------------------------------------


class TestRunBatch:
    def test_happy_path_evaluates_and_records(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")
        cfg = _cfg(tmp_path, max_generations_per_batch=4, max_evaluations_per_batch=2)
        client = m.FakeMinerClient(
            lambda seq: _valid_spec_text(z_threshold=2.0 + seq)  # 防换皮
        )
        report = m.run_batch(
            cfg, client=client, evaluate_fn=_fake_evaluate(), root=tmp_path
        )
        assert report["stop_reason"] == "evaluations_full"
        assert report["counts"]["evaluated"] == 2
        ledger = GlobalTrialLedger.load(tmp_path / "ledger.json")
        assert len(ledger.entries) == 2  # 进入执行壳才登记
        # 审计制品落盘
        batch_dir = Path(report["artifacts"]["batch_dir"])
        assert (batch_dir / "generations.jsonl").exists()
        assert len(list((batch_dir / "audits").glob("*.json"))) == 2
        assert len(list((batch_dir / "specs").glob("*.json"))) == 2
        # Q5 诊断字段在报告里
        assert report["spec_gate_pass_rate"] == 1.0
        assert report["gate_death_distribution"] == {"SOME_GATE": 2}

    def test_format_invalid_never_enters_ledger(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")
        cfg = _cfg(tmp_path, max_generations_per_batch=4)
        client = m.FakeMinerClient(["这不是 json"])
        report = m.run_batch(
            cfg, client=client, evaluate_fn=_fake_evaluate(), root=tmp_path
        )
        assert report["counts"]["format_invalid"] >= 1
        assert report["counts"]["evaluated"] == 0
        ledger = GlobalTrialLedger.load(tmp_path / "ledger.json")
        assert ledger.entries == []

    def test_spec_gate_rejection_not_counted(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")
        bad = json.loads(_valid_spec_text())
        bad["symbols"] = ["BTC", "LIT"]  # 白名单外
        cfg = _cfg(tmp_path, max_generations_per_batch=3)
        client = m.FakeMinerClient([json.dumps(bad, ensure_ascii=False)])
        report = m.run_batch(
            cfg, client=client, evaluate_fn=_fake_evaluate(), root=tmp_path
        )
        assert report["counts"]["spec_gate_rejected"] >= 1
        assert report["counts"]["evaluated"] == 0

    def test_near_duplicate_bounced_without_evaluation(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")
        cfg = _cfg(tmp_path, max_generations_per_batch=5, max_evaluations_per_batch=5)
        client = m.FakeMinerClient([_valid_spec_text()])  # 同一规格反复提
        ev = _fake_evaluate()
        report = m.run_batch(cfg, client=client, evaluate_fn=ev, root=tmp_path)
        assert report["counts"]["evaluated"] == 1  # 只评一次
        assert report["counts"]["near_duplicate"] >= 1
        assert len(ev.calls) == 1

    def test_no_idea_is_honest_outcome(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")
        cfg = _cfg(tmp_path, max_generations_per_batch=3)
        client = m.FakeMinerClient(['{"no_idea": true}'])
        report = m.run_batch(
            cfg, client=client, evaluate_fn=_fake_evaluate(), root=tmp_path
        )
        assert report["counts"]["no_idea"] == 3
        assert report["counts"]["evaluated"] == 0

    def test_llm_circuit_breaker(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")

        class DeadClient:
            def generate(self, system, user):
                raise m.MinerLLMError("connection refused")

        cfg = _cfg(tmp_path, max_generations_per_batch=50, max_consecutive_failures=3)
        report = m.run_batch(
            cfg, client=DeadClient(), evaluate_fn=_fake_evaluate(), root=tmp_path
        )
        assert report["stop_reason"] == "llm_unavailable"
        assert report["counts"]["llm_error"] == 3

    def test_generation_budget_gate(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")
        cfg = _cfg(tmp_path, max_generations_per_batch=3, max_evaluations_per_batch=20)
        client = m.FakeMinerClient(lambda seq: _valid_spec_text(z_threshold=2.0 + seq))
        report = m.run_batch(
            cfg, client=client, evaluate_fn=_fake_evaluate(), root=tmp_path
        )
        assert report["stop_reason"] == "budget_generations"
        assert report["generations"] == 3

    def test_prompt_contains_constitution_and_digest_feedback(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")
        cfg = _cfg(tmp_path, max_generations_per_batch=4, max_evaluations_per_batch=2)
        client = m.FakeMinerClient(lambda seq: _valid_spec_text(z_threshold=2.0 + seq))
        m.run_batch(cfg, client=client, evaluate_fn=_fake_evaluate(), root=tmp_path)
        first_system, _ = client.calls[0]
        assert "宪章" in first_system  # agent.md 恒定注入
        # 第二次生成起，user 里应带第一次的判决摘要（反馈回路）
        assert "SOME_GATE" in client.calls[1][1]

    def test_evaluate_exception_becomes_blocker_not_crash(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")

        def boom(spec, *, as_of, ledger, code_commit):
            raise RuntimeError("shell exploded")

        cfg = _cfg(tmp_path, max_generations_per_batch=2, max_evaluations_per_batch=1)
        client = m.FakeMinerClient([_valid_spec_text()])
        report = m.run_batch(cfg, client=client, evaluate_fn=boom, root=tmp_path)
        assert report["counts"]["evaluated"] == 1
        assert any("execution_shell_error" in b for v in report["verdicts"] for b in v["blockers"])


# --------------------------------------------
# dry-run 隔离（校准探针污染教训的回归钉）
# --------------------------------------------


class TestDryRunIsolation:
    def test_dry_run_never_touches_real_paths(self, tmp_path):
        _write_constitution(tmp_path)
        _write_funding(tmp_path, "BTC")
        # 真实路径哨兵：若在 dry-run 中被创建即失败
        real_log = tmp_path / "real_log"
        real_ledger = tmp_path / "real_ledger.json"
        cfg = _cfg(
            tmp_path,
            log_root=str(real_log),
            ledger_path=str(real_ledger),
            max_generations_per_batch=2,
            max_evaluations_per_batch=1,
        )
        report = m.run_batch(cfg, root=tmp_path, dry_run=True)
        assert report["dry_run"] is True
        assert not real_log.exists()
        assert not real_ledger.exists()
        assert "v2_miner_dry_run_" in report["artifacts"]["batch_dir"]


# --------------------------------------------
# 配置闸
# --------------------------------------------


class TestConfig:
    def test_prompt_budget_must_leave_room_for_output(self, tmp_path):
        with pytest.raises(m.MinerConfigError):
            _cfg(tmp_path, max_prompt_tokens=2500, max_output_tokens=500,
                 max_context_tokens=3000)

    def test_evaluations_cap_is_frozen_at_20(self, tmp_path):
        with pytest.raises(m.MinerConfigError):
            _cfg(tmp_path, max_evaluations_per_batch=21)

    def test_unknown_config_key_rejected(self, tmp_path):
        p = tmp_path / "cfg.json"
        p.write_text(json.dumps({"bogus_key": 1}), encoding="utf-8")
        with pytest.raises(m.MinerConfigError):
            m.load_miner_config(p)


# ============================================================
# 完整性巡检补丁（2026-08-16）：上下文纪律 / 生成器身份 / 崩溃登记 / 原文归档
# ============================================================


class TestMinerContextDiscipline:
    """4080 本地模型的上下文纪律：无状态、确定性压缩、宪章每轮恒定注入。"""

    def test_every_call_is_stateless_with_constitution_as_system(self):
        """没有对话累积 = 「自动清上下文」天然成立；宪章每轮都在 system 里。"""
        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch

        client = FakeMinerClient(m._canned_spec)
        cfg = MinerConfig(max_generations_per_batch=3, max_evaluations_per_batch=3)
        run_batch(
            cfg, client=client, dry_run=True,
            evaluate_fn=lambda spec, *, as_of, ledger, code_commit: (
                ledger.record(spec, source="layer2", stats={}, blockers=[]),
                {"spec_id": spec["spec_id"], "blockers": [],
                 "eligible_for_validation": True},
            )[1],
        )
        assert len(client.calls) >= 3
        systems = {system for system, _user in client.calls}
        assert len(systems) == 1, "system（宪章）必须逐轮恒定，否则前缀缓存失效"
        assert "QuantBox v2 矿机宪章" in systems.pop()
        # 无状态：任何一轮的 user 都不含上一轮的原始输出（只含确定性摘要）
        for _system, user in client.calls:
            assert "assistant" not in user.lower()

    def test_prompt_fits_local_context_with_full_digest(self):
        """真实宪章 + 真实画像 + 满摘要必须装得进预算（否则批内后段会盲写）。"""
        from pathlib import Path

        from quantbox.research.v2_miner import (
            DigestEntry,
            MinerConfig,
            assemble_prompt,
            build_data_profile,
            profile_to_prompt_text,
        )

        # **读实际配置而不是 dataclass 缺省值**（2026-08-18 改）：缺省里那套
        # token 数是本地 LM Studio 时代的遗留（9500/13459），而实际跑的是云 API
        # 的 40000。用缺省值守这条，守的是一个没人会跑的口径——批次 1 扩池
        # （24 -> 35 币）后画像变长，缺省口径失败而真实口径余量充足，正是这个
        # 脱节暴露出来的。单一事实源 = configs/miner_config.json。
        from quantbox.research.v2_miner import load_miner_config

        cfg = load_miner_config("configs/miner_config.json")
        constitution = Path(cfg.constitution_path).read_text(encoding="utf-8")
        profile_text = profile_to_prompt_text(build_data_profile(cfg))
        digest = [
            DigestEntry(seq=i, spec_id=f"miner_x_g{i:03d}",
                        params_gist="k_periods=6/z_threshold=2.0 syms=BTC,ETH,SOL",
                        blockers=["edge_over_cost_below_3x(1.01)"])
            for i in range(1, 21)
        ]
        _s, _u, packing = assemble_prompt(
            constitution=constitution, profile_text=profile_text,
            digest_entries=digest, digest_aggregate={"evaluated": 20},
            near_dup_notes=["#7 与 miner_x_g003 近重复"],
            task_text="本批第 21 次生成。",
            max_prompt_tokens=cfg.max_prompt_tokens,
        )
        assert packing["profile_included"] is True
        assert packing["digest_entries_dropped"] == 0
        assert packing["prompt_tokens_est"] < cfg.max_prompt_tokens

    def test_report_declares_rounds_that_lost_the_data_profile(self):
        """画像装不进时必须在报告里说出来--否则矿机盲写而报告一片祥和。"""
        from quantbox.research.v2_miner import (
            FakeMinerClient,
            MinerConfig,
            estimate_tokens,
            run_batch,
        )

        # 预算按**当前宪章实际大小**推算，只留够宪章+任务的余量，于是画像必被丢。
        # 原实现写死 2600，宪章一增补（v2.13 加了门 6 形状 2/3/4 的声明格式）
        # 就变成「连最小提示词都装不下」的假失败--守卫不该因为被守护的东西
        # 正常演进而报警。
        constitution = Path(MinerConfig().constitution_path).read_text(encoding="utf-8")
        prompt_budget = estimate_tokens(constitution) + 300

        cfg = MinerConfig(
            max_generations_per_batch=2, max_evaluations_per_batch=2,
            max_context_tokens=13459, max_output_tokens=3000,
            max_prompt_tokens=prompt_budget,
        )
        report = run_batch(
            cfg, client=FakeMinerClient(['{"no_idea": true}']), dry_run=True,
        )
        assert report["rounds_without_data_profile"] == report["generations"]
        assert report["profile_never_fit"] is True


class TestMinerBatchProvenance:
    """批次制品必须说得出「这批是谁、什么温度、哪版宪章生成的」（§12 小项）。"""

    def test_report_records_generator_identity(self):
        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch

        cfg = MinerConfig(
            model="test-model", temperature=0.4, top_p=0.8, seed=1234,
            max_generations_per_batch=1, max_evaluations_per_batch=1,
        )
        report = run_batch(
            cfg, client=FakeMinerClient(['{"no_idea": true}']), dry_run=True,
        )
        gen = report["generator"]
        assert gen["model"] == "test-model"
        assert gen["temperature"] == 0.4 and gen["top_p"] == 0.8
        assert gen["seed"] == 1234
        assert len(gen["constitution_sha256"]) == 64
        assert gen["budget"]["max_evaluations_per_batch"] == 1
        assert "seed 已给" in gen["reproducibility_note"]

    def test_reproducibility_note_is_honest_without_seed(self):
        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch

        cfg = MinerConfig(
            seed=None, max_generations_per_batch=1, max_evaluations_per_batch=1,
        )
        report = run_batch(
            cfg, client=FakeMinerClient(['{"no_idea": true}']), dry_run=True,
        )
        assert "不可复现" in report["generator"]["reproducibility_note"]

    def test_seed_is_sent_to_the_endpoint_when_given(self):
        from quantbox.research.v2_miner import MinerConfig, OpenAICompatibleClient

        captured = {}

        class _Req:
            def __init__(self, url, data=None, headers=None, method=None):
                captured["payload"] = json.loads(data.decode("utf-8"))

        with mock.patch("urllib.request.Request", _Req), \
             mock.patch("urllib.request.urlopen", side_effect=OSError("stop")):
            client = OpenAICompatibleClient(MinerConfig(seed=77))
            with pytest.raises(Exception):
                client.generate("sys", "user")
        assert captured["payload"]["seed"] == 77


class TestMinerRawIoArchive:
    def test_raw_prompts_and_completions_are_archived(self):
        """§2.1「挖矿日志全量落盘」：光有结局不够，得留下原文才能查为什么产垃圾。"""
        from pathlib import Path

        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch

        cfg = MinerConfig(max_generations_per_batch=2, max_evaluations_per_batch=2)
        report = run_batch(
            cfg, client=FakeMinerClient(['{"no_idea": true}']), dry_run=True,
        )
        raw_dir = Path(report["artifacts"]["raw_io_dir"])
        files = sorted(p.name for p in raw_dir.iterdir())
        assert files and all(f.endswith(".json") for f in files)
        payload = json.loads((raw_dir / files[0]).read_text(encoding="utf-8"))
        assert payload["user_prompt"] and payload["completion"]
        system = Path(report["artifacts"]["system_prompt"]).read_text(encoding="utf-8")
        assert "矿机宪章" in system   # system 全批恒定，单独存一份不重复占盘

    def test_raw_archive_can_be_switched_off(self):
        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch

        cfg = MinerConfig(
            archive_raw_io=False,
            max_generations_per_batch=1, max_evaluations_per_batch=1,
        )
        report = run_batch(
            cfg, client=FakeMinerClient(['{"no_idea": true}']), dry_run=True,
        )
        assert report["artifacts"]["raw_io_dir"] is None


class TestExecutionShellCrashIsStillATrial:
    """执行壳崩了也必须登记 N，否则编排器对账会把整批注册卡死。"""

    def test_shell_error_is_recorded_in_ledger(self):
        from pathlib import Path

        from quantbox.research.v2_batch_orchestrator import reconcile_miner_log
        from quantbox.research.v2_miner import MinerConfig, run_batch
        from quantbox.research.v2_trial_ledger import GlobalTrialLedger

        def boom(spec, *, as_of, ledger, code_commit):
            raise RuntimeError("no signal events generated")

        cfg = MinerConfig(max_generations_per_batch=2, max_evaluations_per_batch=2)
        report = run_batch(cfg, evaluate_fn=boom, dry_run=True)
        batch_dir = Path(report["artifacts"]["batch_dir"])
        ledger = GlobalTrialLedger.load(batch_dir.parent.parent / "ledger.json")

        assert report["counts"]["evaluated"] == len(ledger.entries) > 0
        assert all(e["source"] == "miner" for e in ledger.entries)
        assert any(
            "execution_shell_error" in b
            for e in ledger.entries for b in e["blockers"]
        )
        # 关键：对账必须通过，一个崩掉的候选不能把整批注册卡死
        recon = reconcile_miner_log(batch_dir / "generations.jsonl", ledger)
        assert recon["passed"], recon


class TestCostAssumptionIsEnforced:
    """宪章承诺 cost_assumption 固定 -> 规格闸必须兑现（否则该字段是装饰）。"""

    def test_optimistic_cost_assumption_is_rejected(self):
        from quantbox.research.candidate_spec_v2 import (
            TRIAL_SPEC_OK,
            validate_candidate_spec,
        )

        spec = copy.deepcopy(TRIAL_SPEC_OK)
        spec["cost_assumption"] = {
            "taker_bps": 1, "slippage_bps": 0, "funding": "settled_per_8h",
        }
        errors = validate_candidate_spec(spec)
        assert any("taker_bps" in e for e in errors)
        assert any("slippage_bps" in e for e in errors)

    def test_frozen_cost_assumption_passes(self):
        from quantbox.research.candidate_spec_v2 import (
            TRIAL_SPEC_OK,
            validate_candidate_spec,
        )

        assert validate_candidate_spec(copy.deepcopy(TRIAL_SPEC_OK)) == []


# ============================================================
# 跨批次重复防线（2026-08-16）：换皮 / 复活 / 未实现模板
# ============================================================


def _mk_spec(**over):
    from quantbox.research.candidate_spec_v2 import TRIAL_SPEC_OK

    spec = copy.deepcopy(TRIAL_SPEC_OK)
    entry_over = over.pop("entry_rule", None)
    spec.update(over)
    if entry_over:
        spec["entry_rule"] = {**spec["entry_rule"], **entry_over}
    return spec


class TestCrossBatchRepeatDefences:
    def test_same_params_new_window_is_a_forbidden_revival_when_prior_died(self):
        """已死参数邻域换个窗口再来 = 捞针，评估前打回（不计 N）。"""
        from quantbox.research.v2_trial_ledger import is_forbidden_revival

        dead = _mk_spec(spec_id="last_month_dead")
        retry = _mk_spec(
            spec_id="this_month_retry",
            backtest_window={"start": "2022-06-01", "end": "2025-06-30"},
        )
        hit, of = is_forbidden_revival(retry, [dead])
        assert hit and of == "last_month_dead"

    def test_revival_lock_ignores_survivors(self):
        """幸存者换窗口复测是正当稳健性检验，不受复活锁约束（仍计 N）。"""
        from quantbox.research.v2_trial_ledger import is_forbidden_revival

        retry = _mk_spec(backtest_window={"start": "2022-06-01", "end": "2025-06-30"})
        assert is_forbidden_revival(retry, [])[0] is False

    def test_revival_lock_lets_a_real_parameter_move_through(self):
        from quantbox.research.v2_trial_ledger import is_forbidden_revival

        dead = _mk_spec(spec_id="dead", entry_rule={"k_periods": 6})
        moved = _mk_spec(entry_rule={"k_periods": 18})   # 远超 ±10%
        assert is_forbidden_revival(moved, [dead])[0] is False

    def test_near_duplicate_still_requires_same_window(self):
        """两条防线分工：近重复看窗口，复活锁不看窗口。"""
        from quantbox.research.v2_trial_ledger import is_near_duplicate

        prior = _mk_spec(spec_id="prior")
        other_window = _mk_spec(
            backtest_window={"start": "2022-06-01", "end": "2025-06-30"}
        )
        assert is_near_duplicate(other_window, [prior])[0] is False
        assert is_near_duplicate(_mk_spec(), [prior])[0] is True

    def test_miner_blocks_revival_across_batches_without_burning_n(self, tmp_path):
        """端到端：上个月判死的规格，本月换窗口重提 -> forbidden_revival，N 不变。"""
        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch
        from quantbox.research.v2_trial_ledger import GlobalTrialLedger

        log_root = tmp_path / "miner_log"
        old = log_root / "batch_20260701T000000Z"
        (old / "specs").mkdir(parents=True)
        (old / "audits").mkdir(parents=True)
        dead = _mk_spec(spec_id="dead_001")
        (old / "specs" / "dead_001.json").write_text(
            json.dumps(dead, ensure_ascii=False), encoding="utf-8"
        )
        (old / "audits" / "dead_001.json").write_text(
            json.dumps({"blockers": ["edge_over_cost_below_3x(1.01)"]}),
            encoding="utf-8",
        )

        retry = _mk_spec(
            backtest_window={"start": "2022-06-01", "end": "2025-06-30"}
        )
        retry.pop("spec_id")
        retry.pop("created_at")
        cfg = MinerConfig(
            max_generations_per_batch=1, max_evaluations_per_batch=1,
            log_root=str(log_root), ledger_path=str(tmp_path / "ledger.json"),
        )
        report = run_batch(
            cfg, client=FakeMinerClient([json.dumps(retry, ensure_ascii=False)]),
        )
        assert report["counts"]["forbidden_revival"] == 1
        assert report["counts"]["evaluated"] == 0
        ledger = GlobalTrialLedger.load(tmp_path / "ledger.json")
        assert ledger.entries == [], "评估前打回不许碰 N"

    def test_tool_crash_does_not_revival_lock_the_direction(self, tmp_path):
        """崩溃过的规格**不**进复活锁已死集：那是引擎状态，不是门的判决（v2.16）。

        实测踩到过：批次 3 的「8 币 / 72h / 每边 1 腿」截面规格崩在
        `no settled events available for shuffle test`--门 7 当时**没有**篮子口径。
        补件后同规格在隔离环境重跑是通过门 7 的，而它却因为崩溃被永久锁进已死集，
        且那一格恰是唯一 edge/cost 到过 2.18 的方向。自己的缺件不能封杀方向。
        """
        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch

        log_root = tmp_path / "miner_log"
        old = log_root / "batch_20260701T000000Z"
        (old / "specs").mkdir(parents=True)
        (old / "audits").mkdir(parents=True)
        crashed = _mk_spec(spec_id="crashed_001")
        (old / "specs" / "crashed_001.json").write_text(
            json.dumps(crashed, ensure_ascii=False), encoding="utf-8"
        )
        (old / "audits" / "crashed_001.json").write_text(
            json.dumps({
                "blockers": ["execution_shell_error(ExecutionShellError)"],
                "error_detail": "no settled events available for shuffle test",
            }),
            encoding="utf-8",
        )

        retry = _mk_spec(backtest_window={"start": "2022-06-01", "end": "2025-06-30"})
        retry.pop("spec_id")
        retry.pop("created_at")
        cfg = MinerConfig(
            max_generations_per_batch=1, max_evaluations_per_batch=1,
            log_root=str(log_root), ledger_path=str(tmp_path / "ledger.json"),
        )
        client = FakeMinerClient([json.dumps(retry, ensure_ascii=False)])
        report = run_batch(
            cfg, client=client, evaluate_fn=lambda spec, **kw: {"blockers": []},
        )
        assert report["counts"]["forbidden_revival"] == 0
        assert report["counts"]["evaluated"] == 1, "补件后该方向必须能重新进评估"
        # 豁免必须**可见**，不能静默
        assert report["prior_crashed_specs_not_revival_locked"] == ["crashed_001"]
        # 崩溃的死因也不该注入给模型（那不是猎场给的信息，只是噪声）
        _system, user = client.calls[0]
        assert "crashed_001" not in user

    def test_mixed_blockers_still_count_as_a_real_death(self, tmp_path):
        """守卫：只要混有一条真门的 blocker，就是正常判死，不走崩溃豁免。"""
        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch

        log_root = tmp_path / "miner_log"
        old = log_root / "batch_20260701T000000Z"
        (old / "specs").mkdir(parents=True)
        (old / "audits").mkdir(parents=True)
        dead = _mk_spec(spec_id="dead_001")
        (old / "specs" / "dead_001.json").write_text(
            json.dumps(dead, ensure_ascii=False), encoding="utf-8"
        )
        (old / "audits" / "dead_001.json").write_text(
            json.dumps({"blockers": [
                "execution_shell_error(ExecutionShellError)",
                "SHUFFLE_EDGE_NOT_DISTINCTIVE",
            ]}),
            encoding="utf-8",
        )

        retry = _mk_spec(backtest_window={"start": "2022-06-01", "end": "2025-06-30"})
        retry.pop("spec_id")
        retry.pop("created_at")
        cfg = MinerConfig(
            max_generations_per_batch=1, max_evaluations_per_batch=1,
            log_root=str(log_root), ledger_path=str(tmp_path / "ledger.json"),
        )
        report = run_batch(
            cfg, client=FakeMinerClient([json.dumps(retry, ensure_ascii=False)]),
        )
        assert report["counts"]["forbidden_revival"] == 1
        assert report["prior_crashed_specs_not_revival_locked"] == []

    def test_prior_deaths_are_injected_without_performance_numbers(self, tmp_path):
        """跨批次死因注入：给参数邻域 + 死门名，不给任何绩效数字（§12 Q2 分级披露）。"""
        from quantbox.research.v2_miner import FakeMinerClient, MinerConfig, run_batch

        log_root = tmp_path / "miner_log"
        old = log_root / "batch_20260701T000000Z"
        (old / "specs").mkdir(parents=True)
        (old / "audits").mkdir(parents=True)
        dead = _mk_spec(spec_id="dead_001")
        (old / "specs" / "dead_001.json").write_text(
            json.dumps(dead, ensure_ascii=False), encoding="utf-8"
        )
        (old / "audits" / "dead_001.json").write_text(
            json.dumps({
                "blockers": ["SHUFFLE_EDGE_NOT_DISTINCTIVE"],
                "backtest_summary": {"avg_net_margin_ret": -0.0233},
            }),
            encoding="utf-8",
        )

        client = FakeMinerClient(['{"no_idea": true}'])
        cfg = MinerConfig(
            max_generations_per_batch=1, max_evaluations_per_batch=1,
            log_root=str(log_root), ledger_path=str(tmp_path / "ledger.json"),
        )
        run_batch(cfg, client=client)
        _system, user = client.calls[0]
        assert "已死 dead_001" in user
        assert "SHUFFLE_EDGE_NOT_DISTINCTIVE" in user
        assert "-0.0233" not in user, "死因记忆不得携带绩效数字"


class TestUnimplementedTemplateIsRejectedAtTheGate:
    def test_allowed_but_unimplemented_hunting_ground_is_refused(self):
        """数据上允许但引擎没模板 -> 拦在规格闸（不计 N），别拦在执行壳（计 N）。"""
        from quantbox.research.candidate_spec_v2 import (
            ALLOWED_HUNTING_GROUNDS,
            IMPLEMENTED_TEMPLATES,
            validate_candidate_spec,
        )

        # v2.15：`cross_sectional_structure` 已实现，样板换成
        # `price_momentum_low_priority`--它是**故意**保持「允许注册但无模板」的
        # 那一个（§17.4：22 个已死 swing 族与它几乎一对一，收益已知为零，
        # 允许注册只为正交性记账，规格闸拦住它不白烧 N）。
        assert "price_momentum_low_priority" in ALLOWED_HUNTING_GROUNDS
        assert "price_momentum_low_priority" not in IMPLEMENTED_TEMPLATES
        spec = _mk_spec(hunting_ground="price_momentum_low_priority")
        errors = validate_candidate_spec(spec)
        assert any("no signal template" in e for e in errors)

    def test_implemented_templates_match_the_execution_shell(self):
        """守卫：模板清单必须与执行壳的分支同步，否则又出现「白烧 N」的缺口。"""
        from pathlib import Path

        from quantbox.research.candidate_spec_v2 import IMPLEMENTED_TEMPLATES

        shell = Path("quantbox/research/v2_execution_shell.py").read_text(
            encoding="utf-8"
        )
        for ground in IMPLEMENTED_TEMPLATES:
            assert f'"{ground}"' in shell


class TestDeadMechanismsAreDisclosedToTheMiner:
    """v2.9：29 个 v1 已死机理进数据画像（只给机制名与结局，不给绩效数字）。"""

    def test_profile_carries_dead_mechanism_tags(self):
        from quantbox.research.v2_miner import (
            MinerConfig,
            build_data_profile,
            profile_to_prompt_text,
        )

        profile = build_data_profile(MinerConfig())
        tags = profile["v1_dead_mechanism_tags"]
        assert sum(len(v) for v in tags.values()) == 29
        text = profile_to_prompt_text(profile)
        assert "v1 已试过并判死" in text
        # 分级披露：机制名与家族标签可以给，绩效数字不许给
        for forbidden in ("sharpe", "total_net", "mean_net", "hit_rate"):
            assert forbidden not in text


class TestRequestHeaders:
    """请求头。2026-08-18 实测：不给 User-Agent 会被 Cloudflare 前置的网关按
    浏览器指纹拦死（HTTP 403 + `body=error code: 1010`），五次连续失败熔断整批
    ——本地 LM Studio 没有这一层，所以换云 API 才暴露。这条守卫防止它被清掉。
    """

    def _capture_headers(self, config):
        captured = {}

        class _Req:
            def __init__(self, url, data=None, headers=None, method=None):
                captured["headers"] = dict(headers or {})

        with mock.patch("urllib.request.Request", _Req), \
             mock.patch("urllib.request.urlopen", side_effect=OSError("stop")):
            with pytest.raises(m.MinerLLMError):
                m.OpenAICompatibleClient(config).generate("sys", "user")
        return captured["headers"]

    def test_user_agent_is_always_sent(self):
        headers = self._capture_headers(m.MinerConfig())
        assert headers.get("User-Agent"), "缺 User-Agent -> Cloudflare 1010"
        assert "urllib" not in headers["User-Agent"].lower()

    def test_user_agent_does_not_impersonate_a_browser(self):
        # 不伪装是有意的：端点侧看到的身份应与真实调用方一致
        ua = self._capture_headers(m.MinerConfig())["User-Agent"].lower()
        assert "quantbox" in ua
        for fake in ("mozilla", "chrome", "safari", "gecko"):
            assert fake not in ua

    def test_api_key_is_referenced_by_env_var_never_inlined(self, monkeypatch):
        monkeypatch.setenv("_QB_TEST_KEY", "sk-secret")
        headers = self._capture_headers(m.MinerConfig(api_key_env="_QB_TEST_KEY"))
        assert headers["Authorization"] == "Bearer sk-secret"
        # 未设环境变量时不发 Authorization（端点会返 401，错误体进制品）
        monkeypatch.delenv("_QB_TEST_KEY")
        assert "Authorization" not in self._capture_headers(
            m.MinerConfig(api_key_env="_QB_TEST_KEY")
        )


class TestApiKeyRotation:
    """备用 key：云网关按 key 计的时间窗配额用满时当场换一把继续。

    要害是**只在确认限流时换**——对 400/401/1010 这类真错误换 key 等于拿第二把
    把同一个 bug 再撞一次，还会把备用配额一起烧掉。
    """

    def _client(self, monkeypatch, statuses, bodies=None):
        """按给定的 HTTP 状态序列作答，记录每次用的 Authorization。

        用 monkeypatch 而不是 `with mock.patch(...)`——补丁必须活到
        `generate()` 被调用之后。
        """
        monkeypatch.setenv("_QB_KEY_A", "sk-a")
        monkeypatch.setenv("_QB_KEY_B", "sk-b")
        cfg = m.MinerConfig(
            api_key_env="_QB_KEY_A", api_key_env_fallbacks=("_QB_KEY_B",),
        )
        used: list[str | None] = []
        seq = {"i": 0}
        bodies = bodies or [""] * len(statuses)

        class _Req:
            def __init__(self, url, data=None, headers=None, method=None):
                used.append((headers or {}).get("Authorization"))

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self):
                return json.dumps({
                    "choices": [{"message": {"content": '{"ok": 1}'},
                                 "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                }).encode("utf-8")

        def _open(req, timeout=None):
            i = seq["i"]
            seq["i"] += 1
            status = statuses[i]
            if status == 200:
                return _Resp()
            raise urllib.error.HTTPError(
                "u", status, "err", {}, io.BytesIO(bodies[i].encode("utf-8"))
            )

        monkeypatch.setattr(urllib.request, "Request", _Req)
        monkeypatch.setattr(urllib.request, "urlopen", _open)
        return m.OpenAICompatibleClient(cfg), used

    def test_429_rotates_to_the_fallback_key_and_succeeds(self, monkeypatch):
        client, used = self._client(monkeypatch, [429, 200])
        text, usage = client.generate("sys", "user")
        assert json.loads(text) == {"ok": 1}
        assert used == ["Bearer sk-a", "Bearer sk-b"]
        assert usage["api_key_env"] == "_QB_KEY_B"
        assert usage["api_key_rotations"] == 1

    def test_rotation_sticks_so_the_exhausted_key_is_not_retried(self, monkeypatch):
        # 第 1 次 429 -> 换 B 成功；第 2 次调用必须直接用 B，不能再撞一次 A
        client, used = self._client(monkeypatch, [429, 200, 200])
        client.generate("sys", "user")
        _t, usage = client.generate("sys", "user")
        assert used == ["Bearer sk-a", "Bearer sk-b", "Bearer sk-b"]
        assert usage["api_key_rotations"] == 1  # 没有第二次轮换

    def test_non_rate_limit_errors_do_not_burn_the_fallback_key(self, monkeypatch):
        client, used = self._client(monkeypatch, [400, 200], bodies=["bad payload", ""])
        with pytest.raises(m.MinerLLMError) as err:
            client.generate("sys", "user")
        assert "bad payload" in str(err.value)
        assert used == ["Bearer sk-a"]   # 备用 key 一次都没被用

    def test_cloudflare_1010_is_not_treated_as_rate_limit(self, monkeypatch):
        # 403/1010 是浏览器指纹拦截，换 key 无用；误判会白烧备用配额
        client, used = self._client(
            monkeypatch, [403, 200], bodies=["error code: 1010", ""]
        )
        with pytest.raises(m.MinerLLMError):
            client.generate("sys", "user")
        assert used == ["Bearer sk-a"]

    def test_403_that_says_quota_is_treated_as_rate_limit(self, monkeypatch):
        client, used = self._client(
            monkeypatch, [403, 200], bodies=["usage limit reached, try again in 2h", ""]
        )
        client.generate("sys", "user")
        assert used == ["Bearer sk-a", "Bearer sk-b"]

    def test_all_keys_rate_limited_raises_with_the_whole_chain(self, monkeypatch):
        client, used = self._client(monkeypatch, [429, 429])
        with pytest.raises(m.MinerLLMError) as err:
            client.generate("sys", "user")
        msg = str(err.value)
        assert "_QB_KEY_A:429" in msg and "_QB_KEY_B:429" in msg
        assert used == ["Bearer sk-a", "Bearer sk-b"]

    def test_rate_limited_signal_never_escapes_the_client(self):
        # _RateLimited 不继承 MinerLLMError，且不得逃出 generate()
        assert not issubclass(m._RateLimited, m.MinerLLMError)

    def test_key_chain_and_rotations_are_recorded_in_the_batch_report(self, tmp_path):
        _write_constitution(tmp_path)
        cfg = _cfg(
            tmp_path, api_key_env="_QB_KEY_A", api_key_env_fallbacks=("_QB_KEY_B",),
        )
        report = m.run_batch(
            cfg, client=m.FakeMinerClient(['{"no_idea": true}']),
            evaluate_fn=lambda *a, **k: {"blockers": []}, dry_run=True,
        )
        gen = report["generator"]
        assert gen["api_key_env_chain"] == ["_QB_KEY_A", "_QB_KEY_B"]
        assert gen["api_key_rotations"] == 0
        # 环境变量名可以进制品，key 不行——这条守卫防止将来有人把值写进来
        assert "sk-" not in json.dumps(gen)


class TestAssistantPrefill:
    """assistant 预填是 qwen3.8-27b 唯一可用的关思考链手段（2026-08-16 实测）。

    2026-08-18 补：对 `deepseek-v4-flash`（云 API）预填**反而有害**——实测同一
    任务下预填把 reasoning_tokens 从 24 推到 104，且模型自己会回显 `{`。
    所以该模型下 `prefill_json=false`。
    """

    def _capture_payload(self, config):
        captured = {}

        class _Req:
            def __init__(self, url, data=None, headers=None, method=None):
                captured["payload"] = json.loads(data.decode("utf-8"))

        with mock.patch("urllib.request.Request", _Req), \
             mock.patch("urllib.request.urlopen", side_effect=OSError("stop")):
            client = m.OpenAICompatibleClient(config)
            with pytest.raises(m.MinerLLMError):
                client.generate("sys", "user")
        return captured["payload"]

    def test_prefill_appends_an_open_brace_assistant_turn(self):
        payload = self._capture_payload(m.MinerConfig(prefill_json=True))
        assert [msg["role"] for msg in payload["messages"]] == [
            "system", "user", "assistant",
        ]
        assert payload["messages"][-1]["content"] == "{"

    def test_prefill_can_be_switched_off(self):
        payload = self._capture_payload(m.MinerConfig(prefill_json=False))
        assert [msg["role"] for msg in payload["messages"]] == ["system", "user"]

    def _generate_with_content(self, config, content):
        body = json.dumps({
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20},
        }).encode("utf-8")

        class _Resp:
            def __enter__(self_inner):
                return self_inner

            def __exit__(self_inner, *_a):
                return False

            def read(self_inner):
                return body

        with mock.patch("urllib.request.Request", lambda *a, **k: None), \
             mock.patch("urllib.request.urlopen", return_value=_Resp()):
            return m.OpenAICompatibleClient(config).generate("sys", "user")[0]

    def test_missing_open_brace_is_restored(self):
        text = self._generate_with_content(
            m.MinerConfig(prefill_json=True), '"hunting_ground": "x"}'
        )
        assert text.startswith("{")
        assert json.loads(text) == {"hunting_ground": "x"}

    def test_model_echoing_the_brace_is_not_double_prefixed(self):
        text = self._generate_with_content(
            m.MinerConfig(prefill_json=True), '{"hunting_ground": "x"}'
        )
        assert text.count("{") == 1
        assert json.loads(text) == {"hunting_ground": "x"}

    def test_prefill_mode_is_recorded_in_the_batch_report(self):
        report = m.run_batch(
            m.MinerConfig(
                prefill_json=True,
                max_generations_per_batch=1, max_evaluations_per_batch=1,
            ),
            client=m.FakeMinerClient(['{"no_idea": true}']),
            dry_run=True,
        )
        assert report["generator"]["prefill_json"] is True

    def test_task_text_tells_the_model_about_the_prefill(self):
        client = m.FakeMinerClient(['{"no_idea": true}'])
        m.run_batch(
            m.MinerConfig(
                prefill_json=True,
                max_generations_per_batch=1, max_evaluations_per_batch=1,
            ),
            client=client, dry_run=True,
        )
        _system, user = client.calls[0]
        assert "已被预填" in user

    def test_task_text_omits_the_prefill_hint_when_disabled(self):
        client = m.FakeMinerClient(['{"no_idea": true}'])
        m.run_batch(
            m.MinerConfig(
                prefill_json=False,
                max_generations_per_batch=1, max_evaluations_per_batch=1,
            ),
            client=client, dry_run=True,
        )
        _system, user = client.calls[0]
        assert "已被预填" not in user


class TestConstitutionHashIsCheckoutStable:
    """宪章哈希进了每份批次报告，必须跨 checkout 可比（行尾无关）。

    背景（2026-08-16，另一会话发现）：仓库 `core.autocrlf=true`，宪章一旦提交
    并在别的机器 checkout，工作区会变 CRLF（6569 B -> 6685 B，字节哈希
    dc04df2b -> a4a77f6b）。救了证据链的是**代码用文本模式读**（通用换行把
    CRLF 归一化回 LF），所以 `generator.constitution_sha256` 不变。

    这条性质必须被测试钉住--否则哪天有人把 `read_text` 改成 `read_bytes()`
    （看着像无害的"优化"），批次报告里的哈希就会随 checkout 的机器而变，
    而且是静默变化：报告照样生成，只是不同机器上跑同一版宪章会得到不同指纹。
    """

    def test_recorded_hash_is_crlf_insensitive(self, tmp_path):
        from pathlib import Path

        source = Path("configs/miner_constitution.md").read_bytes()
        lf_file = tmp_path / "lf.md"
        crlf_file = tmp_path / "crlf.md"
        lf_file.write_bytes(source.replace(b"\r\n", b"\n"))
        crlf_file.write_bytes(source.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
        assert crlf_file.stat().st_size > lf_file.stat().st_size  # 真的不同字节

        def recorded_hash(path):
            # 与 run_batch 完全同一条读取路径（文本模式）
            return hashlib.sha256(
                path.read_text(encoding="utf-8").encode("utf-8")
            ).hexdigest()

        assert recorded_hash(lf_file) == recorded_hash(crlf_file)

    def test_batch_report_hash_matches_the_text_mode_hash_of_the_file(self):
        from pathlib import Path

        report = m.run_batch(
            m.MinerConfig(max_generations_per_batch=1, max_evaluations_per_batch=1),
            client=m.FakeMinerClient(['{"no_idea": true}']),
            dry_run=True,
        )
        expected = hashlib.sha256(
            Path("configs/miner_constitution.md").read_text(encoding="utf-8")
            .encode("utf-8")
        ).hexdigest()
        assert report["generator"]["constitution_sha256"] == expected

    def test_gitattributes_pins_the_constitution_line_endings(self):
        """`.gitattributes` 必须钉住宪章行尾--否则文件层面的哈希核对会假报警。"""
        from pathlib import Path

        attrs = Path(".gitattributes").read_text(encoding="utf-8")
        assert "configs/miner_constitution.md text eol=lf" in attrs
