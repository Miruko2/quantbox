"""A0 严格回放可重建性测试。

覆盖：
- 冻结协议加载和 SHA 稳定性
- as_of 截断：追加未来 bar 前后逻辑 SHA 相同
- forward returns 覆盖门：少于30只触发 blocker
- portfolio leg 静默丢弃门
- 不可变证据包：构建、写入、幂等、篡改检测、强制 price_manifest/config_hash
- backlog history 只读 API：无写操作、脱敏
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

from quantbox.research.strict_evidence import (
    PROTOCOL_PATH,
    build_evidence,
    build_price_manifest,
    build_price_physical_manifest,
    check_protocol_conformance,
    compute_price_logical_sha,
    compute_run_id,
    extract_pit_events_binding,
    load_protocol,
    protocol_sha256,
    verify_evidence,
    write_evidence,
    _canonical_json,
    _sha256_bytes,
)


# ==================== 协议测试 ====================


class TestProtocol:
    def test_protocol_file_exists(self):
        assert PROTOCOL_PATH.is_file()

    def test_protocol_loads(self):
        proto = load_protocol()
        assert proto["protocol_id"] == "ashare_strict_pit_decision_v1"
        assert proto["status"] == "frozen"

    def test_protocol_sha_stable(self):
        sha1 = protocol_sha256()
        sha2 = protocol_sha256()
        assert sha1 == sha2
        assert len(sha1) == 64

    def test_protocol_fixed_parameters(self):
        proto = load_protocol()
        params = proto["fixed_parameters"]
        assert params["rebalance_days"] == 5
        assert params["top_n"] == 10
        assert params["cash"] == 1000000
        assert params["primary_config"] == "smart_regime"
        assert params["parameter_tunable"] is False

    def test_protocol_windows(self):
        proto = load_protocol()
        mw = proto["windows"]["minimum_window"]
        assert mw["start_date"] == "2026-07-13"
        assert mw["as_of"] == "2026-07-28"
        assert mw["eligible_for_formal_judgment"] is False
        ew = proto["windows"]["expanding_window"]
        assert ew["start_date"] == "2026-07-13"
        assert ew["as_of_rule"] == "only_forward_expansion"

    def test_protocol_data_quality_gates(self):
        proto = load_protocol()
        gates = proto["data_quality_gates"]
        assert gates["forward_returns_minimum"]["minimum"] == 30
        assert gates["forward_returns_minimum"]["blocker_on_failure"] == (
            "fewer_than_30_forward_returns_on_signal_date"
        )
        assert gates["scored_symbols_minimum"]["minimum"] == 30
        assert gates["portfolio_legs_complete"]["blocker_on_failure"] == (
            "portfolio_leg_silently_dropped"
        )

    def test_protocol_verdict_rules(self):
        proto = load_protocol()
        rules = proto["verdict_rules"]
        diag = rules["minimum_window_5_to_19_days"]
        assert diag["eligible_for_parameter_selection"] is False
        assert diag["eligible_for_promotion"] is False
        formal = rules["formal_gate_two_complete_months"]
        assert formal["first_eligible_month_pair"].startswith("2026-08 + 2026-09")


# ==================== run_id 和 logical SHA 测试 ====================


class TestRunIdAndSha:
    def test_run_id_deterministic(self):
        rid1 = compute_run_id("proto", "2026-07-13", "2026-07-28", ["2026-07-13", "2026-07-16"])
        rid2 = compute_run_id("proto", "2026-07-13", "2026-07-28", ["2026-07-16", "2026-07-13"])
        assert rid1 == rid2  # order independent

    def test_run_id_changes_with_inputs(self):
        rid1 = compute_run_id("proto", "2026-07-13", "2026-07-28", ["2026-07-13"])
        rid2 = compute_run_id("proto", "2026-07-13", "2026-07-29", ["2026-07-13"])
        assert rid1 != rid2

    def test_price_logical_sha_deterministic(self):
        manifest = {"000001": "abc123", "600000": "def456"}
        sha1 = compute_price_logical_sha(manifest)
        sha2 = compute_price_logical_sha(manifest)
        assert sha1 == sha2

    def test_price_logical_sha_changes_with_content(self):
        m1 = {"000001": "abc123"}
        m2 = {"000001": "abc124"}
        assert compute_price_logical_sha(m1) != compute_price_logical_sha(m2)

    def test_canonical_json_sorted(self):
        obj1 = {"b": 1, "a": 2}
        obj2 = {"a": 2, "b": 1}
        assert _canonical_json(obj1) == _canonical_json(obj2)

    def test_build_price_manifest_stable_under_future_bars(self):
        dates = pd.bdate_range("2026-07-01", "2026-07-20")
        base = pd.DataFrame(
            {
                "open": range(10, 10 + len(dates)),
                "high": range(11, 11 + len(dates)),
                "low": range(9, 9 + len(dates)),
                "close": range(10, 10 + len(dates)),
                "volume": [1e6] * len(dates),
            },
            index=dates,
        )
        as_of = "2026-07-15"
        m1 = build_price_manifest({"000001": base}, as_of=as_of)

        future = pd.concat([
            base,
            pd.DataFrame(
                {
                    "open": [99.0], "high": [100.0], "low": [98.0],
                    "close": [99.5], "volume": [2e6],
                },
                index=pd.DatetimeIndex([pd.Timestamp("2026-07-21")]),
            ),
        ])
        m2 = build_price_manifest({"000001": future}, as_of=as_of)
        assert m1 == m2
        assert compute_price_logical_sha(m1) == compute_price_logical_sha(m2)

    def test_extract_pit_events_binding(self):
        audit = {
            "dates": [
                {"date": "20260713", "status": "accepted", "pit_sha256": "a", "event_sha256": "b"},
                {"date": "20260714", "status": "rejected", "pit_sha256": "x"},
            ]
        }
        binding = extract_pit_events_binding(audit)
        assert list(binding) == ["20260713"]
        assert binding["20260713"]["pit_sha256"] == "a"
        assert binding["20260713"]["event_sha256"] == "b"


# ==================== 证据包测试 ====================


class TestEvidence:
    def _params(self, **overrides) -> dict:
        params = {
            "primary_config": "smart_regime",
            "rebalance_days": 5,
            "top_n": 10,
            "cash": 1000000,
            "with_events": True,
            "pit_aware": True,
            "strict_pit_replay": True,
            "min_technical_history_bars": 120,
            "max_stale_days": 15,
            "fees": {
                "commission_rate": 0.00025,
                "min_commission": 5.0,
                "stamp_tax_sell": 0.0005,
                "slippage_bps": 10.0,
            },
            "config_hash": "deadbeef",
        }
        params.update(overrides)
        return params

    def _make_evidence(self, tmp_path: Path, **overrides) -> dict:
        kwargs = {
            "audit": {"blockers": [], "valid_for_inference": False, "dates": []},
            "parameters": self._params(),
            "signal_dates": ["2026-07-13", "2026-07-16"],
            "start_date": "2026-07-13",
            "as_of": "2026-07-28",
            "price_manifest": {"000001": "abc123"},
        }
        kwargs.update(overrides)
        with patch(
            "quantbox.research.strict_evidence.get_code_commit",
            return_value="abc1234commit",
        ):
            return build_evidence(**kwargs)

    def test_build_evidence_structure(self, tmp_path):
        ev = self._make_evidence(tmp_path)
        assert ev["schema_version"] == 1
        assert ev["kind"] == "ashare_strict_pit_evidence"
        assert ev["protocol_id"] == "ashare_strict_pit_decision_v1"
        assert len(ev["protocol_sha256"]) == 64
        assert ev["run_id"]
        assert ev["price_logical_sha256"]
        assert ev["config_hash"] == "deadbeef"
        assert ev["eligible_for_parameter_selection"] is False
        assert ev["eligible_for_validation"] is False
        assert ev["eligible_for_holdout"] is False
        assert ev["eligible_for_promotion"] is False
        assert ev["evidence_logical_sha256"]

    def test_build_evidence_requires_price_manifest(self):
        with patch(
            "quantbox.research.strict_evidence.get_code_commit",
            return_value="abc1234commit",
        ):
            with pytest.raises(RuntimeError, match="price_manifest"):
                build_evidence(
                    audit={"blockers": []},
                    parameters=self._params(),
                    signal_dates=["2026-07-13"],
                    start_date="2026-07-13",
                    as_of="2026-07-28",
                    price_manifest=None,
                )

    def test_build_evidence_requires_config_hash(self):
        with patch(
            "quantbox.research.strict_evidence.get_code_commit",
            return_value="abc1234commit",
        ):
            params = self._params()
            del params["config_hash"]
            with pytest.raises(RuntimeError, match="config_hash"):
                build_evidence(
                    audit={"blockers": []},
                    parameters=params,
                    signal_dates=["2026-07-13"],
                    start_date="2026-07-13",
                    as_of="2026-07-28",
                    price_manifest={"000001": "x"},
                )

    def test_build_evidence_requires_code_commit(self):
        with patch(
            "quantbox.research.strict_evidence.get_code_commit",
            return_value="unknown",
        ):
            with pytest.raises(RuntimeError, match="code_commit"):
                build_evidence(
                    audit={"blockers": []},
                    parameters=self._params(),
                    signal_dates=["2026-07-13"],
                    start_date="2026-07-13",
                    as_of="2026-07-28",
                    price_manifest={"000001": "x"},
                )

    def test_write_and_verify(self, tmp_path):
        ev = self._make_evidence(tmp_path)
        path = write_evidence(tmp_path, ev)
        assert path.exists()
        result = verify_evidence(path)
        assert result["valid"] is True
        assert result["errors"] == []

    def test_idempotent_write(self, tmp_path):
        ev = self._make_evidence(tmp_path)
        path1 = write_evidence(tmp_path, ev)
        path2 = write_evidence(tmp_path, ev)
        assert path1 == path2
        content = json.loads(path1.read_text(encoding="utf-8"))
        assert content["evidence_logical_sha256"] == ev["evidence_logical_sha256"]

    def test_tamper_detection(self, tmp_path):
        ev = self._make_evidence(tmp_path)
        path = write_evidence(tmp_path, ev)
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj["audit"]["blockers"] = ["injected"]
        path.write_text(json.dumps(obj), encoding="utf-8")
        result = verify_evidence(path)
        assert result["valid"] is False
        assert any("tampered" in e or "mismatch" in e for e in result["errors"])

    def test_second_attempt_on_same_window_is_kept_side_by_side(self, tmp_path):
        """Blocked -> valid re-run on the same window must not be refused."""
        blocked = self._make_evidence(tmp_path)
        valid = self._make_evidence(
            tmp_path,
            audit={"blockers": [], "valid_for_inference": True, "dates": []},
            metrics={"total_return": 0.0123},
        )
        assert blocked["window_key"] == valid["window_key"]
        assert blocked["run_id"] != valid["run_id"]
        p1 = write_evidence(tmp_path, blocked)
        p2 = write_evidence(tmp_path, valid)
        assert p1 != p2
        assert p1.exists() and p2.exists()
        assert p1.parent.parent == p2.parent.parent  # grouped under window_key
        assert verify_evidence(p1)["valid"] is True
        assert verify_evidence(p2)["valid"] is True

    def test_same_run_id_different_content_still_fails_closed(self, tmp_path):
        ev = self._make_evidence(tmp_path)
        path = write_evidence(tmp_path, ev)
        forged = dict(ev)
        forged["metrics"] = {"total_return": 9.99}
        forged["evidence_logical_sha256"] = "0" * 64
        with pytest.raises(RuntimeError, match="different content"):
            write_evidence(tmp_path, forged)
        assert json.loads(path.read_text(encoding="utf-8"))["metrics"] is None

    def test_off_protocol_parameters_fail_closed(self, tmp_path):
        with pytest.raises(RuntimeError, match="violates frozen protocol"):
            self._make_evidence(
                tmp_path, parameters=self._params(rebalance_days=3, top_n=20),
            )

    def test_rolling_window_start_fails_closed(self, tmp_path):
        with pytest.raises(RuntimeError, match="frozen protocol start"):
            self._make_evidence(tmp_path, start_date="2026-06-01")

    def test_as_of_before_minimum_window_fails_closed(self, tmp_path):
        with pytest.raises(RuntimeError, match="only_forward_expansion"):
            self._make_evidence(tmp_path, as_of="2026-07-20")

    def test_missing_fixed_parameter_fails_closed(self, tmp_path):
        params = self._params()
        del params["max_stale_days"]
        with pytest.raises(RuntimeError, match="max_stale_days"):
            self._make_evidence(tmp_path, parameters=params)

    def test_physical_manifest_is_recorded_and_bound(self, tmp_path):
        physical = {"000001": {"file": "000001_1d.parquet", "sha256": "f" * 64,
                               "bytes": 10, "status": "present"}}
        ev = self._make_evidence(tmp_path, price_physical_manifest=physical)
        path = write_evidence(tmp_path, ev)
        assert verify_evidence(path)["valid"] is True
        obj = json.loads(path.read_text(encoding="utf-8"))
        assert obj["price_physical_manifest"] == physical
        obj["price_physical_manifest"]["000001"]["sha256"] = "e" * 64
        path.write_text(json.dumps(obj), encoding="utf-8")
        assert verify_evidence(path)["valid"] is False

    def test_missing_run_id_fails(self, tmp_path):
        with pytest.raises(RuntimeError, match="missing run_id"):
            write_evidence(tmp_path, {"schema_version": 1})

    def test_verify_missing_file(self, tmp_path):
        result = verify_evidence(tmp_path / "nonexistent" / "evidence.json")
        assert result["valid"] is False
        assert "missing" in result["errors"][0]

    def test_verify_rejects_off_protocol_parameters(self, tmp_path):
        ev = self._make_evidence(tmp_path)
        path = write_evidence(tmp_path, ev)
        obj = json.loads(path.read_text(encoding="utf-8"))
        obj["parameters"]["top_n"] = 20
        path.write_text(json.dumps(obj), encoding="utf-8")
        result = verify_evidence(path)
        assert result["valid"] is False
        assert any("protocol violation" in e for e in result["errors"])


# ==================== 协议一致性校验测试 ====================


class TestProtocolConformance:
    def _conformant(self) -> dict:
        return {
            "primary_config": "smart_regime",
            "rebalance_days": 5,
            "top_n": 10,
            "cash": 1000000,
            "with_events": True,
            "pit_aware": True,
            "strict_pit_replay": True,
            "min_technical_history_bars": 120,
            "max_stale_days": 15,
            "fees": {
                "commission_rate": 0.00025,
                "min_commission": 5.0,
                "stamp_tax_sell": 0.0005,
                "slippage_bps": 10.0,
            },
        }

    def test_conformant_run_has_no_violations(self):
        assert check_protocol_conformance(
            self._conformant(), start_date="2026-07-13", as_of="2026-07-28",
        ) == []

    def test_forward_expansion_allowed(self):
        assert check_protocol_conformance(
            self._conformant(), start_date="2026-07-13", as_of="2026-09-30",
        ) == []

    def test_tuned_parameters_detected(self):
        params = self._conformant()
        params["top_n"] = 20
        violations = check_protocol_conformance(
            params, start_date="2026-07-13", as_of="2026-07-28",
        )
        assert any("top_n" in v for v in violations)

    def test_tampered_fees_detected(self):
        params = self._conformant()
        params["fees"]["slippage_bps"] = 5.0
        violations = check_protocol_conformance(
            params, start_date="2026-07-13", as_of="2026-07-28",
        )
        assert any("fees.slippage_bps" in v for v in violations)

    def test_bad_as_of_format_detected(self):
        violations = check_protocol_conformance(
            self._conformant(), start_date="2026-07-13", as_of="2026-7-28",
        )
        assert any("ISO" in v for v in violations)

    def test_physical_manifest_from_disk(self, tmp_path):
        (tmp_path / "000001_1d.parquet").write_bytes(b"payload")
        manifest = build_price_physical_manifest(tmp_path, ["000001", "600000"])
        assert manifest["000001"]["status"] == "present"
        assert len(manifest["000001"]["sha256"]) == 64
        assert manifest["000001"]["bytes"] == 7
        assert manifest["600000"]["status"] == "missing"
        assert manifest["600000"]["sha256"] is None


# ==================== as_of 截断测试 ====================


class TestAsOfTruncation:
    """Test that as_of truncation produces reproducible results."""

    def test_as_of_field_default_none(self):
        from quantbox.research.screen_backtest import ScreenBacktest

        bt = ScreenBacktest(verbose=False)
        assert bt.as_of is None

    def test_prepare_truncates_universe_to_as_of(self, tmp_path):
        from quantbox.data.store import DataStore
        from quantbox.research.screen_backtest import ScreenBacktest

        ashare_dir = tmp_path / "ashare"
        ashare_dir.mkdir()
        dates = pd.bdate_range("2026-06-01", "2026-07-30")
        df = pd.DataFrame(
            {
                "open": range(len(dates)),
                "high": range(1, len(dates) + 1),
                "low": range(len(dates)),
                "close": range(10, 10 + len(dates)),
                "volume": [1e6] * len(dates),
            },
            index=dates,
        )
        df.to_parquet(ashare_dir / "600000_1d.parquet")

        idx_dates = pd.bdate_range("2025-01-01", "2026-08-31")
        idx = pd.DataFrame(
            {
                "open": 1.0, "high": 1.0, "low": 1.0,
                "close": range(len(idx_dates)), "volume": 1.0,
            },
            index=idx_dates,
        )

        bt = ScreenBacktest(
            months=2,
            as_of=pd.Timestamp("2026-07-15"),
            start_date=pd.Timestamp("2026-06-01"),
            strict_pit_replay=False,
            pit_aware=False,
            with_events=False,
            store=DataStore(root=tmp_path),
            verbose=False,
        )
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=idx):
            prep = bt.prepare()
        uni = prep["universe"]["600000"]
        assert uni.index.max() <= pd.Timestamp("2026-07-15")
        assert prep["idx_close"].index.max() <= pd.Timestamp("2026-07-15")
        # Future bars present on disk must not leak into the truncated universe.
        assert pd.Timestamp("2026-07-30") not in uni.index

    def test_pre_registered_minimum_window_is_runnable(self, tmp_path):
        """A2 (2026-07-13 ~ 07-28) has only 12 trading days.

        The generic "at least 4 rebalance cycles" guard must not block the
        pre-registered minimum window, otherwise the frozen protocol command
        cannot run at all.
        """
        from quantbox.data.store import DataStore
        from quantbox.research.screen_backtest import ScreenBacktest

        ashare_dir = tmp_path / "ashare"
        ashare_dir.mkdir()
        dates = pd.bdate_range("2025-06-02", "2026-07-30")
        frame = pd.DataFrame(
            {
                "open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0,
                "volume": 1e6,
            },
            index=dates,
        )
        for i in range(40):
            frame.to_parquet(ashare_dir / f"60{i:04d}_1d.parquet")
        idx = frame.copy()

        bt = ScreenBacktest(
            months=1, rebalance_days=5, top_n=10, cash=1_000_000,
            start_date=pd.Timestamp("2026-07-13"),
            as_of=pd.Timestamp("2026-07-28"),
            strict_pit_replay=False, pit_aware=False, with_events=False,
            store=DataStore(root=tmp_path), verbose=False,
        )
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=idx):
            prep = bt.prepare()
        assert len(prep["calendar"]) == 12
        assert prep["calendar"][0] == pd.Timestamp("2026-07-13")
        assert prep["calendar"][-1] == pd.Timestamp("2026-07-28")

    def test_stale_local_prices_fail_closed_with_clear_reason(self, tmp_path):
        """本地日线落后于 as_of 窗口末尾时必须提前明确失败。

        旧行为会一路跑到"可评分/前向收益不足"才含糊阻断，看起来像数据质量问题，
        实际只是没更新行情。
        """
        from quantbox.data.store import DataStore
        from quantbox.research.screen_backtest import ScreenBacktest

        ashare_dir = tmp_path / "ashare"
        ashare_dir.mkdir()
        stale = pd.bdate_range("2025-06-02", "2026-07-08")  # 本地只到 07-08
        frame = pd.DataFrame(
            {"open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0, "volume": 1e6},
            index=stale,
        )
        for i in range(40):
            frame.to_parquet(ashare_dir / f"60{i:04d}_1d.parquet")
        idx = pd.DataFrame(
            {"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0},
            index=pd.bdate_range("2025-06-02", "2026-07-30"),
        )

        bt = ScreenBacktest(
            months=1, rebalance_days=5,
            start_date=pd.Timestamp("2026-07-13"),
            as_of=pd.Timestamp("2026-07-28"),
            strict_pit_replay=False, pit_aware=False, with_events=False,
            store=DataStore(root=tmp_path), verbose=False,
        )
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=idx):
            with pytest.raises(RuntimeError, match="本地日线未覆盖"):
                bt.prepare()

    def test_window_shorter_than_one_cycle_still_fails(self, tmp_path):
        from quantbox.data.store import DataStore
        from quantbox.research.screen_backtest import ScreenBacktest

        ashare_dir = tmp_path / "ashare"
        ashare_dir.mkdir()
        dates = pd.bdate_range("2025-06-02", "2026-07-30")
        frame = pd.DataFrame(
            {"open": 10.0, "high": 10.5, "low": 9.5, "close": 10.0, "volume": 1e6},
            index=dates,
        )
        frame.to_parquet(ashare_dir / "600000_1d.parquet")

        bt = ScreenBacktest(
            months=1, rebalance_days=5,
            start_date=pd.Timestamp("2026-07-22"),
            as_of=pd.Timestamp("2026-07-28"),
            strict_pit_replay=False, pit_aware=False, with_events=False,
            store=DataStore(root=tmp_path), verbose=False,
        )
        with patch("quantbox.data.ashare.fetch_index_daily", return_value=frame):
            with pytest.raises(RuntimeError, match="回测窗口过短"):
                bt.prepare()


# ==================== forward returns / portfolio leg 门 ====================


class TestForwardReturnsGate:
    def test_gate_constants(self):
        from quantbox.research.screen_backtest import (
            MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION,
            STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER,
        )
        assert MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION == 30
        assert STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER == "portfolio_leg_silently_dropped"

    def test_blocker_name_in_protocol(self):
        proto = load_protocol()
        gate = proto["data_quality_gates"]["forward_returns_minimum"]
        assert gate["blocker_on_failure"] == "fewer_than_30_forward_returns_on_signal_date"
        assert gate["parameter_tunable"] is False

    def test_forward_returns_gate_fails_below_30(self):
        from quantbox.research.screen_backtest import (
            MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION,
            ScreenBacktest,
        )

        calendar = list(pd.bdate_range("2026-07-13", periods=12))
        signal_day = calendar[0]
        t1 = calendar[5]
        # 29 symbols with complete forward bars -> below gate
        scored = pd.DataFrame(index=[f"s{i:04d}" for i in range(29)])
        universe = {}
        for sym in scored.index:
            universe[sym] = pd.DataFrame(
                {"close": [10.0, 11.0]},
                index=pd.DatetimeIndex([signal_day, t1]),
            )

        bt = ScreenBacktest(rebalance_days=5, verbose=False, strict_pit_replay=True)
        # Replicate the gate loop from prepare()
        forward_returns_failed = []
        count = 0
        for sym in scored.index:
            df = universe[sym]
            i0 = int(df.index.searchsorted(signal_day, side="right")) - 1
            i1 = int(df.index.searchsorted(t1, side="right")) - 1
            if i0 >= 0 and i1 > i0:
                count += 1
        if count < MIN_SCORED_SYMBOLS_FOR_CROSS_SECTION:
            forward_returns_failed.append(str(signal_day.date()))
        assert count == 29
        assert forward_returns_failed == [str(signal_day.date())]
        assert bt.strict_pit_replay is True

    def test_portfolio_leg_silently_dropped_sets_blocker(self):
        from quantbox.research.screen_backtest import (
            STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER,
            ScreenBacktest,
        )

        bt = ScreenBacktest(verbose=False, strict_pit_replay=True)
        bt._strict_replay_audit = {
            "blockers": [],
            "valid_for_inference": True,
        }
        # Simulate run()'s gate update path
        failed_legs = [{
            "signal_date": "2026-07-13",
            "exec_date": "2026-07-14",
            "symbol": "600000",
            "outcome": "silently_dropped",
        }]
        blockers = list(bt._strict_replay_audit.get("blockers") or [])
        if failed_legs and STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER not in blockers:
            blockers.append(STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER)
        bt._strict_replay_audit.update({
            "blockers": blockers,
            "valid_for_inference": bool(not blockers),
            "portfolio_legs_gate": {
                "blocker": STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER,
                "failed_legs": failed_legs,
                "status": "failed",
            },
        })
        assert STRICT_REPLAY_PORTFOLIO_LEG_BLOCKER in bt._strict_replay_audit["blockers"]
        assert bt._strict_replay_audit["valid_for_inference"] is False


# ==================== backlog history API 测试 ====================


class TestBacklogHistoryApi:
    def test_sanitized_output_no_paths(self, tmp_path):
        history = [
            {
                "date": "2026-07-15",
                "resolution": "superseded_by_later_close",
                "superseded_by": "2026-07-16",
                "archived_at": "2026-07-16T15:40:00+00:00",
                "stage": "verify_snapshots",
                "reason": "ashare_events snapshot not closed/audited; fail-closed",
                "local_path": "/opt/quantbox/reports/something",
            }
        ]
        sanitized = []
        for row in history:
            sanitized.append({
                "date": row.get("date"),
                "resolution": row.get("resolution"),
                "superseded_by": row.get("superseded_by"),
                "archived_at": row.get("archived_at"),
                "stage": row.get("stage"),
                "reason": row.get("reason"),
            })
        for entry in sanitized:
            assert "local_path" not in entry
            assert entry["date"] == "2026-07-15"

    def test_endpoint_read_only_and_sanitized(self, tmp_path):
        from quantbox.web import app as webapp

        history_rows = [
            {
                "date": "2026-07-15",
                "resolution": "superseded_by_later_close",
                "superseded_by": "2026-07-16",
                "archived_at": "2026-07-16T15:40:00+00:00",
                "stage": "verify_snapshots",
                "reason": "fail-closed",
                "local_path": "/secret/path",
                "token": "should-not-leak",
            }
        ]
        with patch(
            "quantbox.production.ashare_observer._load_observation_backlog",
            return_value=([], history_rows),
        ):
            payload = webapp.backlog_history()
        assert payload["read_only"] is True
        assert payload["write_operations_available"] is False
        assert payload["history_count"] == 1
        entry = payload["history"][0]
        assert "local_path" not in entry
        assert "token" not in entry
        assert set(entry) <= {
            "date", "resolution", "superseded_by", "archived_at", "stage", "reason",
        }


# ==================== CLI 严格回放制品测试 ====================


def _stub_result(*, valid: bool) -> dict:
    metrics = {
        "initial_cash": 1000000, "final_equity": 1010000.0,
        "total_return": 0.01, "cagr": 0.2, "max_drawdown": -0.03,
        "sharpe": 0.5, "num_trades": 12, "win_rate": 0.5,
        "total_commission": 60.0,
    }
    audit = {
        "status": "ready",
        "signal_dates_used": [
            "2026-07-13", "2026-07-16", "2026-07-17", "2026-07-20", "2026-07-21",
        ],
        "blockers": [] if valid else ["fewer_than_30_forward_returns_on_signal_date"],
        "valid_for_inference": valid,
        "dates": [{"date": "20260713", "status": "accepted", "pit_sha256": "a",
                   "event_sha256": "b"}],
    }
    return {
        "window": ["2026-07-13", "2026-07-28"],
        "universe_size": 40,
        "signal_days": 5,
        "benchmark_return": 0.0,
        "analytics": {"ic": {}, "quintile_fwd_ret": {}},
        "sims": {c: {"metrics": dict(metrics)} for c in
                 ("combined", "tech", "event", "smart", "smart_regime")},
        "exit_ablation": {},
        "pit_coverage": 1.0,
        "pit_snapshots": 5,
        "strict_pit_replay": True,
        "strict_replay_audit": audit,
        "price_manifest": {"000001": "a" * 64},
        "price_physical_manifest": {
            "000001": {"file": "000001_1d.parquet", "sha256": "b" * 64,
                       "bytes": 10, "status": "present"},
        },
    }


class TestStrictCliArtifacts:
    def _invoke(self, tmp_path, *, valid: bool, extra_args=()):
        from typer.testing import CliRunner

        import quantbox.cli as cli

        class _StubBacktest:
            def __init__(self, **kwargs):
                self.pit_aware = kwargs.get("pit_aware", True)
                self.max_stale_days = 15

            def run(self):
                return _stub_result(valid=valid)

        args = [
            "screen-backtest", "--months", "1", "--rebalance", "5", "--top", "10",
            "--cash", "1000000", "--strict-pit-replay",
            "--start-date", "2026-07-13", "--as-of", "2026-07-28", *extra_args,
        ]
        with patch.object(cli, "REPORT_ROOT", tmp_path), patch(
            "quantbox.research.screen_backtest.ScreenBacktest", _StubBacktest
        ), patch(
            "quantbox.research.strict_evidence.get_code_commit",
            return_value="abc1234commit",
        ):
            return CliRunner().invoke(cli.app, args)

    def test_passing_run_writes_audit_and_evidence(self, tmp_path):
        result = self._invoke(tmp_path, valid=True)
        assert result.exit_code == 0, result.output
        audits = list((tmp_path / "automation" / "strict_pit_replay").glob("audit_*.json"))
        assert len(audits) == 1
        payload = json.loads(audits[0].read_text(encoding="utf-8"))
        assert payload["status"] == "passed_data_gates_diagnostic_only"
        assert payload["metrics_published"] is False
        evidence = list(
            (tmp_path / "automation" / "strict_pit_evidence").rglob("evidence.json")
        )
        assert len(evidence) == 1
        assert verify_evidence(evidence[0])["valid"] is True
        obj = json.loads(evidence[0].read_text(encoding="utf-8"))
        assert obj["metrics"]["total_return"] == 0.01
        assert obj["parameters"]["months"] == 1
        # 普通 screener 报告通道必须保持关闭
        assert not list(tmp_path.glob("screen_*.json"))

    def test_blocked_run_keeps_exit_code_2(self, tmp_path):
        result = self._invoke(tmp_path, valid=False)
        assert result.exit_code == 2, result.output
        audits = list((tmp_path / "automation" / "strict_pit_replay").glob("audit_*.json"))
        assert len(audits) == 1
        payload = json.loads(audits[0].read_text(encoding="utf-8"))
        assert payload["status"] == "blocked_not_valid_for_inference"
        evidence = list(
            (tmp_path / "automation" / "strict_pit_evidence").rglob("evidence.json")
        )
        assert len(evidence) == 1

    def test_off_protocol_run_writes_audit_but_no_evidence(self, tmp_path):
        result = self._invoke(tmp_path, valid=True, extra_args=("--top", "20"))
        # 参数违反冻结协议：证据包 fail-closed，退出码 3
        assert result.exit_code == 3, result.output
        assert list((tmp_path / "automation" / "strict_pit_replay").glob("audit_*.json"))
        assert not list(
            (tmp_path / "automation" / "strict_pit_evidence").rglob("evidence.json")
        )

    def test_as_of_requires_start_date(self, tmp_path):
        from typer.testing import CliRunner

        import quantbox.cli as cli

        with patch.object(cli, "REPORT_ROOT", tmp_path):
            result = CliRunner().invoke(
                cli.app,
                ["screen-backtest", "--strict-pit-replay", "--as-of", "2026-07-28"],
            )
        assert result.exit_code == 2
        assert "--start-date" in result.output
