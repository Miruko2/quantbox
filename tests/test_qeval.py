"""qeval 评估闭环单测: 实验注册表 / holdout 文件锁 / 前视自检 / 晋级判定。

不跑真实全量回测(慢+联网), 用合成数据验证防过拟合基础设施的正确性。
真实全量 evaluate 的等价性由 CLI 手动验收(见 AI_SELF_IMPROVE.md 2.4)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quantbox.research import harness, lookahead_checks, registry


# ---------------- registry ----------------

def _use_tmp_registry(tmp_path, monkeypatch):
    exp_dir = tmp_path / "experiments"
    monkeypatch.setattr(registry, "EXPERIMENTS_DIR", exp_dir)
    monkeypatch.setattr(registry, "CHAMPION_PATH", exp_dir / "champion.json")
    monkeypatch.setattr(registry, "BACKLOG_PATH", exp_dir / "backlog.json")
    monkeypatch.setattr(registry, "HOLDOUT_LOCK_PATH", exp_dir / "holdout_lock.json")
    monkeypatch.setattr(registry, "HYPOTHESIS_FAMILIES_PATH", exp_dir / "hypothesis_families.json")
    return exp_dir


def test_config_hash_deterministic():
    a = {"kind": "screener", "config": "smart", "months": 12}
    b = {"months": 12, "config": "smart", "kind": "screener"}  # 顺序不同
    assert registry.config_hash(a) == registry.config_hash(b)
    assert registry.config_hash(a) != registry.config_hash({**a, "months": 6})


def test_registry_save_list_champion(tmp_path, monkeypatch):
    _use_tmp_registry(tmp_path, monkeypatch)
    assert registry.n_trials("screener") == 0
    exp = {
        "config": {"kind": "screener", "config": "smart"},
        "config_hash": "abc12345",
        "split_results": {"validation": {
            "primary": 0.03,
            "metrics": {"icir": 0.5},
            "data_fingerprint": {"data_hash": "prices1", "event_weights_hash": "weights1"},
        }},
        "verdict": "baseline",
    }
    path = registry.save_experiment(exp)
    assert path.exists()
    assert registry.n_trials("screener") == 1
    got = registry.load_experiment(exp["id"])
    assert got["config_hash"] == "abc12345"

    registry.set_champion("screener", exp)
    champ = registry.get_champion("screener")
    assert champ["primary"] == 0.03
    assert champ["id"] == exp["id"]
    assert champ["data_fingerprint"]["event_weights_hash"] == "weights1"


def test_holdout_file_lock(tmp_path, monkeypatch):
    _use_tmp_registry(tmp_path, monkeypatch)
    h = "deadbeef"
    registry.set_holdout_window("2026-04-01", "2026-07-01")
    assert registry.can_consume_holdout(h) is True
    registry.record_holdout_consumed(h)
    assert registry.can_consume_holdout(h) is False
    assert registry.holdout_consumed_count(h) == 1
    # 不同 config 仍可消费
    assert registry.can_consume_holdout("cafebabe") is True


def test_family_holdout_lock_blocks_config_variants(tmp_path, monkeypatch):
    _use_tmp_registry(tmp_path, monkeypatch)
    registry.set_holdout_window("2026-04-01", "2026-07-01")
    family = "index-rebalance-v1"
    assert registry.can_consume_holdout("cfg-a", family) is True
    registry.record_holdout_consumed("cfg-a", family)
    assert registry.family_holdout_consumed_count(family) == 1
    # 改 TopK/阈值得到新 config hash，也不能让同一家族重看 holdout。
    assert registry.can_consume_holdout("cfg-b", family) is False
    # 旧 config 锁也保留：给同一配置换个家族名仍不能绕过。
    assert registry.can_consume_holdout("cfg-a", "other-family") is False


def test_family_lock_reads_legacy_config_only_lock(tmp_path, monkeypatch):
    exp_dir = _use_tmp_registry(tmp_path, monkeypatch)
    exp_dir.mkdir(parents=True, exist_ok=True)
    registry.HOLDOUT_LOCK_PATH.write_text(
        '{"lock_start":"2026-04-01","lock_end":"2026-07-01",'
        '"consumed":{"legacy-cfg":1}}',
        encoding="utf-8",
    )
    assert registry.family_holdout_consumed_count("new-family") == 0
    assert registry.can_consume_holdout("legacy-cfg", "new-family") is False
    assert registry.can_consume_holdout("new-cfg", "new-family") is True


def test_hypothesis_family_registration_is_immutable_and_closes_after_holdout(tmp_path, monkeypatch):
    _use_tmp_registry(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="假设不能为空"):
        registry.register_hypothesis_family("empty-family", "screener", "cfg-empty", "")
    first = registry.register_hypothesis_family(
        "index-rebalance-v1", "screener", "cfg-a", "公告后买入纳入股",
    )
    assert first["config_hashes"] == ["cfg-a"]
    second = registry.register_hypothesis_family(
        "index-rebalance-v1", "screener", "cfg-b", "公告后买入纳入股",
    )
    assert second["config_hashes"] == ["cfg-a", "cfg-b"]
    with pytest.raises(ValueError, match="不可在看结果后改写"):
        registry.register_hypothesis_family(
            "index-rebalance-v1", "screener", "cfg-c", "换一个事后更好看的说法",
        )
    registry.record_holdout_consumed("cfg-a", "index-rebalance-v1")
    with pytest.raises(ValueError, match="已消费 holdout"):
        registry.register_hypothesis_family(
            "index-rebalance-v1", "screener", "cfg-c", "公告后买入纳入股",
        )


def test_holdout_window_must_match(tmp_path, monkeypatch):
    _use_tmp_registry(tmp_path, monkeypatch)
    registry.set_holdout_window("2026-04-09", "2026-07-09")
    assert registry.holdout_window_matches("2026-04-09", "2026-07-09") is True
    assert registry.holdout_window_matches("2026-04-08", "2026-07-08") is False


# ---------------- 合成数据 + FakeSB(前视自检) ----------------

class _FakeSB:
    """最小化的 ScreenBacktest 替身: 只实现前视自检用到的两个方法。"""

    rebalance_days = 5

    def __init__(self, universe):
        self.universe = universe

    def _fwd_ret(self, universe, sym, t0, t1):
        df = universe[sym]
        i0 = int(df.index.searchsorted(t0, side="right")) - 1
        i1 = int(df.index.searchsorted(t1, side="right")) - 1
        if i0 < 0 or i1 <= i0:
            return None
        return float(df["close"].iloc[i1] / df["close"].iloc[i0] - 1)

    def _score_date(self, mini, t, idx_upto, ev_scores):
        # 无前视: tech = 截至 t 的最新收盘(mini 已截断到 <=t)
        rows = {}
        for sym, df in mini.items():
            if df.empty:
                continue
            rows[sym] = {"tech": float(df["close"].iloc[-1])}
        return pd.DataFrame.from_dict(rows, orient="index")


def _make_synth(n_syms=40, n_days=60, seed=1, predictive=True):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2025-01-01", periods=n_days)
    universe = {}
    for k in range(n_syms):
        sym = f"{600000 + k}"
        prices = 10 * np.cumprod(1 + rng.normal(0, 0.01, n_days))
        universe[sym] = pd.DataFrame({"close": prices}, index=cal)
    signal_days = list(cal[:: 5])[:-2]
    scored_by_day = {}
    for t in signal_days:
        ev = {}
        tech = {}
        i = int(cal.searchsorted(t, side="right")) - 1
        j = min(i + 5, n_days - 1)
        for sym, df in universe.items():
            fwd = df["close"].iloc[j] / df["close"].iloc[i] - 1
            # predictive: event 分与未来收益强相关(+噪声)
            ev[sym] = float(fwd * 100 + rng.normal(0, 0.1)) if predictive else float(rng.normal())
            tech[sym] = float(df["close"].iloc[i])
        scored_by_day[t] = pd.DataFrame({"event": pd.Series(ev), "tech": pd.Series(tech)})
    prep = {"universe": universe, "idx_close": pd.Series(1.0, index=cal),
            "calendar": cal, "signal_days": signal_days, "scored_by_day": scored_by_day}
    return _FakeSB(universe), prep


def test_permutation_detects_signal_and_collapses_on_shuffle():
    sb, prep = _make_synth(predictive=True)
    res = lookahead_checks.permutation_test(sb, prep, factor_col="event", seed=7)
    assert res["passed"] is True                 # 打乱后 IC≈0 -> 管道不泄漏
    assert abs(res["null_ic_mean"]) < 0.01        # null 塌到 0
    assert res["real_ic"] > 0.1                    # 真实因子有预测力
    assert res["p_value"] < 0.1                    # 真实 IC 落在 null 尾部


def test_causality_passes_when_no_leak():
    sb, prep = _make_synth(predictive=True)
    res = lookahead_checks.causality_check(sb, prep, factor_col="event", seed=3)
    assert res["passed"] is True
    assert res["n_mismatch"] == 0


def test_causality_catches_injected_leak():
    """把 scored 的 tech 换成未来收盘价(前视), 截断重打分应抓到不一致。"""
    sb, prep = _make_synth(predictive=True)
    cal = prep["calendar"]
    n = len(cal)
    for t in prep["signal_days"]:
        i = int(cal.searchsorted(t, side="right")) - 1
        future_i = min(i + 3, n - 1)  # 用 t 之后的收盘价, 制造泄漏
        scored = prep["scored_by_day"][t]
        for sym in scored.index:
            scored.loc[sym, "tech"] = float(sb.universe[sym]["close"].iloc[future_i])
    res = lookahead_checks.causality_check(sb, prep, factor_col="event", seed=3)
    assert res["passed"] is False
    assert res["n_mismatch"] > 0


# ---------------- 晋级判定 ----------------

def _tradable(**overrides):
    out = {
        "two_x_cost_excess_return": 0.03,
        "portfolio_beta": 0.9,
        "beta_adjusted_alpha_annualized": 0.08,
        "n_months": 3,
        "positive_excess_months": 2,
        "max_positive_month_excess_share": 0.70,
        "n_profitable_symbols": 6,
        "top_symbol_profit_share": 0.30,
    }
    out.update(overrides)
    return out


def _val(primary, icir=0.5, twox=0.05, fivex=0.02, la=True, tradability=None):
    return {
        "primary": primary,
        "metrics": {"icir": icir, "ic_mean": primary},
        "cost_stress": {"base": 0.1, "2x_cost": twox, "5x_cost": fivex,
                        "2x_cost_excess": 0.03},
        "tradability": _tradable() if tradability is None else tradability,
        "look_ahead": {"passed": la},
        "robustness": {},
    }


def test_promote_rejects_on_lookahead_fail():
    r = harness.promote_or_reject(_val(0.05, la=False), champion=None, n_trials=1)
    assert r["verdict"] == "reject"
    assert "前视" in r["reason"]


def test_promote_rejects_on_cost_collapse():
    r = harness.promote_or_reject(_val(0.05, twox=-0.01), champion=None, n_trials=1)
    assert r["verdict"] == "reject"


def test_no_champion_still_requires_holdout():
    r = harness.promote_or_reject(_val(0.02), champion=None, n_trials=1)
    assert r["verdict"] == "needs_holdout"


def test_no_champion_rejects_nonpositive_primary():
    r = harness.promote_or_reject(_val(0.0), champion=None, n_trials=1)
    assert r["verdict"] == "reject"


def test_ic_path_rejects_negative_two_x_cost_excess():
    val = _val(0.03)
    val["cost_stress"]["2x_cost_excess"] = -0.01
    r = harness.promote_or_reject(val, champion=None, n_trials=1)
    assert r["verdict"] == "reject"
    assert "相对基准超额" in r["reason"]


def test_ic_path_rejects_beta_only_return():
    r = harness.promote_or_reject(
        _val(0.03, tradability=_tradable(beta_adjusted_alpha_annualized=-0.01)),
        champion=None, n_trials=1,
    )
    assert r["verdict"] == "reject"
    assert "Beta" in r["reason"]


def test_ic_path_rejects_month_and_symbol_concentration():
    one_month = harness.promote_or_reject(
        _val(0.03, tradability=_tradable(positive_excess_months=1,
                                        max_positive_month_excess_share=1.0)),
        champion=None, n_trials=1,
    )
    assert one_month["verdict"] == "reject" and "月份" in one_month["reason"]
    one_symbol = harness.promote_or_reject(
        _val(0.03, tradability=_tradable(top_symbol_profit_share=0.75)),
        champion=None, n_trials=1,
    )
    assert one_symbol["verdict"] == "reject" and "单只股票" in one_symbol["reason"]


def test_tradability_stats_measure_active_return_beta_and_concentration():
    idx = pd.bdate_range("2025-01-02", periods=80)
    wave = np.sin(np.arange(len(idx)) / 5.0) * 0.002
    bench_ret = pd.Series(0.0002 + wave, index=idx)
    strat_ret = 0.001 + bench_ret * 0.8
    benchmark = 100.0 * (1.0 + bench_ret).cumprod()
    equity = 1_000_000.0 * (1.0 + strat_ret).cumprod()
    sim = {
        "equity": equity,
        "trades": [
            {"symbol": "600000", "pnl": 4000},
            {"symbol": "600001", "pnl": 3500},
            {"symbol": "600002", "pnl": 2500},
        ],
    }
    stats = harness._tradability_stats(sim, benchmark)
    assert stats["two_x_cost_excess_return"] > 0
    assert stats["beta_adjusted_alpha_annualized"] > 0
    assert stats["positive_excess_months"] >= 2
    assert stats["max_positive_month_excess_share"] < 0.8
    assert stats["top_symbol_profit_share"] == pytest.approx(0.4)


def test_resolve_config_pins_event_weights(monkeypatch):
    monkeypatch.setattr(harness, "effective_weights", lambda: {"forecast_up": 1.5})
    raw = {"kind": "screener", "config": "smart_regime"}
    resolved = harness.resolve_config(raw)
    assert "event_weights" not in raw
    assert resolved["event_weights"] == {"forecast_up": 1.5}
    assert registry.config_hash(resolved) != registry.config_hash(raw)


def test_resolve_config_expands_partial_event_weights():
    resolved = harness.resolve_config({
        "kind": "screener",
        "config": "smart_regime",
        "event_weights": {"forecast_up": 9.0},
    })
    assert resolved["event_weights"]["forecast_up"] == 9.0
    assert "lhb_inst_buy" in resolved["event_weights"]
    assert len(resolved["event_weights"]) > 1


def test_promote_needs_holdout_when_leads():
    champ = {"primary": 0.02, "metrics": {"icir": 0.4}}
    r = harness.promote_or_reject(_val(0.03, icir=0.5), champion=champ, n_trials=1)
    assert r["verdict"] == "needs_holdout"


def test_promote_rejects_when_lead_too_small():
    champ = {"primary": 0.02, "metrics": {"icir": 0.4}}
    r = harness.promote_or_reject(_val(0.021, icir=0.5), champion=champ, n_trials=1)
    assert r["verdict"] == "reject"


def test_required_lead_grows_with_trials():
    assert harness._required_lead(0.005, 1) == pytest.approx(0.005)
    assert harness._required_lead(0.005, 16) > 0.005


def _multiwindow_report(*, n_windows=6, n_evaluated=6, positive_rate=1.0, robust=True):
    return {
        "aggregate": {
            "n_windows": n_windows,
            "n_evaluated": n_evaluated,
            "positive_rate": positive_rate,
            "cross_regime_robust": robust,
        }
    }


def test_dense_strategy_cannot_reach_holdout_without_multiwindow_evidence():
    r = harness.promote_or_reject(
        _val(0.03), champion=None, n_trials=1, kind="ml",
    )
    assert r["verdict"] == "reject"
    assert "多窗口" in r["reason"]


def test_dense_strategy_multiwindow_gate_requires_depth_and_robustness():
    shallow = _val(0.03)
    shallow["multiwindow"] = _multiwindow_report(n_evaluated=3)
    r1 = harness.promote_or_reject(shallow, None, 1, kind="ml")
    assert r1["verdict"] == "reject" and "有效样本不足" in r1["reason"]

    unstable = _val(0.03)
    unstable["multiwindow"] = _multiwindow_report(positive_rate=0.667, robust=False)
    r2 = harness.promote_or_reject(unstable, None, 1, kind="ml")
    assert r2["verdict"] == "reject" and "跨 regime 不稳健" in r2["reason"]


def test_dense_strategy_robust_multiwindow_can_reach_holdout():
    val = _val(0.03)
    val["multiwindow"] = _multiwindow_report()
    r = harness.promote_or_reject(val, None, 1, kind="ml")
    assert r["verdict"] == "needs_holdout"


def test_promotion_orchestration_runs_multiwindow_only_after_cheap_gates(monkeypatch):
    calls = []

    def _fake(config, n_windows, seed):
        calls.append((config, n_windows, seed))
        return _multiwindow_report()

    monkeypatch.setattr(harness, "evaluate_multiwindow", _fake)
    val = _val(0.03)
    ok = harness.promotion_verdict_with_multiwindow(
        val, None, 1, {"kind": "ml", "objective": "ic"}, seed=7,
    )
    assert ok["verdict"] == "needs_holdout"
    assert calls == [({"kind": "ml", "objective": "ic"}, 6, 7)]
    assert val["multiwindow"]["aggregate"]["cross_regime_robust"] is True

    calls.clear()
    bad = harness.promotion_verdict_with_multiwindow(
        _val(0.03, twox=-0.01), None, 1, {"kind": "ml"}, seed=7,
    )
    assert bad["verdict"] == "reject"
    assert calls == []


def test_holdout_verdict_promote_and_reject():
    val = {"primary": 0.03}
    base_holdout = {
        "primary": 0.025,
        "look_ahead": {"passed": True},
        "cost_stress": {"2x_cost_excess": 0.02},
        "tradability": _tradable(),
    }
    ok = harness.holdout_verdict(base_holdout, val)
    assert ok["verdict"] == "promote"
    bad = harness.holdout_verdict({**base_holdout, "primary": 0.005}, val)
    assert bad["verdict"] == "reject"
    leak = harness.holdout_verdict({**base_holdout, "primary": 0.03,
                                    "look_ahead": {"passed": False}}, val)
    assert leak["verdict"] == "reject"


def test_holdout_ic_requires_tradable_portfolio_too():
    val = {"primary": 0.03}
    hold = {
        "primary": 0.03,
        "look_ahead": {"passed": True},
        "cost_stress": {"2x_cost_excess": -0.01},
        "tradability": _tradable(two_x_cost_excess_return=-0.01),
    }
    r = harness.holdout_verdict(hold, val, kind="ml")
    assert r["verdict"] == "reject"
    assert "holdout 组合可交易性" in r["reason"]


def test_compute_splits_ordering():
    end = pd.Timestamp("2026-07-01")
    sp = harness.compute_splits(months=12, end=end)
    ts, te = sp["train"]
    vs, ve = sp["validation"]
    hs, he = sp["holdout"]
    assert ts < te <= vs < ve <= hs < he == end   # 三段有序、不重叠、段间留 embargo


def test_scaled_fees():
    base = harness.ASHARE_FEES
    x2 = harness._scaled_fees(2.0)
    assert x2.commission_rate == pytest.approx(base.commission_rate * 2)
    assert x2.stamp_tax_sell == pytest.approx(base.stamp_tax_sell * 2)
    assert x2.slippage_bps == pytest.approx(base.slippage_bps * 2)


# ---------------- risk_adjusted 判定路径(组合层改动) ----------------

def _val_ra(sharpe, dd=-0.10, ret=0.06, twox=0.05, la=True):
    return {
        "primary": 0.004,
        "metrics": {"sharpe": sharpe, "max_drawdown": dd, "total_return": ret,
                    "icir": 0.1, "ic_mean": 0.004},
        "cost_stress": {"base": ret, "2x_cost": twox, "5x_cost": 0.0},
        "look_ahead": {"passed": la},
        "robustness": {},
    }


_CHAMP_RA = {"metrics": {"sharpe": 0.99, "max_drawdown": -0.12, "total_return": 0.0646}}


def test_risk_adjusted_needs_holdout_when_better():
    # 夏普领先 +0.31、回撤更小、收益不塌 -> 三重门槛全过
    r = harness.promote_or_reject(_val_ra(1.30, dd=-0.08, ret=0.06),
                                  champion=_CHAMP_RA, n_trials=1, objective="risk_adjusted")
    assert r["verdict"] == "needs_holdout"


def test_risk_adjusted_rejects_small_sharpe_lead():
    r = harness.promote_or_reject(_val_ra(1.05, dd=-0.08),
                                  champion=_CHAMP_RA, n_trials=1, objective="risk_adjusted")
    assert r["verdict"] == "reject"
    assert "夏普领先" in r["reason"]


def test_risk_adjusted_rejects_drawdown_worsening():
    # 夏普够高但回撤恶化(-0.20 < -0.12-0.02) -> 拒绝(不放松裁判)
    r = harness.promote_or_reject(_val_ra(1.40, dd=-0.20),
                                  champion=_CHAMP_RA, n_trials=1, objective="risk_adjusted")
    assert r["verdict"] == "reject"
    assert "回撤" in r["reason"]


def test_risk_adjusted_rejects_return_sacrifice():
    # 夏普高、回撤好, 但收益为降回撤砍到冠军 70% 以下 -> 拒绝
    r = harness.promote_or_reject(_val_ra(1.50, dd=-0.05, ret=0.02),
                                  champion=_CHAMP_RA, n_trials=1, objective="risk_adjusted")
    assert r["verdict"] == "reject"
    assert "收益" in r["reason"]


def test_risk_adjusted_still_needs_lookahead_and_cost():
    # 组合层路径同样必须先过前视 + 成本压力关
    assert harness.promote_or_reject(_val_ra(1.5, la=False), _CHAMP_RA, 1,
                                     objective="risk_adjusted")["verdict"] == "reject"
    assert harness.promote_or_reject(_val_ra(1.5, twox=-0.01), _CHAMP_RA, 1,
                                     objective="risk_adjusted")["verdict"] == "reject"


def test_holdout_verdict_risk_adjusted():
    val = {"metrics": {"sharpe": 1.0, "max_drawdown": -0.10}}
    ok = harness.holdout_verdict(
        {"metrics": {"sharpe": 0.9, "max_drawdown": -0.10}, "look_ahead": {"passed": True}},
        val, objective="risk_adjusted")
    assert ok["verdict"] == "promote"
    # 夏普衰减
    bad = harness.holdout_verdict(
        {"metrics": {"sharpe": 0.3, "max_drawdown": -0.10}, "look_ahead": {"passed": True}},
        val, objective="risk_adjusted")
    assert bad["verdict"] == "reject"
    # 回撤恶化
    dd_bad = harness.holdout_verdict(
        {"metrics": {"sharpe": 1.0, "max_drawdown": -0.20}, "look_ahead": {"passed": True}},
        val, objective="risk_adjusted")
    assert dd_bad["verdict"] == "reject"


def test_distinct_trials_excludes_baseline_and_dedups(tmp_path, monkeypatch):
    _use_tmp_registry(tmp_path, monkeypatch)
    # 只有 baseline: 无候选假设 -> 计数下限 1
    registry.save_experiment({"config": {"kind": "screener"}, "config_hash": "h0", "verdict": "baseline"})
    assert registry.distinct_trials("screener") == 1
    # 一个候选(reject 也算一次检验)
    registry.save_experiment({"config": {"kind": "screener"}, "config_hash": "h1", "verdict": "reject"})
    assert registry.distinct_trials("screener") == 1
    # 重跑同一 config_hash 不增加计数(去重)
    registry.save_experiment({"config": {"kind": "screener"}, "config_hash": "h1", "verdict": "reject"})
    assert registry.distinct_trials("screener") == 1
    # 当前待判定的新假设并入计数
    assert registry.distinct_trials("screener", extra_hash="h2") == 2


def test_distinct_trials_counts_families_not_parameter_variants(tmp_path, monkeypatch):
    _use_tmp_registry(tmp_path, monkeypatch)
    registry.save_experiment({
        "config": {"kind": "screener"}, "config_hash": "a1",
        "hypothesis_family_id": "family-a", "verdict": "reject",
    })
    registry.save_experiment({
        "config": {"kind": "screener"}, "config_hash": "a2",
        "hypothesis_family_id": "family-a", "verdict": "reject",
    })
    assert registry.distinct_trials("screener") == 1
    assert registry.distinct_trials("screener", extra_hash="b1",
                                    extra_family_id="family-b") == 2
