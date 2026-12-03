"""P2-A 单测: harness 接入 kind=ml + ML 专用前视自检(embargo + 置换)。

不跑真实全量训练(慢+联网): build_dataset/compute_splits 用合成数据打桩,
验证 (1) kind=ml 端到端跑通、primary=OOS RankIC、指标含 sharpe/回撤;
(2) embargo 自检能抓到训练集侵入 embargo 区; (3) 置换检验打乱标签后 IC 塌到 ≈0。
真实全量 evaluate 的等价性由 CLI 手动验收(qeval run --config {kind:ml} --split validation)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantbox.research import harness, lookahead_checks


# ---------------- ML 专用前视自检 ----------------

def test_embargo_audit_detects_violation():
    good = [
        {"test_first": "2026-03-02", "train_max": "2026-02-20", "train_cut": "2026-02-25"},
        {"test_first": "2026-04-01", "train_max": "2026-03-20", "train_cut": "2026-03-27"},
    ]
    r = lookahead_checks.embargo_audit_check(good, embargo_days=5)
    assert r["passed"] is True
    assert r["n_folds"] == 2 and r["n_violations"] == 0

    # 训练集最大日期落到测试日 embargo 区内 -> 抓到
    bad = good + [{"test_first": "2026-05-01", "train_max": "2026-04-29", "train_cut": "2026-04-26"}]
    rb = lookahead_checks.embargo_audit_check(bad, embargo_days=5)
    assert rb["passed"] is False
    assert rb["n_violations"] == 1


def test_embargo_audit_empty_fails():
    r = lookahead_checks.embargo_audit_check([], embargo_days=5)
    assert r["passed"] is False


def _synth_oos_pairs(n_days=12, n_syms=60, seed=1, predictive=True):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-04-01", periods=n_days, freq="5B")
    syms = [f"{600000 + i:06d}" for i in range(n_syms)]
    pairs = {}
    for d in dates:
        real = pd.Series(rng.normal(0, 0.03, n_syms), index=syms)
        if predictive:
            pred = pd.Series(real.values * 10 + rng.normal(0, 0.05, n_syms), index=syms)
        else:
            pred = pd.Series(rng.normal(0, 1, n_syms), index=syms)
        pairs[d] = (pred, real)
    return pairs


def test_permutation_ml_collapses_on_shuffle_and_detects_signal():
    pairs = _synth_oos_pairs(predictive=True)
    r = lookahead_checks.permutation_test_ml(pairs, seed=7)
    assert r["passed"] is True                       # 打乱后 IC≈0(阈值内)
    assert abs(r["null_ic_mean"]) < r["threshold"]   # 与 0 无显著差异
    assert r["real_ic"] > 0.1                         # 真实预测有效
    assert r["p_value"] < 0.1


def test_run_ml_checks_combines():
    pairs = _synth_oos_pairs(predictive=True)
    audit = [{"test_first": "2026-04-01", "train_max": "2026-03-10", "train_cut": "2026-03-27"}]
    res = lookahead_checks.run_ml_checks(audit, pairs, embargo_days=5, seed=3)
    assert res["passed"] is True
    names = {c["name"] for c in res["checks"]}
    assert names == {"embargo", "permutation"}


# ---------------- harness kind=ml 端到端(打桩) ----------------

def _install_synth_ml(monkeypatch, tmp_path, n_syms=280, n_days=200, seed=0):
    """给 MLRanker.build_dataset / harness.compute_splits 打桩, 避免联网/读盘。

    合成: 事件特征 event_score 与未来收益强相关(可学), 其余特征噪声。
    返回合成日历供断言窗口。
    """
    import quantbox.research.ml_ranker as mlmod
    from quantbox.research.ml_ranker import MLRanker, FEATURES

    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2025-01-01", periods=n_days)
    universe = {}
    for k in range(n_syms):
        sym = f"{600000 + k:06d}"
        close = 10 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
        openp = close * (1 + rng.normal(0, 0.001, n_days))
        vol = rng.uniform(1e6, 5e6, n_days)
        universe[sym] = pd.DataFrame({
            "open": openp, "high": close * 1.02, "low": close * 0.98,
            "close": close, "volume": vol, "amount": vol * close * 100,
        }, index=cal)
    idx_close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, n_days)), index=cal)
    signal_days = list(cal[:: 5])[:-2]

    cal_pos = {t: i for i, t in enumerate(cal)}
    rows = []
    for t in signal_days:
        i = cal_pos[t]
        j = min(i + 5, n_days - 1)
        for sym, df in universe.items():
            fwd = float(df["close"].iloc[j] / df["close"].iloc[i] - 1)
            feat = {f: float(rng.standard_normal()) for f in FEATURES}
            feat["event_score"] = float(fwd * 50 + rng.normal(0, 0.1))  # 可学信号
            rows.append({"symbol": sym, "date": t, "label_raw": fwd, **feat})
    data = pd.DataFrame(rows)
    data["label"] = data.groupby("date")["label_raw"].transform(lambda s: s.rank(pct=True))

    def fake_build(self):
        return data.copy(), universe, idx_close, cal, signal_days

    def fake_splits(**kw):
        # validation/holdout 落在合成日历后段, 训练数据充足(前段 > 3000 样本)
        return {
            "train": (cal[0], cal[40]),
            "validation": (cal[130], cal[-1]),
            "holdout": (cal[160], cal[-1]),
        }

    monkeypatch.setattr(MLRanker, "build_dataset", fake_build)
    monkeypatch.setattr(harness, "compute_splits", fake_splits)
    monkeypatch.setattr(mlmod, "REPORTS_DIR", tmp_path)  # 报告落 tmp, 不污染 reports/
    return cal


def test_ml_harness_evaluate_end_to_end(monkeypatch, tmp_path):
    cal = _install_synth_ml(monkeypatch, tmp_path)
    res = harness.evaluate({"kind": "ml", "months": 9, "top_n": 10}, split="validation", seed=42)

    assert res["kind"] == "ml"
    # primary 就是 OOS RankIC 均值
    assert res["primary"] is not None
    assert res["primary"] == res["metrics"]["ic_mean"]
    # 组合层指标齐全
    for key in ("sharpe", "max_drawdown", "total_return"):
        assert key in res["metrics"]
    # 前视自检含 embargo + permutation
    names = {c["name"] for c in res["look_ahead"]["checks"]}
    assert names == {"embargo", "permutation"}
    # embargo 应通过(walk-forward + 5日隔离)
    emb = next(c for c in res["look_ahead"]["checks"] if c["name"] == "embargo")
    assert emb["passed"] is True and emb["n_folds"] >= 1
    # OOS 窗口落在 validation 段内
    assert pd.Timestamp(res["window"][0]) >= cal[130]


def test_ml_harness_deterministic(monkeypatch, tmp_path):
    """同 config 两次评估 primary 一致(LightGBM deterministic + 单线程)。"""
    _install_synth_ml(monkeypatch, tmp_path)
    r1 = harness.evaluate({"kind": "ml", "months": 9}, split="validation", seed=42)
    _install_synth_ml(monkeypatch, tmp_path, seed=0)  # 同一合成种子重装
    r2 = harness.evaluate({"kind": "ml", "months": 9}, split="validation", seed=42)
    assert r1["primary"] == r2["primary"]


# ---------------- CHK-2: _evaluate_ml 数据不足护栏 ----------------
#
# 轮次19: 多窗口审计最老窗(数据饥饿)时 _evaluate_ml 抛 IndexError 而非优雅返回
# (evaluate_multiwindow 已 try/except 容错不阻断, 但单次 qeval run 会崩)。
# 护栏: train_eval 数据不足时返回 insufficient_data 降级结果, 而非让异常上抛。


def _install_synth_ml_insufficient(monkeypatch, tmp_path, n_signal_days=10):
    """打桩造数据不足场景: build_dataset 返回极少信号日(<20), 触发 train_eval 的
    "信号日太少, 无法walk-forward" RuntimeError。其余打桩同 _install_synth_ml。"""
    import quantbox.research.ml_ranker as mlmod
    from quantbox.research.ml_ranker import MLRanker, FEATURES

    rng = np.random.default_rng(0)
    # 日历够长(给 compute_splits 切窗用), 但信号日极少 -> data["date"].nunique() < 20
    cal = pd.bdate_range("2025-01-01", periods=200)
    n_syms = 50
    universe = {}
    for k in range(n_syms):
        sym = f"{600000 + k:06d}"
        close = 10 * np.cumprod(1 + rng.normal(0, 0.02, 200))
        universe[sym] = pd.DataFrame({
            "open": close, "high": close * 1.02, "low": close * 0.98,
            "close": close, "volume": rng.uniform(1e6, 5e6, 200),
            "amount": rng.uniform(1e6, 5e6, 200) * close * 100,
        }, index=cal)
    idx_close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, 200)), index=cal)
    signal_days = list(cal[:: 5][:n_signal_days])  # 极少信号日

    rows = []
    for t in signal_days:
        for sym in universe:
            rows.append({"symbol": sym, "date": t, "label_raw": 0.0,
                         **{f: 0.0 for f in FEATURES}})
    data = pd.DataFrame(rows)
    data["label"] = data.groupby("date")["label_raw"].transform(
        lambda s: s.rank(pct=True) if s.notna().sum() > 10 else pd.Series(np.nan, index=s.index))

    def fake_build(self):
        return data.copy(), universe, idx_close, cal, signal_days

    def fake_splits(**kw):
        return {"train": (cal[0], cal[40]),
                "validation": (cal[130], cal[-1]),
                "holdout": (cal[160], cal[-1])}

    monkeypatch.setattr(MLRanker, "build_dataset", fake_build)
    monkeypatch.setattr(harness, "compute_splits", fake_splits)
    monkeypatch.setattr(mlmod, "REPORTS_DIR", tmp_path)


def test_ml_insufficient_data_returns_gracefully(monkeypatch, tmp_path):
    """数据不足(信号日<20)时 _evaluate_ml 返回 insufficient_data 降级结果, 而非抛异常。

    验证 CHK-2 护栏: train_eval 抛 RuntimeError("信号日太少")被 _evaluate_ml 捕获,
    返回同 schema 的结构化结果(primary=None + insufficient_data=True)。
    """
    _install_synth_ml_insufficient(monkeypatch, tmp_path, n_signal_days=10)
    res = harness.evaluate({"kind": "ml", "months": 9, "top_n": 10}, split="validation", seed=42)

    # 不抛异常, 返回降级结果
    assert res["insufficient_data"] is True
    assert res["primary"] is None
    assert res["n_samples"] == 0
    assert res["window"] is None
    # 同 schema: 评估器补上的字段齐全(CLI/registry/promote_or_reject 都能消费)
    assert res["kind"] == "ml"
    assert res["split"] == "validation"
    assert "config_hash" in res
    assert "data_fingerprint" in res
    assert res["look_ahead"] == {"passed": None, "skipped": True}
    assert isinstance(res["insufficient_reason"], str) and res["insufficient_reason"]


def test_ml_insufficient_data_no_oos_predictions(monkeypatch, tmp_path):
    """另一数据不足路径: 信号日够多但 walk-forward 训练样本全 <3000 -> 无 OOS 预测 ->
    train_eval 在 oos_days[0] 抛 IndexError。护栏同样捕获(IndexError 在捕获清单内)。"""
    import quantbox.research.ml_ranker as mlmod
    from quantbox.research.ml_ranker import MLRanker, FEATURES

    rng = np.random.default_rng(0)
    cal = pd.bdate_range("2025-01-01", periods=200)
    # 信号日够多(>20, 绕过第一道 raise), 但每信号日样本极少 -> 训练集 <3000 被跳过
    signal_days = list(cal[:: 5][:-2])
    n_syms = 10
    universe = {f"{600000 + k:06d}": pd.DataFrame(
        {"open": 10.0, "high": 10.2, "low": 9.8, "close": 10.0,
         "volume": 1e6, "amount": 1e8}, index=cal) for k in range(n_syms)}
    idx_close = pd.Series(100.0, index=cal)
    rows = []
    for t in signal_days:
        for sym in universe:
            rows.append({"symbol": sym, "date": t, "label_raw": 0.0,
                         **{f: 0.0 for f in FEATURES}})
    data = pd.DataFrame(rows)
    data["label"] = data.groupby("date")["label_raw"].transform(lambda s: s.rank(pct=True))

    def fake_build(self):
        return data.copy(), universe, idx_close, cal, signal_days

    def fake_splits(**kw):
        return {"train": (cal[0], cal[40]),
                "validation": (cal[130], cal[-1]),
                "holdout": (cal[160], cal[-1])}

    monkeypatch.setattr(MLRanker, "build_dataset", fake_build)
    monkeypatch.setattr(harness, "compute_splits", fake_splits)
    monkeypatch.setattr(mlmod, "REPORTS_DIR", tmp_path)

    res = harness.evaluate({"kind": "ml", "months": 9}, split="validation", seed=42)
    # 信号日>20 绕过第一道 raise, 但训练样本不足 -> 走到 oos_days 空 -> IndexError 被护栏捕获
    assert res["insufficient_data"] is True
    assert res["primary"] is None
    assert "IndexError" in res["insufficient_reason"] or "RuntimeError" in res["insufficient_reason"]


def test_ml_insufficient_data_in_multiwindow(monkeypatch, tmp_path):
    """多窗口审计: 某 ML 窗口数据不足时, evaluate_multiwindow 不崩且把该窗标为
    insufficient_data(primary=None), 聚合时计入 n_evaluated 排除(CHK-2 与 P0-D 容错的交叉验证)。

    护栏生效后 _evaluate_ml 不再抛异常, 而是返回 insufficient_data 降级结果--
    evaluate_multiwindow 透传该标记到 window row(比笼统 error 更明确是已知良性原因)。
    """
    _install_synth_ml_insufficient(monkeypatch, tmp_path, n_signal_days=10)
    # 打桩 _natural_end 避免联网拉指数; multiwindow_windows 用它作 i=0 锚点
    base = pd.Timestamp("2026-04-01")
    monkeypatch.setattr(harness, "_natural_end", lambda cfg: base)
    # _natural_end 不是唯一出口: compute_splits(harness.py:224) 在 end=None 时会独立
    # 回落到 _index_end() -> ashare.fetch_index_daily, 那次抓取跑在 call_with_timeout
    # 的工作线程里、异常又被降级分支吞掉, 所以过去测试照绿却在偷偷依赖公网。
    # 用同一个锚点把这条路也堵上。
    monkeypatch.setattr(harness, "_index_end", lambda: base)
    # 真正伸出去的是逐窗口基准收益: evaluate_multiwindow -> _bench_return_for_window
    # -> ashare.fetch_index_daily(akshare 联网)。抓取跑在 call_with_timeout 的工作线程里,
    # 异常又被降级分支吞掉, 所以过去测试照绿却在偷偷依赖公网(该文件 15s 里约 10s 花在这)。
    # 直接打桩 fetch_index_daily —— 它是唯一咽喉, 也堵住将来经它的新路径。
    _bench_idx = pd.DataFrame(
        {"close": [3000.0 + i for i in range(700)]},
        index=pd.bdate_range("2023-08-01", periods=700),
    )
    monkeypatch.setattr(harness.ashare, "fetch_index_daily", lambda *a, **k: _bench_idx)

    rep = harness.evaluate_multiwindow({"kind": "ml", "months": 9}, n_windows=3, seed=42)
    # 每个窗口都走 _evaluate_ml(数据不足) -> 全部 insufficient 降级 -> 不走 error 分支
    assert rep["aggregate"]["n_windows"] == 3
    for w in rep["windows"]:
        assert w.get("primary") is None
        assert w.get("insufficient_data") is True
        assert "error" not in w  # 护栏生效: 不再是笼统 error, 而是明确的 insufficient_data
    # 不阻断整体, 聚合字段齐全; 数据不足窗口不计入 n_evaluated
    assert rep["aggregate"]["n_evaluated"] == 0
    assert "positive_rate" in rep["aggregate"]
    assert "cross_regime_robust" in rep["aggregate"]
