"""点4(轮38): ML walk-forward embargo 精确化 —— 用 label_end_date(标签的5交易日
覆盖终点)隔离训练/测试, 而非按日历日近似(会漏)。

覆盖:
1. embargo_audit_check 的精确模式: label_end_max < test_first 才算无泄漏;
2. 精确模式能抓到"日历 embargo 看似安全、但标签实际侵入测试期"的泄漏(修复的价值);
3. 端到端(harness kind=ml 打桩): 真实路径带 label_end_date → embargo 自检走精确模式并通过。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantbox.research import harness, lookahead_checks


# ---------------- 1) 审计精确模式 ----------------

def test_embargo_precise_mode_passes_when_label_ends_before_test():
    audit = [
        {"test_first": "2026-03-02", "train_max": "2026-02-20",
         "label_end_max": "2026-02-27", "train_cut": "2026-03-02"},
        {"test_first": "2026-04-01", "train_max": "2026-03-20",
         "label_end_max": "2026-03-27", "train_cut": "2026-04-01"},
    ]
    r = lookahead_checks.embargo_audit_check(audit, embargo_days=5)
    assert r["passed"] is True
    assert r["n_violations"] == 0
    assert r["mode"] == "label_end_date(精确)"


def test_embargo_precise_mode_catches_leak_calendar_mode_would_miss():
    """关键: 训练集最大信号日在日历 embargo 之外(旧口径判无泄漏), 但其标签(未来5交易日)
    实际延伸进测试期 → label_end_max >= test_first, 精确模式必须抓到。"""
    fold = {
        "test_first": "2026-03-02",
        "train_max": "2026-02-24",       # 距 test_first 6 日历日 > embargo=5 → 旧口径"安全"
        "label_end_max": "2026-03-03",   # 但标签结束日已越过 test_first → 泄漏!
        "train_cut": "2026-03-02",
    }
    # 旧的按日历口径(忽略 label_end_max)会误判通过:
    old = lookahead_checks.embargo_check([fold["train_max"]], fold["test_first"], embargo_days=5)
    assert old["passed"] is True, "旧日历口径本应看不出这个泄漏(这正是要修的)"
    # 精确口径抓到泄漏:
    r = lookahead_checks.embargo_audit_check([fold], embargo_days=5)
    assert r["passed"] is False
    assert r["n_violations"] == 1
    assert r["mode"] == "label_end_date(精确)"


def test_embargo_falls_back_to_calendar_when_no_label_end():
    """无 label_end_max(旧记录/打桩)时退回按日历日口径, 保持向后兼容。"""
    audit = [{"test_first": "2026-03-02", "train_max": "2026-02-20", "train_cut": "2026-02-25"}]
    r = lookahead_checks.embargo_audit_check(audit, embargo_days=5)
    assert r["passed"] is True
    assert r["mode"] != "label_end_date(精确)"


# ---------------- 2) 端到端: 真实路径带 label_end_date → 精确模式 ----------------

def _install_synth_ml_with_label_end(monkeypatch, tmp_path, n_syms=280, n_days=200, seed=0):
    """打桩 build_dataset, 返回**带 label_end_date 列**的合成数据(模拟真实 build_dataset)。"""
    import quantbox.research.ml_ranker as mlmod
    from quantbox.research.ml_ranker import MLRanker, FEATURES, LABEL_FWD_DAYS

    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2025-01-01", periods=n_days)
    universe = {}
    for k in range(n_syms):
        sym = f"{600000 + k:06d}"
        close = 10 * np.cumprod(1 + rng.normal(0, 0.02, n_days))
        universe[sym] = pd.DataFrame({
            "open": close, "high": close * 1.02, "low": close * 0.98,
            "close": close, "volume": rng.uniform(1e6, 5e6, n_days),
            "amount": rng.uniform(1e6, 5e6, n_days) * close * 100,
        }, index=cal)
    idx_close = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.01, n_days)), index=cal)
    signal_days = list(cal[:: 5])[:-2]
    cal_pos = {t: i for i, t in enumerate(cal)}

    rows = []
    for t in signal_days:
        i = cal_pos[t]
        j = min(i + LABEL_FWD_DAYS, n_days - 1)
        label_end = cal[j]
        for sym, df in universe.items():
            fwd = float(df["close"].iloc[j] / df["close"].iloc[i] - 1)
            feat = {f: float(rng.standard_normal()) for f in FEATURES}
            feat["event_score"] = float(fwd * 50 + rng.normal(0, 0.1))
            rows.append({"symbol": sym, "date": t, "label_raw": fwd,
                         "label_end_date": label_end, **feat})
    data = pd.DataFrame(rows)
    data["label_end_date"] = pd.to_datetime(data["label_end_date"])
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
    return cal


def test_ml_embargo_uses_precise_mode_end_to_end(monkeypatch, tmp_path):
    _install_synth_ml_with_label_end(monkeypatch, tmp_path)
    res = harness.evaluate({"kind": "ml", "months": 9, "top_n": 10}, split="validation", seed=42)
    emb = next(c for c in res["look_ahead"]["checks"] if c["name"] == "embargo")
    assert emb["passed"] is True and emb["n_folds"] >= 1
    # 真实路径带 label_end_date → 走精确口径(而非日历近似)
    assert emb["mode"] == "label_end_date(精确)"
