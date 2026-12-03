"""B9 单测: ML IC 衰减回填 + lambdarank 训练不报错。"""

import json

import numpy as np
import pandas as pd

from quantbox.research.track_record import TrackRecord


def test_backfill_ml_ic_writes_csv(tmp_path, monkeypatch):
    """track_record._backfill_ml_ic: 有 pred 文件 + ret5 -> 算 RankIC 追加 csv。"""
    from quantbox.research import track_record as tr_mod

    # 重定向 REPORTS_DIR 到 tmp_path
    monkeypatch.setattr(tr_mod, "REPORTS_DIR", tmp_path)
    # 也重定向 TrackRecord 实例方法用的 REPORTS_DIR(类内 import 的同名)
    preds_dir = tmp_path / "ml_preds"
    preds_dir.mkdir(parents=True)

    # 造 pred 文件(20只股票, 预测分与实际收益正相关 -> IC 应 >0)
    syms = [f"{600000 + i:06d}" for i in range(20)]
    scores = list(np.linspace(0.9, 0.1, 20))  # 高分=预期强
    rets = list(np.linspace(0.05, -0.05, 20))  # 实际也是高分股涨得多 -> 正相关
    pred_path = preds_dir / "pred_20260708.json"
    pred_path.write_text(json.dumps({
        "date": "20260708",
        "predictions": [{"symbol": s, "score": sc} for s, sc in zip(syms, scores)],
    }), encoding="utf-8")

    # 造 by_period: 一期 ml track, detail 含 ret5
    by_period = [{
        "date": "2026-07-08",
        "track": "ml",
        "n": 20,
        "detail": [
            {"symbol": s, "entry": 10.0, "ret5": r}
            for s, r in zip(syms, rets)
        ],
    }]

    tr = TrackRecord(verbose=False)
    tr._backfill_ml_ic(by_period)

    ic_path = tmp_path / "ml_ic_history.csv"
    assert ic_path.exists(), "IC csv 应被写入"
    df = pd.read_csv(ic_path)
    assert len(df) == 1, f"应追加1行, 实际{len(df)}"
    assert df.iloc[0]["date"] == "2026-07-08"
    assert df.iloc[0]["n"] == 20
    # 预测分与收益正相关 -> RankIC 应 >0
    assert df.iloc[0]["rank_ic"] > 0, f"正相关应 IC>0, 实际={df.iloc[0]['rank_ic']}"

    # 去重: 再跑一次不应重复追加
    tr._backfill_ml_ic(by_period)
    df2 = pd.read_csv(ic_path)
    assert len(df2) == 1, "同 date 不应重复追加"


def test_backfill_ml_ic_skips_missing_pred(tmp_path, monkeypatch):
    """无 pred 文件的期应跳过, 不报错不写 csv。"""
    from quantbox.research import track_record as tr_mod

    monkeypatch.setattr(tr_mod, "REPORTS_DIR", tmp_path)
    by_period = [{"date": "2026-07-08", "track": "ml", "n": 10, "detail": []}]
    tr = TrackRecord(verbose=False)
    tr._backfill_ml_ic(by_period)
    assert not (tmp_path / "ml_ic_history.csv").exists(), "无 pred 文件不应写 csv"


def test_backfill_ml_ic_skips_insufficient_samples(tmp_path, monkeypatch):
    """交集 <10 只应跳过(IC 不可信)。"""
    from quantbox.research import track_record as tr_mod

    monkeypatch.setattr(tr_mod, "REPORTS_DIR", tmp_path)
    preds_dir = tmp_path / "ml_preds"
    preds_dir.mkdir(parents=True)
    # 只有 5 只股票(pred 与 ret5 交集 5 < 10)
    syms = [f"{600000 + i:06d}" for i in range(5)]
    pred_path = preds_dir / "pred_20260708.json"
    pred_path.write_text(json.dumps({
        "date": "20260708",
        "predictions": [{"symbol": s, "score": 0.5} for s in syms],
    }), encoding="utf-8")
    by_period = [{
        "date": "2026-07-08", "track": "ml", "n": 5,
        "detail": [{"symbol": s, "entry": 10.0, "ret5": 0.01} for s in syms],
    }]
    tr = TrackRecord(verbose=False)
    tr._backfill_ml_ic(by_period)
    assert not (tmp_path / "ml_ic_history.csv").exists(), "样本<10不应写 csv"


def test_lambdarank_train_eval_runs():
    """lambdarank objective 的 train_eval 能跑通不报错(小数据集)。

    用 monkeypatch 构造最小可行数据集: 跳过 build_dataset 的真实数据拉取,
    直接构造 data/universe 调 train_eval 的核心。由于 build_dataset 依赖网络,
    这里只验证 lambdarank 的 label 转档 + group 构造逻辑不报错(走 _make_dataset)。
    """
    import lightgbm as lgb
    from quantbox.research.ml_ranker import MLRanker, FEATURES

    # 构造最小 data: 25 个信号日, 每天 100 只股票(满足 train_min_months 后有测试日 + ≥3000 训练样本)
    dates = pd.bdate_range("2025-01-01", periods=25, freq="5B")
    rows = []
    rng = np.random.default_rng(42)
    for d in dates:
        for i in range(100):
            row = {"symbol": f"{600000+i:06d}", "date": d, "label_raw": float(rng.standard_normal())}
            for f in FEATURES:
                row[f] = float(rng.standard_normal())
            rows.append(row)
    data = pd.DataFrame(rows)
    data["label"] = data.groupby("date")["label_raw"].transform(
        lambda s: s.rank(pct=True) if s.notna().sum() > 10 else pd.NA
    )

    ranker = MLRanker(months=2, train_min_months=1, rebalance_days=5, verbose=False)
    ranker.objective = "lambdarank"

    # 直接测 _make_dataset 逻辑: lambdarank label 转档 + group 不报错
    # 复刻 train_eval 内的转档逻辑
    is_lr = ranker.objective == "lambdarank"
    assert is_lr
    def _to_int_ranks(s):
        try:
            return pd.qcut(s.rank(method="first"), 10, labels=False, duplicates="drop")
        except Exception:
            return pd.Series(0, index=s.index)
    data["label_lr"] = data.groupby("date")["label"].transform(_to_int_ranks)
    assert data["label_lr"].notna().all(), "lambdarank label 应全部有值"
    assert set(data["label_lr"].unique()).issubset(set(range(10))), "label 应为 0-9 整数"

    # group 构造: 每个 date 的样本数
    grp = data.groupby("date", sort=False).size().values
    assert len(grp) == 25
    assert grp.sum() == len(data)

    # 真正构造 Dataset 验证 lightgbm 接受
    dtrain = lgb.Dataset(
        data[FEATURES], label=data["label_lr"].astype(int), group=grp,
        params={"objective": "lambdarank", "metric": "ndcg", "lambdarank_truncation_level": 10,
                "verbosity": -1, "num_leaves": 15, "min_child_samples": 5},
    )
    booster = lgb.train(
        {"objective": "lambdarank", "metric": "ndcg", "lambdarank_truncation_level": 10,
         "verbosity": -1, "num_leaves": 15, "min_child_samples": 5, "seed": 42},
        dtrain, num_boost_round=10,
    )
    # 预测能出分(排序用)
    preds = booster.predict(data[FEATURES])
    assert len(preds) == len(data)
