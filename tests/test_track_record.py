"""S3: track_record 价格口径校正测试。

核心校正点(对照 AI_HANDOFF_NEXT.md S3 要求):
1. _price_at 不再 `<= day` 回退旧 bar; 停牌/缺精确日期返回 None(对齐 screen_backtest._bar_at)
2. entry 用次日开盘价(旧实现误用收盘价), 涨停开盘标记 unfilled_limit_up
3. 指数 _idx_close_at 同样拆回退
4. 成本从 frozen config 的 cost_model 派生(佣金+印花税+滑点)

全部用合成 DataFrame 隔离, 不依赖真实数据/网络。
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from quantbox.core.cost_model import fee_model_from_config
from quantbox.core.models import Market
from quantbox.research.track_record import TrackRecord, _limit_pct

# 与 v1 config 一致的 cost_model
V1_COST = {
    "commission_bps": 2.5, "stamp_duty_sell_bps": 5.0, "slippage_bps": 5.0,
    "fill_rule": "next_trading_day_open", "eval_rule": "close",
}


def _make_store(stock_bars: dict[str, pd.DataFrame]) -> MagicMock:
    """造一个 mock DataStore, load(symbol) 返回指定 DataFrame 或 None。"""
    store = MagicMock()
    store.load.side_effect = lambda market, symbol, timeframe="1d": stock_bars.get(symbol)
    return store


def _df(rows: list[dict]) -> pd.DataFrame:
    """rows: [{date, open, close}, ...] -> DataFrame with DatetimeIndex."""
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")


def _idx_series(rows: list[dict]) -> pd.Series:
    """造沪深300指数 close 序列, index 为交易日。"""
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["close"]


# --------------------------------------------------------------------------- #
# _price_at: 不回退旧 bar
# --------------------------------------------------------------------------- #

def test_price_at_exact_match_returns_close():
    """有当日 bar -> 返回当日 close(精确匹配)。"""
    df = _df([
        {"date": "2026-07-08", "open": 10.0, "close": 10.5},
        {"date": "2026-07-10", "open": 11.0, "close": 11.5},
    ])
    tr = TrackRecord(store=_make_store({"002008": df}), verbose=False)
    assert tr._price_at("002008", "2026-07-10", "close") == 11.5
    assert tr._price_at("002008", "2026-07-10", "open") == 11.0


def test_price_at_no_bar_on_day_returns_none_not_old_bar():
    """关键: 当日停牌(无 bar) -> 返回 None, 不回退到上一根 bar 的旧价。

    旧实现 `<= day_ts` 会返回 07-08 的 close=10.5 冒充 07-10 的价, 这是 S3 要修的 bug。
    """
    df = _df([
        {"date": "2026-07-08", "open": 10.0, "close": 10.5},
        {"date": "2026-07-13", "open": 12.0, "close": 12.5},  # 07-10 缺 bar(停牌)
    ])
    tr = TrackRecord(store=_make_store({"002008": df}), verbose=False)
    assert tr._price_at("002008", "2026-07-10", "close") is None
    assert tr._price_at("002008", "2026-07-10", "open") is None


def test_price_at_missing_symbol_returns_none():
    tr = TrackRecord(store=_make_store({}), verbose=False)
    assert tr._price_at("999999", "2026-07-10") is None


def test_price_at_empty_df_returns_none():
    tr = TrackRecord(store=_make_store({"002008": pd.DataFrame()}), verbose=False)
    assert tr._price_at("002008", "2026-07-10") is None


def test_price_at_future_day_returns_none():
    """请求未来日 -> None(不回退)。"""
    df = _df([{"date": "2026-07-08", "open": 10.0, "close": 10.5}])
    tr = TrackRecord(store=_make_store({"002008": df}), verbose=False)
    assert tr._price_at("002008", "2026-07-20") is None


# --------------------------------------------------------------------------- #
# _idx_close_at: 同样不回退
# --------------------------------------------------------------------------- #

def test_idx_close_at_exact_match():
    idx = _idx_series([
        {"date": "2026-07-09", "close": 4000.0},
        {"date": "2026-07-10", "close": 4050.0},
    ])
    tr = TrackRecord(verbose=False)
    assert tr._idx_close_at(idx, "2026-07-10") == 4050.0


def test_idx_close_at_no_bar_returns_none():
    """指数缺精确日期 -> None(旧实现会回退到 07-09 的 4000.0, S3 修正为 None)。"""
    idx = _idx_series([
        {"date": "2026-07-09", "close": 4000.0},
        {"date": "2026-07-13", "close": 4100.0},  # 07-10 缺
    ])
    tr = TrackRecord(verbose=False)
    assert tr._idx_close_at(idx, "2026-07-10") is None


# --------------------------------------------------------------------------- #
# _trading_days_before / _trading_days_after
# --------------------------------------------------------------------------- #

def test_trading_days_after_skips_anchor():
    idx = _idx_series([
        {"date": "2026-07-09", "close": 4000.0},
        {"date": "2026-07-10", "close": 4050.0},
        {"date": "2026-07-13", "close": 4100.0},
    ])
    tr = TrackRecord(verbose=False)
    # anchor=07-09 不含在内, 第1个交易日 = 07-10
    assert tr._trading_days_after(idx, "2026-07-09", 1) == "2026-07-10"
    # 第2个 = 07-13(跳过周末)
    assert tr._trading_days_after(idx, "2026-07-09", 2) == "2026-07-13"
    assert tr._trading_days_after(idx, "2026-07-09", 3) is None  # 不足


def test_trading_days_before_returns_previous_trading_day():
    idx = _idx_series([
        {"date": "2026-07-09", "close": 4000.0},
        {"date": "2026-07-10", "close": 4050.0},
        {"date": "2026-07-13", "close": 4100.0},
    ])
    tr = TrackRecord(verbose=False)
    assert tr._trading_days_before(idx, "2026-07-10") == "2026-07-09"
    assert tr._trading_days_before(idx, "2026-07-13") == "2026-07-10"
    # 无前一交易日 -> None
    assert tr._trading_days_before(idx, "2026-07-09") is None


# --------------------------------------------------------------------------- #
# _entry_open: 次日开盘成交 + 涨停判定
# --------------------------------------------------------------------------- #

def test_entry_open_returns_open_with_slippage():
    """可成交 -> 返回 open * (1+slip), 含买入滑点抬价。"""
    df = _df([
        {"date": "2026-07-09", "open": 9.9, "close": 10.0},
        {"date": "2026-07-10", "open": 10.0, "close": 10.5},
    ])
    fees = fee_model_from_config(V1_COST)  # slippage_bps=5
    tr = TrackRecord(store=_make_store({"002008": df}), verbose=False, fees=fees)
    px, status = tr._entry_open("002008", "2026-07-10", "2026-07-09")
    assert status is None
    # open=10.0, slip=5bps -> 10.0 * 1.0005
    assert px == pytest.approx(10.005, abs=1e-6)


def test_entry_open_suspended_returns_none():
    """entry_day 无 bar(停牌) -> None + suspended。"""
    df = _df([{"date": "2026-07-09", "open": 10.0, "close": 10.5}])  # 07-10 缺
    tr = TrackRecord(store=_make_store({"002008": df}), verbose=False, fees=fee_model_from_config(V1_COST))
    px, status = tr._entry_open("002008", "2026-07-10", "2026-07-09")
    assert px is None
    assert status == "suspended"


def test_entry_open_limit_up_marks_unfilled():
    """开盘涨停(相对前日收盘 >= limit_pct) -> 不可成交 + unfilled_limit_up。

    对齐 screen_backtest :820-821: prev_close=10.0, open=10.99, 主板 9.7% 阈值。
    10.99/10.0 - 1 = 0.099 >= 0.097 -> 涨停买不进。
    """
    df = _df([
        {"date": "2026-07-09", "open": 9.9, "close": 10.0},
        {"date": "2026-07-10", "open": 10.99, "close": 11.0},
    ])
    tr = TrackRecord(store=_make_store({"002008": df}), verbose=False, fees=fee_model_from_config(V1_COST))
    px, status = tr._entry_open("002008", "2026-07-10", "2026-07-09")
    assert px is None
    assert status == "unfilled_limit_up"


def test_entry_open_just_below_limit_fills():
    """开盘刚好低于涨停阈值 -> 可成交(边界不误判)。"""
    df = _df([
        {"date": "2026-07-09", "open": 9.9, "close": 10.0},
        {"date": "2026-07-10", "open": 10.96, "close": 11.0},  # 9.6% < 9.7%
    ])
    tr = TrackRecord(store=_make_store({"002008": df}), verbose=False, fees=fee_model_from_config(V1_COST))
    px, status = tr._entry_open("002008", "2026-07-10", "2026-07-09")
    assert status is None
    assert px == pytest.approx(10.96 * 1.0005, abs=1e-6)


def test_entry_open_gem_uses_higher_limit():
    """创业板/科创板用 19.7% 阈值(代码 30x/688x)。"""
    assert _limit_pct("300001") == 0.197
    assert _limit_pct("688001") == 0.197
    assert _limit_pct("000001") == 0.097
    assert _limit_pct("600001") == 0.097


def test_entry_open_missing_prev_fails_closed():
    """缺前一日参考价(无法判定涨停) -> fail-closed, 不假成交。"""
    df = _df([{"date": "2026-07-10", "open": 10.0, "close": 10.5}])
    tr = TrackRecord(store=_make_store({"002008": df}), verbose=False, fees=fee_model_from_config(V1_COST))
    px, status = tr._entry_open("002008", "2026-07-10", None)
    assert px is None
    assert status == "missing_prev"


# --------------------------------------------------------------------------- #
# _net_return: 成本扣减(对齐 screen_backtest)
# --------------------------------------------------------------------------- #

def test_net_return_deducts_buy_commission_sell_commission_and_stamp():
    """最低佣金按透明的 10 万元名义金额计算，不能误当成每股 5 元。"""
    tr = TrackRecord(verbose=False, fees=fee_model_from_config(V1_COST))
    net, costs = tr._net_return(10.0, 11.0)
    assert costs["gross_return"] == pytest.approx(0.1)
    assert costs["assumed_position_notional"] == pytest.approx(100_000.0)
    assert costs["equivalent_qty"] == pytest.approx(10_000.0)
    assert costs["fee_buy"] == pytest.approx(25.0)
    assert costs["fee_sell"] == pytest.approx(82.5)
    assert costs["fee_buy_per_share"] == pytest.approx(0.0025)
    assert costs["fee_sell_per_share"] == pytest.approx(0.00825)
    assert 0.098 < net < 0.1


def test_net_return_respects_minimum_commission_at_small_notional():
    tr = TrackRecord(
        verbose=False,
        fees=fee_model_from_config(V1_COST),
        assumed_position_notional=1_000.0,
    )
    _net, costs = tr._net_return(10.0, 11.0)
    assert costs["fee_buy"] == pytest.approx(5.0)
    assert costs["fee_sell"] == pytest.approx(5.55)


def test_net_return_slippage_bps_5_from_config():
    """关键: 注入 frozen config 时 slippage_bps=5, 而非 ASHARE_FEES 的 10。"""
    tr = TrackRecord(verbose=False, fees=fee_model_from_config(V1_COST))
    assert tr.fees.slippage_bps == 5.0


def test_cost_audit_marks_provenance():
    """provenance 字段区分 config 派生 vs 回退。"""
    tr_cfg = TrackRecord(verbose=False, fees=fee_model_from_config(V1_COST))
    audit = tr_cfg._cost_audit()
    assert audit["provenance"] == "frozen_config"
    assert audit["slippage_bps"] == 5.0

    tr_fb = TrackRecord(verbose=False)
    assert tr_fb._cost_audit()["provenance"] == "fallback_no_config"


# =========================================================================== #
# S3 提交 2: 不可变 outcome artifact + 原子聚合
# =========================================================================== #

import hashlib
import json as _json

from quantbox.research.track_record import (
    OUTCOME_KIND,
    _outcome_sha,
    aggregate_outcomes,
    compute_outcome_artifact,
    current_outcome_artifact_path,
    outcome_artifact_path,
)


def _report_sha(report: dict) -> str:
    return hashlib.sha256(
        _json.dumps(report, ensure_ascii=False, sort_keys=True,
                    separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _screen_report(date: str, picks: list[dict], tracks: dict | None = None) -> dict:
    """造合成 screen report(新版多轨 schema)。"""
    return {
        "date": date, "universe_size": 100, "after_risk_filter": 50,
        "picks": picks, "tracks": tracks or {}, "data_warnings": [],
    }


def _seed_stock(store_mock, symbol: str, bars: list[dict]) -> None:
    """往 mock store 加一只股票的日线。"""
    existing = store_mock.load.side_effect
    df = _df(bars)

    def _load(market, sym, timeframe="1d"):
        if sym == symbol:
            return df
        return existing(market, sym, timeframe) if existing else None
    store_mock.load.side_effect = _load


def _make_track_store(stock_bars: dict[str, pd.DataFrame]) -> MagicMock:
    return _make_store(stock_bars)


# ---- outcome artifact 路径 ---- #

def test_outcome_artifact_path_uses_report_sha_and_as_of(tmp_path):
    """路径 = outcomes/<report_sha[:12]>/<eval_as_of>/outcome.json。"""
    sha = "a" * 64
    p = outcome_artifact_path(tmp_path, sha, "2026-07-14")
    assert p == tmp_path / "automation" / "outcomes" / "aaaaaaaaaaaa" / "2026-07-14" / "outcome.json"


# ---- compute_outcome_artifact: 基本契约 ---- #

def test_outcome_binds_report_sha_and_cost_and_provenance(tmp_path):
    """outcome 必须绑定 report_sha256/cost_model/entry 口径, 便于复算与审计。"""
    report = _screen_report("2026-07-08", [{"symbol": "002008", "name": "x", "score": 6.0}])
    report_sha = _report_sha(report)
    # 合成指数: 07-08/09/10/13/14/15..., 足够 T+5/T+20
    idx_dates = pd.bdate_range("2026-07-08", periods=30)
    idx = pd.Series(range(4000, 4000 + 30), index=idx_dates, dtype=float)
    # 合成个股: 07-09(前日) close=10, 07-10(entry) open=10.5 close=10.8, 后续递增
    bars = [{"date": str(d.date()), "open": 10.0 + i * 0.1, "close": 10.0 + i * 0.1 + 0.3}
            for i, d in enumerate(idx_dates)]
    tr = TrackRecord(
        store=_make_store({"002008": _df(bars)}), verbose=False,
        fees=fee_model_from_config(V1_COST),
    )
    outcome = compute_outcome_artifact(
        tr, report, report_sha, evaluation_as_of="2026-08-15",
        index_close=idx, reports_root=tmp_path,
    )
    assert outcome["kind"] == OUTCOME_KIND
    assert outcome["report_sha256"] == report_sha
    assert outcome["evaluation_as_of"] == "2026-08-15"
    assert outcome["signal_date"] == "2026-07-08"
    assert outcome["price_path"]["entry_rule"] == "next_trading_day_open_with_slippage"
    assert outcome["price_path"]["cost_model"]["provenance"] == "frozen_config"
    assert outcome["price_path"]["cost_model"]["slippage_bps"] == 5.0
    assert outcome["price_path"]["cost_model"]["assumed_position_notional"] == 100_000.0
    assert outcome["schema_version"] == 2
    assert "outcome_sha256" in outcome  # 自引用 hash


def test_pending_horizon_exposes_diagnostic_mark_without_maturing(tmp_path):
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    dates = pd.bdate_range("2026-07-08", periods=30)
    idx = pd.Series([4000.0 + i * 4 for i in range(30)], index=dates)
    bars = [
        {"date": str(d.date()), "open": 10.0 + i * 0.05, "close": 10.2 + i * 0.08}
        for i, d in enumerate(dates)
    ]
    tr = TrackRecord(
        store=_make_store({"002008": _df(bars)}), verbose=False,
        fees=fee_model_from_config(V1_COST),
    )
    outcome = compute_outcome_artifact(
        tr, report, report_sha, evaluation_as_of="2026-07-14",
        index_close=idx[idx.index <= pd.Timestamp("2026-07-14")],
        reports_root=tmp_path,
        trading_calendar=dates,
    )

    smart = outcome["per_track"]["smart"]
    assert smart["horizons"]["5"]["status"] == "pending"
    mark = smart["mark_to_market"]
    assert mark["diagnostic_only"] is True
    assert mark["status"] == "available"
    assert mark["n_marked"] == 1
    assert mark["n_entered"] == 1
    assert mark["net_return"] is not None
    assert mark["excess_return"] is not None
    assert outcome["diagnostic_policy"]["eligible_for_promotion"] is False


def test_outcome_self_hash_is_stable(tmp_path):
    """outcome_sha256 是 canonical JSON 的 sha256, 稳定可复算(对齐 observer)。"""
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.0} for d in idx.index]
    tr = TrackRecord(store=_make_store({"002008": _df(bars)}), verbose=False,
                     fees=fee_model_from_config(V1_COST))
    o1 = compute_outcome_artifact(tr, report, report_sha, "2026-08-15", idx, tmp_path)
    o2 = compute_outcome_artifact(tr, report, report_sha, "2026-08-15", idx, tmp_path)
    assert o1["outcome_sha256"] == o2["outcome_sha256"]


def test_valid_v1_outcome_migration_preserves_old_file_and_writes_v2(tmp_path):
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    sha = _report_sha(report)
    dates = pd.bdate_range("2026-07-08", periods=30)
    idx = pd.Series([4000.0 + i for i in range(30)], index=dates)
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.2} for d in dates]
    tr = TrackRecord(
        store=_make_store({"002008": _df(bars)}), verbose=False,
        fees=fee_model_from_config(V1_COST),
    )
    current = compute_outcome_artifact(
        tr, report, sha, "2026-08-15", idx, tmp_path,
    )
    path = outcome_artifact_path(tmp_path, sha, "2026-08-15")
    legacy = dict(current)
    legacy.pop("status", None)
    legacy["schema_version"] = 1
    legacy.pop("diagnostic_policy", None)
    for track in (legacy.get("per_track") or {}).values():
        track.pop("mark_to_market", None)
        for symbol in track.get("per_symbol") or []:
            symbol.pop("mark_to_market", None)
    legacy["outcome_sha256"] = _outcome_sha(legacy)
    path.write_text(_json.dumps(legacy, ensure_ascii=False), encoding="utf-8")
    legacy_bytes = path.read_bytes()

    migrated = compute_outcome_artifact(
        tr, report, sha, "2026-08-15", idx, tmp_path,
    )
    migrated_path = outcome_artifact_path(
        tmp_path, sha, "2026-08-15", schema_version=2,
    )

    assert migrated["schema_version"] == 2
    assert migrated["status"] == "ok"
    assert migrated.get("idempotent_reuse") is not True
    assert migrated["outcome_sha256"] != legacy["outcome_sha256"]
    assert path.is_file()
    assert path.read_bytes() == legacy_bytes
    assert migrated_path.is_file()
    assert migrated_path != path
    assert migrated["schema_migration"] == {
        "from_schema_version": 1,
        "source_artifact": "outcome.json",
        "source_file_sha256": hashlib.sha256(legacy_bytes).hexdigest(),
        "source_outcome_sha256": legacy["outcome_sha256"],
        "source_preserved": True,
    }
    assert current_outcome_artifact_path(
        tmp_path, sha, "2026-08-15",
    ) == migrated_path

    migrated_bytes = migrated_path.read_bytes()
    reused = compute_outcome_artifact(
        tr, report, sha, "2026-08-15", idx, tmp_path,
    )
    assert reused["status"] == "already_present"
    assert reused["idempotent_reuse"] is True
    assert path.read_bytes() == legacy_bytes
    assert migrated_path.read_bytes() == migrated_bytes

    aggregate = aggregate_outcomes(tmp_path, "2026-08-15")
    assert aggregate["n_outcomes"] == 1
    assert aggregate["source_artifacts"] == [migrated["outcome_sha256"]]


def test_current_outcome_rejects_tampered_versioned_sibling(tmp_path):
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    sha = _report_sha(report)
    dates = pd.bdate_range("2026-07-08", periods=30)
    idx = pd.Series([4000.0 + i for i in range(30)], index=dates)
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.2} for d in dates]
    tr = TrackRecord(
        store=_make_store({"002008": _df(bars)}), verbose=False,
        fees=fee_model_from_config(V1_COST),
    )
    compute_outcome_artifact(tr, report, sha, "2026-08-15", idx, tmp_path)
    versioned = outcome_artifact_path(
        tmp_path, sha, "2026-08-15", schema_version=2,
    )
    versioned.write_text("{\"schema_version\": 2}", encoding="utf-8")

    from quantbox.research.track_record import TrackRecordError

    with pytest.raises(TrackRecordError, match="mismatch"):
        current_outcome_artifact_path(tmp_path, sha, "2026-08-15")


# ---- 幂等: 同 (report_sha, as_of) 不重算 ---- #

def test_outcome_idempotent_second_call_already_present(tmp_path):
    """同 (report_sha, eval_as_of) 第二次调用 -> already_present, 不重算(对齐 observer)。"""
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.0} for d in idx.index]
    tr = TrackRecord(store=_make_store({"002008": _df(bars)}), verbose=False,
                     fees=fee_model_from_config(V1_COST))

    r1 = compute_outcome_artifact(tr, report, report_sha, "2026-08-15", idx, tmp_path)
    assert r1["status"] == "ok"
    r2 = compute_outcome_artifact(tr, report, report_sha, "2026-08-15", idx, tmp_path)
    assert r2["status"] == "already_present"
    assert r2["idempotent_reuse"] is True
    # artifact 文件存在且未被覆盖
    p = outcome_artifact_path(tmp_path, report_sha, "2026-08-15")
    assert p.is_file()


def test_outcome_force_reruns_when_forced(tmp_path):
    """force=True 时重算(对齐 observer force 语义)。"""
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.0} for d in idx.index]
    tr = TrackRecord(store=_make_store({"002008": _df(bars)}), verbose=False,
                     fees=fee_model_from_config(V1_COST))
    compute_outcome_artifact(tr, report, report_sha, "2026-08-15", idx, tmp_path)
    r2 = compute_outcome_artifact(tr, report, report_sha, "2026-08-15", idx, tmp_path, force=True)
    assert r2["status"] == "ok"
    assert r2.get("idempotent_reuse") is not True


# ---- 防未来: eval_day 在 as_of 之后算未来数据被拒 ---- #

def test_outcome_future_eval_marked_pending(tmp_path):
    """eval_day 超过 evaluation_as_of -> 该 horizon 标 pending, 不算收益(防未来)。"""
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    # 指数只到 07-20, T+20 eval_day 在 07-20 之后但 as_of=07-15 -> 未到期
    idx = pd.Series([4000.0 + i for i in range(10)],
                    index=pd.bdate_range("2026-07-08", periods=10))
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.0} for d in idx.index]
    tr = TrackRecord(store=_make_store({"002008": _df(bars)}), verbose=False,
                     fees=fee_model_from_config(V1_COST))
    outcome = compute_outcome_artifact(
        tr, report, report_sha, evaluation_as_of="2026-07-15", index_close=idx,
        reports_root=tmp_path,
    )
    # T+5 entry=07-09, eval=07-16(在 as_of=07-15 之后) -> pending
    per = outcome["per_track"]["smart"]["horizons"]["5"]
    assert per["status"] == "pending"


def test_outcome_materializes_pending_before_next_open(tmp_path):
    """Signal-day close creates a pending artifact without inventing entry prices."""
    idx = _idx_series([
        {"date": "2026-07-15", "close": 4000.0},
        {"date": "2026-07-16", "close": 4010.0},
    ])
    calendar = pd.bdate_range("2026-07-15", periods=30)
    report = _screen_report("2026-07-16", [{"symbol": "600000"}])
    report_sha = _report_sha(report)
    tr = TrackRecord(
        store=_make_track_store({}), verbose=False,
        fees=fee_model_from_config(V1_COST),
    )

    outcome = compute_outcome_artifact(
        tr, report, report_sha, evaluation_as_of="2026-07-16",
        index_close=idx, reports_root=tmp_path, trading_calendar=calendar,
    )

    assert outcome["entry_day"] == "2026-07-17"
    smart = outcome["per_track"]["smart"]
    assert smart["horizons"]["5"]["status"] == "pending"
    assert smart["horizons"]["5"]["eval_day"] == "2026-07-24"
    assert smart["horizons"]["20"]["eval_day"] == "2026-08-14"
    assert smart["n_filled"] == 0
    assert smart["per_symbol"][0]["status"] == "pending_entry"
    assert smart["per_symbol"][0]["entry_px"] is None


def test_entry_fill_coverage_is_known_while_horizons_pending(tmp_path):
    """After next open, execution coverage is visible before T+5 matures."""
    idx = _idx_series([
        {"date": "2026-07-16", "close": 4000.0},
        {"date": "2026-07-17", "close": 4010.0},
    ])
    calendar = pd.bdate_range("2026-07-16", periods=30)
    bars = _df([
        {"date": "2026-07-16", "open": 10.0, "close": 10.0},
        {"date": "2026-07-17", "open": 10.1, "close": 10.2},
    ])
    tr = TrackRecord(
        store=_make_track_store({"600000": bars}), verbose=False,
        fees=fee_model_from_config(V1_COST),
    )
    report = _screen_report("2026-07-16", [{"symbol": "600000"}])

    outcome = compute_outcome_artifact(
        tr, report, _report_sha(report), evaluation_as_of="2026-07-17",
        index_close=idx, reports_root=tmp_path, trading_calendar=calendar,
    )

    smart = outcome["per_track"]["smart"]
    assert smart["n_filled"] == 1
    assert smart["fill_coverage"] == 1.0
    assert smart["horizons"]["5"]["status"] == "pending"
    assert smart["per_symbol"][0]["status"] == "entered_pending"


def test_outcome_rejects_future_as_of(tmp_path):
    """evaluation_as_of 超过指数最后交易日 -> fail-closed(防用未知指数当基准)。

    指数到 07-10, entry_day=07-09 可解析, 但 as_of=2099 远超指数覆盖 -> 拒绝。
    """
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    idx = pd.Series([4000.0, 4010.0, 4020.0],
                    index=pd.to_datetime(["2026-07-08", "2026-07-09", "2026-07-10"]))
    tr = TrackRecord(store=_make_store({}), verbose=False)
    from quantbox.research.track_record import TrackRecordError
    with pytest.raises(TrackRecordError, match="beyond index"):
        compute_outcome_artifact(
            tr, report, report_sha, evaluation_as_of="2099-12-31",
            index_close=idx, reports_root=tmp_path,
        )


# ---- 指数缺失整期 fail-closed ---- #

def test_outcome_index_missing_fails_closed(tmp_path):
    """指数缺 entry_day 的 bar -> 整期 fail-closed, 不把基准缺失当 0。

    指数有 07-08 和 07-10(跳过 entry_day=07-09): _trading_days_after 能解析
    entry_day=07-09, 但 _idx_close_at(07-09) 精确匹配失败 -> 触发 index fail。
    """
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    idx = pd.Series([4000.0, 4010.0],
                    index=pd.to_datetime(["2026-07-08", "2026-07-10"]))
    bars = [{"date": "2026-07-09", "open": 10.0, "close": 10.5},
            {"date": "2026-07-10", "open": 10.5, "close": 11.0}]
    tr = TrackRecord(store=_make_store({"002008": _df(bars)}), verbose=False,
                     fees=fee_model_from_config(V1_COST))
    from quantbox.research.track_record import TrackRecordError
    with pytest.raises(TrackRecordError, match="index"):
        compute_outcome_artifact(
            tr, report, report_sha, evaluation_as_of="2026-08-15",
            index_close=idx, reports_root=tmp_path,
        )


# ---- 聚合可从 artifacts 重建 ---- #

def test_aggregate_rebuilds_from_artifacts(tmp_path):
    """删掉 track_record.json, 从 outcomes 重建一致的聚合。"""
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0 + i * 0.1, "close": 10.0 + i * 0.1 + 0.3}
            for i, d in enumerate(idx.index)]
    tr = TrackRecord(store=_make_store({"002008": _df(bars)}), verbose=False,
                     fees=fee_model_from_config(V1_COST))
    compute_outcome_artifact(tr, report, report_sha, "2026-08-15", idx, tmp_path)

    # 第一次聚合
    agg1 = aggregate_outcomes(tmp_path, evaluation_as_of="2026-08-15")
    assert agg1["n_outcomes"] == 1
    # 删聚合文件, 重建应一致
    agg_path = tmp_path / "track_record.json"
    if agg_path.exists():
        agg_path.unlink()
    agg2 = aggregate_outcomes(tmp_path, evaluation_as_of="2026-08-15")
    assert agg2["n_outcomes"] == 1
    assert agg2["source_artifacts"] == agg1["source_artifacts"]


def test_aggregate_atomic_write(tmp_path):
    """聚合文件必须原子写(tmp+replace), 不留半截 JSON。"""
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.0} for d in idx.index]
    tr = TrackRecord(store=_make_store({"002008": _df(bars)}), verbose=False,
                     fees=fee_model_from_config(V1_COST))
    compute_outcome_artifact(tr, report, report_sha, "2026-08-15", idx, tmp_path)
    aggregate_outcomes(tmp_path, evaluation_as_of="2026-08-15")
    agg_path = tmp_path / "track_record.json"
    assert agg_path.is_file()
    # 必须是合法 JSON(原子写后无半截)
    _json.loads(agg_path.read_text(encoding="utf-8"))
    # 无残留 tmp
    assert not (tmp_path / "track_record.json.tmp").exists()


# ---- 少样本不输出"有效" ---- #

def test_aggregate_marks_small_sample_inconclusive(tmp_path):
    """n_periods < 5 时统计字段标 null, 不下"有效"结论。"""
    report = _screen_report("2026-07-08", [{"symbol": "002008", "score": 6.0}])
    report_sha = _report_sha(report)
    idx = pd.Series([4000.0 + i for i in range(30)],
                    index=pd.bdate_range("2026-07-08", periods=30))
    bars = [{"date": str(d.date()), "open": 10.0, "close": 10.0} for d in idx.index]
    tr = TrackRecord(store=_make_store({"002008": _df(bars)}), verbose=False,
                     fees=fee_model_from_config(V1_COST))
    compute_outcome_artifact(tr, report, report_sha, "2026-08-15", idx, tmp_path)
    agg = aggregate_outcomes(tmp_path, evaluation_as_of="2026-08-15")
    # 只有 1 期 < 5 -> 不下结论
    assert agg["inconclusive_small_sample"] is True
