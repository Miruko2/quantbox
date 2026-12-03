# -*- coding: utf-8 -*-
"""funding 空洞可填性判定：REST 保留下限、跨所替代、永久不可达。

这些测试钉的是一个结论：`2025-09-07~2026-04-07` 那段空洞**补不上**，而且
"以后再拉"这条路不存在。既有登记的 reason 文本（`api_lookback_limit_at_
backfill_time_2026-08-18`）读起来像可以重试，那会让下一个人白花一个会话。
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from quantbox.data.funding_gap_feasibility import (
    MAX_SUBSTITUTION_ERR_OVER_LEVEL,
    FundingGapFeasibilityError,
    assess_funding_gap_feasibility,
    assess_gap_fillability,
    measure_rest_retention_floor,
    okx_binance_funding_agreement,
    substitution_verdict,
)

FLOOR_MS = int(pd.Timestamp("2026-05-18 08:00", tz="UTC").value // 1_000_000)


def _paged_fetcher(floor_ms: int = FLOOR_MS, step_h: int = 8, page: int = 100):
    """假 OKX funding-rate-history：翻到 floor 就返回空页（服务端保留下限的形状）。"""

    def fetch(url: str, params: dict) -> dict:
        cursor = int(params["after"]) if "after" in params else None
        newest = cursor if cursor is not None else floor_ms + page * 5 * step_h * 3_600_000
        stamps = [
            newest - i * step_h * 3_600_000 for i in range(1, page + 1)
        ]
        stamps = [s for s in stamps if s >= floor_ms]
        return {"code": "0", "data": [{"fundingTime": str(s)} for s in stamps]}

    return fetch


# --- REST 保留下限 ---


def test_shared_floor_across_symbols_means_server_side_retention():
    """多个 instId 停在同一时刻 = 服务端保留下限，不是逐币历史短。

    这个区分是决定性的：前者永远不会往回长（空洞永久不可达），后者只说明某个币
    上市晚。两者对"能不能填"的含义完全相反。
    """
    res = measure_rest_retention_floor(
        ["AAVE-USDT-SWAP", "ATOM-USDT-SWAP", "SOL-USDT-SWAP"],
        fetch_json=_paged_fetcher(), sleep_s=0.0,
    )
    assert res["shared_floor"] == "2026-05-18 08:00:00"
    assert res["distinct_floors"] == ["2026-05-18 08:00:00"]
    for row in res["per_symbol"].values():
        assert row["exhausted"] is True, "必须真的翻到底，否则下限可能是翻页预算"
        assert row["error"] is None


def test_per_symbol_floors_are_not_reported_as_a_shared_floor():
    """守卫：各币下限不同时不得报 shared_floor（那就成了误判永久不可达）。"""
    floors = {
        "A-USDT-SWAP": FLOOR_MS,
        "B-USDT-SWAP": FLOOR_MS + 30 * 24 * 3_600_000,
    }

    def fetch(url: str, params: dict) -> dict:
        return _paged_fetcher(floors[params["instId"]])(url, params)

    res = measure_rest_retention_floor(
        list(floors), fetch_json=fetch, sleep_s=0.0
    )
    assert res["shared_floor"] is None
    assert len(res["distinct_floors"]) == 2


def test_retention_probe_records_pagination_budget_exhaustion():
    """翻页预算用尽必须能被看出来——否则我们自己的预算会冒充服务端下限。

    这正是 §3.5 Bug C 那一类错误的形状（`--max-pages` 把追赶上界伪装成数据边界）。
    """
    res = measure_rest_retention_floor(
        ["A-USDT-SWAP"],
        fetch_json=_paged_fetcher(floor_ms=0),  # 永不见底
        max_pages=3, sleep_s=0.0,
    )
    assert res["per_symbol"]["A-USDT-SWAP"]["pages_walked"] == 3
    assert res["per_symbol"]["A-USDT-SWAP"]["exhausted"] is False


def test_retention_probe_records_network_errors_without_pretending_a_floor():
    def boom(url: str, params: dict) -> dict:
        raise TimeoutError("probe timed out")

    res = measure_rest_retention_floor(
        ["A-USDT-SWAP"], fetch_json=boom, sleep_s=0.0
    )
    row = res["per_symbol"]["A-USDT-SWAP"]
    assert row["oldest_reachable"] is None
    assert "TimeoutError" in row["error"]
    assert res["shared_floor"] is None


def test_retention_probe_needs_at_least_one_symbol():
    with pytest.raises(FundingGapFeasibilityError, match="at least one instId"):
        measure_rest_retention_floor([], fetch_json=_paged_fetcher(), sleep_s=0.0)


# --- 跨所一致性与替代判定 ---


def _write_funding(path, index, rates):
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"rate": rates}, index=pd.DatetimeIndex(index)).to_parquet(path)


def _corpus(tmp_path, *, okx_rates, bnc_rates, symbol="BTC", bnc_symbol="BTCUSDT"):
    idx = pd.date_range("2024-01-01", periods=len(okx_rates), freq="8h")
    _write_funding(
        tmp_path / "crypto_perp" / "okx" / f"{symbol}-USDT-SWAP" / "funding.parquet",
        idx, okx_rates,
    )
    _write_funding(
        tmp_path / "crypto_perp" / "binance" / bnc_symbol / "funding.parquet",
        idx, bnc_rates,
    )
    return idx


def test_agreement_reports_error_relative_to_the_level_being_replaced(tmp_path):
    """关键量是 err/level，不是相关系数。

    相关系数去掉了均值，容易看着还行；而替代的后果是**逐期费率被换掉**，所以要看
    误差相对水位本身有多大。真实语料实测 0.86 —— 误差和被替代量同量级。
    """
    rng = pd.Series(range(400))
    okx = [0.0001 * (1 + 0.1 * (i % 7)) for i in rng]
    bnc = [v + 0.00008 * (1 if i % 2 else -1) for i, v in enumerate(okx)]
    _corpus(tmp_path, okx_rates=okx, bnc_rates=bnc)

    res = okx_binance_funding_agreement(
        ["BTC"], root=tmp_path, overlap_end="2030-01-01"
    )
    assert res["n_symbols_measured"] == 1
    row = res["per_symbol"]["BTC"]
    assert row["status"] == "measured"
    assert row["mad_bps"] == pytest.approx(0.8, abs=0.05)
    assert row["okx_abs_level_bps"] == pytest.approx(1.3, abs=0.1)
    assert res["median_err_over_level"] == pytest.approx(0.8 / 1.3, rel=0.05)


def test_agreement_only_uses_the_overlap_before_the_gap(tmp_path):
    """重叠期必须截在空洞左沿：之后 OKX 没有数据，比下去只是在比 NaN 的补集。"""
    idx = _corpus(
        tmp_path,
        okx_rates=[0.0001] * 300,
        bnc_rates=[0.00011] * 300,
    )
    cut = idx[150]
    res = okx_binance_funding_agreement(["BTC"], root=tmp_path, overlap_end=cut)
    assert res["per_symbol"]["BTC"]["n_settlements"] == 150


def test_agreement_flags_thin_overlap_instead_of_reporting_a_number(tmp_path):
    _corpus(tmp_path, okx_rates=[0.0001] * 20, bnc_rates=[0.0001] * 20)
    with pytest.raises(FundingGapFeasibilityError, match="enough OKX/Binance overlap"):
        okx_binance_funding_agreement(["BTC"], root=tmp_path, overlap_end="2030-01-01")


def test_agreement_marks_missing_corpus_and_unmapped_symbols(tmp_path):
    _corpus(tmp_path, okx_rates=[0.0001] * 300, bnc_rates=[0.00011] * 300)
    res = okx_binance_funding_agreement(
        ["BTC", "ETH", "NOT_A_SYMBOL"], root=tmp_path, overlap_end="2030-01-01"
    )
    assert res["per_symbol"]["ETH"]["status"] == "missing_corpus"
    assert res["per_symbol"]["NOT_A_SYMBOL"]["status"] == "no_binance_mapping"


def test_constant_series_reports_null_correlation_not_nan(tmp_path):
    """零方差 -> 相关系数无定义 -> 必须记 None。

    `json.dumps` 会把 NaN 写成裸 `NaN`，那是非法 JSON：制品当场看着正常，等到
    下游解析时才炸。审计制品最坏的失效方式就是这种延迟损坏。
    """
    _corpus(tmp_path, okx_rates=[0.0001] * 300, bnc_rates=[0.00018] * 300)
    res = okx_binance_funding_agreement(
        ["BTC"], root=tmp_path, overlap_end="2030-01-01"
    )
    assert res["per_symbol"]["BTC"]["correlation"] is None
    assert res["median_correlation"] is None
    assert res["n_symbols_with_correlation"] == 0
    # 制品必须是合法 JSON（NaN 会让这一步产出非法文本）
    assert "NaN" not in json.dumps(res, allow_nan=False)


def test_substitution_rejected_when_error_rivals_the_level():
    """实测值 0.86 必须被拒，而且判定对阈值不敏感（高出 8.6 倍）。"""
    verdict = substitution_verdict({"median_err_over_level": 0.86})
    assert verdict["acceptable"] is False
    assert "CROSS_EXCHANGE_FUNDING_SUBSTITUTION_REJECTED" in verdict["blocker"]
    assert verdict["margin_factor"] == pytest.approx(8.6, rel=0.01)
    # 阈值放宽到 0.5 仍然拒 -> 结论不依赖阈值取值
    assert substitution_verdict(
        {"median_err_over_level": 0.86}, max_err_over_level=0.5
    )["acceptable"] is False


def test_substitution_accepted_when_error_is_genuinely_small():
    """守卫：这不是一道"什么都拒"的门。误差真的小就该放行。"""
    verdict = substitution_verdict({"median_err_over_level": 0.02})
    assert verdict["acceptable"] is True
    assert verdict["blocker"] is None
    assert MAX_SUBSTITUTION_ERR_OVER_LEVEL == 0.10


# --- 单空洞判定 ---


def test_gap_beyond_the_rest_floor_with_dead_cdn_is_permanently_unreachable():
    """三条同时成立才判永久不可达：CDN 仍空 + 右沿在下限之前 + 替代不可接受。"""
    res = assess_gap_fillability(
        {
            "inst_id": "AAVE-USDT-SWAP",
            "after": "2025-09-07 16:00:00",
            "before": "2026-04-07 08:00:00",
            "reason": "okx_cdn_swaprate_stopped_publishing_2025-09-07",
        },
        rest_floor="2026-05-18 08:00:00",
        cdn_still_empty=True,
        substitution_ok=False,
    )
    assert res["reachability"] == "beyond_rest_retention_floor"
    assert res["verdict"] == "permanently_unreachable"


def test_misleading_registered_reason_is_called_out():
    """`at_backfill_time` 读起来像可以重试，判定为永久不可达时必须标出来。

    不改登记（那必须人工），但要让读的人看见这条 reason 会误导。
    """
    res = assess_gap_fillability(
        {
            "inst_id": "ATOM-USDT-SWAP",
            "after": "2025-09-07 16:00:00",
            "before": "2026-05-18 08:00:00",
            "reason": "okx_cdn_stopped_plus_api_lookback_limit_at_backfill_time_2026-08-18",
        },
        rest_floor="2026-05-18 08:00:00",
        cdn_still_empty=True,
        substitution_ok=False,
    )
    assert res["verdict"] == "permanently_unreachable"
    assert res["registered_reason_is_misleading"] is True


def test_gap_extending_past_the_floor_is_only_partially_reachable():
    """右沿晚于下限 = REST 能覆盖一段尾巴，交人工看是否缩窄登记。"""
    res = assess_gap_fillability(
        {
            "inst_id": "X-USDT-SWAP",
            "after": "2025-09-07 16:00:00",
            "before": "2026-08-01 08:00:00",
            "reason": "whatever",
        },
        rest_floor="2026-05-18 08:00:00",
        cdn_still_empty=True,
        substitution_ok=False,
    )
    assert res["reachability"] == "partially_reachable_via_rest"
    assert res["verdict"] == "needs_manual_review"


def test_unmeasured_floor_does_not_produce_a_permanent_verdict():
    """没测到下限就不给永久判定：宁可让人工白看一次，也不要凭空定案。"""
    res = assess_gap_fillability(
        {"inst_id": "X", "after": "2025-01-01", "before": "2025-02-01", "reason": ""},
        rest_floor=None, cdn_still_empty=True, substitution_ok=False,
    )
    assert res["reachability"] == "unknown_rest_floor_not_measured"
    assert res["verdict"] == "needs_manual_review"


# --- 汇总 ---


def test_full_assessment_never_touches_the_registry(tmp_path):
    _corpus(tmp_path, okx_rates=[0.0001 * (1 + 0.1 * (i % 7)) for i in range(400)],
            bnc_rates=[0.0001 * (1 + 0.1 * (i % 7)) + 0.00008 for i in range(400)])
    registry = (
        tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "funding_known_gaps.json"
    )
    payload = {
        "gaps": [{
            "after": "2025-09-07 16:00:00",
            "before": "2026-04-07 08:00:00",
            "reason": "okx_cdn_swaprate_stopped_publishing_2025-09-07",
        }]
    }
    registry.write_text(json.dumps(payload), encoding="utf-8")
    before = registry.read_bytes()

    report = assess_funding_gap_feasibility(
        symbols=["BTC"], overlap_end="2030-01-01",
        rest_floor="2026-05-18 08:00:00", cdn_still_empty=True,
        root=tmp_path, reports_root=tmp_path / "reports",
    )
    assert report["writes_registry"] is False
    assert registry.read_bytes() == before, "判定模块绝不允许改登记"
    assert report["n_gaps"] == 1
    assert report["n_permanently_unreachable"] == 1
    assert report["substitution_verdict"]["acceptable"] is False
    assert "Binance-native corpus" in report["recommendation"]
    assert (tmp_path / "reports" / "funding_gap_feasibility").exists()


def test_report_separates_material_gaps_from_trivial_ones(tmp_path):
    """不可达 != 有后果：2~4 天的小洞不能和 7 个月的洞并列成一句"50 个全不可达"。"""
    _corpus(tmp_path, okx_rates=[0.0001 * (1 + 0.1 * (i % 7)) for i in range(400)],
            bnc_rates=[0.0001 * (1 + 0.1 * (i % 7)) + 0.00008 for i in range(400)])
    registry = (
        tmp_path / "crypto_perp" / "okx" / "BTC-USDT-SWAP" / "funding_known_gaps.json"
    )
    registry.write_text(json.dumps({"gaps": [
        {"after": "2022-02-22 08:00:00", "before": "2022-02-26 00:00:00",
         "reason": "okx_cdn_missing_publish_window_2022-02"},
        {"after": "2025-09-07 16:00:00", "before": "2026-04-07 08:00:00",
         "reason": "okx_cdn_swaprate_stopped_publishing_2025-09-07"},
    ]}), encoding="utf-8")

    report = assess_funding_gap_feasibility(
        symbols=["BTC"], overlap_end="2030-01-01",
        rest_floor="2026-05-18 08:00:00", cdn_still_empty=True,
        root=tmp_path, reports_root=tmp_path / "reports",
    )
    assert report["impact"]["material_gaps_over_30d"] == 1
    assert report["impact"]["trivial_gaps_under_30d"] == 1
    assert report["impact"]["longest_gap_days"] == pytest.approx(211.67, abs=0.1)
    short = next(g for g in report["gaps"] if g["after"].startswith("2022"))
    assert short["duration_days"] == pytest.approx(3.67, abs=0.01)
    assert short["settlements_lost_at_8h"] == 11
