"""PIT 动态币池构建器测试（crossasset_epoch_v2 U3-B）。

验证 crossasset_epoch_v2_protocol.json 的 PIT 资格规则：
- 上市前不可交易（pre_listing 排除）
- 至少 180 天历史（insufficient_history 排除）
- 过去 30 天滚动成交额/数据完整性达门槛
- 排除稳定币/股票代币/商品/杠杆代币（excluded_base）
- 不得使用未来信息（调仓日只用当时已知数据）

关键防 p-hack 断言：调仓日的 universe 只含当日已满足资格的币，
不包含未来才上市或未来才满足流动性的币。
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from quantbox.research.universe_snapshot import (
    EXCLUDED_BASES,
    MIN_DATA_INTEGRITY_RATIO,
    MIN_HISTORY_DAYS,
    ROLLING_LIQUIDITY_THRESHOLD_USDT,
    ROLLING_LIQUIDITY_WINDOW_DAYS,
    compute_universe_snapshot,
)


def _make_spec(symbol: str, base: str, list_time_ms: int, state: str = "live") -> dict:
    """构造合成 specs.jsonl 条目。"""
    inst_id = symbol.replace("/", "-") + "-SWAP"
    return {
        "captured_at": "2026-07-12T00:00:00+00:00",
        "okx": {
            "baseCcy": "", "ctVal": "1", "ctValCcy": base,
            "instId": inst_id, "instType": "SWAP", "listTime": str(list_time_ms),
            "settleCcy": "USDT", "state": state,
        },
        "unified": {
            "active": True, "base": base, "id": inst_id, "linear": True,
            "settle": "USDT", "swap": True, "symbol": symbol,
        },
        "spec_hash": "test",
    }


def _make_ohlcv(start: datetime, end: datetime, vol_per_bar: float = 100.0) -> pd.DataFrame:
    """构造合成 1h OHLCV，含 volume 和 close。"""
    idx = pd.date_range(start, end, freq="1h")
    n = len(idx)
    return pd.DataFrame({
        "open": [100.0] * n,
        "high": [101.0] * n,
        "low": [99.0] * n,
        "close": [100.0] * n,
        "volume": [vol_per_bar] * n,
    }, index=idx)


def _write_full_dimensions(sym_dir: Path, start: datetime, end: datetime,
                           *, funding_gap: tuple[datetime, datetime] | None = None):
    """写 mark/index/basis(1h) + funding(8h) + costs.json，使 symbol 满足全维度资格。

    funding_gap: 可选 (after, before)，在该区间内不生成 funding 观测，模拟空洞。
    """
    idx = pd.date_range(start, end, freq="1h")
    n = len(idx)
    for name in ("mark", "index"):
        pd.DataFrame({"open": [100.0] * n, "high": [101.0] * n,
                      "low": [99.0] * n, "close": [100.0] * n}, index=idx
                     ).to_parquet(sym_dir / f"{name}_1h.parquet")
    pd.DataFrame({"contract_close": [100.0] * n, "mark_close": [100.0] * n,
                  "index_close": [100.0] * n, "mark_basis_bps": [1.0] * n,
                  "contract_basis_bps": [1.0] * n}, index=idx
                 ).to_parquet(sym_dir / "basis_1h.parquet")
    fidx = pd.date_range(start, end, freq="8h")
    if funding_gap is not None:
        a, b = funding_gap
        fidx = fidx[(fidx < a) | (fidx > b)]
    pd.DataFrame({"rate": [0.0001] * len(fidx)}, index=fidx).to_parquet(sym_dir / "funding.parquet")
    (sym_dir / "costs.json").write_text(json.dumps({"base": {}, "2x": {}}), encoding="utf-8")


@pytest.fixture
def tmp_perp_root(tmp_path):
    """构造临时 perp 数据目录，含 2 个 symbol 的 specs + ohlcv。"""
    root = tmp_path / "data" / "crypto_perp" / "okx"
    root.mkdir(parents=True)

    # symbol A: 2021-01-01 上市，base=ABC，足够历史和高流动性
    sym_a = "ABC/USDT"
    dir_a = root / "ABC-USDT-SWAP"
    dir_a.mkdir()
    list_a = int(datetime(2021, 1, 1).timestamp() * 1000)
    (dir_a / "specs.jsonl").write_text(json.dumps(_make_spec(sym_a, "ABC", list_a)) + "\n",
                                        encoding="utf-8")
    ohlcv_a = _make_ohlcv(datetime(2021, 1, 1), datetime(2026, 7, 12), vol_per_bar=1000.0)
    ohlcv_a.to_parquet(dir_a / "ohlcv_1h.parquet")
    _write_full_dimensions(dir_a, datetime(2021, 1, 1), datetime(2026, 7, 12))

    # symbol B: 2025-06-01 上市（<180d 历史），base=XYZ
    sym_b = "XYZ/USDT"
    dir_b = root / "XYZ-USDT-SWAP"
    dir_b.mkdir()
    list_b = int(datetime(2025, 6, 1).timestamp() * 1000)
    (dir_b / "specs.jsonl").write_text(json.dumps(_make_spec(sym_b, "XYZ", list_b)) + "\n",
                                        encoding="utf-8")
    ohlcv_b = _make_ohlcv(datetime(2025, 6, 1), datetime(2026, 7, 12), vol_per_bar=1000.0)
    ohlcv_b.to_parquet(dir_b / "ohlcv_1h.parquet")
    _write_full_dimensions(dir_b, datetime(2025, 6, 1), datetime(2026, 7, 12))

    # symbol C: 排除的稳定币 base=USDT
    sym_c = "USDT/USDC"
    dir_c = root / "USDT-USDC-SWAP"
    dir_c.mkdir()
    list_c = int(datetime(2021, 1, 1).timestamp() * 1000)
    (dir_c / "specs.jsonl").write_text(json.dumps(_make_spec(sym_c, "USDT", list_c)) + "\n",
                                        encoding="utf-8")

    return tmp_path / "data"


def test_pre_listing_excluded(tmp_perp_root):
    """上市前的 symbol 不可交易（pre_listing 排除）。"""
    # 调仓日 2020-12-01：A 和 B 都未上市
    snap = compute_universe_snapshot(
        ["ABC/USDT", "XYZ/USDT"],
        rebalance_dates=[datetime(2020, 12, 1)],
        root=tmp_perp_root,
    )
    d = datetime(2020, 12, 1).isoformat()
    assert snap["per_date"][d]["n_eligible"] == 0
    reasons = {r["symbol"]: r["reason"] for r in snap["per_date"][d]["ineligible"]}
    assert all(r == "pre_listing" for r in reasons.values())


def test_insufficient_history_excluded(tmp_perp_root):
    """上市 <180 天的 symbol 不可交易（insufficient_history）。"""
    # 调仓日 2025-07-01：B 上市 30 天 < 180
    snap = compute_universe_snapshot(
        ["XYZ/USDT"],
        rebalance_dates=[datetime(2025, 7, 1)],
        root=tmp_perp_root,
    )
    d = datetime(2025, 7, 1).isoformat()
    reasons = {r["symbol"]: r["reason"] for r in snap["per_date"][d]["ineligible"]}
    assert reasons["XYZ/USDT"] == "insufficient_history"


def test_eligible_when_meets_all_criteria(tmp_perp_root):
    """满足全部条件的 symbol 应 eligible。"""
    # 调仓日 2026-07-01：A 上市 5+ 年、有足够历史和高流动性
    snap = compute_universe_snapshot(
        ["ABC/USDT"],
        rebalance_dates=[datetime(2026, 7, 1)],
        root=tmp_perp_root,
    )
    d = datetime(2026, 7, 1).isoformat()
    assert snap["per_date"][d]["n_eligible"] == 1
    elig = snap["per_date"][d]["eligible"][0]
    assert elig["symbol"] == "ABC/USDT"
    assert elig["daily_avg_vol_usdt"] > 0
    assert elig["integrity_ratio"] >= MIN_DATA_INTEGRITY_RATIO


def test_excluded_base_filtered(tmp_perp_root):
    """稳定币/股票代币/商品/杠杆代币应被排除（excluded_base）。"""
    snap = compute_universe_snapshot(
        ["USDT/USDC"],
        rebalance_dates=[datetime(2026, 7, 1)],
        root=tmp_perp_root,
    )
    d = datetime(2026, 7, 1).isoformat()
    reasons = {r["symbol"]: r["reason"] for r in snap["per_date"][d]["ineligible"]}
    assert "excluded_base" in reasons["USDT/USDC"]


def test_no_future_information_in_universe(tmp_perp_root):
    """调仓日的 universe 只含当日已满足资格的币，不含未来才上市的币。

    关键防 p-hack 断言：2025-07-01 时 XYZ 已上市但 <180d，
    所以 XYZ 不在 eligible；ABC 满足条件在 eligible。
    """
    snap = compute_universe_snapshot(
        ["ABC/USDT", "XYZ/USDT"],
        rebalance_dates=[datetime(2025, 7, 1)],
        root=tmp_perp_root,
    )
    d = datetime(2025, 7, 1).isoformat()
    elig_syms = {e["symbol"] for e in snap["per_date"][d]["eligible"]}
    # ABC 上市 4.5 年 >= 180d，应 eligible
    assert "ABC/USDT" in elig_syms
    # XYZ 上市 30 天 < 180d，不应 eligible（未来才会满足，但调仓日不可见未来）
    assert "XYZ/USDT" not in elig_syms


def test_low_liquidity_excluded(tmp_path):
    """过去 30 天滚动日均成交额 < 阈值的 symbol 应排除。"""
    root = tmp_path / "data" / "crypto_perp" / "okx"
    root.mkdir(parents=True)
    sym = "LOW/USDT"
    dir_s = root / "LOW-USDT-SWAP"
    dir_s.mkdir()
    list_s = int(datetime(2021, 1, 1).timestamp() * 1000)
    (dir_s / "specs.jsonl").write_text(json.dumps(_make_spec(sym, "LOW", list_s)) + "\n",
                                        encoding="utf-8")
    # vol_per_bar=0.001 USDT，30天日均远低于 100万阈值
    ohlcv = _make_ohlcv(datetime(2021, 1, 1), datetime(2026, 7, 12), vol_per_bar=0.001)
    ohlcv.to_parquet(dir_s / "ohlcv_1h.parquet")

    snap = compute_universe_snapshot(
        ["LOW/USDT"],
        rebalance_dates=[datetime(2026, 7, 1)],
        root=tmp_path / "data",
    )
    d = datetime(2026, 7, 1).isoformat()
    reasons = {r["symbol"]: r["reason"] for r in snap["per_date"][d]["ineligible"]}
    assert reasons["LOW/USDT"] == "low_liquidity"


def test_delisted_symbol_marked_survivorship_limited(tmp_path):
    """state != live 的 symbol 标 survivorship_limited。"""
    root = tmp_path / "data" / "crypto_perp" / "okx"
    root.mkdir(parents=True)
    sym = "DEL/USDT"
    dir_s = root / "DEL-USDT-SWAP"
    dir_s.mkdir()
    list_s = int(datetime(2021, 1, 1).timestamp() * 1000)
    (dir_s / "specs.jsonl").write_text(
        json.dumps(_make_spec(sym, "DEL", list_s, state="delisted")) + "\n", encoding="utf-8")
    ohlcv = _make_ohlcv(datetime(2021, 1, 1), datetime(2026, 7, 12), vol_per_bar=1000.0)
    ohlcv.to_parquet(dir_s / "ohlcv_1h.parquet")

    snap = compute_universe_snapshot(
        ["DEL/USDT"],
        rebalance_dates=[datetime(2026, 7, 1)],
        root=tmp_path / "data",
    )
    assert snap["survivorship_limited"] is True
    d = datetime(2026, 7, 1).isoformat()
    reasons = {r["symbol"]: r["reason"] for r in snap["per_date"][d]["ineligible"]}
    assert reasons["DEL/USDT"] == "delisted_or_unknown_state"


def test_universe_snapshot_reproducible(tmp_perp_root):
    """相同输入两次运行结果一致（可复现）。"""
    syms = ["ABC/USDT", "XYZ/USDT"]
    dates = [datetime(2026, 7, 1)]
    snap1 = compute_universe_snapshot(syms, rebalance_dates=dates, root=tmp_perp_root)
    snap2 = compute_universe_snapshot(syms, rebalance_dates=dates, root=tmp_perp_root)
    # 比较 eligible symbol 集合
    d = datetime(2026, 7, 1).isoformat()
    e1 = {e["symbol"] for e in snap1["per_date"][d]["eligible"]}
    e2 = {e["symbol"] for e in snap2["per_date"][d]["eligible"]}
    assert e1 == e2


def test_missing_dimension_makes_ineligible(tmp_path):
    """U3-C2：缺 mark 维度的币不 eligible（全维度门槛）。"""
    root = tmp_path / "data" / "crypto_perp" / "okx"
    root.mkdir(parents=True)
    dir_s = root / "NOM-USDT-SWAP"
    dir_s.mkdir()
    list_s = int(datetime(2021, 1, 1).timestamp() * 1000)
    (dir_s / "specs.jsonl").write_text(json.dumps(_make_spec("NOM/USDT", "NOM", list_s)) + "\n",
                                        encoding="utf-8")
    _make_ohlcv(datetime(2021, 1, 1), datetime(2026, 7, 12), vol_per_bar=1000.0).to_parquet(
        dir_s / "ohlcv_1h.parquet")
    # 只写 index/basis/funding/costs，故意不写 mark
    _write_full_dimensions(dir_s, datetime(2021, 1, 1), datetime(2026, 7, 12))
    (dir_s / "mark_1h.parquet").unlink()

    snap = compute_universe_snapshot(["NOM/USDT"], rebalance_dates=[datetime(2026, 7, 1)],
                                     root=tmp_path / "data")
    d = datetime(2026, 7, 1).isoformat()
    reasons = {r["symbol"]: r["reason"] for r in snap["per_date"][d]["ineligible"]}
    assert reasons["NOM/USDT"] == "missing_mark"


def test_funding_gap_in_lookback_makes_ineligible(tmp_path):
    """U3-C2：调仓日过去 7 天 funding 落在空洞内的币不 eligible。"""
    root = tmp_path / "data" / "crypto_perp" / "okx"
    root.mkdir(parents=True)
    dir_s = root / "GAP-USDT-SWAP"
    dir_s.mkdir()
    list_s = int(datetime(2021, 1, 1).timestamp() * 1000)
    (dir_s / "specs.jsonl").write_text(json.dumps(_make_spec("GAP/USDT", "GAP", list_s)) + "\n",
                                        encoding="utf-8")
    _make_ohlcv(datetime(2021, 1, 1), datetime(2026, 7, 12), vol_per_bar=1000.0).to_parquet(
        dir_s / "ohlcv_1h.parquet")
    # funding 在 2025-09-07~2026-04-07 挖洞
    _write_full_dimensions(dir_s, datetime(2021, 1, 1), datetime(2026, 7, 12),
                           funding_gap=(datetime(2025, 9, 7, 16), datetime(2026, 4, 7, 8)))

    # 调仓日 2025-12-01：过去 7 天全落在 funding 空洞内 -> ineligible
    snap = compute_universe_snapshot(["GAP/USDT"], rebalance_dates=[datetime(2025, 12, 1)],
                                     root=tmp_path / "data")
    d = datetime(2025, 12, 1).isoformat()
    reasons = {r["symbol"]: r["reason"] for r in snap["per_date"][d]["ineligible"]}
    assert reasons["GAP/USDT"] == "funding_gap_in_lookback"

    # 调仓日 2025-08-01：funding 完整 -> eligible
    snap2 = compute_universe_snapshot(["GAP/USDT"], rebalance_dates=[datetime(2025, 8, 1)],
                                      root=tmp_path / "data")
    d2 = datetime(2025, 8, 1).isoformat()
    assert {e["symbol"] for e in snap2["per_date"][d2]["eligible"]} == {"GAP/USDT"}


def test_survivorship_limited_true_even_when_all_live(tmp_perp_root):
    """U3-C2：即使输入全为 live 合约，survivorship_limited 也必须为 true（下载清单来自当前 live）。"""
    snap = compute_universe_snapshot(["ABC/USDT"], rebalance_dates=[datetime(2026, 7, 1)],
                                     root=tmp_perp_root)
    assert snap["survivorship_limited"] is True
    assert "当前 live" in snap["survivorship_limited_reason"] or "下市" in snap["survivorship_limited_reason"]


def test_survivorship_false_only_when_historical_provided(tmp_perp_root):
    """只有显式提供历史下市合约清单且输入无非 live 时才可 False。"""
    snap = compute_universe_snapshot(["ABC/USDT"], rebalance_dates=[datetime(2026, 7, 1)],
                                     root=tmp_perp_root,
                                     historical_delisted_contracts_provided=True)
    assert snap["survivorship_limited"] is False


def test_default_rebalance_is_daily_not_hourly(tmp_perp_root):
    """U3-C2：默认调仓日按日级生成，避免小时级冗余（249MB 根源）。"""
    snap = compute_universe_snapshot(["ABC/USDT"], root=tmp_perp_root)
    dates = sorted(snap["per_date"].keys())
    # ABC 2021-01-01~2026-07-12 约 2020 天，而非 48000+ 小时
    assert 1900 < len(dates) < 2100
    # 每个日期是午夜（日级）
    assert all(pd.Timestamp(d).hour == 0 for d in dates[:50])


def test_output_has_rule_version_and_source_hash(tmp_perp_root):
    """U3-C2：输出含规则版本、symbols 源哈希，用于绑定与失效旧 snapshot。"""
    snap = compute_universe_snapshot(["ABC/USDT"], rebalance_dates=[datetime(2026, 7, 1)],
                                     root=tmp_perp_root)
    assert snap["rule_version"]
    assert len(snap["symbols_source_hash"]) == 16


# 需要导入 json（fixture 用到）
import json  # noqa: E402
