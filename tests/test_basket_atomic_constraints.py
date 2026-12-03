"""U4-C (5.13.4)：组合层整篮原子约束，绝不产生孤儿腿。

断言 _apply_portfolio_constraints 对同一 pair_id 的篮子整篮 ACCEPT/REJECT：
- 保证金刚好不足 -> 整篮拒绝；
- 与活跃仓同币冲突 -> 整篮拒绝；
- 篮内重复币 -> 整篮拒绝；
- 保证金按权重(每侧和=1)而非腿数计；
- 任何情形下每个 pair_id 要么全接受要么全拒绝（无部分接受/孤儿腿）；
- 无 pair_id 的 trade 各自成单腿篮子。
"""
from __future__ import annotations

import pandas as pd
import pytest

from quantbox.research.swing_cross_asset import _apply_portfolio_constraints


def _leg(pair_id, symbol, side, weight, entry, exit_, ):
    return {
        "pair_id": pair_id, "symbol": symbol, "side": side, "weight": weight,
        "entry_ts": pd.Timestamp(entry), "exit_ts": pd.Timestamp(exit_),
        "scaled_net_pnl": 0.0, "net_pnl": 0.0,
    }


def _basket(pair_id, entry, exit_, longs, shorts):
    legs = []
    for s in longs:
        legs.append(_leg(pair_id, s, 1, 1.0 / len(longs), entry, exit_))
    for s in shorts:
        legs.append(_leg(pair_id, s, -1, 1.0 / len(shorts), entry, exit_))
    return legs


def _assert_no_orphans(accepted, rejected):
    """每个 pair_id 要么全在 accepted 要么全在 rejected，绝不分裂。"""
    acc_ids = {t["pair_id"] for t in accepted}
    rej_ids = {t["pair_id"] for t in rejected}
    assert acc_ids.isdisjoint(rej_ids), f"孤儿腿：pair_id 同时出现在 accepted 和 rejected: {acc_ids & rej_ids}"


def test_non_overlapping_baskets_both_accepted():
    b1 = _basket("d1", "2025-01-01", "2025-01-06", ["BTC"], ["ETH"])
    b2 = _basket("d2", "2025-01-06", "2025-01-11", ["BTC"], ["ETH"])
    accepted, rejected = _apply_portfolio_constraints(
        b1 + b2, margin_cap_per_symbol=0.10, max_concurrent_positions=10, total_margin_cap=1.0)
    assert len(accepted) == 4 and len(rejected) == 0
    _assert_no_orphans(accepted, rejected)


def test_whole_basket_rejected_on_margin_just_insufficient():
    # 两个重叠 2 腿篮子各占 0.20，cap=0.20 只容一个 -> 第二个整篮拒绝
    b1 = _basket("d1", "2025-01-01", "2025-01-10", ["BTC"], ["ETH"])
    b2 = _basket("d2", "2025-01-02", "2025-01-11", ["SOL"], ["XRP"])
    accepted, rejected = _apply_portfolio_constraints(
        b1 + b2, margin_cap_per_symbol=0.10, max_concurrent_positions=10, total_margin_cap=0.20)
    _assert_no_orphans(accepted, rejected)
    assert {t["pair_id"] for t in accepted} == {"d1"}
    assert {t["pair_id"] for t in rejected} == {"d2"}
    assert all(t["reject_reason"] == "total_margin_cap" for t in rejected)


def test_whole_basket_rejected_on_symbol_conflict():
    # 两个重叠篮子共享 BTC -> 第二个整篮拒绝（不是只拒冲突腿）
    b1 = _basket("d1", "2025-01-01", "2025-01-10", ["BTC"], ["ETH"])
    b2 = _basket("d2", "2025-01-02", "2025-01-11", ["BTC"], ["SOL"])
    accepted, rejected = _apply_portfolio_constraints(
        b1 + b2, margin_cap_per_symbol=0.10, max_concurrent_positions=10, total_margin_cap=1.0)
    _assert_no_orphans(accepted, rejected)
    assert {t["pair_id"] for t in accepted} == {"d1"}
    assert {t["pair_id"] for t in rejected} == {"d2"}
    assert all(t["reject_reason"] == "overlap_same_symbol" for t in rejected)
    # 关键：d2 的 SOL 腿也被拒（没有孤儿 SOL 单腿）
    assert len(rejected) == 2


def test_within_basket_duplicate_symbol_rejected():
    legs = _basket("d1", "2025-01-01", "2025-01-10", ["BTC"], ["BTC"])  # 同币多空
    accepted, rejected = _apply_portfolio_constraints(
        legs, margin_cap_per_symbol=0.10, max_concurrent_positions=10, total_margin_cap=1.0)
    assert len(accepted) == 0
    assert all(t["reject_reason"] == "overlap_same_symbol_within_basket" for t in rejected)


def test_margin_uses_weights_not_leg_count():
    # 6 腿篮子（3 多 3 空，每侧权重和=1）总保证金应为 2*0.10=0.20，而非 6*0.10=0.60
    b = _basket("d1", "2025-01-01", "2025-01-06", ["BTC", "ETH", "SOL"], ["XRP", "ADA", "BNB"])
    # cap=0.25 能容 0.20 但容不下 0.60
    accepted, rejected = _apply_portfolio_constraints(
        b, margin_cap_per_symbol=0.10, max_concurrent_positions=10, total_margin_cap=0.25)
    assert len(accepted) == 6 and len(rejected) == 0
    total_margin = sum(t["margin_used"] for t in accepted)
    assert total_margin == pytest.approx(0.20, abs=1e-9)


def test_max_concurrent_rejects_whole_basket():
    b1 = _basket("d1", "2025-01-01", "2025-01-10", ["BTC"], ["ETH"])
    b2 = _basket("d2", "2025-01-02", "2025-01-11", ["SOL"], ["XRP"])
    # 只允许 2 个并发腿：第一个篮子占 2，第二个篮子(2腿)超限 -> 整篮拒绝
    accepted, rejected = _apply_portfolio_constraints(
        b1 + b2, margin_cap_per_symbol=0.10, max_concurrent_positions=2, total_margin_cap=1.0)
    _assert_no_orphans(accepted, rejected)
    assert {t["pair_id"] for t in accepted} == {"d1"}
    assert all(t["reject_reason"] == "max_concurrent_positions" for t in rejected)


def test_singleton_trades_without_pair_id_are_per_trade():
    # 无 pair_id 的单资产 swing trade：各自成篮，重叠同币后者被拒（不整批连坐）
    t1 = {"symbol": "BTC", "entry_ts": pd.Timestamp("2025-01-01"),
          "exit_ts": pd.Timestamp("2025-01-10"), "scaled_net_pnl": 0.0}
    t2 = {"symbol": "BTC", "entry_ts": pd.Timestamp("2025-01-02"),
          "exit_ts": pd.Timestamp("2025-01-11"), "scaled_net_pnl": 0.0}
    t3 = {"symbol": "ETH", "entry_ts": pd.Timestamp("2025-01-02"),
          "exit_ts": pd.Timestamp("2025-01-11"), "scaled_net_pnl": 0.0}
    accepted, rejected = _apply_portfolio_constraints(
        [t1, t2, t3], margin_cap_per_symbol=0.10, max_concurrent_positions=10, total_margin_cap=1.0)
    acc_syms = [t["symbol"] for t in accepted]
    assert "ETH" in acc_syms
    assert acc_syms.count("BTC") == 1  # 重叠 BTC 只接受一个
    assert any(t["symbol"] == "BTC" and t["reject_reason"] == "overlap_same_symbol" for t in rejected)


def test_no_partial_basket_across_many_overlapping():
    # 多个重叠篮子，紧 cap 下必然大量拒绝——但任何 pair_id 都不得分裂
    baskets = []
    for k in range(6):
        baskets += _basket(f"d{k}", "2025-01-01", "2025-01-20",
                           [f"L{k}A", f"L{k}B"], [f"S{k}A", f"S{k}B"])
    accepted, rejected = _apply_portfolio_constraints(
        baskets, margin_cap_per_symbol=0.10, max_concurrent_positions=6, total_margin_cap=0.5)
    _assert_no_orphans(accepted, rejected)
