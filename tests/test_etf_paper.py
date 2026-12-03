"""离线单元测试：A 股跨资产场内 ETF 前向纸面追踪、QDII 溢价守卫、哈希链账本与只读 API。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.data.etf import (
    CROSS_ASSET_ETF_UNIVERSE,
    parse_sina_etf_premium,
    sync_etf_universe,
)
from quantbox.research.etf_paper import (
    EtfPaperError,
    apply_qdii_premium_guard,
    build_paper_plan,
    load_protocol,
    paper_status,
    plan_rebalance_orders,
    register_paper_ledger,
    run_paper_cycle,
    verify_ledger_integrity,
)


def _make_frames(end: str = "2026-11-30", seed: int = 19) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-02", end)
    n = len(dates)
    base_px = {
        "510300": 4.2,
        "510500": 5.5,
        "159915": 2.1,
        "510880": 3.2,
        "513100": 1.8,
        "518880": 6.0,
        "511010": 107.0,
    }
    frames: dict[str, pd.DataFrame] = {}
    for sym in CROSS_ASSET_ETF_UNIVERSE:
        vol = 0.0015 if sym == "511010" else 0.011
        rets = rng.normal(0.0002, vol, size=n)
        close = base_px[sym] * np.cumprod(1.0 + rets)
        open_px = np.concatenate([[close[0]], close[:-1] * (1.0 + rng.normal(0.0, 0.0005, size=n - 1))])
        high = np.maximum(open_px, close) * 1.002
        low = np.minimum(open_px, close) * 0.998
        frames[sym] = pd.DataFrame(
            {
                "open": open_px,
                "high": high,
                "low": low,
                "close": close,
                "volume": np.full(n, 1e7),
                "amount": np.full(n, 5e8),
            },
            index=dates,
        )
    return frames


def _seed_etf_dir(root: Path, frames: dict[str, pd.DataFrame]) -> None:
    def _fetcher(symbol: str, start: str, end: str | None, adjust: str):
        return frames[symbol], "synthetic"

    sync_etf_universe(symbols=tuple(frames.keys()), root=root, fetcher=_fetcher)


def test_protocol_loads_and_binds_frozen_spec():
    proto, sha = load_protocol()
    assert proto["protocol_id"] == "paper_etf_risk_parity_v1"
    assert proto["safety"]["paper_only"] is True
    assert proto["safety"]["orders"] is False
    assert proto["safety"]["crypto_v2_ledger_n_consumed"] == 0
    assert len(sha) == 64


def test_parse_sina_etf_premium_handles_live_qdii_and_stale_fail_closed():
    raw = (
        'var hq_str_sh513100="纳指ETF国泰,2.128,2.108,2.162,2.163,2.116,2.161,2.162,'
        '265442816,567747281.000,1682600,2.161,1453600,2.160,197500,2.159,236200,2.158,'
        '425700,2.157,488108,2.162,830300,2.163,184200,2.164,86500,2.165,55400,2.166,'
        '2026-11-30,15:34:58,00,D";\n'
        'var hq_str_f_513100="国泰纳斯达克100(QDII-ETF),1.7852,8.926,1.7407,2026-11-27,96.8461";\n'
    )
    res = parse_sina_etf_premium("513100", raw)
    assert res["status"] == "ok"
    assert res["premium_pct"] == pytest.approx(2.162 / 1.7852 - 1.0, abs=1e-4)
    assert res["nav_age_days"] == 3

    # 净值陈旧超过 10 天必须 fail-closed
    stale_raw = raw.replace("2026-11-27", "2026-11-01")
    stale = parse_sina_etf_premium("513100", stale_raw)
    assert stale["status"] == "unavailable"
    assert "stale_nav" in stale["reason"]

    # 缺失字段必须 fail-closed
    missing = parse_sina_etf_premium("513100", "")
    assert missing["status"] == "unavailable"


def test_qdii_premium_guard_blocks_high_premium_buys_but_keeps_or_reduces_existing():
    raw_target = {"513100": 0.15, "510300": 0.25, "511010": 0.60}

    # 1. 空仓准备买 513100，溢价 +21% -> 全额拦截并转入 511010
    eff, ev = apply_qdii_premium_guard(
        raw_target,
        current_weights={},
        qdii_checks={"513100": {"status": "ok", "premium_pct": 0.211}},
        max_buy_premium_pct=0.03,
    )
    assert "513100" not in eff
    assert eff["511010"] == pytest.approx(0.75)
    assert len(ev) == 1 and ev[0]["routed_to"] == "511010"

    # 2. 已持有 10%，目标 15%，净值不可用 -> fail-closed 拦截新增 5%，保住原有 10%
    eff2, ev2 = apply_qdii_premium_guard(
        raw_target,
        current_weights={"513100": 0.10, "510300": 0.25, "511010": 0.65},
        qdii_checks={"513100": {"status": "unavailable", "reason": "network_error"}},
        max_buy_premium_pct=0.03,
        fail_closed_on_unavailable=True,
    )
    assert eff2["513100"] == pytest.approx(0.10)
    assert eff2["511010"] == pytest.approx(0.65)
    assert len(ev2) == 1

    # 3. 目标下降（卖出减仓）在高溢价时仍正常放行
    eff3, ev3 = apply_qdii_premium_guard(
        {"513100": 0.05, "510300": 0.25, "511010": 0.70},
        current_weights={"513100": 0.10, "510300": 0.25, "511010": 0.65},
        qdii_checks={"513100": {"status": "ok", "premium_pct": 0.211}},
        max_buy_premium_pct=0.03,
    )
    assert eff3["513100"] == pytest.approx(0.05)
    assert ev3 == []


def test_plan_rebalance_orders_enforces_100_lot_and_deadband():
    prices = {"511010": 107.0, "510300": 4.2, "518880": 6.0}
    target = {"511010": 0.70, "510300": 0.15, "518880": 0.15}
    plan = plan_rebalance_orders(
        cash_rmb=100_000.0,
        current_shares={},
        target_weights=target,
        prices=prices,
        lot_size=100,
        force_rebalance=True,
    )
    assert plan["triggered"] is True
    assert plan["cash_after_rmb"] >= 0.0
    for order in plan["orders"]:
        assert order["shares"] % 100 == 0
        assert order["fee_rmb"] >= 5.0  # 最低 5 元佣金

    # 漂移小于 5% 死区时不调仓
    plan_noop = plan_rebalance_orders(
        cash_rmb=plan["cash_after_rmb"],
        current_shares=plan["shares_after"],
        target_weights={"511010": 0.69, "510300": 0.16, "518880": 0.15},
        prices=prices,
        lot_size=100,
        deadband=0.05,
        force_rebalance=False,
    )
    assert plan_noop["triggered"] is False
    assert plan_noop["orders"] == []


def test_full_forward_lifecycle_idempotency_and_tamper_detection(tmp_path: Path):
    etf_dir = tmp_path / "etf"
    ledger = tmp_path / "etf_paper_ledger.jsonl"
    art_dir = tmp_path / "artifacts"

    # 阶段 1：2026-11-30（forward_start=2026-12-01 之前）-> pre_start_ready，100% 现金 + 待建仓计划
    frames_pre = _make_frames(end="2026-11-30")
    _seed_etf_dir(etf_dir, frames_pre)
    high_prem = lambda s: {"symbol": s, "status": "ok", "premium_pct": 0.211, "market_price": 2.162, "nav": 1.7852}

    reg = register_paper_ledger(ledger_path=ledger)
    assert reg["status"] == "registered"

    r1 = run_paper_cycle(
        etf_root=etf_dir,
        ledger_path=ledger,
        artifact_dir=art_dir,
        qdii_fetcher=high_prem,
    )
    assert r1["status"] == "recorded"
    assert r1["phase"] == "pre_start_ready"
    assert r1["equity_rmb"] == pytest.approx(100_000.0)
    assert len(r1["qdii_guard_events"]) == 1  # 513100 溢价拦截生效

    # 同一天重复跑必须幂等不重记
    r1_dup = run_paper_cycle(
        etf_root=etf_dir,
        ledger_path=ledger,
        artifact_dir=art_dir,
        qdii_fetcher=high_prem,
    )
    assert r1_dup["status"] == "already_recorded"

    # 阶段 2：推进至 2026-12-01（首个 >= forward_start 闭合日）-> 开盘建仓成交，active
    frames_day1 = _make_frames(end="2026-12-01")
    _seed_etf_dir(etf_dir, frames_day1)
    r2 = run_paper_cycle(
        etf_root=etf_dir,
        ledger_path=ledger,
        artifact_dir=art_dir,
        qdii_fetcher=high_prem,
    )
    assert r2["status"] == "recorded"
    assert r2["phase"] == "active"
    assert r2["executed_rebalances"] == 1

    st = paper_status(ledger_path=ledger)
    assert st["status"] == "ok"
    assert st["snapshots_recorded"] == 2
    # 513100 在高溢价拦截下未买入
    held_syms = {p["symbol"] for p in st["latest_snapshot"]["portfolio"]["positions"]}
    assert "513100" not in held_syms
    assert "511010" in held_syms

    # 预览计划只读可用
    plan = build_paper_plan(etf_root=etf_dir, ledger_path=ledger, qdii_fetcher=high_prem)
    assert plan["safety"]["paper_only"] is True

    # 篡改磁盘快照制品必须被哈希链 fail-closed 拦截
    art_path = Path(r2["artifact_path"])
    bad_art = json.loads(art_path.read_text(encoding="utf-8"))
    bad_art["portfolio"]["equity_rmb"] = 999999.0
    art_path.write_text(json.dumps(bad_art), encoding="utf-8")

    ver_bad = verify_ledger_integrity(ledger)
    assert ver_bad["valid"] is False
    assert "artifact_sha256_mismatch" in ver_bad["reason"]
    with pytest.raises(EtfPaperError):
        run_paper_cycle(etf_root=etf_dir, ledger_path=ledger, artifact_dir=art_dir, qdii_fetcher=high_prem)
