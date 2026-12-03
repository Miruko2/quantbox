"""离线单元测试：2027-01-01 Crypto 推进前两个零 N 候选模板与沙盒边界守卫。"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from quantbox.research.candidate_spec_v2 import HISTORY_END
from quantbox.research.v2_candidate_contract_oi import (
    CONTRACT_OI_DEFAULT_OVERLAY,
    CONTRACT_OI_TAILWIND_V1_DRAFT_SPEC,
    audit_contract_oi_template_readiness,
    build_contract_oi_tailwind_signals,
)
from quantbox.research.v2_liquidation_cascade import (
    build_liquidation_exhaustion_signals,
    parse_binance_liq_jsonl_files,
    parse_okx_micro_jsonl_files,
)


def _synthetic_pit_for_contract_oi() -> pd.DataFrame:
    rng = np.random.default_rng(77)
    ts = pd.date_range("2024-01-01 00:00:00", periods=24 * 60, freq="1h")
    rows = []
    for sym in ("BTC", "ETH", "SOL", "ARB", "LINK", "SUI"):
        n = len(ts)
        close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.015, size=n))
        high = close * 1.01
        low = close * 0.99
        oi_coin = 1e6 * np.cumprod(1.0 + rng.normal(0.0, 0.025, size=n))
        funding = rng.normal(0.0, 0.0005, size=n)
        rows.append(
            pd.DataFrame(
                {
                    "decision_ts": ts,
                    "ccy": sym,
                    "closed_high": high,
                    "closed_low": low,
                    "closed_close": close,
                    "sum_open_interest": oi_coin,
                    "funding_rate": funding,
                    "m1_join_ready": True,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def test_contract_oi_template_enforces_tailwind_and_overlay_caps():
    panel = _synthetic_pit_for_contract_oi()
    sigs = build_contract_oi_tailwind_signals(panel, spec=CONTRACT_OI_TAILWIND_V1_DRAFT_SPEC)
    assert not sigs.empty
    # 所有信号必须严格满足币本位 OI 下降 <= -2% 且资金费顺风
    assert (sigs["oi_coin_24h"] <= -0.02).all()
    assert ((-sigs["side"].astype(float) * sigs["funding_rate"].astype(float)) > 0.0).all()
    assert (sigs["decision_ts"] <= pd.Timestamp(HISTORY_END)).all()

    audit = audit_contract_oi_template_readiness(panel)
    assert audit["zero_n_guarantee"] is True
    assert audit["returns_computed"] is False
    assert audit["overlay_capacity_audit"]["peak_open_positions"] <= CONTRACT_OI_DEFAULT_OVERLAY.max_concurrent_positions
    assert audit["overlay_capacity_audit"]["peak_margin_pct"] <= CONTRACT_OI_DEFAULT_OVERLAY.max_total_margin_pct + 1e-6


def test_liquidation_and_micro_parsers_and_sandbox_clamp(tmp_path: Path):
    # 1. 在沙盒内（2026-06）写 30 个小时的强平与盘口桶，外加 1 条越过 HISTORY_END 的 2026-09 桶
    liq_file = tmp_path / "liq_test.jsonl"
    micro_file = tmp_path / "micro_test.jsonl"

    base_ts = pd.Timestamp("2026-06-01 00:00:00", tz="UTC")
    liq_lines = []
    micro_lines = []
    for h in range(30):
        t = base_ts + pd.Timedelta(hours=h, minutes=10)
        ts_ms = int(t.timestamp() * 1000)
        # 最后一个小时制造大额多头强平瀑布 + 买盘承接
        qty = 500.0 if h == 29 else 10.0
        liq_lines.append(
            json.dumps({
                "symbol": "BTCUSDT",
                "side": "SELL",
                "qty": qty,
                "cum_filled_qty": qty,
                "price": 60000.0,
                "avg_price": 60000.0,
                "event_ms": ts_ms,
                "ts_ms": ts_ms,
            })
        )
        micro_lines.append(
            json.dumps({
                "inst_id": "BTC-USDT-SWAP",
                "bucket_time": t.isoformat().replace("+00:00", "Z"),
                "bbo": {"spread_bps_mean": 1.2, "spread_bps_max": 2.5},
                "books5": {"imbalance_top5": 0.25 if h == 29 else 0.0},
                "trades": {"buy_px_contracts": 200000.0, "sell_px_contracts": 100000.0},
            })
        )

    # 故意追加一条 2026-09-01 越界记录，必须被默认沙盒闸裁掉
    future_ts = pd.Timestamp("2026-09-01 05:10:00", tz="UTC")
    future_ms = int(future_ts.timestamp() * 1000)
    liq_lines.append(
        json.dumps({
            "symbol": "BTCUSDT", "side": "SELL", "qty": 999.0, "cum_filled_qty": 999.0,
            "price": 60000.0, "avg_price": 60000.0, "event_ms": future_ms, "ts_ms": future_ms,
        })
    )
    micro_lines.append(
        json.dumps({
            "inst_id": "BTC-USDT-SWAP",
            "bucket_time": future_ts.isoformat().replace("+00:00", "Z"),
            "bbo": {"spread_bps_mean": 1.0, "spread_bps_max": 1.5},
            "books5": {"imbalance_top5": 0.40},
            "trades": {"buy_px_contracts": 500000.0, "sell_px_contracts": 100000.0},
        })
    )

    liq_file.write_text("\n".join(liq_lines) + "\n", encoding="utf-8")
    micro_file.write_text("\n".join(micro_lines) + "\n", encoding="utf-8")

    liq_df = parse_binance_liq_jsonl_files([liq_file], clamp_sandbox=True)
    micro_df = parse_okx_micro_jsonl_files([micro_file], clamp_sandbox=True)
    assert (liq_df["hour_ts"] <= pd.Timestamp(HISTORY_END)).all()
    assert (micro_df["hour_ts"] <= pd.Timestamp(HISTORY_END)).all()
    assert len(liq_df) == 30 and len(micro_df) == 30

    sigs = build_liquidation_exhaustion_signals(
        liq_df, micro_df, min_prior_hours=20, clamp_sandbox=True
    )
    assert len(sigs) == 1
    assert sigs.iloc[0]["ccy"] == "BTC"
    assert int(sigs.iloc[0]["side"]) == 1  # 多头强平瀑布 + 买盘回补 -> 反抽做多


def test_both_2027_templates_never_import_execution_shell_or_ledger():
    import quantbox.research.v2_candidate_contract_oi as mod_a
    import quantbox.research.v2_liquidation_cascade as mod_b

    forbidden = ("v2_execution_shell", "v2_trial_ledger", "v2_look_log", "settle_event")
    for mod in (mod_a, mod_b):
        tree = ast.parse(open(mod.__file__, encoding="utf-8").read())
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.add(node.module)
                imported.update(a.name for a in node.names)
        for name in imported:
            for bad in forbidden:
                assert bad not in name, f"{mod.__name__} 禁止导入 {name}"
