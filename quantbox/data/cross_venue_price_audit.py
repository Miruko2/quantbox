# -*- coding: utf-8 -*-
"""OKX vs Binance 价格语料的一致性与"换语料能买到多少样本"（只读，零 N）。

## 这份审计要回答什么

`funding_gap_feasibility` 已经定案：OKX 的 `2025-09-07~` funding 空洞**永久
不可达**，跨所替代 funding 也不可接受（误差是被替代量的 86%）。所以那约 10 个月
样本的唯一路径是**整体换到 Binance 原生语料**——价格、funding、metrics 全取自
同一家的官方归档。

换语料和"替代某一列"是两件不同的事，判据也不同：

- **替代**问的是"两个数够不够像，能不能互换"。funding 那次就是这个问题，答案是否。
- **换语料**问的是"换了之后研究结论会不会变"。它不要求两家一模一样——真正要
  知道的是：① 逐小时**收益**是否足够一致（收益差才改 PnL，价位水平的持续偏移
  不影响任何单所策略）；② **尾部**（插针 / 跳空）是否一致（门 3 的判定全靠它，
  两家不一致就意味着生存判决会随语料而变）；③ 换了能多买到多少可用样本。

## 必须一并说清的代价

**换研究语料就隐含换执行场所。** 生产侧现在整条链在 OKX（perp-refresh、
Rubik OI/stats、OKX 清算流）。若研究在 Binance、下单仍在 OKX，那只是把
"信号在 Binance、执行在 OKX"的错配从 metrics 一列扩大到了全部价格。所以本审计
的产出是决策依据，不是决策本身；它刻意**不**推荐自动切换。

## 纪律

- 只读两份已落盘语料，不联网、不写语料、不改任何登记。
- 1000 系合约（`1000PEPEUSDT` / `1000SHIBUSDT`）价格是原币的 1000 倍，比较前
  按 `BINANCE_SYMBOL_MAP` 的 `scale` 归一。**这一步错了整份审计就是废的**，
  所以有专门的守卫测试。
- 收益用逐 bar 简单收益，与 `block_shuffle_test` 的 `step_ret` 同口径。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from quantbox.data.binance_vision import BINANCE_SYMBOL_MAP
from quantbox.data.perpetual import _atomic_write_json, _utc_iso
from quantbox.paths import DATA_DIR, REPORTS_DIR

SCHEMA_VERSION = 1

# 门 7 的冻结口径（与 ShuffleTestConfig 一致，守卫测试钉住）
BLOCK_HOURS = 24
N_PERMUTATIONS = 200


class CrossVenuePriceAuditError(RuntimeError):
    """审计输入违反硬约束。fail-closed。"""


def _load_ohlcv(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame.index = pd.DatetimeIndex(frame.index).floor("h")
    return frame[~frame.index.duplicated()].sort_index()


def aligned_bars(
    ccy: str,
    *,
    root: str | Path = DATA_DIR,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """两家在共同小时刻度上的 OHLC，Binance 侧已按 scale 归一。

    1000 系合约不归一的话，价位差会是 99.9%、收益差却接近 0——报告里两个数字
    互相矛盾，而读者很可能只看其中一个。所以归一放在装载层，不给调用方选择。
    """
    mapping = BINANCE_SYMBOL_MAP.get(ccy)
    if mapping is None:
        raise CrossVenuePriceAuditError(f"{ccy!r} 不在 BINANCE_SYMBOL_MAP")
    base = Path(root) / "crypto_perp"
    okx_path = base / "okx" / f"{ccy}-USDT-SWAP" / "ohlcv_1h.parquet"
    bnc_path = base / "binance" / mapping["symbol"] / "ohlcv_1h.parquet"
    if not okx_path.exists():
        raise CrossVenuePriceAuditError(f"missing OKX ohlcv: {okx_path}")
    if not bnc_path.exists():
        raise CrossVenuePriceAuditError(f"missing Binance ohlcv: {bnc_path}")

    okx = _load_ohlcv(okx_path)
    bnc = _load_ohlcv(bnc_path)
    scale = float(mapping["scale"])
    for col in ("open", "high", "low", "close"):
        bnc[col] = bnc[col] / scale

    cols = ["open", "high", "low", "close"]
    joined = okx[cols].join(bnc[cols], how="inner", lsuffix="_okx", rsuffix="_bnc")
    joined = joined.dropna()
    if window is not None:
        lo, hi = pd.Timestamp(window[0]), pd.Timestamp(window[1])
        joined = joined[(joined.index >= lo) & (joined.index <= hi)]
    return joined


def price_agreement(
    ccy: str,
    *,
    root: str | Path = DATA_DIR,
    window: tuple[str | pd.Timestamp, str | pd.Timestamp] | None = None,
    min_bars: int = 500,
) -> dict[str, Any]:
    """单币一致性。分三组报，因为它们对决策的含义完全不同。

    1. **价位水平**（`close_rel_diff_*`）：持续偏移对单所策略无害，只用来抓
       scale / 映射错误——量级异常（>1%）几乎一定是映射错了，不是市场差异。
    2. **逐 bar 收益**（`return_*`）：收益差才改 PnL。这是"换语料会不会改结论"
       的主判据。
    3. **尾部**（`wick_*` / `gap_*`）：门 3 的判定全靠它。两家不一致意味着生存
       判决会随语料而变，这是换语料最实质的后果。
    """
    joined = aligned_bars(ccy, root=root, window=window)
    if len(joined) < min_bars:
        return {"status": "thin_overlap", "n_common_bars": int(len(joined))}

    okx_c = joined["close_okx"].to_numpy(dtype=float)
    bnc_c = joined["close_bnc"].to_numpy(dtype=float)
    rel = np.abs(bnc_c - okx_c) / okx_c

    okx_r = okx_c[1:] / okx_c[:-1] - 1.0
    bnc_r = bnc_c[1:] / bnc_c[:-1] - 1.0
    ret_diff = np.abs(okx_r - bnc_r)
    okx_ret_scale = float(np.abs(okx_r).mean())

    # 尾部：与 `_gap_wick_arrays` 同口径（相对前收 / 相对开盘）
    def _tails(o: np.ndarray, h: np.ndarray, low: np.ndarray, c: np.ndarray):
        ref = np.concatenate(([o[0]], c[:-1]))
        safe_o = np.where(o > 0, o, 1.0)
        return {
            "gap": np.maximum(
                np.clip((ref - o) / ref, 0.0, None),
                np.clip((o - ref) / ref, 0.0, None),
            ),
            "wick": np.maximum(
                np.clip((o - low) / safe_o, 0.0, None),
                np.clip((h - o) / safe_o, 0.0, None),
            ),
        }

    okx_t = _tails(*(joined[f"{k}_okx"].to_numpy(dtype=float)
                     for k in ("open", "high", "low", "close")))
    bnc_t = _tails(*(joined[f"{k}_bnc"].to_numpy(dtype=float)
                     for k in ("open", "high", "low", "close")))

    return {
        "status": "measured",
        "n_common_bars": int(len(joined)),
        "first_bar": str(joined.index[0]),
        "last_bar": str(joined.index[-1]),
        # ① 价位水平（抓映射/scale 错误）
        "close_rel_diff_median": round(float(np.median(rel)), 8),
        "close_rel_diff_p95": round(float(np.quantile(rel, 0.95)), 8),
        "close_rel_diff_max": round(float(rel.max()), 8),
        # ② 逐 bar 收益（换语料是否改结论的主判据）
        "return_correlation": round(float(np.corrcoef(okx_r, bnc_r)[0, 1]), 6),
        "return_mad_bps": round(float(ret_diff.mean()) * 1e4, 4),
        "return_p95_abs_diff_bps": round(float(np.quantile(ret_diff, 0.95)) * 1e4, 4),
        "okx_abs_return_bps": round(okx_ret_scale * 1e4, 4),
        "return_err_over_level": (
            round(float(ret_diff.mean()) / okx_ret_scale, 6)
            if okx_ret_scale > 0 else None
        ),
        # ③ 尾部（门 3 的判定量）
        "worst_gap_okx": round(float(okx_t["gap"].max()), 6),
        "worst_gap_bnc": round(float(bnc_t["gap"].max()), 6),
        "worst_wick_okx": round(float(okx_t["wick"].max()), 6),
        "worst_wick_bnc": round(float(bnc_t["wick"].max()), 6),
        "wick_ratio_bnc_over_okx": (
            round(float(bnc_t["wick"].max() / okx_t["wick"].max()), 4)
            if okx_t["wick"].max() > 0 else None
        ),
    }


def usable_window_gain(
    ccy: str,
    *,
    root: str | Path = DATA_DIR,
    okx_window: tuple[str, str],
    binance_window: tuple[str, str],
    block_hours: int = BLOCK_HOURS,
    n_permutations: int = N_PERMUTATIONS,
) -> dict[str, Any]:
    """换语料买到多少可用 bar，以及门 7 的可判定性是否随之解决。

    可判定性算术与 `block_shuffle_test_baskets` 完全一致：互异全局平移数 =
    `bars // block_hours - 1`，须 >= `n_permutations`。M3 就是死在这里
    （PARTI 只有 163 个），所以这份审计必须直接回答"换了还会不会死在这"。
    """
    mapping = BINANCE_SYMBOL_MAP.get(ccy)
    if mapping is None:
        raise CrossVenuePriceAuditError(f"{ccy!r} 不在 BINANCE_SYMBOL_MAP")
    base = Path(root) / "crypto_perp"

    def _count(path: Path, window: tuple[str, str]) -> int:
        if not path.exists():
            return 0
        idx = _load_ohlcv(path).index
        lo, hi = pd.Timestamp(window[0]), pd.Timestamp(window[1])
        return int(((idx >= lo) & (idx <= hi)).sum())

    okx_bars = _count(
        base / "okx" / f"{ccy}-USDT-SWAP" / "ohlcv_1h.parquet", okx_window
    )
    bnc_bars = _count(
        base / "binance" / mapping["symbol"] / "ohlcv_1h.parquet", binance_window
    )

    def _shifts(bars: int) -> int:
        return max(0, bars // block_hours - 1)

    return {
        "okx_bars_in_window": okx_bars,
        "binance_bars_in_window": bnc_bars,
        "extra_bars": bnc_bars - okx_bars,
        "okx_distinct_shifts": _shifts(okx_bars),
        "binance_distinct_shifts": _shifts(bnc_bars),
        "n_permutations_required": n_permutations,
        "okx_shuffle_decidable": _shifts(okx_bars) >= n_permutations,
        "binance_shuffle_decidable": _shifts(bnc_bars) >= n_permutations,
    }


def audit_cross_venue_prices(
    symbols: list[str],
    *,
    root: str | Path = DATA_DIR,
    okx_window: tuple[str, str],
    binance_window: tuple[str, str],
    agreement_window: tuple[str, str] | None = None,
    reports_root: str | Path = REPORTS_DIR,
    write_report: bool = True,
) -> dict[str, Any]:
    """汇总审计并落制品。不给"要不要换"的结论，只给决策需要的数字。"""
    per_symbol: dict[str, Any] = {}
    for ccy in sorted(symbols):
        row: dict[str, Any] = {}
        try:
            row["agreement"] = price_agreement(
                ccy, root=root, window=agreement_window
            )
        except CrossVenuePriceAuditError as exc:
            row["agreement"] = {"status": "unavailable", "reason": str(exc)}
        row["window_gain"] = usable_window_gain(
            ccy, root=root, okx_window=okx_window, binance_window=binance_window
        )
        per_symbol[ccy] = row

    measured = [
        r["agreement"] for r in per_symbol.values()
        if r["agreement"].get("status") == "measured"
    ]
    if not measured:
        raise CrossVenuePriceAuditError("no symbol had enough common bars to measure")

    def _med(key: str) -> float:
        vals = [m[key] for m in measured if m.get(key) is not None]
        return round(float(np.median(vals)), 6) if vals else None

    gains = [r["window_gain"] for r in per_symbol.values()]
    okx_blocked = [
        c for c, r in per_symbol.items()
        if not r["window_gain"]["okx_shuffle_decidable"]
    ]
    bnc_blocked = [
        c for c, r in per_symbol.items()
        if not r["window_gain"]["binance_shuffle_decidable"]
    ]

    report = {
        "kind": "v2_cross_venue_price_audit",
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_iso(),
        "okx_window": list(okx_window),
        "binance_window": list(binance_window),
        "agreement_window": list(agreement_window) if agreement_window else None,
        "n_symbols": len(per_symbol),
        "n_measured": len(measured),
        "agreement_summary": {
            "median_close_rel_diff": _med("close_rel_diff_median"),
            "max_close_rel_diff": round(
                float(max(m["close_rel_diff_max"] for m in measured)), 8
            ),
            "median_return_correlation": _med("return_correlation"),
            "min_return_correlation": round(
                float(min(m["return_correlation"] for m in measured)), 6
            ),
            "median_return_mad_bps": _med("return_mad_bps"),
            "median_okx_abs_return_bps": _med("okx_abs_return_bps"),
            "median_return_err_over_level": _med("return_err_over_level"),
            "median_wick_ratio_bnc_over_okx": _med("wick_ratio_bnc_over_okx"),
        },
        "window_gain_summary": {
            "total_extra_bars": int(sum(g["extra_bars"] for g in gains)),
            "median_extra_bars": int(np.median([g["extra_bars"] for g in gains])),
            "symbols_okx_shuffle_undecidable": sorted(okx_blocked),
            "symbols_binance_shuffle_undecidable": sorted(bnc_blocked),
        },
        "per_symbol": per_symbol,
        "note": (
            "Read-only. Switching the research corpus implies switching the "
            "execution venue too - production is entirely on OKX today, so "
            "researching on Binance while trading on OKX would widen the existing "
            "cross-venue mismatch rather than remove it. This audit supplies the "
            "numbers for that decision; it deliberately makes no recommendation."
        ),
    }
    if write_report:
        out = Path(reports_root) / "cross_venue_price_audit" / (
            f"audit_{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d')}.json"
        )
        _atomic_write_json(out, report)
        report["report_path"] = str(out)
    return report
