# -*- coding: utf-8 -*-
"""已登记 funding 空洞**能不能填**的可行性判定（只读，绝不改登记）。

## 为什么需要它

`2025-09-07 ~ 2026-04-07`（部分币到 05-14/05-18）这段 OKX funding 空洞，把每个
回测窗口硬截在 `2025-09-06`。填上它就是把研究样本往后延约 10 个月（到点时沙盒
上界 `2026-07-12`），门 2 的 T、门 7 的 block 数、门 5 的事件数全部受益。所以
"能不能填"是这条线上性价比最高的一个问题。

但既有登记的 `reason` 文本会把人误导：

    api_lookback_boundary_drift_20260819
    okx_cdn_swaprate_stopped_publishing_2025-09-07_plus_api_lookback_limit_at_backfill_time_2026-08-18

"at_backfill_time" 读起来像"以后再拉就能补上"。**它不能。** 本模块把这件事变成
可复算的测量，而不是留在某次会话的记忆里。

## 三项测量与判定

1. **REST 保留下限**（`measure_rest_retention_floor`）：把
   `/api/v5/public/funding-rate-history` 一路翻到底，记录最老可达时点。
   2026-08-22 实测：`AAVE-USDT-SWAP` 与 `ATOM-USDT-SWAP` **都恰好停在
   `2026-05-18 08:00 UTC`、3 页耗尽**。两个不同币同一个时刻 = 这是**服务端全局
   保留下限**，不是逐币数据差异；而且它与 2026-08-18/19 那次回填留下的右沿完全
   相同，四天过去没有前移 —— 也不是滚动窗口。结论：空洞左沿 2025-09-07 **永远**
   在 REST 可达范围之外。
2. **CDN 归档**：OKX 自 2025-09-07 起停止发布日 ZIP，`funding_gap_recheck`
   的采样仍是 404（2026-08-22 复测 still_empty）。
3. **跨所替代是否可接受**（`okx_binance_funding_agreement`）：Binance Vision 的
   `fundingRate` 月度归档**完整覆盖**该窗口（实测 636 条结算，应有 635），官方
   SHA-256 校验，且已经落在本机 `data/crypto_perp/binance/*/funding.parquet`。
   所以数据"有"，问题在于它是**另一个交易所的**费率。

   实测（29 个研究准入币，重叠期 2025-09-07 之前）：

   | 量 | 中位 | 区间 |
   |---|---|---|
   | 相关系数 | 0.561 | 0.216 ~ 0.718 |
   | 平均绝对差 | 1.594 bps | 0.355 ~ 3.160 |
   | `|OKX funding|` 平均水平 | 1.900 bps | — |
   | **误差 / 被替代量** | **0.86** | 0.63 ~ 1.14 |

   **替代误差是被替代量本身的 86%。** 折算到一次 24h 持仓、5x 是 23.9 bps 保证金，
   而 M2 实测的平均毛保证金收益只有 35.2 bps（误差占它 68%），M1 的 funding 持续性
   场景又恰恰是把毛收益从 +4.35% 拉到 -1.36% 的那一项。拿 Binance 费率去顶 OKX 的
   位置，等于在一个一阶项上注入与它同量级的噪声。

## 判定结论（本模块的产出）

空洞 **`permanently_unreachable`**：OKX 自己填不上（CDN 停发 + REST 保留下限在
右沿之后），跨所替代不可接受（误差/被替代量 0.86 >> 阈值）。

要拿到那 10 个月样本，唯一诚实的路径是**Binance 原生语料**——价格、funding、
metrics 全部取自同一家交易所的官方归档，内部自洽、没有空洞，也顺手消掉"信号在
Binance、执行在 OKX"的跨所错配。那是一个独立的、需要授权的决定，不是本模块的
职责；本模块只负责把"补不上"这件事钉死，并给出它的量化依据。

## 纪律

- 只读。**绝不修改 `funding_known_gaps.json`**（与 `funding_gap_recheck` 同一条
  纪律：登记变更必须人工走 `register-funding-gap`）。
- 不写任何语料文件，不做任何替代写入。
- 网络取数全部可注入，测试路径不联网。
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from quantbox.data.binance_vision import BINANCE_SYMBOL_MAP
from quantbox.data.funding_gap_recheck import (
    FUNDING_HISTORY_URL,
    RECHECK_USER_AGENT,
    list_registered_gaps,
)
from quantbox.data.perpetual import _atomic_write_json, _utc_iso
from quantbox.paths import DATA_DIR, REPORTS_DIR

SCHEMA_VERSION = 1

# 跨所替代的可接受上限：替代误差的平均绝对值不得超过**被替代量**平均绝对水平的
# 这个比例。判断性常数，改动须留痕。
#
# 取 0.10 的理由：funding 在 24h 持仓里是一阶项（M1 的 funding 持续性场景把毛
# 收益从 +4.35% 拉到 -1.36%），一个一阶项的替代误差若超过它自身的一成，任何基于
# 它的成本口径都不可引用。
#
# **判定对这个数字不敏感**：实测 0.86，比阈值高 8.6 倍；阈值取 0.1 还是 0.5，
# 结论都是拒绝。所以这里不需要为"该取多少"争论。
MAX_SUBSTITUTION_ERR_OVER_LEVEL = 0.10

# 翻页上限。OKX 实测 3 页即耗尽；给到 40 页是为了让"下限前移"这件事将来能被看见，
# 而不是被我们自己的翻页预算掩盖（这正是 §3.5 Bug C 那一类错误的形状）。
DEFAULT_MAX_PAGES = 40


class FundingGapFeasibilityError(RuntimeError):
    """可行性测量的输入违反硬约束。fail-closed。"""


def _default_fetch_json(url: str, params: dict) -> dict:
    req = Request(
        url + "?" + urlencode(params),
        headers={"User-Agent": RECHECK_USER_AGENT, "Accept": "application/json"},
    )
    with urlopen(req, timeout=30.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def measure_rest_retention_floor(
    inst_ids: list[str],
    *,
    fetch_json: Callable[[str, dict], dict] | None = None,
    max_pages: int = DEFAULT_MAX_PAGES,
    sleep_s: float = 0.3,
) -> dict[str, Any]:
    """把 funding-rate-history 翻到底，测每个 instId 的最老可达结算时点。

    `shared_floor` 是关键判据：多个 instId 落在**同一个**时刻，说明这是服务端
    保留下限而不是逐币数据差异——前者永远不会往回长，后者可能只是某个币历史短。
    两者对"能不能填"的含义完全相反，所以必须分清。
    """
    fetcher = fetch_json or _default_fetch_json
    if not inst_ids:
        raise FundingGapFeasibilityError("need at least one instId to probe")

    per_symbol: dict[str, Any] = {}
    for inst in inst_ids:
        oldest: int | None = None
        cursor: int | None = None
        pages = 0
        error: str | None = None
        while pages < max_pages:
            params = {"instId": inst, "limit": "100"}
            if cursor is not None:
                params["after"] = str(cursor)
            try:
                payload = fetcher(FUNDING_HISTORY_URL, params)
            except Exception as exc:  # noqa: BLE001 - 网络异常一律记 inconclusive
                error = f"{type(exc).__name__}: {str(exc)[:160]}"
                break
            if payload.get("code") not in (None, "0", 0):
                error = f"code={payload.get('code')} {payload.get('msg')}"
                break
            rows = payload.get("data") or []
            stamps = [
                int(r["fundingTime"]) for r in rows
                if str(r.get("fundingTime") or "").isdigit()
            ]
            if not stamps:
                break
            oldest = min(stamps) if oldest is None else min(oldest, min(stamps))
            cursor = min(stamps)
            pages += 1
            if sleep_s > 0:
                time.sleep(sleep_s)
        per_symbol[inst] = {
            "oldest_reachable": (
                str(pd.Timestamp(oldest, unit="ms", tz="UTC").tz_localize(None))
                if oldest is not None else None
            ),
            "pages_walked": pages,
            "exhausted": error is None and pages < max_pages,
            "error": error,
        }

    floors = {
        v["oldest_reachable"] for v in per_symbol.values()
        if v["oldest_reachable"] is not None
    }
    return {
        "probed_at": _utc_iso(),
        "n_inst": len(per_symbol),
        "per_symbol": per_symbol,
        "distinct_floors": sorted(floors),
        # 全部 instId 落在同一时刻 = 服务端全局保留下限（不会往回长）
        "shared_floor": (
            sorted(floors)[0] if len(floors) == 1 and len(per_symbol) > 1 else None
        ),
    }


def _read_funding(path: Path) -> pd.DataFrame:
    frame = pd.read_parquet(path)
    frame.index = pd.DatetimeIndex(frame.index).floor("h")
    return frame[~frame.index.duplicated()]


def okx_binance_funding_agreement(
    symbols: list[str],
    *,
    root: str | Path = DATA_DIR,
    overlap_end: str | pd.Timestamp,
    min_overlap: int = 100,
) -> dict[str, Any]:
    """OKX vs Binance funding 在重叠期的一致性（离线，只读两份语料）。

    `overlap_end` 应当取空洞左沿：之后 OKX 没有数据，比较无意义。

    报的四个量里最关键的是 `err_over_level` = 平均绝对差 / `|OKX rate|` 的平均
    绝对水平。相关系数容易让人乐观（去掉均值之后看着还行），而替代的后果是
    **逐期费率被换掉**，所以要看的是误差相对水位本身有多大。
    """
    base = Path(root) / "crypto_perp"
    cutoff = pd.Timestamp(overlap_end)
    per_symbol: dict[str, Any] = {}
    for sym in sorted(symbols):
        mapped = BINANCE_SYMBOL_MAP.get(sym)
        if mapped is None:
            per_symbol[sym] = {"status": "no_binance_mapping"}
            continue
        okx_path = base / "okx" / f"{sym}-USDT-SWAP" / "funding.parquet"
        bnc_path = base / "binance" / mapped["symbol"] / "funding.parquet"
        if not okx_path.exists() or not bnc_path.exists():
            per_symbol[sym] = {"status": "missing_corpus"}
            continue
        okx = _read_funding(okx_path)
        bnc = _read_funding(bnc_path)
        joined = (
            okx[["rate"]]
            .join(bnc[["rate"]], how="inner", lsuffix="_okx", rsuffix="_bnc")
            .dropna()
        )
        joined = joined[joined.index < cutoff]
        if len(joined) < min_overlap:
            per_symbol[sym] = {"status": "thin_overlap", "n": int(len(joined))}
            continue
        diff = (joined["rate_okx"] - joined["rate_bnc"]).abs()
        level = float(joined["rate_okx"].abs().mean())
        mad = float(diff.mean())
        # 任一序列零方差时相关系数无定义。**必须记 None 而不是 NaN**：
        # `json.dumps` 会把 NaN 写成裸 `NaN`，那是非法 JSON，制品会在下游解析时
        # 才炸——审计制品最坏的失效方式就是这种延迟到读取时的损坏。
        okx_std = float(joined["rate_okx"].std(ddof=1))
        bnc_std = float(joined["rate_bnc"].std(ddof=1))
        corr = (
            round(float(joined["rate_okx"].corr(joined["rate_bnc"])), 6)
            if okx_std > 0 and bnc_std > 0 else None
        )
        per_symbol[sym] = {
            "status": "measured",
            "n_settlements": int(len(joined)),
            "correlation": corr,
            "mad_bps": round(mad * 1e4, 4),
            "p95_abs_diff_bps": round(float(diff.quantile(0.95)) * 1e4, 4),
            "okx_abs_level_bps": round(level * 1e4, 4),
            "err_over_level": round(mad / level, 6) if level > 0 else None,
        }

    measured = [v for v in per_symbol.values() if v.get("status") == "measured"]
    if not measured:
        raise FundingGapFeasibilityError(
            "no symbol had enough OKX/Binance overlap to measure agreement"
        )
    ratios = [v["err_over_level"] for v in measured if v["err_over_level"] is not None]
    corrs = [v["correlation"] for v in measured if v["correlation"] is not None]
    if not ratios:
        raise FundingGapFeasibilityError(
            "no symbol produced a usable err_over_level (all levels were zero)"
        )
    return {
        "overlap_end": str(cutoff),
        "n_symbols_measured": len(measured),
        "n_symbols_with_correlation": len(corrs),
        "median_correlation": round(float(np.median(corrs)), 6) if corrs else None,
        "min_correlation": round(float(min(corrs)), 6) if corrs else None,
        "median_mad_bps": round(float(np.median([v["mad_bps"] for v in measured])), 4),
        "median_okx_abs_level_bps": round(
            float(np.median([v["okx_abs_level_bps"] for v in measured])), 4
        ),
        "median_err_over_level": round(float(np.median(ratios)), 6),
        "max_err_over_level": round(float(max(ratios)), 6),
        "per_symbol": per_symbol,
    }


def substitution_verdict(
    agreement: dict[str, Any],
    *,
    max_err_over_level: float = MAX_SUBSTITUTION_ERR_OVER_LEVEL,
) -> dict[str, Any]:
    """跨所替代是否可接受。判据只有一条，且判定对阈值不敏感（实测高出 8.6 倍）。"""
    ratio = agreement["median_err_over_level"]
    acceptable = ratio <= max_err_over_level
    return {
        "acceptable": bool(acceptable),
        "median_err_over_level": ratio,
        "threshold": max_err_over_level,
        "margin_factor": round(ratio / max_err_over_level, 3) if max_err_over_level else None,
        "blocker": None if acceptable else (
            f"CROSS_EXCHANGE_FUNDING_SUBSTITUTION_REJECTED("
            f"err_over_level={ratio:.3f}>{max_err_over_level})"
        ),
        "note": (
            "substituting another venue's funding into this corpus would inject an "
            "error comparable to the quantity being replaced; funding is a first-order "
            "term in the 24h-hold cost model (M1: gross +4.35% -> -1.36% under the "
            "funding persistence scenario)"
        ),
    }


def assess_gap_fillability(
    gap: dict[str, Any],
    *,
    rest_floor: str | None,
    cdn_still_empty: bool,
    substitution_ok: bool,
) -> dict[str, Any]:
    """单个空洞的可填性判定。

    `permanently_unreachable` 的成立条件：CDN 仍空，**且**空洞右沿不晚于 REST
    保留下限（即整个空洞都在可达范围之外），**且**跨所替代不可接受。

    右沿晚于下限时记 `partially_reachable`——那说明 REST 能覆盖空洞的一段尾巴，
    值得人工看一眼是否该缩窄登记（缩窄仍必须人工走 register-funding-gap）。
    """
    before = pd.Timestamp(gap["before"])
    floor_ts = pd.Timestamp(rest_floor) if rest_floor else None
    if floor_ts is None:
        reachability = "unknown_rest_floor_not_measured"
    elif before <= floor_ts:
        reachability = "beyond_rest_retention_floor"
    else:
        reachability = "partially_reachable_via_rest"

    permanent = (
        cdn_still_empty
        and reachability == "beyond_rest_retention_floor"
        and not substitution_ok
    )
    # 影响度量：不可达 ≠ 有后果。2022-02 那批只有 2~4 天，永久不可达也无所谓；
    # 2025-09 那个是 7 个月，它才是把回测窗口截在 2025-09-06 的那一个。判定里
    # 必须能把两者分开，否则"50 个空洞全部永久不可达"这句话只会造成无谓恐慌。
    after = pd.Timestamp(gap["after"])
    duration_h = (before - after) / pd.Timedelta("1h")
    return {
        "inst_id": gap["inst_id"],
        "after": gap["after"],
        "before": gap["before"],
        "duration_hours": round(float(duration_h), 2),
        "duration_days": round(float(duration_h / 24.0), 2),
        "settlements_lost_at_8h": int(duration_h // 8),
        "registered_reason": gap.get("reason", ""),
        "rest_retention_floor": rest_floor,
        "reachability": reachability,
        "cdn_still_empty": bool(cdn_still_empty),
        "cross_exchange_substitution_acceptable": bool(substitution_ok),
        "verdict": "permanently_unreachable" if permanent else "needs_manual_review",
        "registered_reason_is_misleading": bool(
            permanent and "at_backfill_time" in str(gap.get("reason", ""))
        ),
    }


def assess_funding_gap_feasibility(
    *,
    symbols: list[str],
    overlap_end: str | pd.Timestamp,
    rest_floor: str | None,
    cdn_still_empty: bool,
    root: str | Path = DATA_DIR,
    reports_root: str | Path = REPORTS_DIR,
    write_report: bool = True,
) -> dict[str, Any]:
    """汇总判定并落制品。**不联网**（REST 下限由调用方先测好后传入）。

    刻意把网络测量与判定分开：判定要能在离线、可复算的条件下重跑，而
    `measure_rest_retention_floor` 的结果是一次时点观测，应当作为输入被记录。
    """
    agreement = okx_binance_funding_agreement(
        symbols, root=root, overlap_end=overlap_end
    )
    substitution = substitution_verdict(agreement)
    gaps = list_registered_gaps(root)
    assessments = [
        assess_gap_fillability(
            gap, rest_floor=rest_floor, cdn_still_empty=cdn_still_empty,
            substitution_ok=substitution["acceptable"],
        )
        for gap in gaps
    ]
    permanent = [a for a in assessments if a["verdict"] == "permanently_unreachable"]
    misleading = [a for a in assessments if a["registered_reason_is_misleading"]]
    # 按时长分档：只有长洞才有研究后果。阈值 30 天纯粹是为了让报告可读，
    # 不参与任何判定。
    material = sorted(
        (a for a in permanent if a["duration_days"] >= 30.0),
        key=lambda a: -a["duration_days"],
    )
    trivial = [a for a in permanent if a["duration_days"] < 30.0]

    report = {
        "kind": "v2_funding_gap_feasibility",
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_iso(),
        "rest_retention_floor": rest_floor,
        "cdn_still_empty": bool(cdn_still_empty),
        "cross_exchange_agreement": agreement,
        "substitution_verdict": substitution,
        "n_gaps": len(assessments),
        "n_permanently_unreachable": len(permanent),
        "n_registered_reasons_misleading": len(misleading),
        "impact": {
            "material_gaps_over_30d": len(material),
            "trivial_gaps_under_30d": len(trivial),
            "longest_gap_days": material[0]["duration_days"] if material else None,
            "note": (
                "unreachable != consequential. The 2022-02 registrations are 2-4 days "
                "and cost nothing; the 2025-09 one is ~7 months and is what caps every "
                "backtest window at 2025-09-06."
            ),
        },
        "gaps": assessments,
        "recommendation": (
            "The OKX-native path is exhausted: the CDN stopped publishing and the "
            "REST retention floor sits after the gap's right edge, so waiting or "
            "paginating harder cannot help. Cross-venue substitution is rejected on "
            "measured grounds. The only honest route to the extra ~10 months of "
            "sample is a Binance-native corpus (price + funding + metrics from one "
            "venue, no gap), which is a separate authorised decision."
        ),
        "writes_registry": False,
        "note": (
            "read-only; this module never modifies funding_known_gaps.json. "
            "Narrowing or removing a registration must go through the manual "
            "register-funding-gap path."
        ),
    }
    if write_report:
        out = Path(reports_root) / "funding_gap_feasibility" / (
            f"feasibility_{pd.Timestamp.now(tz='UTC').strftime('%Y%m%d')}.json"
        )
        _atomic_write_json(out, report)
        report["report_path"] = str(out)
    return report
