# -*- coding: utf-8 -*-
"""层②门 4：数据驱动的正交性检验（与已拒家族的持仓重合度）。

CRYPTO_RESEARCH_PROGRAM_V2_PROPOSAL.md §2.2 门 4 + §12.2 第四轮增补：

- 参照集 = **4 个可审计家族**（rejection_ledger 实体；原「16 家族」口径已在
  §12.1 证明无实体出处并作废）；
- 判定**数据驱动**（信号序列相关性 + 冻结阈值），不采信候选的自我声明
  （`orthogonality_claim` 只是叙事，叙事不是证据）。

## 为什么用「持仓方向序列」而不是「收益序列」

rejection_ledger 对 4 个家族都写了 `forbidden_revivals`：不得改参数/改杠杆/
加止损/换窗口来复活，look_003 更是 `forbidden_revival` 全面禁止重跑。**重算
家族收益 = 对被拒家族再做一次绩效评估**，既踩禁令，又会凭空生出新的绩效估计
（还得考虑要不要计 N）。持仓方向序列不产生任何绩效数字，却足以回答门 4 真正
要问的问题：**这个候选是不是在同一时间、同一币种上下同样的注**。

因此本模块只重建家族的**信号 -> 持仓时间-方向**，不重建其损益。

## 参照序列的重建口径（关键：as_of 必须冻结）

四个家族的信号函数都还在仓内，参数在 evidence 里冻结，所以参照序列是
「用仓内冻结信号函数 + evidence 冻结参数重新生成」，evidence 的作用是**对账
校验**（见 tests：look_001 的 22 条已接受成交必须落在重建信号集内；look_002
的 2024-11-22 信号必须给出 long XRP / short ETH；look_004 的首篮必须是
2022-07-03 的 NEAR/AVAX/FIL vs ADA/XLM/UNI）。

重建结果依赖数据末端（look_001 的 fit 段由数据末端推算；截面家族靠索引位置），
所以 `ORTHOGONALITY_AS_OF` 必须冻结，否则参照序列随本地语料增长而漂移、
正交性判定不可复现。实测过这个漂移：数据从 evidence 的 2026-07-11 14:00 长到
2026-07-12 04:00 后，look_001 的 `median_atr_pct` 第 6 位小数就变了。

**look_001 的额外纪律**：不重新 fit 参数，直接用 evidence 里冻结的
`fit_params_by_symbol`（重新 fit 会随数据漂移，且 rejection_ledger 明令
这些参数已冻结不得再动）。

## 四家族的可重建等级（实地盘点结论）

| look | 家族 | 等级 | 说明 |
|---|---|---|---|
| 001 | ATR trailing 跨资产迁移（1h） | `signal_level_nominal_hold` | 信号可逐位重建并与 evidence 全量成交对账；但退出路径由止损/止盈决定，重建退出等于重跑回测 -> 持仓时长按冻结的 `max_hold_bars=72` 名义投影 |
| 002 | 1d 截面动量 | `bitwise` | 信号数与 evidence `n_total_signals` 一致，逐笔对账通过 |
| 003 | 1d 截面 funding carry | `mechanism_only` | 原始运行**不可且不应**重建：定义它的 dropna bug 已修、eligibility 当年是运行时现算无冻结制品、verdict 本身是 INVALIDATED_DATA_PROTOCOL。按机理（7 日均 funding 截面）重建，审计显式标注 |
| 004 | 8 周截面反转篮子 | `bitwise` | PIT 快照 sha256 与 evidence binding 完全匹配，篮子数与首篮成分逐位一致 |

`mechanism_only` 的含义必须落在审计里：那条参照序列是**机理重建**，不是有效
历史运行，不得被读成「该家族已被有效证伪」的证据（§12.1 的教训：种子的每一条
都必须是可审计实体）。

## 判定与冻结阈值

「测不出来」与「时间上正交」必须分开：候选交易日绝大多数落在家族参照跨度之外
（参照集没覆盖候选时段）-> fail-closed 阻断；落在跨度内但两边从不同时持仓
-> 真正的正交，放行并记数字。

投影：把两边都投成 `(日期 x 币)` 的**逐日有向暴露**矩阵，取值 [-1, 1]
（当日持仓小时数占比 x 方向；日频家族的持仓日恰为 ±1）。这解决了频率不可比的
问题--候选是 1h 事件、参照有 1h/1d/周频，事件层时间戳几乎不重合，直接在事件层
算相关是没有意义的。

- `active` 单元 = 至少一侧非零（相关性只在这些单元上算：双零单元会把相关性
  稀释向 0，等于替候选放水）；
- `co_held` 单元 = 两侧同时非零（同向占比只在这些单元上算）；
- 阈值冻结：`|pearson| >= 0.5` 或 `same_direction_share >= 0.7` -> 出局。
  用**绝对值**是有意的：反向复制同一家族仍是同一参数空间的产物
  （rejection_ledger 明令不得靠改符号/加止损复活；反做是另一个假设，须独立
  预注册），不能靠翻符号绕过门 4。
- 不可测量则 fail-closed（`ORTHOGONALITY_NOT_MEASURABLE`）：日期无交集或
  active 单元太少时**不放行**，宁可阻断不许涂绿。
- 币种无交集 / co_held 太少 -> 通过（真的没下同样的注），但数字全部入审计。

本模块不联网、不写业务数据、不产生任何绩效估计；审计制品由调用方落盘。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# 参照序列的冻结 as_of：evidence 运行时的数据截止日。比 HISTORY_END
# （2026-07-12）早一天是有意的--evidence 的 global_end 是 2026-07-11 14:00，
# 钉在这一天才能与 4 家族制品逐位对账。候选侧不受影响（候选窗口仍由规格闸
# 按 HISTORY_END 管辖）。改这个值 = 换参照集口径，必须开新版本留痕。
ORTHOGONALITY_AS_OF = "2026-07-11"

EVIDENCE_DIR = Path("reports/experiments/cross_asset")
CROSS_ASSET_SYMBOLS: tuple[str, ...] = ("BTC/USDT", "ETH/USDT", "SOL/USDT")
SECTIONAL_MOMENTUM_SYMBOLS: tuple[str, ...] = (
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "XRP/USDT", "DOGE/USDT",
)
UNIVERSE_SNAPSHOT = EVIDENCE_DIR / "universe_snapshot_v46k.json"


class OrthogonalityError(RuntimeError):
    """门 4 无法在冻结口径下执行。fail-closed：调用方不得降级放行。"""


@dataclass(frozen=True)
class OrthogonalityConfig:
    """冻结阈值（提案 §2.2 门 4；改动须开新版本留痕）。"""

    max_abs_position_correlation: float = 0.5
    max_same_direction_share: float = 0.7
    min_co_held_cells: int = 20      # 低于此值 = 几乎没下同样的注，判正交
    min_active_cells: int = 30       # 低于此值 = 测不出来，fail-closed
    min_reference_coverage: float = 0.8  # 候选交易日落在家族参照跨度内的比例下限


@dataclass(frozen=True)
class ReferenceFamily:
    """rejection_ledger 里的一个可审计家族（参照集成员）。"""

    family_id: str
    look_id: str
    verdict: str
    mechanism_tag: str
    alpha_data_inputs: tuple[str, ...]   # 该家族 alpha 的来源数据（诊断标，非判定量）
    rebuild_level: str
    rebuild_note: str
    evidence_file: str


REFERENCE_FAMILIES: tuple[ReferenceFamily, ...] = (
    ReferenceFamily(
        family_id="crossasset-atr-trailing-transfer-v1",
        look_id="look_001",
        verdict="REJECT_TRANSFER",
        mechanism_tag="atr_trailing_breakout",
        alpha_data_inputs=("ohlcv_1h",),
        rebuild_level="signal_level_nominal_hold",
        rebuild_note=(
            "信号用 evidence 冻结参数重建（不重新 fit）；持仓时长按冻结的 "
            "max_hold_bars=72 名义投影--重建真实退出路径等于重跑该家族回测"
        ),
        evidence_file="reports/experiments/cross_asset/cross_asset_atr_trailing_probe.json",
    ),
    ReferenceFamily(
        family_id="crossasset-1d-sectional-momentum-v1",
        look_id="look_002",
        verdict="REJECT_LIQUIDATION+INVALIDATED_ENGINE",
        mechanism_tag="cross_sectional_price_momentum",
        alpha_data_inputs=("ohlcv_1h",),
        rebuild_level="bitwise",
        rebuild_note="lookback=20 / hold=5 冻结，信号数与 evidence 逐笔对账通过",
        evidence_file="reports/experiments/cross_asset/sectional_momentum_probe.json",
    ),
    ReferenceFamily(
        family_id="crossasset-1d-funding-carry-basket-v1",
        look_id="look_003",
        verdict="INVALIDATED_DATA_PROTOCOL",
        mechanism_tag="cross_sectional_funding_carry",
        alpha_data_inputs=("funding",),
        rebuild_level="mechanism_only",
        rebuild_note=(
            "原始运行不可重建且不应重建（dropna bug 已修、eligibility 无冻结制品、"
            "verdict=INVALIDATED_DATA_PROTOCOL）。本序列 = 机理重建（7 日均 funding "
            "截面，最负做多/最正做空，hold=5），**不是**有效历史运行，不得当作该家族"
            "已被有效证伪的证据"
        ),
        evidence_file="reports/experiments/cross_asset/funding_carry_look003.json",
    ),
    ReferenceFamily(
        family_id="crossasset-8w-reversal-basket-v1",
        look_id="look_004",
        verdict="REJECT_LIQUIDATION",
        mechanism_tag="cross_sectional_long_horizon_reversal",
        alpha_data_inputs=("ohlcv_1h",),
        rebuild_level="bitwise",
        rebuild_note=(
            "ReversalConfig 冻结默认值与 evidence signal_config 一致；PIT 快照 "
            "sha256 与 evidence binding 匹配"
        ),
        evidence_file="reports/experiments/cross_asset/reversal_look004_research_oos.json",
    ),
)


# v2.9 增补：v1 单币 1h 家族的机理标签集（29 个可审计制品，见
# `reports/experiments/*_prereg.json` + `*_train_probe.json`，账本 schema v4 的
# `seed_history.v1_single_coin_family_artifacts`）。
#
# 为什么只到「机理标签」而不做数据驱动比对：这 29 个都是**单币 BTC 1h** 家族，
# 用 swing 引擎（`swing_signals.py` + `swing_backtest.py`）跑的，重建 29 条持仓
# 序列的工作量与风险都远大于收益；而 v2 候选是多币事件，与单币 BTC 序列的重合度
# 天然偏低--真正的碰撞不在持仓上，而在**机制**上（同一个 alpha 故事换个实现）。
# 所以这一层是**机理级披露 + 审计标**，不是 blocker：
# - 给矿机（数据画像）用：这些方向已经死过，别再提；
# - 给审计用：候选与哪些已死机制同源，一眼能看到，人来判要不要放行。
# 判定权不给它，是因为「同机制标签」不等于「换皮」：v2 的多币 + expanding-z +
# 11 道门与 v1 的单币 + 固定分位 + train_probe 是两个强度完全不同的检验。
# 该不该把某个标签升级成硬 blocker 是用户/评审的裁定（提案 §17.3）。
V1_SINGLE_COIN_MECHANISM_TAGS: dict[str, tuple[str, ...]] = {
    # funding 族：**与 v2 当前唯一模板同源**，最需要盯（§17.2）
    "funding_extreme_reversion": (
        "ref6c-okx-btc-funding-extreme-reversal-v1(reject)",
        "swing-d-okx-btc-funding-reversal-bar-v1(reject)",
    ),
    "funding_carry_or_persistence": (
        "ref6-okx-btc-funding-sign-carry-v1(reject)",
        "ref6b-okx-btc-funding-hold-sign-flip-v1(reject)",
    ),
    # basis 族：三个都已证伪。**口径更正（v2.10）**：ref6e/ref6f 的
    # `train_probe.verdict` 字段是 `needs_validation`，看字段会误判成「未被证伪」--
    # 但权威记录是 backlog.json 的 `status=tried-reject` + multiwindow 诊断：
    # 两者都是「多窗口 4 窗仅 1 正 = 单 regime 运气」，按铁律不进 validation，
    # 且明文「禁止同家族调参复活」「crypto 六家族全部证伪」。
    # 教训：train_probe 只是第一道，**家族的最终状态看 backlog 状态 + 多窗口诊断**。
    "basis_reversion_or_momentum": (
        "ref6d-okx-btc-basis-extreme-reversal-v1(reject)",
        "ref6e-okx-btc-basis-momentum-asymmetric-v1(tried-reject:单regime运气)",
        "ref6f-okx-btc-basis-joint-reversal-v1(tried-reject:单regime运气)",
    ),
    # 23 个 swing-* 指标族：价格动量/突破/反转/波动/量能/时段
    "price_momentum_and_breakout": (
        "swing-a-trend-momentum", "swing-b-vol-squeeze-breakout",
        "swing-c-mom-accel-peak-freshness", "swing-f-breakout-pullback",
        "swing-h-multi-tf-momentum", "swing-j-atr-breakout",
        "swing-k-low-vol-momentum", "swing-l-limit-pullback-breakout",
        "swing-m-us-session-atr-breakout", "swing-n-vol-compression-continuation",
        "swing-o-trend-pullback", "swing-r-trend-filtered-trailing",
        "swing-t-atr-trailing", "swing-u-trend-atr-trailing",
        "swing-p-trailing-stop-trend", "swing-s-volume-confirmed-trailing",
        "swing-v-volume-atr-trailing", "swing-w-multi-confirm-atr-trailing",
    ),
    "price_reversal_and_mean_reversion": (
        "swing-e-rsi-divergence", "swing-g-mean-reversion-swing",
        "swing-i-vol-anomaly-reversal", "swing-q-short-mean-reversion",
    ),
}


@dataclass
class ReferenceSeries:
    """一个家族的参照持仓序列（无任何绩效数字）。"""

    family: ReferenceFamily
    as_of: str
    n_signals: int
    exposure: pd.DataFrame          # index=日期, columns=币基名, 值 ∈ [-1,1]
    first_signal: str | None = None
    last_signal: str | None = None


# --------------------------------------------
# 持仓投影：spans -> 逐日有向暴露矩阵
# --------------------------------------------


def _base(symbol: str) -> str:
    """'BTC/USDT' -> 'BTC'（候选规格用基名，家族代码用交易对名）。"""
    return symbol.split("/")[0].upper()


def daily_exposure_matrix(
    spans: list[tuple[str, pd.Timestamp, pd.Timestamp, int]]
) -> pd.DataFrame:
    """把 (币, 入场, 退出, 方向) 区间投成 `(日期 x 币)` 有向暴露矩阵。

    单元值 = 当日持仓小时数 / 24 x 方向，同币多仓叠加后裁到 [-1, 1]。
    日频家族的整持仓日恰为 ±1；1h 候选的首末日为小数（诚实反映部分暴露）。
    """
    acc: dict[pd.Timestamp, dict[str, float]] = {}
    for symbol, start, end, direction in spans:
        if end is None or start is None or end <= start:
            continue
        sym = _base(symbol)
        day = pd.Timestamp(start).normalize()
        last = pd.Timestamp(end).normalize()
        while day <= last:
            lo = max(pd.Timestamp(start), day)
            hi = min(pd.Timestamp(end), day + pd.Timedelta(days=1))
            hours = (hi - lo).total_seconds() / 3600.0
            if hours > 0:
                acc.setdefault(day, {}).setdefault(sym, 0.0)
                acc[day][sym] += float(direction) * hours / 24.0
            day += pd.Timedelta(days=1)
    if not acc:
        return pd.DataFrame()
    frame = pd.DataFrame.from_dict(acc, orient="index").sort_index()
    frame = frame.reindex(sorted(frame.columns), axis=1).fillna(0.0)
    return frame.clip(-1.0, 1.0)


def spans_from_basket_signals(
    signals: list[dict],
    *,
    long_key: str = "long_symbols",
    short_key: str = "short_symbols",
) -> list[tuple[str, pd.Timestamp, pd.Timestamp, int]]:
    """截面篮子/两腿信号 -> 持仓区间（只取方向，不取风险权重）。

    门 4 问的是「有没有下同样的注」，权重大小是二阶问题；只用方向可让 4 个
    家族与候选在同一口径下比较（look_002 是两腿等权，look_003/004 是风险加权）。
    """
    spans: list[tuple[str, pd.Timestamp, pd.Timestamp, int]] = []
    for sig in signals:
        entry = pd.Timestamp(sig["entry_date"])
        exit_ = pd.Timestamp(sig["exit_date"])
        longs = sig.get(long_key) or ([sig["long_symbol"]] if sig.get("long_symbol") else [])
        shorts = sig.get(short_key) or ([sig["short_symbol"]] if sig.get("short_symbol") else [])
        for sym in longs:
            spans.append((sym, entry, exit_, +1))
        for sym in shorts:
            spans.append((sym, entry, exit_, -1))
    return spans


def candidate_exposure(per_event: list[dict[str, Any]]) -> pd.DataFrame:
    """候选侧投影：执行壳 per_event -> 逐日有向暴露矩阵。"""
    spans: list[tuple[str, pd.Timestamp, pd.Timestamp, int]] = []
    for row in per_event:
        if not row.get("exit_ts") or row.get("exit_ts") == "None":
            continue
        entry, exit_ = pd.Timestamp(row["entry_ts"]), pd.Timestamp(row["exit_ts"])
        # 篮子事件（截面模板，v2.15）：按**腿**展开。门 4 问的是「有没有在同一天
        # 对同一个币下同一方向的注」，聚合成一个 BASKET_* 标签会让这个问题问不出来
        # --而截面家族（look_002/004）恰恰是本模板最可能撞车的参照。
        legs = row.get("legs")
        if legs:
            for leg in legs:
                spans.append((
                    leg["symbol"], entry, exit_, int(leg["direction"]),
                ))
            continue
        spans.append((row["symbol"], entry, exit_, int(row["direction"])))
    return daily_exposure_matrix(spans)


# --------------------------------------------
# 四家族参照序列重建（as_of 冻结）
# --------------------------------------------


def _truncate(frame: pd.DataFrame, as_of: str) -> pd.DataFrame:
    end = pd.Timestamp(as_of) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    return frame[frame.index <= end]


def _load_evidence(rel_path: str) -> dict[str, Any]:
    path = Path(rel_path)
    if not path.exists():
        raise OrthogonalityError(
            f"evidence artefact missing: {rel_path} (门 4 参照集不得凭记忆重建)"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def rebuild_look_001(as_of: str) -> tuple[list[tuple[str, pd.Timestamp, pd.Timestamp, int]], int]:
    """look_001 ATR trailing（1h，BTC/ETH/SOL）：evidence 冻结参数 + 名义持仓。"""
    import quantbox.research.swing_signals as sigmod
    from quantbox.research.swing_cross_asset import CrossAssetConfig, load_cross_asset_data

    evidence = _load_evidence(REFERENCE_FAMILIES[0].evidence_file)
    fit_params = evidence["fit_params_by_symbol"]
    cfg = CrossAssetConfig()
    assets = load_cross_asset_data(
        cfg.symbols, timeframe=cfg.timeframe, warmup_bars=cfg.warmup_bars
    )
    compute = sigmod.atr_trailing_compute

    spans: list[tuple[str, pd.Timestamp, pd.Timestamp, int]] = []
    n_signals = 0
    hold = pd.Timedelta(hours=CrossAssetConfig().max_hold_bars)
    for symbol, asset in assets.items():
        ohlcv = _truncate(asset.ohlcv, as_of)
        entries = compute(ohlcv, **dict(fit_params[symbol]))
        if entries is None or len(entries) == 0:
            continue
        entries = entries[entries["entry_bar"] >= asset.listing_bar]
        n_signals += len(entries)
        for _, row in entries.iterrows():
            entry_ts = pd.Timestamp(row["entry_ts"])
            spans.append((symbol, entry_ts, entry_ts + hold, int(row["side"])))
    return spans, n_signals


def rebuild_look_002(as_of: str) -> tuple[list[tuple[str, pd.Timestamp, pd.Timestamp, int]], int]:
    """look_002 1d 截面动量（5 币，lookback=20/hold=5）。"""
    from quantbox.research.sectional_momentum import (
        load_daily_ohlcv,
        sectional_momentum_signals,
    )

    daily, _f, _g, _c = load_daily_ohlcv(SECTIONAL_MOMENTUM_SYMBOLS)
    daily = _truncate(daily, as_of)
    signals = sectional_momentum_signals(daily, lookback=20, hold=5)
    spans = spans_from_basket_signals(
        signals, long_key="long_symbols", short_key="short_symbols"
    )
    return spans, len(signals)


def rebuild_look_003(as_of: str) -> tuple[list[tuple[str, pd.Timestamp, pd.Timestamp, int]], int]:
    """look_003 截面 funding carry：**机理重建**（非原始运行，见家族 rebuild_note）。"""
    from quantbox.research.long_horizon_reversal import (
        FULLY_AUDITED_SYMBOLS,
        load_pit_eligibility,
    )
    from quantbox.research.sectional_basket import BasketConfig, sectional_basket_signals
    from quantbox.research.sectional_momentum import load_daily_ohlcv

    eligible, _payload = load_pit_eligibility(
        UNIVERSE_SNAPSHOT, allowed_symbols=FULLY_AUDITED_SYMBOLS
    )
    daily, funding_by_symbol, _g, _c = load_daily_ohlcv(FULLY_AUDITED_SYMBOLS)
    daily = _truncate(daily, as_of)

    ranking: dict[str, pd.Series] = {}
    for sym, funding in funding_by_symbol.items():
        if funding is None or len(funding) == 0:
            continue
        ranking[sym] = funding["rate"].resample("1D").mean().rolling(7).mean()
    if not ranking:
        raise OrthogonalityError("look_003 rebuild: no funding series available")
    rank_frame = pd.DataFrame(ranking).reindex(daily.index)

    config = BasketConfig(
        lookback=7, hold=5, n_long=3, n_short=3,
        min_per_side=3, risk_weighted=True, vol_lookback=20,
    )
    signals = sectional_basket_signals(
        daily, eligible, config=config, ranking_data=rank_frame, long_is_high=False,
    )
    return spans_from_basket_signals(signals), len(signals)


def rebuild_look_004(as_of: str) -> tuple[list[tuple[str, pd.Timestamp, pd.Timestamp, int]], int]:
    """look_004 8 周截面反转篮子（冻结 ReversalConfig + 冻结 PIT 快照）。"""
    from quantbox.research.long_horizon_reversal import (
        FULLY_AUDITED_SYMBOLS,
        ReversalConfig,
        load_pit_eligibility,
        long_horizon_reversal_signals,
    )
    from quantbox.research.sectional_momentum import load_daily_ohlcv

    eligible, _payload = load_pit_eligibility(
        UNIVERSE_SNAPSHOT, allowed_symbols=FULLY_AUDITED_SYMBOLS
    )
    daily, _f, _g, _c = load_daily_ohlcv(FULLY_AUDITED_SYMBOLS)
    daily = _truncate(daily, as_of)
    signals = long_horizon_reversal_signals(daily, eligible, config=ReversalConfig())
    return spans_from_basket_signals(signals), len(signals)


_REBUILDERS = {
    "look_001": rebuild_look_001,
    "look_002": rebuild_look_002,
    "look_003": rebuild_look_003,
    "look_004": rebuild_look_004,
}


def build_reference_series(as_of: str = ORTHOGONALITY_AS_OF) -> tuple[ReferenceSeries, ...]:
    """重建全部 4 个家族的参照持仓序列（无绩效数字，可安全缓存）。"""
    out: list[ReferenceSeries] = []
    for family in REFERENCE_FAMILIES:
        spans, n_signals = _REBUILDERS[family.look_id](as_of)
        exposure = daily_exposure_matrix(spans)
        if exposure.empty:
            raise OrthogonalityError(
                f"{family.look_id} rebuild produced no positions at as_of={as_of}"
            )
        out.append(ReferenceSeries(
            family=family,
            as_of=as_of,
            n_signals=n_signals,
            exposure=exposure,
            first_signal=str(exposure.index[0].date()),
            last_signal=str(exposure.index[-1].date()),
        ))
    return tuple(out)


@lru_cache(maxsize=4)
def cached_reference_series(as_of: str = ORTHOGONALITY_AS_OF) -> tuple[ReferenceSeries, ...]:
    """进程内缓存（参照集是 as_of 的纯函数，重复候选不必重复重建）。"""
    return build_reference_series(as_of)


# --------------------------------------------
# 门 4 判定
# --------------------------------------------


@dataclass
class OrthogonalityPair:
    family_id: str
    look_id: str
    family_verdict: str
    mechanism_tag: str
    rebuild_level: str
    shares_alpha_data_input: bool
    n_shared_symbols: int
    n_shared_dates: int
    active_cells: int
    co_held_cells: int
    same_direction_share: float | None
    pearson: float | None
    spearman: float | None
    verdict: str
    blocker: str | None
    note: str = ""


@dataclass
class OrthogonalityResult:
    as_of: str
    n_families: int
    candidate_days: int
    candidate_symbols: list[str]
    pairs: list[OrthogonalityPair]
    passed: bool
    config: OrthogonalityConfig = field(default_factory=OrthogonalityConfig)
    blockers: list[str] = field(default_factory=list)


def _corr(a: np.ndarray, b: np.ndarray, method: str) -> float | None:
    if len(a) < 3 or float(np.std(a)) == 0.0 or float(np.std(b)) == 0.0:
        return None
    value = pd.Series(a).corr(pd.Series(b), method=method)
    return None if pd.isna(value) else round(float(value), 4)


def _compare(
    candidate: pd.DataFrame,
    reference: ReferenceSeries,
    *,
    candidate_data_inputs: tuple[str, ...],
    config: OrthogonalityConfig,
) -> OrthogonalityPair:
    family = reference.family
    shares_input = bool(set(candidate_data_inputs) & set(family.alpha_data_inputs))
    shared_syms = sorted(set(candidate.columns) & set(reference.exposure.columns))

    # 参照跨度 = 该家族重建序列的首末持仓日。候选交易日必须绝大多数落在跨度内，
    # 否则参照集根本没覆盖候选的时段 -> 测不出来 -> fail-closed。
    # 注意与「跨度内但从不同时持仓」的区别：后者是真正的时间正交，应放行。
    span_lo = reference.exposure.index.min()
    span_hi = reference.exposure.index.max()
    inside = candidate.index[(candidate.index >= span_lo) & (candidate.index <= span_hi)]
    coverage = len(inside) / max(len(candidate.index), 1)
    # 比较日集合 = 参照持仓日 ∪ 跨度内的候选持仓日（缺失日补 0）。
    # 用并集而非交集：家族在场、候选空仓的日子同样是「没下同样的注」的证据，
    # 用交集会把分母缩到两边都在场的日子，等于替候选放水。
    dates = pd.DatetimeIndex(sorted(set(reference.exposure.index) | set(inside)))

    base = dict(
        family_id=family.family_id,
        look_id=family.look_id,
        family_verdict=family.verdict,
        mechanism_tag=family.mechanism_tag,
        rebuild_level=family.rebuild_level,
        shares_alpha_data_input=shares_input,
        n_shared_symbols=len(shared_syms),
        n_shared_dates=len(dates),
    )

    if not shared_syms:
        return OrthogonalityPair(
            **base, active_cells=0, co_held_cells=0, same_direction_share=None,
            pearson=None, spearman=None, verdict="orthogonal_no_shared_symbols",
            blocker=None, note="候选与该家族没有共同币种，构造上不可能下同样的注",
        )
    if coverage < config.min_reference_coverage:
        return OrthogonalityPair(
            **base, active_cells=0, co_held_cells=0, same_direction_share=None,
            pearson=None, spearman=None, verdict="not_measurable_reference_coverage",
            blocker=f"ORTHOGONALITY_NOT_MEASURABLE(reference_coverage={coverage:.2f})",
            note=(
                f"候选仅 {coverage:.0%} 的交易日落在该家族参照跨度 "
                f"[{span_lo.date()}, {span_hi.date()}] 内 -> 无法判定；fail-closed"
            ),
        )

    a = candidate.reindex(index=dates, columns=shared_syms).fillna(0.0)
    b = reference.exposure.reindex(index=dates, columns=shared_syms).fillna(0.0)
    a = a.to_numpy(dtype=float).ravel()
    b = b.to_numpy(dtype=float).ravel()
    active = (a != 0.0) | (b != 0.0)
    co_held = (a != 0.0) & (b != 0.0)
    n_active, n_co = int(active.sum()), int(co_held.sum())

    if n_active < config.min_active_cells:
        return OrthogonalityPair(
            **base, active_cells=n_active, co_held_cells=n_co,
            same_direction_share=None, pearson=None, spearman=None,
            verdict="not_measurable_too_few_active_cells",
            blocker=f"ORTHOGONALITY_NOT_MEASURABLE({n_active}_active_cells)",
            note=f"活跃单元 {n_active} < {config.min_active_cells} -> 测不出来；fail-closed",
        )

    pearson = _corr(a[active], b[active], "pearson")
    spearman = _corr(a[active], b[active], "spearman")
    same_share = (
        round(float(np.mean(np.sign(a[co_held]) == np.sign(b[co_held]))), 4)
        if n_co else None
    )

    if n_co < config.min_co_held_cells:
        return OrthogonalityPair(
            **base, active_cells=n_active, co_held_cells=n_co,
            same_direction_share=same_share, pearson=pearson, spearman=spearman,
            verdict="orthogonal_low_overlap", blocker=None,
            note=(
                f"同时持仓单元 {n_co} < {config.min_co_held_cells}"
                "：几乎没在同一天同一币上共同下注"
            ),
        )

    corr_hit = pearson is not None and abs(pearson) >= config.max_abs_position_correlation
    share_hit = same_share is not None and same_share >= config.max_same_direction_share
    if corr_hit or share_hit:
        reason = "corr" if corr_hit else "same_direction"
        return OrthogonalityPair(
            **base, active_cells=n_active, co_held_cells=n_co,
            same_direction_share=same_share, pearson=pearson, spearman=spearman,
            verdict="correlated_with_rejected_family",
            blocker=(
                "ORTHOGONALITY_OVERLAP_WITH_REJECTED_FAMILY"
                f"({family.mechanism_tag}:{reason})"
            ),
            note="与已拒家族持仓重合超冻结阈值 = 换皮重测，直接拒",
        )
    return OrthogonalityPair(
        **base, active_cells=n_active, co_held_cells=n_co,
        same_direction_share=same_share, pearson=pearson, spearman=spearman,
        verdict="orthogonal", blocker=None,
    )


def orthogonality_test(
    per_event: list[dict[str, Any]],
    *,
    candidate_data_inputs: tuple[str, ...] = (),
    references: tuple[ReferenceSeries, ...] | None = None,
    config: OrthogonalityConfig | None = None,
    as_of: str = ORTHOGONALITY_AS_OF,
) -> OrthogonalityResult:
    """门 4：候选持仓序列 vs 4 个可审计家族，数据驱动判定。"""
    config = config or OrthogonalityConfig()
    refs = references if references is not None else cached_reference_series(as_of)
    if not refs:
        raise OrthogonalityError("empty reference set (门 4 不得在无参照集时放行)")

    candidate = candidate_exposure(per_event)
    if candidate.empty:
        raise OrthogonalityError(
            "candidate produced no settled positions for orthogonality projection"
        )

    pairs = [
        _compare(
            candidate, ref,
            candidate_data_inputs=tuple(candidate_data_inputs),
            config=config,
        )
        for ref in refs
    ]
    blockers = [p.blocker for p in pairs if p.blocker]
    return OrthogonalityResult(
        as_of=as_of,
        n_families=len(refs),
        candidate_days=int(len(candidate.index)),
        candidate_symbols=sorted(candidate.columns),
        pairs=pairs,
        passed=not blockers,
        config=config,
        blockers=blockers,
    )


def v1_mechanism_overlap(hunting_ground: str) -> dict[str, Any]:
    """候选猎场与 v1 单币家族的**机理同源**披露（审计标，不判定）。

    v2 的 `funding_extreme_reversion` 与 v1 的 ref6c / swing-d 是同一个 alpha
    故事（funding 极端后反向），两者都已被 v1 判死。这不自动等于换皮--v1 是单币
    BTC + 固定分位 + train_probe，v2 是多币 + expanding-z + 十一道门，检验强度
    不是一个量级。但**审计必须把这件事说出来**，不能让读报告的人以为这是一块
    从没人碰过的地。
    """
    tag_map = {
        "funding_extreme_reversion": (
            "funding_extreme_reversion", "funding_carry_or_persistence",
        ),
        # 截面结构猎场与 v1 单币族无机理同源（v1 的 6 个 ref6 全是单币 BTC）；
        # 但注意它与**跨资产 4 家族**的同源由门 4 的数据驱动比对负责，不在本表。
        "cross_sectional_structure": (),
        # 异常波动截面（v2.21）：排序键 = 各币已实现波动的自身历史 z。v1 单币
        # 死家族里最邻近的是「波动压缩突破」类（swing 系，单币绝对阈值触发），
        # 但那携带的是 price_momentum_and_breakout 标签且属单币触发口径，与截面
        # 相对排序不同源；与跨资产 4 家族（价格/费率排序）的分界由门 4 数据驱动
        # 比对负责。如此披露，不预判定。
        "cross_sectional_abnormal_vol": (),
        "price_momentum_low_priority": (
            "price_momentum_and_breakout", "price_reversal_and_mean_reversion",
        ),
    }
    tags = tag_map.get(hunting_ground, ())
    families = [
        f for tag in tags for f in V1_SINGLE_COIN_MECHANISM_TAGS.get(tag, ())
    ]
    return {
        "shares_mechanism_with_v1_families": bool(families),
        "v1_mechanism_tags": list(tags),
        "v1_families": families,
        "level": "mechanism_tag_disclosure_only",
        "is_blocker": False,
        "note": (
            "v1 单币族用 swing 引擎、单币 BTC、固定分位、train_probe 强度；v2 是"
            "多币 + expanding-z + 十一道门。同机制标签 != 换皮，故只披露不判定；"
            "是否要把某个标签升级为硬 blocker 属用户/评审裁定（提案 §17.3）"
            if families else "该猎场与 v1 单币家族无机理同源记录"
        ),
    }


def orthogonality_to_audit_dict(
    result: OrthogonalityResult, *, hunting_ground: str | None = None
) -> dict[str, Any]:
    """门 4 审计段（层②套件的 `gate_4_orthogonality`）。"""
    return {
        **(
            {"v1_single_coin_mechanism_overlap": v1_mechanism_overlap(hunting_ground)}
            if hunting_ground else {}
        ),
        "reference_set": "4_auditable_rejected_families",
        "reference_set_note": (
            "提案 §12.1/§12.2：原「16 个被拒家族」口径无实体出处已作废；"
            "参照集 = rejection_ledger 的 4 个可审计家族"
        ),
        "as_of": result.as_of,
        "thresholds": {
            "max_abs_position_correlation": result.config.max_abs_position_correlation,
            "max_same_direction_share": result.config.max_same_direction_share,
            "min_co_held_cells": result.config.min_co_held_cells,
            "min_active_cells": result.config.min_active_cells,
        },
        "projection": "daily_signed_exposure_share_in_[-1,1]",
        "performance_recomputed_for_families": False,
        "shares_alpha_data_input_is_diagnostic_only": True,
        "candidate_days": result.candidate_days,
        "candidate_symbols": result.candidate_symbols,
        "families": [p.__dict__ for p in result.pairs],
        "passed": result.passed,
        "blockers": result.blockers,
    }
