# -*- coding: utf-8 -*-
"""历史沙盒边界的**唯一执行点**：把 crypto 永续研究语料截到 `HISTORY_END`。

## 这个模块要堵的洞

`candidate_spec_v2.HISTORY_END` 把 crypto 语料切成两半：`<= HISTORY_END` 是可
搜索的历史沙盒，之后是**前瞻专用区**——没有被任何策略搜索过的数据，是将来
validation 的唯一来源。规格闸（`validate_candidate_spec`）和 v2 执行壳
（`v2_execution_shell.load_symbol`）都强制这条边界。

但 v1 时代的两条研究线**没有**。`swing_backtest` / `swing_probe` /
`funding_carry_probe` 用的是

    data_end = mark.index.max()               # 语料最后一根 bar
    splits = compute_splits(..., end=data_end)

窗口锚在语料末端，而它们算的是 PnL / fit / oos / holdout。2026-08-22 的语料刷新
把 OKX 1h 推到 `2026-08-22 09:00`（29/29 币），于是这两条线**下次一跑**就会把
前瞻区读进绩效计算。

2026-08-28 的制品审计（`_scratch/_audit_forward_zone_reads.py`）确认它们自
`2026-07-11T20:59` 起没有再跑过，窗口最新末端是 `2026-04-04 14:00`——所以这是
**潜在隐患而不是已发生的污染**。本模块在它变成污染之前把口封上。

## 为什么是截断，不是 fail-closed 抛错

语料现在**永远**长于边界（刷新是常态，而且是好事）。抛错等于让这两条线全部
停摆——那不是闸，是关机。截断与 `v2_execution_shell.load_symbol` 同一语义
（`frame[frame.index <= cutoff]`），也与 A 股 `--as-of` 纪律同形。

## 为什么不能静默截断

静默会让人以为跑的是全部语料。所以**真的丢了行**才 `warnings.warn` 一次，并把
披露写进 `frame.attrs[SANDBOX_ATTR]`。没有行可丢时不警告——否则每次加载都响一
声，只会训练人忽略它（与 `CRYPTO_BRIEF_HANDOFF.md` §9.3 那条「每周期闪一次黄
只会训练人忽略真黄」同一判据）。

`attrs` 会在多数 pandas 运算后丢失，所以它是**给写制品的人取用的便利**，不是
保证；保证由警告和这里的测试提供。

## 边界只有一个来源

`HISTORY_END` 从 `candidate_spec_v2` **导入**，绝不在这里复制。仓库已经有过
「同一个 funding 空洞边界三份拷贝」的教训（`CRYPTO_BRIEF_HANDOFF.md` §3.11 ②），
不再造第四份。推进边界是需要留痕的裁定，改的是那**一个**常量。
"""

from __future__ import annotations

import warnings

import pandas as pd

from quantbox.research.candidate_spec_v2 import HISTORY_END

__all__ = [
    "HISTORY_END",
    "SANDBOX_ATTR",
    "HistorySandboxWarning",
    "history_sandbox_cutoff",
    "clamp_to_history_sandbox",
]

# 截断披露挂在 `frame.attrs` 的这个键下。
SANDBOX_ATTR = "history_sandbox_clamp"


class HistorySandboxWarning(UserWarning):
    """语料越过历史沙盒上界，已被截断（不是错误，但绝不能静默）。"""


def history_sandbox_cutoff(boundary: str | None = None) -> pd.Timestamp:
    """边界的 Timestamp 形式。

    `HISTORY_END` 是日期字符串而语料是小时级，所以取该日 `00:00` 并用 `<=`
    比较——与 `v2_execution_shell.load_symbol` 的 `pd.Timestamp(as_of)` 逐字
    一致。两处口径必须相同，否则同一份语料在两条线上会有一根 bar 的差别。
    """
    return pd.Timestamp(boundary or HISTORY_END)


def clamp_to_history_sandbox(
    frame: pd.DataFrame,
    *,
    name: str,
    boundary: str | None = None,
) -> pd.DataFrame:
    """把 `frame` 截到历史沙盒上界；越界行被丢弃，边界内的行逐位不变。

    Args:
        frame: DatetimeIndex 索引的语料，**必须已经归一为 naive UTC**。
        name: 出现在警告与披露里的可读名字（如 ``"BTC/USDT ohlcv_1h"``）。
        boundary: 仅供测试覆盖；生产调用一律用默认的 `HISTORY_END`。

    Returns:
        没有越界行时返回**原对象**（零拷贝、不警告）；否则返回截断后的副本，
        `attrs[SANDBOX_ATTR]` 带披露。
    """
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError(
            f"{name}: history-sandbox clamp needs a DatetimeIndex, "
            f"got {type(frame.index).__name__}"
        )
    if frame.index.tz is not None:
        # 带时区的索引与 naive 的 cutoff 比较会抛或给出错误结果。调用方必须先
        # 归一（三个装载器都是先归一再截断）——这里 fail-closed 而不是猜。
        raise ValueError(
            f"{name}: history-sandbox clamp expects naive UTC; normalise the "
            "index before clamping"
        )

    cutoff = history_sandbox_cutoff(boundary)
    beyond = int((frame.index > cutoff).sum())
    if beyond == 0:
        return frame

    corpus_end = frame.index.max()
    clamped = frame[frame.index <= cutoff].copy()
    clamped.attrs[SANDBOX_ATTR] = {
        "boundary": str(cutoff),
        "rows_dropped": beyond,
        "corpus_end": str(corpus_end),
        "clamped_end": str(clamped.index.max()) if len(clamped) else None,
    }
    warnings.warn(
        f"{name}: dropped {beyond} row(s) past the historical sandbox boundary "
        f"{cutoff.date()} (corpus ends {corpus_end}). The forward-only zone is "
        "reserved for future out-of-sample validation and must not enter a "
        "backtest; advancing the boundary is a ruling that must leave a trace.",
        HistorySandboxWarning,
        stacklevel=2,
    )
    return clamped
